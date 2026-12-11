"""Crossmatch N LSDB catalogs with nway (astronomy-commons/lsdb-crossmatch#31).

This is the plumbing that connects the N-way alignment (#30) and the
single-pixel nway call (#32): it aligns the input catalogs, runs nway on every
aligned pixel with ``align_and_apply`` and wraps the result in a new catalog.
"""

from __future__ import annotations

import lsdb
import nested_pandas as npd
import numpy as np
import pandas as pd
from hats.pixel_tree import PixelAlignmentType
from lsdb.io.schema import get_arrow_schema
from lsdb.operations.functions.merge_catalog_functions import align_and_apply

from lsdb_crossmatch.nway.nway_alignment import align_n_trees
from lsdb_crossmatch.nway.nway_pixel import (
    NO_COUNTERPART,
    NwayCatalogConfig,
    _empty_result,
    nway_crossmatch_pixel,
    prepare_primary,
    prepare_secondary,
)

# Area of the whole sky in square degrees: 4 * pi steradians.
FULL_SKY_DEG2 = 4 * np.pi * (180 / np.pi) ** 2


# pylint: disable=too-many-locals
def nway_crossmatch_catalogs(
    primary: lsdb.Catalog,
    secondaries: list[lsdb.Catalog],
    configs: list[NwayCatalogConfig],
    *,
    radius_arcsec: float,
    source_densities: list[float] | None = None,
    output_catalog_name: str | None = None,
    **nway_kwargs,
) -> lsdb.Catalog:
    """Crossmatch a primary catalog with N secondary catalogs using nway.

    Parameters
    ----------
    primary : lsdb.Catalog
        The primary catalog. Every output row belongs to one primary source.
    secondaries : list of lsdb.Catalog
        The secondary catalogs. Each needs a margin cache, so counterparts
        just across a pixel boundary are found.
    configs : list of NwayCatalogConfig
        One config per catalog, primary first. Config names are used as
        column suffixes in the output.
    radius_arcsec : float
        Maximum separation considered by nway.
    source_densities : list of float, optional
        Rows per square degree of each catalog, primary first. Computed from
        each catalog's total rows and sky coverage when not given.
    output_catalog_name : str, optional
        Name of the result. Defaults to the catalog names joined by ``_x_``.
    **nway_kwargs
        Passed to ``nway_crossmatch_pixel`` (``match_flag``,
        ``prior_completeness``, ``keep_unmatched``).

    Returns
    -------
    lsdb.Catalog
        One row per match, partitioned like the aligned pixel tree.
    """
    if len(configs) != len(secondaries) + 1:
        raise ValueError(f"Need one config per catalog: got {len(configs)} for {len(secondaries) + 1}.")
    for secondary in secondaries:
        if secondary.margin is None:
            raise ValueError(f"Secondary catalog '{secondary.name}' needs a margin cache.")

        margin_threshold = secondary.margin.hc_structure.catalog_info.margin_threshold
        if margin_threshold < radius_arcsec:
            raise ValueError(
                f"Secondary catalog '{secondary.name}' has a {margin_threshold} arcsec margin, "
                f"smaller than the {radius_arcsec} arcsec crossmatch radius."
            )

    # Inputs in the order perform_nway_crossmatch expects:
    # [primary, secondary_1, margin_1, secondary_2, margin_2, ...]
    inputs = [primary]
    for secondary in secondaries:
        inputs += [secondary, secondary.margin]

    # LEFT keeps all sky covered by the primary, even where a secondary is missing.
    alignment = align_n_trees(
        [catalog.hc_structure.pixel_tree for catalog in inputs], PixelAlignmentType.LEFT
    )
    aligned_pixels = alignment.aligned_pixels()

    if source_densities is None:
        source_densities = [_source_density(catalog) for catalog in [primary, *secondaries]]

    meta = _create_nway_meta([primary, *secondaries], configs)

    op = align_and_apply(
        [(catalog, alignment.catalog_pixels(k)) for k, catalog in enumerate(inputs)]
        + [(None, aligned_pixels)],
        perform_nway_crossmatch,
        meta,
        aligned_pixels,
        n_catalogs=len(inputs),
        configs=configs,
        radius_arcsec=radius_arcsec,
        source_densities=source_densities,
        **nway_kwargs,
    )

    if output_catalog_name is None:
        output_catalog_name = "_x_".join(catalog.name for catalog in [primary, *secondaries])
    primary_config = configs[0]
    catalog_info = primary.hc_structure.catalog_info.copy_and_update(
        catalog_name=output_catalog_name,
        ra_column=f"{primary_config.ra_column}_{primary_config.name}",
        dec_column=f"{primary_config.dec_column}_{primary_config.name}",
        total_rows=None,
        default_columns=None,
    )

    # With LEFT alignment the output covers the primary's sky. If unmatched rows
    # are dropped this is an overestimate, which is still safe for LSDB to use.
    hc_catalog = primary.hc_structure.__class__(
        catalog_info,
        alignment.pixel_tree,
        schema=get_arrow_schema(op.meta),
        moc=primary.hc_structure.moc,
    )
    return lsdb.Catalog(op, hc_catalog)


def _source_density(catalog: lsdb.Catalog) -> float:
    """Rows per square degree over the sky the catalog covers."""
    total_rows = catalog.hc_structure.catalog_info.total_rows
    moc = catalog.hc_structure.moc
    if moc is None:
        moc = catalog.hc_structure.pixel_tree.to_moc()
    if not total_rows:
        raise ValueError(f"Catalog '{catalog.name}' has no total_rows; pass source_densities explicitly.")
    return total_rows / (moc.sky_fraction * FULL_SKY_DEG2)


def _create_nway_meta(catalogs: list[lsdb.Catalog], configs: list[NwayCatalogConfig]) -> npd.NestedFrame:
    """Empty frame with the output columns and dtypes, built the same way as the real rows."""
    indices, extra = _empty_result([config.name for config in configs])
    return _create_nway_crossmatch_df([catalog.meta for catalog in catalogs], configs, indices, extra)


def perform_nway_crossmatch(*args, **kwargs) -> npd.NestedFrame:
    """Run nway on the partitions of one aligned pixel (called by ``align_and_apply``).

    ``align_and_apply`` passes one flat list of positional arguments, in this order:

    1. the partition of every input (``n_catalogs`` of them), then ``None``
       for the ``(None, aligned_pixels)`` input,
    2. the pixel of every input, then the aligned pixel,
    3. the catalog info of every input, then ``None``,
    4. any extra positional arguments given to ``align_and_apply``.

    ``n_catalogs`` (catalogs + margins) comes in ``kwargs`` and tells us where
    each group ends. The inputs are ordered
    ``[primary, secondary_1, margin_1, secondary_2, margin_2, ...]``.
    """
    n_catalogs = kwargs.pop("n_catalogs")
    group = n_catalogs + 1  # every group also has one entry for the aligned pixel input

    partitions = list(args[:group])
    pixels = list(args[group : 2 * group])
    catalog_infos = list(args[2 * group : 3 * group])
    extra_args = args[3 * group :]

    # The last entry of each group belongs to the (None, aligned_pixels) input.
    frames = partitions[:-1]
    catalog_pixels = pixels[:-1]
    aligned_pixel = pixels[-1]
    catalog_infos = catalog_infos[:-1]

    configs = kwargs.pop("configs")

    # Primary: keep only the rows inside the aligned pixel, so a source is
    # never matched in two aligned pixels.
    primary_df = prepare_primary(
        frames[0],
        catalog_pixels[0],
        aligned_pixel,
        spatial_index_order=catalog_infos[0].healpix_order,
    )
    # Secondaries: partition + margin, so counterparts just outside the pixel are found.
    # frames[1:] alternates secondary, margin, secondary, margin, ...
    secondary_dfs = [prepare_secondary(frames[k], frames[k + 1]) for k in range(1, n_catalogs, 2)]
    match_frames = [primary_df, *secondary_dfs]

    indices, extra = nway_crossmatch_pixel(match_frames, configs, aligned_pixel.order, *extra_args, **kwargs)
    return _create_nway_crossmatch_df(match_frames, configs, indices, extra)


def _create_nway_crossmatch_df(frames, configs, indices, extra) -> npd.NestedFrame:
    """Build the output rows of one pixel from nway's row indices.

    Row ``i`` of the output joins ``frames[k].iloc[indices[k][i]]`` for every
    catalog ``k`` side by side, followed by nway's columns from ``extra``.
    Each catalog's columns get its config name as a suffix (``ra`` -> ``ra_B``).
    Where a catalog has no counterpart (index ``-1``) its columns are null.
    The output index is the primary's spatial index, so every row stays in
    the aligned pixel of its primary source.
    """
    blocks = []
    for frame, config, idx in zip(frames, configs, indices):
        rows = _take_rows(frame, idx)
        blocks.append(rows.add_suffix(f"_{config.name}"))
    blocks.append(extra.reset_index(drop=True))
    out = pd.concat(blocks, axis=1)

    primary = frames[0]
    out.index = primary.index[indices[0]]
    return npd.NestedFrame(out)


def _take_rows(frame: pd.DataFrame, idx: np.ndarray) -> pd.DataFrame:
    """Rows of ``frame`` at positions ``idx`` with a fresh 0..n-1 index; null rows where ``idx`` is -1."""
    found = idx != NO_COUNTERPART
    rows = frame.iloc[idx[found]].reset_index(drop=True)
    if found.all():
        return rows
    # Put the found rows at their output positions; reindex fills the rest with nulls.
    rows.index = np.flatnonzero(found)
    return rows.reindex(range(len(idx)))
