import lsdb
import numpy as np
import pandas as pd
import pytest

from lsdb_crossmatch.nway.nway_catalog import nway_crossmatch_catalogs
from lsdb_crossmatch.nway.nway_pixel import NwayCatalogConfig, nway_crossmatch_pixel

ARCSEC = 1 / 3600
RADIUS_ARCSEC = 3


def make_frames(n=600, seed=7):
    """Noisy copies of the same sources in a 1x1 deg patch, with known true ids.

    A has every source, B 80% of them plus unrelated field sources, C 60%.
    """
    rng = np.random.default_rng(seed)
    ra = rng.uniform(150.0, 151.0, n)
    dec = rng.uniform(2.0, 3.0, n)
    true_id = np.arange(n)

    def noisy_copy(keep, err_arcsec, n_field=0):
        n_keep = keep.sum()
        return pd.DataFrame(
            {
                "ra": np.concatenate(
                    [ra[keep] + rng.normal(0, err_arcsec * ARCSEC, n_keep), rng.uniform(150, 151, n_field)]
                ),
                "dec": np.concatenate(
                    [dec[keep] + rng.normal(0, err_arcsec * ARCSEC, n_keep), rng.uniform(2, 3, n_field)]
                ),
                "err": err_arcsec,
                "true_id": np.concatenate([true_id[keep], np.full(n_field, -1)]),
            }
        )

    a = noisy_copy(np.ones(n, dtype=bool), 0.3)
    b = noisy_copy(rng.random(n) < 0.8, 0.5, n_field=200)
    c = noisy_copy(rng.random(n) < 0.6, 0.8)
    return a, b, c


def to_catalog(df, name, partition_rows):
    """Partition a frame into an LSDB catalog with a margin cache wider than the match radius."""
    return lsdb.from_dataframe(
        df,
        catalog_name=name,
        partition_rows=partition_rows,
        highest_order=10,
        margin_threshold=3 * RADIUS_ARCSEC,
    )


@pytest.fixture(name="frames")
def frames_fixture():
    return make_frames()


@pytest.fixture(name="catalogs")
def catalogs_fixture(frames):
    a, b, c = frames
    # Different partition sizes give the three catalogs different pixel trees.
    return to_catalog(a, "A", 60), to_catalog(b, "B", 150), to_catalog(c, "C", 300)


@pytest.fixture(name="configs")
def configs_fixture():
    return [
        NwayCatalogConfig(name=name, ra_column="ra", dec_column="dec", pos_err_column="err")
        for name in ("A", "B", "C")
    ]


def test_catalogs_have_different_pixel_trees(catalogs):
    """Guard for the other tests: alignment is only exercised if the trees differ."""
    pixel_sets = [set(catalog.get_healpix_pixels()) for catalog in catalogs]
    assert pixel_sets[0] != pixel_sets[1] != pixel_sets[2]
    assert len(pixel_sets[0]) > 1


def test_finds_true_counterparts(frames, catalogs, configs):
    a, b, c = catalogs
    result = nway_crossmatch_catalogs(a, [b, c], configs, radius_arcsec=RADIUS_ARCSEC, match_flag=1)
    df = result.compute()

    # With match_flag=1 every primary source appears at most once...
    assert not df["true_id_A"].duplicated().any()
    # ...and every source seen in all three catalogs is found.
    in_all = set(frames[1]["true_id"]) & set(frames[2]["true_id"])
    assert in_all <= set(df["true_id_A"])
    # Every counterpart nway picked is the true one.
    for name in ("B", "C"):
        matched = df[f"true_id_{name}"].notna()
        assert (df.loc[matched, f"true_id_{name}"] == df.loc[matched, "true_id_A"]).all()


@pytest.mark.parametrize(
    "partition_rows",
    [(60, 150, 300), (300, 150, 60)],
    ids=["primary_finest", "primary_coarsest"],
)
def test_same_result_as_one_nway_call_on_whole_catalogs(frames, configs, partition_rows):
    """Splitting the sky into pixels must not change nway's answer.

    With the coarsest primary, primary pixels are larger than the aligned
    pixels and have to be split up by ``prepare_primary``.
    """
    a, b, c = (to_catalog(frame, name, rows) for frame, name, rows in zip(frames, "ABC", partition_rows))
    densities = [len(frame) for frame in frames]  # rows per deg^2 over the 1 deg^2 patch

    result = nway_crossmatch_catalogs(
        a, [b, c], configs, radius_arcsec=RADIUS_ARCSEC, source_densities=densities
    ).compute()

    indices, extra = nway_crossmatch_pixel(
        list(frames), configs, 0, radius_arcsec=RADIUS_ARCSEC, source_densities=densities
    )
    expected = pd.DataFrame(
        {
            f"true_id_{config.name}": np.where(idx >= 0, frame["true_id"].to_numpy()[idx], -2)
            for frame, config, idx in zip(frames, configs, indices)
        }
    )
    # Field sources share true_id -1, so also key on the B position to tell them apart.
    expected["ra_B"] = np.where(indices[1] >= 0, frames[1]["ra"].to_numpy()[indices[1]], np.nan)
    expected["prob_this_match"] = extra["prob_this_match"].to_numpy()

    actual = pd.DataFrame(
        {
            "true_id_A": result["true_id_A"].to_numpy(),
            "true_id_B": result["true_id_B"].fillna(-2).to_numpy(dtype=np.int64),
            "true_id_C": result["true_id_C"].fillna(-2).to_numpy(dtype=np.int64),
            "ra_B": result["ra_B"].to_numpy(dtype=float, na_value=np.nan),
            "prob_this_match": result["prob_this_match"].to_numpy(),
        }
    )

    keys = ["true_id_A", "true_id_B", "true_id_C", "ra_B"]
    expected = expected.sort_values(keys).reset_index(drop=True)
    actual = actual.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_result_matches_meta(catalogs, configs):
    a, b, c = catalogs
    result = nway_crossmatch_catalogs(a, [b, c], configs, radius_arcsec=RADIUS_ARCSEC)
    df = result.compute()

    assert list(df.columns) == list(result.columns)
    pd.testing.assert_series_equal(df.dtypes, result.dtypes)
    assert df.index.name == a.meta.index.name
    assert result.hc_structure.catalog_info.ra_column == "ra_A"
    assert result.name == "A_x_B_x_C"
    assert result.hc_structure.moc == a.hc_structure.moc


def test_keeps_primary_sky_not_covered_by_a_secondary(frames, configs):
    """LEFT alignment: primary rows outside C's coverage are still matched with B."""
    a_df, b_df, c_df = frames
    c_half = c_df[c_df["dec"] < 2.5]
    a, b, c = to_catalog(a_df, "A", 60), to_catalog(b_df, "B", 150), to_catalog(c_half, "C", 300)

    df = nway_crossmatch_catalogs(a, [b, c], configs, radius_arcsec=RADIUS_ARCSEC, match_flag=1).compute()

    north = df[df["dec_A"] > 2.6]
    assert len(north) > 0
    assert north["true_id_C"].isna().all()
    assert north["true_id_B"].notna().any()


def test_needs_one_config_per_catalog(catalogs, configs):
    a, b, c = catalogs
    with pytest.raises(ValueError, match="one config per catalog"):
        nway_crossmatch_catalogs(a, [b, c], configs[:2], radius_arcsec=RADIUS_ARCSEC)


def test_secondary_needs_margin(frames, catalogs, configs):
    a, b, _ = catalogs
    c_no_margin = lsdb.from_dataframe(frames[2], catalog_name="C", margin_threshold=None)
    with pytest.raises(ValueError, match="needs a margin cache"):
        nway_crossmatch_catalogs(a, [b, c_no_margin], configs, radius_arcsec=RADIUS_ARCSEC)


def test_secondary_margin_must_cover_radius(frames, catalogs, configs):
    a, b, _ = catalogs
    c_thin_margin = lsdb.from_dataframe(frames[2], catalog_name="C", margin_threshold=1)
    with pytest.raises(ValueError, match="smaller than the 3 arcsec crossmatch radius"):
        nway_crossmatch_catalogs(a, [b, c_thin_margin], configs, radius_arcsec=RADIUS_ARCSEC)
