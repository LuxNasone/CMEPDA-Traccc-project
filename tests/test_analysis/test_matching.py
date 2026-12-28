"""Tests of the matching of the tracks to the truth (matching.py).

Most of them on the test event of synthetic.py.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import matching
from synthetic import PARTICLES


# --- truth and matching --------------------------------------------------------------------

def test_read_truth_links_measurements_to_particles(event_folders):
    meas, particles = matching.read_truth(event_folders[0], 0)
    assert len(meas) == sum(n for _, _, n in PARTICLES.values())
    # Every measurement goes back to the particle that crossed its module
    assert (meas["geometry_id"] % 1000 == meas["particle_id"]).all()
    particles = particles.set_index("particle_id")
    assert particles.loc[0, "pt"] == pytest.approx(2.0)
    assert particles.loc[4, "n_true_meas"] == 2


def test_match_measurements_takes_the_closest_on_the_same_module():
    truth = pd.DataFrame({"geometry_id": [1, 1, 2], "local0": [0.0, 1.0, 0.0],
                          "local1": [0.0, 0.0, 0.0], "particle_id": [10, 11, 12],
                          "tpx": 1.0, "tpy": 0.0, "tpz": 0.0})
    reco = pd.DataFrame({"track_id": [0, 0, 0], "geometry_id": [1, 1, 3],
                         "local0": [0.9, 0.1, 0.0], "local1": [0.0, 0.0, 0.0]})
    matched = matching.match_measurements(reco, truth, tolerance=0.25)
    assert list(matched["particle_id"][:2]) == [11, 10]
    assert np.isnan(matched["particle_id"][2])          # no true measurement on module 3


def test_match_measurements_respects_the_tolerance():
    truth = pd.DataFrame({"geometry_id": [1], "local0": [0.0], "local1": [0.0],
                          "particle_id": [10], "tpx": 1.0, "tpy": 0.0, "tpz": 0.0})
    reco = pd.DataFrame({"track_id": [0], "geometry_id": [1], "local0": [0.3], "local1": [0.0]})
    assert np.isnan(matching.match_measurements(reco, truth, 0.25)["particle_id"][0])
    assert matching.match_measurements(reco, truth, 0.5)["particle_id"][0] == 10


def test_classify_tracks_keeps_the_best_track():
    """The purest (then longest) track of a particle is matched, whatever the order."""
    tracks = pd.DataFrame({"track_id": [0, 1, 2], "particle_id": [7.0, 7.0, 3.0],
                           "purity": [0.6, 1.0, 0.2], "n_meas": [4, 7, 5]})
    out = matching.classify_tracks(tracks, min_fraction=0.5)
    assert out["category"].tolist() == ["duplicate", "matched", "fake"]


# --- one event -----------------------------------------------------------------------------

def test_track_categories(event):
    tracks, _ = event
    categories = tracks.set_index("track_id")["category"].to_dict()
    assert categories == {0: "matched", 1: "duplicate", 2: "matched", 3: "fake"}


def test_purity_of_a_mixed_track(event):
    track = event[0].set_index("track_id").loc[2]
    assert track["particle_id"] == 1
    assert track["purity"] == pytest.approx(2 / 3)


def test_reconstructable_and_found(event):
    particles = event[1].set_index("particle_id")
    assert list(particles["reconstructable"]) == [True, True, True, False, False]
    assert list(particles["found"]) == [True, True, False, False, False]


def test_stricter_purity_turns_the_mixed_track_into_a_fake(event_folders, cuts):
    truth, tracks_folder = event_folders
    strict = dataclasses.replace(cuts, min_fraction=0.8)
    tracks, _ = matching.analyse_event(tracks_folder, truth, 0, strict)
    assert tracks.set_index("track_id").loc[2, "category"] == "fake"


def test_analyse_events_in_parallel_processes(event_folders, cuts):
    """Two processes give the same result as one."""
    truth, tracks = event_folders
    serial = matching.analyse_events(tracks, truth, cuts, jobs=1)
    parallel = matching.analyse_events(tracks, truth, cuts, jobs=2)
    pd.testing.assert_frame_equal(serial[0], parallel[0])


def test_analyse_events_without_tracks(tmp_path, cuts):
    with pytest.raises(FileNotFoundError):
        matching.analyse_events(tmp_path, tmp_path, cuts)


# --- residuals -----------------------------------------------------------------------------

def test_exact_parameters_give_zero_residuals(event):
    residuals = matching.add_residuals(event[0])
    assert sorted(residuals["track_id"]) == [0, 2]      # matched tracks only
    for column in ("res_phi", "res_theta", "rel_pt"):
        assert residuals[column].abs().max() < 1e-9


def test_phi_residual_is_wrapped():
    tracks = pd.DataFrame({"category": ["matched"], "phi": [np.pi - 0.01],
                           "theta": [np.pi / 2], "qop": [1.0],
                           "tpx": [-1.0], "tpy": [-0.01], "tpz": [0.0]})
    # True phi is just below -pi + 0.01: the residual is small, not about 2 pi
    assert abs(matching.add_residuals(tracks)["res_phi"].iloc[0]) < 0.05


# --- fit quality and summary ---------------------------------------------------------------

def test_fit_quality_detects_wrong_ndf():
    """p-values computed with ndf + 5 are not uniform and give chi2/ndf < 1."""
    rng = np.random.default_rng(3)
    ndf = rng.choice([5, 7, 9, 11], 20_000)
    chi2 = rng.chisquare(ndf)
    good = pd.DataFrame({"ndf": ndf, "pval": stats.chi2.sf(chi2, ndf), "n_meas": (ndf + 5) // 2})
    bad = good.assign(pval=stats.chi2.sf(chi2, ndf + 5))
    fitted, checks_good = matching.fit_quality(good)
    _, checks_bad = matching.fit_quality(bad)
    assert fitted["chi2"].to_numpy() == pytest.approx(chi2, rel=1e-6)   # from the p-values
    assert checks_good["ks_pvalue"] > 1e-3
    assert checks_good["chi2_slope"] == pytest.approx(1.0, abs=0.05)
    assert checks_good["ndf_minus_2nmeas"] == -5
    assert checks_bad["ks_pvalue"] < 1e-10
    assert checks_bad["chi2_ndf_mean"] < 0.8


def test_fit_quality_without_fitted_tracks():
    """Without p-values, or without ndf > 0 (Hough transform), no checks."""
    tracks, checks = matching.fit_quality(pd.DataFrame({"ndf": [3]}))
    assert tracks.empty and checks == {}
    tracks, checks = matching.fit_quality(pd.DataFrame({"ndf": [0, -1], "pval": [0.5, 0.5]}))
    assert tracks.empty and checks == {}


def test_fit_summary():
    """Widths of the residuals, the angles in mrad."""
    rng = np.random.default_rng(4)
    residuals = pd.DataFrame({"rel_pt": rng.normal(0, 0.01, 20_000),
                              "res_phi": rng.normal(0, 1e-3, 20_000),
                              "res_theta": rng.normal(0, 2e-3, 20_000)})
    summary = matching.fit_summary(residuals)
    assert summary["res_pt_rel"] == pytest.approx(0.01, rel=0.05)
    assert summary["res_phi_mrad"] == pytest.approx(1.0, rel=0.05)
    assert summary["res_theta_mrad"] == pytest.approx(2.0, rel=0.05)


def test_summarize(event):
    row = matching.summarize(*event)
    assert (row["reconstructable"], row["found"], row["tracks"]) == (3, 2, 4)
    assert row["efficiency"] == pytest.approx(2 / 3)
    assert row["fake_rate"] == pytest.approx(1 / 4)
    assert row["duplicate_rate"] == pytest.approx(1 / 4)
    assert 0 < row["efficiency_lo"] < 2 / 3 and 0 < row["efficiency_hi"] < 1 / 3
    # Fake track: 3 measurements without a true one; the others all matched
    assert row["measurement_match_fraction"] == pytest.approx(11 / 14)


def test_summarize_without_reconstructable_particles():
    particles = pd.DataFrame({"reconstructable": [False], "found": [False]})
    tracks = pd.DataFrame({"category": [], "n_meas": [], "n_meas_matched": [],
                           "matched": [], "purity": []})
    row = matching.summarize(tracks, particles)
    assert np.isnan(row["efficiency"]) and np.isnan(row["fake_rate"])
    assert np.isnan(row["measurement_match_fraction"])


def test_analyse_keeps_the_summary(result):
    summary = result["summary"]
    assert summary["efficiency"] == pytest.approx(2 / 3)
    assert summary["fake_rate"] == pytest.approx(1 / 4)
    assert summary["matched_tracks"] == 2
    assert summary["chi2_ndf_mean"] > 0


def test_analyse_tables_are_compact(result):
    """Only the reconstructable particles, compact types."""
    tables = result["tables"]
    assert len(tables["particles"]) == 3 and tables["particles"]["found"].sum() == 2
    assert len(tables["residuals"]) == 2
    assert tables["residuals"].dtypes.eq(np.float32).all()
    assert list(tables["fitted"].columns) == ["chi2", "ndf"]
