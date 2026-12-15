"""Tests of the physics quantities of the plots (physics.py)."""

import numpy as np
import pandas as pd
import pytest

import physics


def fake_result(n=4000, width=0.01, seed=0, pulls=True, fitted=True):
    """A run as `matching.analyse` returns it, with known distributions."""
    rng = np.random.default_rng(seed)
    pt = rng.uniform(0.6, 10, n)
    residuals = pd.DataFrame({"rel_pt": rng.normal(0, width, n),
                              "res_phi": rng.normal(0, 1e-3, n),
                              "res_theta": rng.normal(0, 2e-3, n),
                              "pt_hit": pt, "n_meas": rng.choice([5, 6, 7], n)})
    if pulls:
        for column in ("pull_phi", "pull_theta", "pull_qop", "pull_pt"):
            residuals[column] = rng.standard_normal(n)
    ndf = rng.choice([5, 7], n)
    return {"summary": {"chi2_ndf_mean": 1.0},
            "tables": {"particles": pd.DataFrame({"pt": pt, "eta": rng.uniform(-2, 2, n),
                                                  "found": rng.random(n) < 0.9}),
                       "residuals": residuals.astype("float32"),
                       "fitted": (pd.DataFrame({"chi2": rng.chisquare(ndf), "ndf": ndf})
                                  if fitted else pd.DataFrame(columns=["chi2", "ndf"])),
                       "tracks": pd.DataFrame({"category": ["matched"] * (n - 2)
                                               + ["duplicate", "fake"],
                                               "n_meas": rng.choice([5, 6, 7], n)})}}


def test_histograms_long_shape():
    hist = physics.histograms({"a": [0.5, 1.5, 1.6], "b": []}, [0, 1, 2])
    assert list(hist.columns) == ["group", "lo", "hi", "value"]
    assert hist[hist["group"] == "a"]["value"].tolist() == [1, 2]
    assert hist[hist["group"] == "b"]["value"].tolist() == [0, 0]


def test_edges():
    edges = physics.span_edges([1.0, 10.0, np.nan], 4)
    assert len(edges) == 5 and edges[0] == 1.0 and edges[-1] == pytest.approx(10.0)
    assert physics.span_edges([1.0, 10.0], 2, log=True)[1] == pytest.approx(np.sqrt(10.0))
    assert physics.integer_edges([3, 5]).tolist() == [2.5, 3.5, 4.5, 5.5]


def test_efficiency_curve():
    particles = pd.DataFrame({"pt": [0.5, 0.7, 1.5, 1.6], "found": [True, False, True, True]})
    curve = physics.efficiency_curve(particles, "pt", np.array([0.0, 1.0, 2.0, 3.0]))
    assert curve["x"].tolist() == [0.5, 1.5, 2.5]
    assert curve["y"].iloc[:2].tolist() == pytest.approx([0.5, 1.0])
    assert np.isnan(curve["y"].iloc[2])                     # empty bin
    assert curve["y_hi"].iloc[1] == 0.0 and curve["y_lo"].iloc[1] > 0


def test_efficiency_curves_share_the_bins():
    runs = {"a": fake_result(seed=1), "b": fake_result(seed=2)}
    curves = physics.efficiency_curves(runs, "pt", 12, log=True)
    assert set(curves["group"]) == {"a", "b"}
    a, b = (curves[curves["group"] == g]["x"].tolist() for g in "ab")
    assert a == b and len(a) == 12
    assert curves["y"].mean() == pytest.approx(0.9, abs=0.02)


def test_residual_histograms():
    """Densities on median +- 5 widths of all the runs, with the width of every run."""
    runs = {"narrow": fake_result(width=0.01), "wide": fake_result(width=0.02, seed=3)}
    hist, st = physics.residual_histograms(runs, "rel_pt")
    st = st.set_index("group")
    assert st.loc["narrow", "width"] == pytest.approx(0.01, rel=0.05)
    assert st.loc["wide", "tracks"] == 4000
    assert st.loc["narrow", "outside"] < st.loc["wide", "outside"]
    narrow = hist[hist["group"] == "narrow"]
    assert np.sum(narrow["value"] * (narrow["hi"] - narrow["lo"])) == pytest.approx(1.0)


def test_residual_histograms_without_residuals():
    run = fake_result()
    run["tables"]["residuals"]["rel_pt"] = np.nan
    assert physics.residual_histograms({"a": run}, "rel_pt") is None


def test_binned_width():
    """The width grows with x; bins with too few tracks are dropped."""
    rng = np.random.default_rng(5)
    x = np.repeat([0.5, 1.5, 2.5], [1000, 2000, 10])
    t = pd.DataFrame({"x": x, "res": rng.normal(0, x)})
    out = physics.binned_width(t, "res", "x", np.array([0, 1, 2, 3]))
    assert out["y"].tolist() == pytest.approx([0.5, 1.5], rel=0.06)
    assert out["y_err"].iloc[1] == pytest.approx(out["y"].iloc[1] / np.sqrt(2 * 1999))


def test_resolution_curves():
    """One point per track length; the scale turns rad into mrad."""
    runs = {"a": fake_result()}
    curve = physics.resolution_curves(runs, "res_phi", "n_meas", scale=1e3)
    assert curve["x"].tolist() == pytest.approx([5, 6, 7], abs=0.01)
    assert curve["y"].tolist() == pytest.approx([1.0] * 3, rel=0.1)
    assert len(physics.resolution_curves(runs, "rel_pt", "pt_hit")) == 8


def test_track_length():
    hist, st = physics.track_length({"a": fake_result()})
    st = st.set_index("category")
    assert st.loc["matched", "tracks"] == 3998 and st.loc["duplicate", "tracks"] == 1
    assert set(hist["category"]) == {"matched", "duplicate"}


def test_chi2_and_pulls_need_fitted_tracks_and_covariance():
    """The Hough transform has neither: no distribution."""
    hough = fake_result(pulls=False, fitted=False)
    assert physics.chi2_histograms({"h": hough}) is None
    assert physics.pull_histograms({"h": hough}) is None
    hist, st = physics.chi2_histograms({"t": fake_result(), "h": hough})
    assert st["group"].tolist() == ["t"] and st["mean"].iloc[0] == 1.0
    hist, fits = physics.pull_histograms({"t": fake_result()})
    assert set(fits["pull"]) == {"pull_phi", "pull_theta", "pull_qop", "pull_pt"}
    assert fits["sigma"].tolist() == pytest.approx([1.0] * 4, abs=0.06)


def test_distributions_of_the_test_event(result):
    """Everything the detail pages draw, for the one event of the tests."""
    dist = physics.distributions({"4 layers": result})
    # The three reconstructable particles have the same pT: one bin, 2 of 3 found
    assert dist["efficiency_pt"]["y"].max() == pytest.approx(2 / 3)
    assert dist["residuals"]["rel_pt"] is not None
    assert dist["pulls"] is None                         # no covariance in the event
    assert dist["chi2"] is not None


def test_backend_differences():
    """Differences of the rates and ratio of the resolutions, on every common point."""
    rows = [{"backend": b, "layers": layers, "particles": p, "efficiency": eff,
             "fake_rate": 0.01, "duplicate_rate": 0.1, "res_pt_rel": res}
            for b, eff, res in (("gpu", 0.99, 0.02), ("hough", 0.95, 0.04))
            for layers in (4, 6) for p in (10, 100)]
    diff = physics.backend_differences(pd.DataFrame(rows[:-1]), "gpu", "hough")
    assert len(diff) == 3
    assert diff["efficiency_diff"].tolist() == pytest.approx([0.04] * 3)
    assert diff["fake_rate_diff"].tolist() == pytest.approx([0.0] * 3)
    assert diff["res_pt_ratio"].tolist() == pytest.approx([0.5] * 3)
