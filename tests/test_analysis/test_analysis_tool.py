"""Unit tests of the statistical tools and of the timing and physics helpers."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

# The scripts live in src/analysis and are not an installed package: look for
# them from tests/test_analysis/ (layout of the repository) or from a tests/
# folder next to them
HERE = Path(__file__).resolve()
for candidate in (HERE.parents[2] / "src" / "analysis", HERE.parents[1]):
    if (candidate / "common.py").is_file():
        sys.path.insert(0, str(candidate))
        break

# pylint: disable=wrong-import-position
from common import (amdahl, clopper_pearson, fit_amdahl, gaussian_core_fit,  # noqa: E402
                    robust_width)
import reconstruction_performance as reco  # noqa: E402
import timing_performance as timing  # noqa: E402


def test_robust_width_gaussian():
    """Half of the 16-84% interval is sigma for a Gaussian."""
    values = np.random.default_rng(0).normal(3.0, 2.0, 200_000)
    assert robust_width(values) == pytest.approx(2.0, rel=0.01)


def test_robust_width_ignores_tails_and_nan():
    """A few far outliers and NaN do not change the width."""
    rng = np.random.default_rng(1)
    values = np.concatenate([rng.normal(0, 1, 100_000), [1e6] * 100, [np.nan] * 10])
    assert robust_width(values) == pytest.approx(1.0, rel=0.02)
    assert np.isnan(robust_width([]))


def test_clopper_pearson_edges():
    """The interval at k = n is not empty and stays in [0, 1]."""
    eff, low, high = clopper_pearson(100, 100)
    assert eff == 1.0 and high == 0.0
    # Exact lower bound: (alpha/2)^(1/n) for k = n
    assert eff - low == pytest.approx(((1 - 0.6827) / 2) ** (1 / 100))
    eff, low, high = clopper_pearson(0, 100)
    assert eff == 0.0 and low == 0.0 and high > 0
    assert np.isnan(clopper_pearson(0, 0)[0])


def test_clopper_pearson_covers_normal_approximation():
    """For large n the interval matches the normal approximation."""
    eff, low, high = clopper_pearson(5000, 10000)
    sigma = np.sqrt(0.25 / 10000)
    assert low == pytest.approx(sigma, rel=0.02)
    assert high == pytest.approx(sigma, rel=0.02)
    assert eff == 0.5


def test_gaussian_core_fit_recovers_parameters():
    """The fit of a Gaussian with tails gives the core mean and sigma."""
    rng = np.random.default_rng(2)
    values = np.concatenate([rng.normal(0.1, 1.2, 50_000), rng.uniform(-50, 50, 500)])
    fit = gaussian_core_fit(values)
    assert fit["mu"] == pytest.approx(0.1, abs=4 * fit["mu_err"] + 0.01)
    assert fit["sigma"] == pytest.approx(1.2, rel=0.03)
    assert 0 < fit["outside"] < 0.05


def test_gaussian_core_fit_small_sample():
    """Too few values give NaN, not an exception."""
    assert np.isnan(gaussian_core_fit([1.0, 2.0])["sigma"])


@pytest.mark.parametrize("fraction", [0.0, 0.05, 0.3])
def test_fit_amdahl_recovers_serial_fraction(fraction):
    """Fitting exact Amdahl points gives back the serial fraction."""
    threads = np.array([1, 2, 4, 8, 16, 32])
    value, _ = fit_amdahl(threads, amdahl(threads, fraction))
    assert value == pytest.approx(fraction, abs=1e-4)


def test_amdahl_limits():
    """One thread gives no speed-up; many threads tend to 1 / F."""
    assert amdahl(1, 0.2) == pytest.approx(1.0)
    assert amdahl(1e9, 0.2) == pytest.approx(5.0, rel=1e-6)


def test_thread_usage():
    """Two threads busy half of the time each give 0.5."""
    data = pd.DataFrame({"thread": [0, 1], "t_start_ms": [0.0, 50.0],
                         "t_end_ms": [50.0, 100.0]})
    assert timing.thread_usage(data) == pytest.approx(0.5)


def test_drop_warmup_removes_first_event_of_every_thread():
    """The earliest event of each thread is removed."""
    data = pd.DataFrame({"thread": [0, 0, 1, 1], "t_start_ms": [0, 10, 1, 12]})
    assert timing.drop_warmup(data)["t_start_ms"].tolist() == [10, 12]


def test_scaling_table_speedup_and_efficiency():
    """Speed-up and efficiency are computed against the 1-thread series."""
    series = {
        f"{n} threads": pd.DataFrame({"backend": ["gpu"], "run": ["run_10"], "particles": [10],
                                      "threads": [n], "events_per_s": [10.0 * s],
                                      "thread_usage": [1.0]})
        for n, s in ((1, 1.0), (2, 2.0), (4, 3.0))
    }
    table = timing.scaling_table(series).set_index("threads")
    assert table.loc[4, "speedup"] == pytest.approx(3.0)
    assert table.loc[4, "efficiency"] == pytest.approx(0.75)


def test_classify_tracks_keeps_the_best_track():
    """The purest (then longest) track of a particle is matched, whatever the order."""
    tracks = pd.DataFrame({"track_id": [0, 1, 2], "particle_id": [7.0, 7.0, 3.0],
                           "purity": [0.6, 1.0, 0.2], "n_meas": [4, 7, 5]})
    out = reco.classify_tracks(tracks, min_fraction=0.5)
    assert out["category"].tolist() == ["duplicate", "matched", "fake"]


def test_fit_quality_detects_wrong_ndf():
    """p-values computed with ndf + 5 are not uniform and give chi2/ndf < 1."""
    rng = np.random.default_rng(3)
    ndf = rng.choice([5, 7, 9, 11], 20_000)
    chi2 = rng.chisquare(ndf)
    good = pd.DataFrame({"ndf": ndf, "pval": stats.chi2.sf(chi2, ndf), "n_meas": (ndf + 5) // 2})
    bad = good.assign(pval=stats.chi2.sf(chi2, ndf + 5))
    _, checks_good = reco.fit_quality(good)
    _, checks_bad = reco.fit_quality(bad)
    assert checks_good["ks_pvalue"] > 1e-3
    assert checks_good["chi2_slope"] == pytest.approx(1.0, abs=0.05)
    assert checks_good["ndf_minus_2nmeas"] == -5
    assert checks_bad["ks_pvalue"] < 1e-10
    assert checks_bad["chi2_ndf_mean"] < 0.8