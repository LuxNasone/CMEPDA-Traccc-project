"""Tests of the statistical tools (stats.py)."""

import numpy as np
import pytest

from stats import clopper_pearson, gaussian_core_fit, histogram, median_error, robust_width


def test_robust_width_gaussian():
    """Half of the 16-84% interval is sigma for a Gaussian."""
    values = np.random.default_rng(0).normal(3.0, 2.0, 200_000)
    assert robust_width(values) == pytest.approx(2.0, rel=0.01)


def test_robust_width_ignores_tails_and_nan():
    """A few far outliers and NaN do not change the width; no values give NaN."""
    rng = np.random.default_rng(1)
    values = np.concatenate([rng.normal(0, 1, 100_000), [1e6] * 100, [np.nan] * 10])
    assert robust_width(values) == pytest.approx(1.0, rel=0.02)
    assert np.isnan(robust_width([]))


def test_clopper_pearson_edges():
    """At k = 0 and k = n the interval is not empty and stays in [0, 1]."""
    eff, low, high = clopper_pearson(100, 100)
    assert eff == 1.0 and high == 0.0
    # Exact lower bound: (alpha/2)^(1/n) for k = n
    assert eff - low == pytest.approx(((1 - 0.6827) / 2) ** (1 / 100))
    eff, low, high = clopper_pearson(0, 100)
    assert eff == 0.0 and low == 0.0 and high > 0
    assert np.isnan(clopper_pearson(0, 0)[0])


def test_clopper_pearson_matches_the_normal_approximation_for_large_n():
    eff, low, high = clopper_pearson(5000, 10000)
    sigma = np.sqrt(0.25 / 10000)
    assert eff == 0.5
    assert low == pytest.approx(sigma, rel=0.02) and high == pytest.approx(sigma, rel=0.02)


def test_clopper_pearson_on_arrays():
    """Bin by bin, NaN in the empty bins."""
    eff, low, _ = clopper_pearson([1, 2, 0], [2, 2, 0])
    assert eff[:2].tolist() == [0.5, 1.0] and np.isnan(eff[2]) and np.isnan(low[2])


def test_gaussian_core_fit_recovers_parameters():
    """The fit of a Gaussian with flat tails gives the mean and sigma of the core."""
    rng = np.random.default_rng(2)
    values = np.concatenate([rng.normal(0.1, 1.2, 50_000), rng.uniform(-50, 50, 500)])
    fit = gaussian_core_fit(values)
    assert fit["mu"] == pytest.approx(0.1, abs=4 * fit["mu_err"] + 0.01)
    assert fit["sigma"] == pytest.approx(1.2, rel=0.03)
    assert 0 < fit["outside"] < 0.05
    assert fit["ndf"] > 0 and fit["chi2"] / fit["ndf"] < 2


@pytest.mark.parametrize("values", [[1.0, 2.0], [3.0] * 100])
def test_gaussian_core_fit_without_a_fit(values):
    """Too few values, or no width, give NaN, not an exception."""
    assert np.isnan(gaussian_core_fit(values)["sigma"])


def test_median_error():
    """1.2533 sigma / sqrt(n), also on arrays."""
    assert median_error(2.0, 100) == pytest.approx(1.2533 * 0.2)
    assert median_error([1.0, 2.0], [4, 16]).tolist() == pytest.approx([0.62665, 0.62665])


def test_histogram_counts_and_density():
    """Counts per bin, NaN ignored; the density has unit area over the bins."""
    values = [0.5, 0.6, 1.5, np.nan, 5.0]
    assert histogram(values, [0, 1, 2]).tolist() == [2, 1]
    density = histogram(values, [0, 1, 3], density=True)
    assert np.sum(density * [1, 2]) == pytest.approx(1.0)
    assert histogram([], [0, 1]).tolist() == [0.0]
