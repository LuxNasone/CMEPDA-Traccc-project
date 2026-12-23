"""Statistical tools of the analysis.

Pure functions of numpy arrays: no files, no pandas tables, no plots.
"""

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit


def robust_width(values):
    """Width of a distribution that the tails do not inflate.

    Half of the 16-84% interval, equal to sigma for a Gaussian.

    Parameters
    ----------
    values : array_like
        Sample; non finite values are ignored.

    Returns
    -------
    float
        The width, NaN for an empty sample.

    Examples
    --------
    >>> round(float(robust_width(np.random.default_rng(1).normal(0, 2, 100000))), 1)
    2.0
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    low, high = np.percentile(values, [16, 84])
    return 0.5 * (high - low)


def clopper_pearson(k, n, cl=0.6827):
    """Efficiency with its exact (Clopper-Pearson) binomial interval.

    Unlike the normal approximation ``sqrt(e(1-e)/n)``, the interval is never
    empty at ``k = 0`` or ``k = n`` and never leaves [0, 1].

    Parameters
    ----------
    k : int or array_like
        Successes.
    n : int or array_like
        Trials.
    cl : float, optional
        Confidence level of the central interval (1 sigma by default).

    Returns
    -------
    (eff, err_low, err_high) : tuple of numpy.ndarray
        The ratio ``k / n`` and its distances from the bounds of the interval;
        NaN where ``n = 0``.

    Examples
    --------
    >>> eff, lo, hi = clopper_pearson(10, 10)
    >>> float(eff), float(hi), bool(lo > 0)
    (1.0, 0.0, True)
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    alpha = 1.0 - cl
    with np.errstate(invalid="ignore", divide="ignore"):
        eff = np.where(n > 0, k / n, np.nan)
        low = np.where(k > 0, stats.beta.ppf(alpha / 2, k, n - k + 1), 0.0)
        high = np.where(k < n, stats.beta.ppf(1 - alpha / 2, k + 1, n - k), 1.0)
    low = np.where(n > 0, low, np.nan)
    high = np.where(n > 0, high, np.nan)
    return eff, eff - low, high - eff


def gaussian_core_fit(values, n_sigma=3.0, bins=60):
    """Binned least-squares Gaussian fit of the core of a distribution.

    The fit range is ``median +- n_sigma * robust_width``, so the tails do not
    drive the result; the bin errors are Poisson (``sqrt(n)``).

    Parameters
    ----------
    values : array_like
        Sample to fit.
    n_sigma : float, optional
        Half width of the fit range in units of the robust width.
    bins : int, optional
        Number of bins in the fit range.

    Returns
    -------
    dict
        ``mu``, ``mu_err``, ``sigma``, ``sigma_err``, ``chi2``, ``ndf`` and the
        fraction of the sample outside the range (``outside``); NaN values if
        the fit cannot be done.
    """
    nan = {"mu": np.nan, "mu_err": np.nan, "sigma": np.nan, "sigma_err": np.nan,
           "chi2": np.nan, "ndf": 0, "outside": np.nan}
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    width = robust_width(values)
    if values.size < 50 or not width > 0:
        return nan
    centre = np.median(values)
    edges = np.linspace(centre - n_sigma * width, centre + n_sigma * width, bins + 1)
    counts, _ = np.histogram(values, edges)
    x = 0.5 * (edges[1:] + edges[:-1])
    bin_width = edges[1] - edges[0]
    good = counts > 0

    def model(xx, norm, mu, sigma):
        return norm * bin_width * stats.norm.pdf(xx, mu, sigma)

    try:
        popt, pcov = curve_fit(model, x[good], counts[good],
                               p0=(counts.sum(), centre, width),
                               sigma=np.sqrt(counts[good]), absolute_sigma=True)
    except RuntimeError:
        return nan
    chi2 = float(np.sum(((counts[good] - model(x[good], *popt)) / np.sqrt(counts[good])) ** 2))
    errors = np.sqrt(np.diag(pcov))
    inside = np.count_nonzero((values >= edges[0]) & (values <= edges[-1]))
    return {"mu": popt[1], "mu_err": errors[1], "sigma": abs(popt[2]), "sigma_err": errors[2],
            "chi2": chi2, "ndf": int(good.sum() - 3), "outside": 1.0 - inside / values.size}


def median_error(sigma, n):
    """Statistical error of the median of a sample.

    About ``1.2533 sigma / sqrt(n)`` for a Gaussian sample of ``n`` values.

    Parameters
    ----------
    sigma : float or array_like
        Width of the sample (e.g. half of its 16-84% interval).
    n : int or array_like
        Size of the sample.

    Returns
    -------
    float or numpy.ndarray

    Examples
    --------
    >>> round(float(median_error(1.0, 100)), 4)
    0.1253
    """
    return 1.2533 * np.asarray(sigma, dtype=float) / np.sqrt(n)


def histogram(values, edges, density=False):
    """Contents of the bins of a sample, non finite values ignored.

    Parameters
    ----------
    values : array_like
    edges : array_like
        Bin edges.
    density : bool, optional
        Normalize to unit area over the bins (the values outside do not count).

    Returns
    -------
    numpy.ndarray
        One value per bin; zeros for an empty sample.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    counts, _ = np.histogram(values, edges)
    counts = counts.astype(float)
    if density:
        area = np.sum(counts * np.diff(edges))
        counts = counts / area if area > 0 else counts
    return counts
