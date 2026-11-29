"""Helpers shared by the analysis scripts.

The progress bar, the PDF writer and the statistical estimators used by both
``timing_performance.py`` and ``reconstruction_performance.py`` live here, so
that there is a single copy of each of them.
"""

import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats
from scipy.optimize import curve_fit

try:
    from tqdm import tqdm
except ImportError:  # tqdm not installed: a minimal text progress bar

    def tqdm(iterable, desc="", total=None, **_):
        """Minimal replacement of ``tqdm`` that prints a text bar on stderr.

        Parameters
        ----------
        iterable : iterable
            Items to loop over.
        desc : str, optional
            Text written before the bar.
        total : int, optional
            Number of items; ``len(iterable)`` by default.

        Yields
        ------
        object
            The items of ``iterable``, one at a time.
        """
        items = list(iterable)
        total = total or len(items)
        width = 30
        for i, item in enumerate(items, start=1):
            yield item
            done = int(width * i / total) if total else width
            sys.stderr.write(f"\r{desc} [{'#' * done}{'.' * (width - done)}] {i}/{total}")
            sys.stderr.flush()
        if total:
            sys.stderr.write("\n")


def save_plots(figs, output):
    """Save figures in a single PDF file, one per page.

    Parameters
    ----------
    figs : list of matplotlib.figure.Figure
        Figures in page order; ``None`` entries are skipped.
    output : str or pathlib.Path
        Output PDF file, overwritten if it exists.
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figs = [f for f in figs if f is not None]
    with PdfPages(output) as pdf:
        for fig in figs:
            pdf.savefig(fig, bbox_inches="tight")
    print(f"{len(figs)} plots saved in {output}")


def save_provenance(output, args, **extra):
    """Write the options of a run next to its output, for reproducibility.

    Parameters
    ----------
    output : str or pathlib.Path
        Output file of the analysis; the options go to the same name with the
        suffix ``.json``.
    args : argparse.Namespace
        Command line options.
    **extra
        Other information to store (e.g. the list of input folders).
    """
    record = {"command": " ".join(sys.argv),
              "options": {k: str(v) if isinstance(v, Path) else v
                          for k, v in vars(args).items()},
              **extra}
    path = Path(output).with_suffix(".json")
    path.write_text(json.dumps(record, indent=2, default=str))
    print(f"Options saved in {path}")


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
    >>> round(robust_width(np.random.default_rng(1).normal(0, 2, 100000)), 1)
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


def amdahl(n, serial_fraction):
    """Amdahl speed-up with ``n`` workers.

    Parameters
    ----------
    n : array_like
        Number of workers (threads).
    serial_fraction : float
        Fraction F of the work that cannot run in parallel.

    Returns
    -------
    numpy.ndarray
        ``1 / (F + (1 - F) / n)``.
    """
    n = np.asarray(n, dtype=float)
    return 1.0 / (serial_fraction + (1.0 - serial_fraction) / n)


def fit_amdahl(threads, speedups):
    """Fit Amdahl's law to measured speed-ups.

    Parameters
    ----------
    threads : array_like
        Number of threads of every point.
    speedups : array_like
        Measured speed-ups with respect to one thread.

    Returns
    -------
    (float, float)
        Serial fraction F and its error from the fit (NaN if fewer than three
        points); the error is scaled by the residuals, since the points have
        no individual errors.
    """
    threads = np.asarray(threads, dtype=float)
    speedups = np.asarray(speedups, dtype=float)
    good = np.isfinite(threads) & np.isfinite(speedups) & (threads > 0)
    if good.sum() < 3:
        return np.nan, np.nan
    try:
        popt, pcov = curve_fit(amdahl, threads[good], speedups[good], p0=(0.1,),
                               bounds=(0.0, 1.0))
    except (RuntimeError, ValueError):
        return np.nan, np.nan
    return float(popt[0]), float(np.sqrt(pcov[0, 0]))