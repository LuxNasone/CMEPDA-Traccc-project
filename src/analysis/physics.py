"""Physics quantities for the plots, from the cached analysis of the runs.

`matching.analyse` reduces every run to a summary and a few compact tables;
the functions here turn them into what the pages draw, in two shapes only:

*curve*
    a long DataFrame with the columns ``group`` (one line each), ``x``, ``y``
    and, when known, the errors ``y_lo`` and ``y_hi`` (distances from ``y``)
    or ``y_err``;
*histogram*
    a long DataFrame with the columns ``group``, ``lo``, ``hi`` (bin edges)
    and ``value`` (count or density), plus a table of statistics with one
    row per group (number of entries, width, Gaussian fit, ...).

A run is passed as ``{label: result}``, ``result`` as returned by
`matching.analyse`; the labels become the groups. Nothing here reads a file
or draws.
"""

import numpy as np
import pandas as pd

from matching import PULLS
from stats import clopper_pearson, gaussian_core_fit, histogram, robust_width

## Smallest number of tracks in a bin of the resolution curves
MIN_TRACKS_PER_BIN = 50

## Residuals whose distributions are drawn
RESIDUALS = ("rel_pt", "res_phi", "res_theta")

## Categories of tracks whose length is drawn
LENGTH_CATEGORIES = ("matched", "duplicate")


# --- the two shapes ------------------------------------------------------------------------

def histograms(samples, edges, density=False):
    """Histogram of every sample, in the long shape.

    Parameters
    ----------
    samples : dict
        Group -> values.
    edges : array_like
        Bin edges, the same for all the groups.
    density : bool, optional

    Returns
    -------
    pandas.DataFrame
        group, lo, hi, value.
    """
    edges = np.asarray(edges, dtype=float)
    parts = [pd.DataFrame({"group": group, "lo": edges[:-1], "hi": edges[1:],
                           "value": histogram(values, edges, density)})
             for group, values in samples.items()]
    return (pd.concat(parts, ignore_index=True) if parts
            else pd.DataFrame(columns=["group", "lo", "hi", "value"]))


def span_edges(values, bins, log=False):
    """Bin edges that span a set of values.

    Parameters
    ----------
    values : array_like
    bins : int
    log : bool, optional
        Logarithmic bins.

    Returns
    -------
    numpy.ndarray
    """
    values = pd.Series(values, dtype=float).dropna()
    low, high = values.min(), values.max()
    if log:
        return np.geomspace(low, high * (1 + 1e-9), bins + 1)
    return np.linspace(low, high + 1e-9 * abs(high), bins + 1)


def integer_edges(values):
    """Bins of width 1 centred on the integers of a set of values.

    Examples
    --------
    >>> integer_edges([3, 5]).tolist()
    [2.5, 3.5, 4.5, 5.5]
    """
    values = pd.Series(values, dtype=float).dropna()
    return np.arange(values.min(), values.max() + 2) - 0.5


def _tables(runs, name):
    """One table of every run: label -> DataFrame."""
    return {label: result["tables"][name] for label, result in runs.items()}


# --- efficiency ----------------------------------------------------------------------------

def efficiency_curve(particles, column, edges):
    """Efficiency in bins of a particle variable, with exact errors.

    Parameters
    ----------
    particles : pandas.DataFrame
        Reconstructable particles, with found.
    column : str
        Variable, e.g. ``"pt"`` or ``"eta"``.
    edges : numpy.ndarray

    Returns
    -------
    pandas.DataFrame
        x (bin centres), y (efficiency, NaN in the empty bins), y_lo and
        y_hi (Clopper-Pearson 68%).
    """
    total, _ = np.histogram(particles[column], edges)
    found, _ = np.histogram(particles.loc[particles["found"], column], edges)
    eff, lo, hi = clopper_pearson(found, total)
    return pd.DataFrame({"x": 0.5 * (edges[1:] + edges[:-1]), "y": eff, "y_lo": lo,
                         "y_hi": hi})


def efficiency_curves(runs, column, bins, log=False):
    """Efficiency against a particle variable, one curve per run.

    Parameters
    ----------
    runs : dict
        Label -> result of `matching.analyse`.
    column : str
    bins : int
    log : bool, optional
        Logarithmic bins.

    Returns
    -------
    pandas.DataFrame
        A curve; the bins span the values of all the runs.
    """
    particles = _tables(runs, "particles")
    edges = span_edges(pd.concat([p[column] for p in particles.values()]), bins, log)
    return pd.concat([efficiency_curve(p, column, edges).assign(group=label)
                      for label, p in particles.items()], ignore_index=True)


# --- resolutions ---------------------------------------------------------------------------

def residual_histograms(runs, column, n_widths=5.0, bins=60):
    """Distribution of the residual of one fitted parameter, every run.

    The range is ``median +- n_widths`` robust widths of all the runs, so the
    peak is visible even with long tails.

    Parameters
    ----------
    runs : dict
        Label -> result of `matching.analyse`.
    column : str
        Residual column.
    n_widths : float, optional
    bins : int, optional

    Returns
    -------
    (pandas.DataFrame, pandas.DataFrame) or None
        The histogram (densities) and the statistics of every run: tracks,
        robust width, fraction outside the range. ``None`` without residuals.
    """
    samples = {label: t[column].dropna() for label, t in _tables(runs, "residuals").items()}
    values = pd.concat(samples.values())
    if values.empty:
        return None
    centre, width = values.median(), robust_width(values)
    # All the residuals equal (e.g. a single track): no width, a fixed range
    if not width > 0:
        width = max(abs(centre), 1e-3) / n_widths
    edges = np.linspace(centre - n_widths * width, centre + n_widths * width, bins + 1)
    stats = pd.DataFrame([{"group": label, "tracks": len(v), "width": robust_width(v),
                           "outside": (np.mean((v < edges[0]) | (v > edges[-1]))
                                       if len(v) else np.nan)}
                          for label, v in samples.items()])
    return histograms(samples, edges, density=True), stats


def binned_width(t, column, by, edges):
    """Robust width of a residual in bins of another variable.

    Parameters
    ----------
    t : pandas.DataFrame
        Matched tracks with residuals.
    column : str
        Residual column.
    by : str
        Binning column.
    edges : numpy.ndarray

    Returns
    -------
    pandas.DataFrame
        x (mean of ``by`` in the bin), y (width) and y_err
        (``width / sqrt(2 (n - 1))``); only the bins with at least
        `MIN_TRACKS_PER_BIN` tracks.
    """
    grouped = t.groupby(pd.cut(t[by], edges), observed=True)
    out = pd.DataFrame({"x": grouped[by].mean(), "n": grouped.size(),
                        "y": grouped[column].agg(robust_width)})
    out = out[out["n"] >= MIN_TRACKS_PER_BIN]
    out["y_err"] = out["y"] / np.sqrt(2 * (out["n"] - 1))
    return out.reset_index(drop=True)


def resolution_curves(runs, column, by, scale=1.0):
    """Resolution of a parameter against the track length or the pT, every run.

    Parameters
    ----------
    runs : dict
        Label -> result of `matching.analyse`.
    column : str
        Residual column.
    by : {"n_meas", "pt_hit"}
        Measurements on the track (one bin per value) or true pT (8
        logarithmic bins).
    scale : float, optional
        Factor of the widths (1e3 for mrad).

    Returns
    -------
    pandas.DataFrame
        A curve; empty if no bin has enough tracks.
    """
    residuals = _tables(runs, "residuals")
    values = pd.concat([t[by] for t in residuals.values()]).dropna()
    if values.empty:
        return pd.DataFrame(columns=["group", "x", "y", "y_err"])
    edges = (integer_edges(values) if by == "n_meas"
             else np.geomspace(values.min(), values.max() * 1.0001, 9))
    parts = [binned_width(t, column, by, edges).assign(group=label)
             for label, t in residuals.items()]
    out = pd.concat(parts, ignore_index=True)
    out[["y", "y_err"]] *= scale
    return out


# --- tracks and fit ------------------------------------------------------------------------

def track_length(runs, categories=LENGTH_CATEGORIES):
    """Measurements per track of every category of tracks.

    Short duplicates point to tracks split in two pieces.

    Parameters
    ----------
    runs : dict
        Label -> result of `matching.analyse`.
    categories : tuple of str, optional

    Returns
    -------
    (pandas.DataFrame, pandas.DataFrame)
        Histogram (counts) and statistics (tracks, mean), both with a column
        ``category``; the runs without tracks of a category are left out of
        it.
    """
    tracks = _tables(runs, "tracks")
    edges = integer_edges(pd.concat([t["n_meas"] for t in tracks.values()]))
    hists, stats = [], []
    for category in categories:
        samples = {label: t.loc[t["category"] == category, "n_meas"].dropna()
                   for label, t in tracks.items()}
        samples = {label: n for label, n in samples.items() if len(n)}
        hists.append(histograms(samples, edges).assign(category=category))
        stats += [{"category": category, "group": label, "tracks": len(n), "mean": n.mean()}
                  for label, n in samples.items()]
    return pd.concat(hists, ignore_index=True), pd.DataFrame(stats)


def chi2_histograms(runs):
    """Distribution of chi2/ndf of the fitted tracks of every run.

    Parameters
    ----------
    runs : dict
        Label -> result of `matching.analyse`.

    Returns
    -------
    (pandas.DataFrame, pandas.DataFrame) or None
        Histogram (densities, 0 to 4) and statistics (mean chi2/ndf of the
        run); ``None`` if no run has fitted tracks (the Hough transform).
    """
    fitted = {label: t for label, t in _tables(runs, "fitted").items() if len(t)}
    if not fitted:
        return None
    samples = {label: t["chi2"] / t["ndf"] for label, t in fitted.items()}
    stats = pd.DataFrame([{"group": label,
                           "mean": runs[label]["summary"].get("chi2_ndf_mean", np.nan)}
                          for label in fitted])
    return histograms(samples, np.linspace(0, 4, 41), density=True), stats


def pull_histograms(runs):
    """Pulls of phi, theta, q/p and pT, with a Gaussian fit of their core.

    Parameters
    ----------
    runs : dict
        Label -> result of `matching.analyse`.

    Returns
    -------
    (pandas.DataFrame, pandas.DataFrame) or None
        Histogram (densities, -5 to 5) and fits (mu, sigma and their
        errors), both with a column ``pull``; ``None`` without pulls (no
        covariance in the tracks files).
    """
    residuals = {label: t for label, t in _tables(runs, "residuals").items() if PULLS[0] in t}
    if not residuals:
        return None
    hists, fits = [], []
    for pull in PULLS:
        samples = {label: t[pull].dropna() for label, t in residuals.items()}
        samples = {label: v for label, v in samples.items() if len(v)}
        hists.append(histograms(samples, np.linspace(-5, 5, 51), density=True)
                     .assign(pull=pull))
        fits += [{"pull": pull, "group": label, **gaussian_core_fit(v)}
                 for label, v in samples.items()]
    return pd.concat(hists, ignore_index=True), pd.DataFrame(fits)


def distributions(runs):
    """Everything the detail pages of a set of runs draw.

    Parameters
    ----------
    runs : dict
        Label -> result of `matching.analyse`, in the order of the legends.

    Returns
    -------
    dict
        ``efficiency_pt``, ``efficiency_eta`` (curves); ``residuals``
        (column -> histogram and statistics, or ``None``); ``length``;
        ``resolution_n_meas``, ``resolution_pt`` (residual column -> curve);
        ``chi2`` and ``pulls`` (or ``None``).
    """
    resolution = {"n_meas": {}, "pt_hit": {}}
    for by, curves in resolution.items():
        curves["rel_pt"] = resolution_curves(runs, "rel_pt", by)
        curves["res_phi"] = resolution_curves(runs, "res_phi", by, scale=1e3)
    return {"efficiency_pt": efficiency_curves(runs, "pt", 12, log=True),
            "efficiency_eta": efficiency_curves(runs, "eta", 10),
            "residuals": {column: residual_histograms(runs, column) for column in RESIDUALS},
            "length": track_length(runs),
            "resolution_n_meas": resolution["n_meas"],
            "resolution_pt": resolution["pt_hit"],
            "chi2": chi2_histograms(runs),
            "pulls": pull_histograms(runs)}


# --- comparison of the backends ------------------------------------------------------------

def backend_differences(summary, numerator, denominator):
    """Differences of two backends on every detector and multiplicity.

    Parameters
    ----------
    summary : pandas.DataFrame
        One row per run, with backend, layers and particles.
    numerator, denominator : str
        Backends.

    Returns
    -------
    pandas.DataFrame
        layers, particles, the differences of efficiency, fake rate and
        duplicate rate (numerator - denominator) and the ratio of the
        relative pT resolutions (numerator / denominator).
    """
    keys = ["layers", "particles"]
    top = summary[summary["backend"] == numerator].set_index(keys)
    bottom = summary[summary["backend"] == denominator].set_index(keys)
    out = pd.DataFrame({
        "efficiency_diff": top["efficiency"] - bottom["efficiency"],
        "fake_rate_diff": top["fake_rate"] - bottom["fake_rate"],
        "duplicate_rate_diff": top["duplicate_rate"] - bottom["duplicate_rate"],
        "res_pt_ratio": top["res_pt_rel"] / bottom["res_pt_rel"],
    })
    return out.dropna(how="all").reset_index()
