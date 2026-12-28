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
    row per group (number of entries, width, ...).

A run is passed as ``{label: result}``, ``result`` as returned by
`matching.analyse`; the labels become the groups. Nothing here reads a file
or draws.
"""

import numpy as np
import pandas as pd

from stats import clopper_pearson, histogram, robust_width

## Smallest number of tracks in a bin of the resolution curves
MIN_TRACKS_PER_BIN = 50

## Residuals whose distributions are drawn
RESIDUALS = ("rel_pt", "res_phi", "res_theta")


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


def resolution_curves(runs, column, scale=1.0):
    """Resolution of a parameter against the true pT (8 logarithmic bins), every run.

    Parameters
    ----------
    runs : dict
        Label -> result of `matching.analyse`.
    column : str
        Residual column.
    scale : float, optional
        Factor of the widths (1e3 for mrad).

    Returns
    -------
    pandas.DataFrame
        A curve; empty if no bin has enough tracks.
    """
    residuals = _tables(runs, "residuals")
    values = pd.concat([t["pt_hit"] for t in residuals.values()]).dropna()
    if values.empty:
        return pd.DataFrame(columns=["group", "x", "y", "y_err"])
    edges = np.geomspace(values.min(), values.max() * 1.0001, 9)
    parts = [binned_width(t, column, "pt_hit", edges).assign(group=label)
             for label, t in residuals.items()]
    out = pd.concat(parts, ignore_index=True)
    out[["y", "y_err"]] *= scale
    return out


# --- fit -----------------------------------------------------------------------------------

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
        (column -> histogram and statistics, or ``None``);
        ``resolution_pt`` (residual column -> curve); ``chi2`` (or ``None``).
    """
    return {"efficiency_pt": efficiency_curves(runs, "pt", 12, log=True),
            "efficiency_eta": efficiency_curves(runs, "eta", 10),
            "residuals": {column: residual_histograms(runs, column) for column in RESIDUALS},
            "resolution_pt": {"rel_pt": resolution_curves(runs, "rel_pt"),
                              "res_phi": resolution_curves(runs, "res_phi", scale=1e3)},
            "chi2": chi2_histograms(runs)}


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
