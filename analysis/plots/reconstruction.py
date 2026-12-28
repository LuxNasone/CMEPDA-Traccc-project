"""Pages of the physics performance of one backend.

From the summary of its runs (one row each) and from the distributions of
`physics.distributions` for one multiplicity, one line per detector.
"""

import numpy as np
from matplotlib import pyplot as plt

from plots import primitives as draw
from plots.style import finish_legend, legend_text, retitle, shared_legend

## Rates drawn against the particles: column, label
RATES = (("efficiency", "Efficiency"), ("fake_rate", "Fake rate"),
         ("duplicate_rate", "Duplicate rate"))

## Residuals: column, axis label, title
RESIDUALS = (("rel_pt", r"$(p_T^{\mathrm{reco}} - p_T^{\mathrm{true}})\,/\,p_T^{\mathrm{true}}$",
              r"Relative $p_T$ resolution"),
             ("res_phi", r"$\phi_{\mathrm{reco}} - \phi_{\mathrm{true}}$ [rad]",
              r"$\phi$ resolution"),
             ("res_theta", r"$\theta_{\mathrm{reco}} - \theta_{\mathrm{true}}$ [rad]",
              r"$\theta$ resolution"))

## Resolutions against the pT: column, axis label
RESOLUTIONS = (("rel_pt", r"Relative $p_T$ resolution"),
               ("res_phi", r"$\phi$ resolution [mrad]"))

def rates(summary):
    """Efficiency, fake and duplicate rates against the particles, one line per detector.

    Parameters
    ----------
    summary : pandas.DataFrame
        One row per run of the backend.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (column, label) in zip(axes, RATES):
        draw.curves(ax, summary.sort_values("layers"), x="particles", y=column,
                    group="layers", label="{} layers", ms=4)
        ax.set_xscale("log")
        ax.set_xlabel("Particles per event")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("Tracking rates against the particles")
    fig.tight_layout()
    shared_legend(fig)
    return fig


def zoomed_limits(low, high, min_span=0.01, max_value=1.0):
    """Y range of an efficiency plot around its points.

    Parameters
    ----------
    low, high : float
        Lowest and highest point (NaN if none).
    min_span : float, optional
        Smallest range shown.
    max_value : float, optional
        Highest value shown, plus a margin.

    Returns
    -------
    (float, float)
        Bottom and top of the y axis.

    Examples
    --------
    >>> [round(v, 4) for v in zoomed_limits(0.98, 0.99)]
    [0.9785, 0.9915]
    """
    low = low if np.isfinite(low) else 0.0
    high = high if np.isfinite(high) else 1.0
    margin = 0.15 * max(high - low, min_span)
    top = min(high + margin, max_value + 0.2 * margin)
    bottom = max(min(low - margin, top - min_span), 0.0)
    return bottom, top


def efficiency(curves_pt, curves_eta, colours):
    """Efficiency against pT and against eta, side by side.

    Parameters
    ----------
    curves_pt, curves_eta : pandas.DataFrame
        Curves of `physics.efficiency_curves`.
    colours : dict
        Group -> colour.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, table, xlabel, name in ((axes[0], curves_pt, r"$p_T$ [GeV]", r"$p_T$"),
                                    (axes[1], curves_eta, r"$\eta$", r"$\eta$")):
        draw.curves(ax, table, colours=colours, ms=3)
        ax.set_ylim(*zoomed_limits(table["y"].min(), table["y"].max()))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Efficiency")
        ax.set_title(f"Efficiency against {name}")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_xscale("log")
    fig.suptitle("Efficiency of the reconstructable particles")
    fig.tight_layout()
    shared_legend(fig)
    return fig


def residuals(distributions, colours):
    """Residuals of pT, phi and theta on one page.

    Parameters
    ----------
    distributions : dict
        Column -> (histogram, statistics) of `physics.residual_histograms`,
        or ``None``.
    colours : dict
        Group -> colour.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without residuals.
    """
    if all(distributions.get(column) is None for column, _, _ in RESIDUALS):
        return None
    fig, axes = plt.subplots(1, len(RESIDUALS), figsize=(6 * len(RESIDUALS), 6))
    for ax, (column, xlabel, title) in zip(axes, RESIDUALS):
        if distributions.get(column) is None:
            continue
        hist, st = distributions[column]
        labels = {r["group"]: legend_text(r["group"], f"width {r['width']:.3g}, "
                                                      f"{r['outside']:.1%} outside, "
                                                      f"{r['tracks']} tracks")
                  for _, r in st.iterrows()}
        draw.histograms(ax, hist, labels, colours)
        ax.axvline(0, color="grey", lw=0.8, ls="--", label="zero residual")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("normalized tracks")
        ax.set_title(title)
        # Below the axes: in a narrow panel the legend would hide the peak
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("Residuals of the fitted parameters (matched tracks)")
    fig.tight_layout()
    return fig


def resolution(curves, colours):
    """Resolution of pT and phi against the true pT.

    Parameters
    ----------
    curves : dict
        Residual column -> curve of `physics.resolution_curves`.
    colours : dict
        Group -> colour.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` if no bin has enough tracks.
    """
    if all(curves[column].empty for column, _ in RESOLUTIONS):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (column, ylabel) in zip(axes, RESOLUTIONS):
        draw.curves(ax, curves[column], colours=colours, ms=3)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(r"True $p_T$ at the first measurement [GeV]")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("Resolution against true $p_T$ at the first measurement (half of the 16-84% "
                 "interval, bins with $\\geq$50 tracks)")
    fig.tight_layout()
    shared_legend(fig)
    return fig


def fit_quality(chi2, colours):
    """Quality of the fit: distribution of chi2/ndf.

    Parameters
    ----------
    chi2 : (pandas.DataFrame, pandas.DataFrame) or None
        Histogram and statistics of `physics.chi2_histograms`.
    colours : dict
        Group -> colour.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without fitted tracks.
    """
    if chi2 is None:
        return None
    hist, st = chi2
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = {r["group"]: legend_text(r["group"], f"mean {r['mean']:.2f}")
              for _, r in st.iterrows()}
    draw.histograms(ax, hist, labels, colours)
    ax.set_xlabel(r"$\chi^2$ / ndf")
    ax.set_ylabel("normalized tracks")
    ax.set_title(r"$\chi^2$ / ndf (mean 1 for a correct fit)")
    fig.suptitle("Quality of the fit")
    finish_legend(ax)
    fig.tight_layout()
    return fig


def detail_pages(dist, particles):
    """Distributions of one multiplicity, one line per detector.

    Parameters
    ----------
    dist : dict
        From `physics.distributions`.
    particles : int
        Particles per event, written in the titles.

    Returns
    -------
    list of matplotlib.figure.Figure
    """
    groups = list(dict.fromkeys(dist["efficiency_pt"]["group"]))
    colours = {g: f"C{i % 10}" for i, g in enumerate(groups)}
    figs = [efficiency(dist["efficiency_pt"], dist["efficiency_eta"], colours),
            residuals(dist["residuals"], colours),
            resolution(dist["resolution_pt"], colours),
            fit_quality(dist["chi2"], colours)]
    figs = [f for f in figs if f is not None]
    for fig in figs:
        retitle(fig, suffix=f"\n{particles} particles per event")
        fig.tight_layout()
    return figs
