"""Pages of the physics performance of one backend.

From the summary of its runs (one row each) and from the distributions of
`physics.distributions` for one multiplicity, one line per detector.
"""

import numpy as np
from matplotlib import pyplot as plt
from scipy import stats

from plots import primitives as draw
from plots.style import finish_legend, fmt, legend_text, retitle, shared_legend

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

## Resolutions against the track length or the pT: column, axis label
RESOLUTIONS = (("rel_pt", r"Relative $p_T$ resolution"),
               ("res_phi", r"$\phi$ resolution [mrad]"))

## Pulls: column, name of the parameter
PULLS = (("pull_phi", r"$\phi$"), ("pull_theta", r"$\theta$"), ("pull_qop", r"$q/p$"),
         ("pull_pt", r"$p_T$"))


def layer_table(summary, particles):
    """Key numbers of every detector, for one multiplicity.

    Parameters
    ----------
    summary : pandas.DataFrame
        One row per run of the backend.
    particles : int

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without runs of that multiplicity.
    """
    s = summary[summary["particles"] == particles].sort_values("layers")
    if s.empty:
        return None
    headers = ["Layers", "Reconstr.\nparticles", "Efficiency", "Fake rate",
               "Duplicate rate", "Purity", "Meas.\nper track", "Rel. $p_T$\nresolution",
               r"$\phi$ res." "\n[mrad]", r"$\theta$ res." "\n[mrad]",
               r"Pull $\sigma$" "\n" r"$q/p$"]
    cells = [[f"{r['layers']:g}", f"{int(r['reconstructable'])}",
              fmt(r["efficiency"], ".4f"), fmt(r["fake_rate"], ".4f"),
              fmt(r["duplicate_rate"], ".4f"), fmt(r["mean_purity"], ".3f"),
              fmt(r["mean_measurements"], ".2f"), fmt(r["res_pt_rel"]),
              fmt(r["res_phi_mrad"]), fmt(r["res_theta_mrad"]),
              fmt(r.get("pull_qop_sigma", np.nan), ".3f")]
             for _, r in s.iterrows()]
    note = (f"{particles} particles per event. Resolutions: half of the 16-84% interval of "
            "the matched tracks; pull sigma: Gaussian fit of the core (1 for correct errors).")
    return draw.table_page(headers, cells, "Physics performance against the number of layers",
                           note, col_width=1.25)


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


def track_length(length, colours):
    """Measurements per track, one panel per category of tracks.

    Parameters
    ----------
    length : (pandas.DataFrame, pandas.DataFrame)
        Histogram and statistics of `physics.track_length`.
    colours : dict
        Group -> colour.

    Returns
    -------
    matplotlib.figure.Figure
    """
    hist, st = length
    categories = list(dict.fromkeys(hist["category"]))
    fig, axes = plt.subplots(1, len(categories), figsize=(5 * len(categories), 4.5),
                             sharex=True, squeeze=False)
    for ax, category in zip(axes[0], categories):
        rows = st[st["category"] == category]
        labels = {r["group"]: legend_text(r["group"], f"{r['tracks']} tracks, "
                                                      f"mean {r['mean']:.2f}")
                  for _, r in rows.iterrows()}
        draw.histograms(ax, hist[hist["category"] == category], labels, colours)
        ax.set_xlabel("measurements per track")
        ax.set_ylabel("tracks")
        ax.set_title(f"{category.capitalize()} tracks")
        finish_legend(ax)
    fig.suptitle("Track length by category")
    fig.tight_layout()
    return fig


def resolution(curves, xlabel, colours, log_x=False):
    """Resolution of pT and phi against the track length or the pT.

    The relative pT resolution of a track depends strongly on its lever arm:
    short tracks (split or with missing layers) are much worse, and this page
    tells whether they drive the integrated resolution.

    Parameters
    ----------
    curves : dict
        Residual column -> curve of `physics.resolution_curves`.
    xlabel : str
    colours : dict
        Group -> colour.
    log_x : bool, optional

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
        ax.set_xlabel(xlabel)
        if log_x:
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle(f"Resolution against {xlabel[:1].lower() + xlabel[1:]} (half of the 16-84% "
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


def pulls(distributions, colours):
    """Pulls of phi, theta, q/p and pT, with the Gaussian fit of their core.

    Parameters
    ----------
    distributions : (pandas.DataFrame, pandas.DataFrame) or None
        Histograms and fits of `physics.pull_histograms`.
    colours : dict
        Group -> colour.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without pulls.
    """
    if distributions is None:
        return None
    hist, fits = distributions
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    x = np.linspace(-5, 5, 201)
    for ax, (column, name) in zip(axes.flat, PULLS):
        rows = fits[fits["pull"] == column]
        labels = {r["group"]: legend_text(r["group"],
                                          f"$\\mu$ = {r['mu']:.3f} $\\pm$ {r['mu_err']:.3f}, "
                                          f"$\\sigma$ = {r['sigma']:.3f} $\\pm$ "
                                          f"{r['sigma_err']:.3f}")
                  for _, r in rows.iterrows()}
        draw.histograms(ax, hist[hist["pull"] == column], labels, colours)
        for _, r in rows.iterrows():
            if np.isfinite(r["sigma"]):
                ax.plot(x, stats.norm.pdf(x, r["mu"], r["sigma"]), color=colours[r["group"]],
                        lw=0.8)
        ax.plot(x, stats.norm.pdf(x), "k--", lw=0.8, label=r"$\mathcal{N}(0,1)$")
        ax.set_xlabel(rf"pull of {name} = (fit $-$ true) / $\sigma$")
        ax.set_ylabel("normalized tracks")
        ax.legend()
    fig.suptitle("Pulls of the fitted parameters (matched tracks), with a Gaussian fit "
                 "of the core (median $\\pm$ 3 widths)")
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
            track_length(dist["length"], colours),
            resolution(dist["resolution_n_meas"], "Measurements on the track", colours),
            resolution(dist["resolution_pt"], r"True $p_T$ at the first measurement [GeV]",
                       colours, log_x=True),
            fit_quality(dist["chi2"], colours),
            pulls(dist["pulls"], colours)]
    figs = [f for f in figs if f is not None]
    for fig in figs:
        retitle(fig, suffix=f"\n{particles} particles per event")
        fig.tight_layout()
    return figs
