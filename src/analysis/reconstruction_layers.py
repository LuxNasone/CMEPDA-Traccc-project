"""Physics performance against the number of barrel layers, for every backend.

The counterpart of the timing study ``timing_performance.py --by-layers``:
every reconstructed run is identified by its backend (traccc on the GPU, the
Hough transform, ...), its detector (number of barrel layers) and its number
of particles per event, and is analysed with the matching of
``reconstruction_performance.py``. The analysis of a run is reduced to

- a *summary*: one row of numbers (efficiency, fake and duplicate rates,
  resolutions, pulls, fit checks), cheap to keep for every run;
- the *tables* needed by the distributions (reconstructable particles,
  residuals and pulls of the matched tracks, fitted tracks, length of every
  track), stored in compact types.

From them the pages are drawn:

1. table of the key numbers of every backend and detector, for one particle
   multiplicity (the *reference*);
2. efficiency, fake and duplicate rates against the particles (one line per
   detector) and against the layers (one line per multiplicity);
3. resolutions of pT, phi and theta against the layers;
4. measurements per track, purity and pulls against the layers;
5. distributions for the reference multiplicity, one line per detector:
   efficiency against pT and eta, residuals, resolution against the track
   length and the pT, quality of the fit, track length, pulls;
6. with two backends, maps of their differences on layers x particles;
7. with the timing, the cost of the physics performance: efficiency, rates
   and resolution against the time per event, and a summary table.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm

import common
import reconstruction_performance as rp

LOGGER = logging.getLogger(__name__)

## Columns of the matched tracks kept for the distributions
RESIDUAL_COLUMNS = ("rel_pt", "res_phi", "res_theta", "pt_hit", "n_meas",
                    "pull_phi", "pull_theta", "pull_qop", "pull_pt")

## Fit checks of `rp.fit_quality`, kept in the summary and needed by
## `rp.plot_fit_quality`
FIT_CHECKS = ("ks_statistic", "ks_pvalue", "chi2_ndf_mean", "chi2_slope", "chi2_offset")

## Rates drawn against the layers: column, label
RATES = (("efficiency", "Efficiency"), ("fake_rate", "Fake rate"),
         ("duplicate_rate", "Duplicate rate"))

## Resolutions drawn against the layers: column, label, number of tracks
## column for the error
RESOLUTIONS = (("res_pt_rel", r"Relative $p_T$ resolution"),
               ("res_phi_mrad", r"$\phi$ resolution [mrad]"),
               ("res_theta_mrad", r"$\theta$ resolution [mrad]"))

## Marker and line style of every backend, the same on all the pages
BACKEND_STYLES = {"gpu": ("o", "-"), "cpu": ("s", "-."), "hough": ("D", "--")}


def backend_style(backend):
    """Marker and line style of a backend.

    Parameters
    ----------
    backend : str

    Returns
    -------
    (str, str)
    """
    return BACKEND_STYLES.get(backend, ("^", ":"))


# --- analysis of one run ---------------------------------------------------------------

def reduce_run(tracks, particles):
    """Summary and compact tables of the analysis of one run.

    Parameters
    ----------
    tracks, particles : pandas.DataFrame
        All the tracks and particles of the run (`rp.analyse_run`).

    Returns
    -------
    dict
        ``summary`` (dict of numbers) and ``tables`` (dict of DataFrames:
        particles, residuals, fitted, tracks).
    """
    residuals = rp.add_residuals(tracks)
    if rp.has_covariance(residuals):
        residuals = rp.add_pulls(residuals)
    fitted, checks = rp.fit_quality(tracks)
    summary = {**rp.summarize(tracks, particles), **rp.fit_summary(residuals), **checks,
               "matched_tracks": len(residuals)}

    rec = particles.loc[particles["reconstructable"], ["pt", "eta", "found"]]
    rec = rec.astype({"pt": "float32", "eta": "float32", "found": bool})
    kept = [c for c in RESIDUAL_COLUMNS if c in residuals]
    tables = {
        "particles": rec.assign(reconstructable=True).reset_index(drop=True),
        "residuals": residuals[kept].astype("float32").reset_index(drop=True),
        "fitted": (fitted[["pval", "chi2", "ndf"]].astype("float32").reset_index(drop=True)
                   if len(fitted) else pd.DataFrame(columns=["pval", "chi2", "ndf"])),
        "tracks": pd.DataFrame({"category": tracks["category"].astype("category"),
                                "n_meas": tracks["n_meas"].astype("int16")}),
    }
    return {"summary": summary, "tables": tables}


def analyse(tracks_folder, truth_folder, options, jobs=1):
    """Analyse one reconstructed run and reduce it.

    Parameters
    ----------
    tracks_folder, truth_folder : pathlib.Path
        Folders of the reconstructed tracks and of the simulated run.
    options : dict
        tolerance_mm, min_fraction, min_pt, min_hits (see
        ``reconstruction_performance.py``).
    jobs : int, optional
        Processes used for the events.

    Returns
    -------
    dict
        See `reduce_run`.
    """
    args = SimpleNamespace(**options, jobs=jobs)
    tracks, particles = rp.analyse_run(tracks_folder, truth_folder, args)
    return reduce_run(tracks, particles)


## The code the result of `analyse` depends on: a change in any of them makes
## the cached analyses stale
ANALYSIS_CODE = (rp.read_truth, rp.match_measurements, rp.classify_tracks, rp.analyse_event,
                 rp.add_residuals, rp.add_pulls, rp.fit_quality, rp.fit_summary, rp.summarize,
                 common.robust_width, common.clopper_pearson, common.gaussian_core_fit,
                 reduce_run)


# --- tables -----------------------------------------------------------------------------

def draw_table(headers, cells, title, note="", col_width=1.3):
    """Page with a table, one header row.

    Parameters
    ----------
    headers : list of str
    cells : list of list of str
    title, note : str
    col_width : float, optional
        Width of a column in inches.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(max(8.0, col_width * len(headers)),
                                    0.36 * len(cells) + 1.6))
    ax.axis("off")
    table = ax.table(cellText=cells, colLabels=headers, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.45)
    # Columns as wide as their longest text: the rates with their errors are long
    table.auto_set_column_width(list(range(len(headers))))
    for (i, _), cell in table.get_celld().items():
        cell.set_edgecolor("0.75")
        if i == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("0.93")
            cell.set_height(cell.get_height() * 1.9)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    if note:
        ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top",
                fontsize=8, color="0.3")
    return fig


def fmt(value, spec=".3g"):
    """Text of a number for a table, ``-`` if missing.

    Parameters
    ----------
    value : float
    spec : str, optional

    Returns
    -------
    str

    Examples
    --------
    >>> fmt(0.12345), fmt(np.nan)
    ('0.123', '-')
    """
    if value is None or not np.isfinite(value):
        return "-"
    return format(value, spec)


def rate_text(row, column):
    """Rate with its Clopper-Pearson 68% errors.

    Parameters
    ----------
    row : pandas.Series
    column : str

    Returns
    -------
    str
    """
    if not np.isfinite(row.get(column, np.nan)):
        return "-"
    return f"{row[column]:.4f} +{row[column + '_hi']:.1g}/-{row[column + '_lo']:.1g}"


def plot_layer_table(summary, particles):
    """Key numbers of every backend and detector, for one multiplicity.

    Parameters
    ----------
    summary : pandas.DataFrame
        One row per run, with backend, layers, particles.
    particles : int
        Particles per event of the runs in the table.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without runs of that multiplicity.
    """
    s = summary[summary["particles"] == particles].sort_values(["backend", "layers"])
    if s.empty:
        return None
    headers = ["Backend", "Layers", "Reconstr.\nparticles", "Efficiency", "Fake rate",
               "Duplicate rate", "Purity", "Meas.\nper track", "Rel. $p_T$\nresolution",
               r"$\phi$ res." "\n[mrad]", r"$\theta$ res." "\n[mrad]",
               r"Pull $\sigma$" "\n" r"$q/p$"]
    cells = [[r["backend"], f"{r['layers']}", f"{int(r['reconstructable'])}",
              rate_text(r, "efficiency"), rate_text(r, "fake_rate"),
              rate_text(r, "duplicate_rate"), fmt(r["mean_purity"], ".3f"),
              fmt(r["mean_measurements"], ".2f"), fmt(r["res_pt_rel"], ".3g"),
              fmt(r["res_phi_mrad"], ".3g"), fmt(r["res_theta_mrad"], ".3g"),
              fmt(r.get("pull_qop_sigma", np.nan), ".3f")]
             for _, r in s.iterrows()]
    note = (f"{particles} particles per event. Rates with Clopper-Pearson 68% intervals; "
            "resolutions: half of the 16-84% interval of the matched tracks; "
            "pull sigma: Gaussian fit of the core (1 for correct errors).")
    return draw_table(headers, cells, "Physics performance against the number of layers",
                      note, col_width=1.25)


# --- against the layers -----------------------------------------------------------------

def plot_rates_layers(summary, backend):
    """Efficiency, fake and duplicate rates against the particles and the layers.

    Parameters
    ----------
    summary : pandas.DataFrame
        One row per run.
    backend : str

    Returns
    -------
    matplotlib.figure.Figure
    """
    b = summary[summary["backend"] == backend]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for col, (column, label) in enumerate(RATES):
        ax_p, ax_l = axes[0, col], axes[1, col]
        for i, (layers, g) in enumerate(b.groupby("layers")):
            g = g.sort_values("particles")
            ax_p.errorbar(g["particles"], g[column], yerr=[g[f"{column}_lo"], g[f"{column}_hi"]],
                          marker="o", ms=4, capsize=3, color=f"C{i % 10}",
                          label=f"{layers} layers")
        for i, (particles, g) in enumerate(b.groupby("particles")):
            g = g.sort_values("layers")
            ax_l.errorbar(g["layers"], g[column], yerr=[g[f"{column}_lo"], g[f"{column}_hi"]],
                          marker="o", ms=4, capsize=3, color=f"C{i % 10}",
                          label=f"{particles:g} particles")
        ax_p.set_xscale("log")
        ax_p.set_xlabel("Particles per event")
        ax_l.set_xlabel("Barrel layers")
        ax_l.set_xticks(sorted(b["layers"].unique()))
        for ax in (ax_p, ax_l):
            ax.set_ylabel(label)
            ax.set_title(label)
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=7)
    fig.suptitle(f"Tracking rates, {backend}: against the particles (top) and the layers "
                 "(bottom); Clopper-Pearson 68% intervals", fontsize=12)
    fig.tight_layout()
    return fig


def width_error(width, n):
    """Statistical error of a robust width measured on n tracks.

    Parameters
    ----------
    width, n : array_like

    Returns
    -------
    numpy.ndarray
        ``width / sqrt(2 (n - 1))``, NaN for n < 2.
    """
    width = np.asarray(width, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1, width / np.sqrt(2 * (n - 1)), np.nan)


def plot_resolution_layers(summary):
    """Resolutions of pT, phi and theta against the layers, every backend.

    Colour: particles per event; marker and line style: backend.

    Parameters
    ----------
    summary : pandas.DataFrame

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    multiplicities = sorted(summary["particles"].unique())
    colours = {p: f"C{i % 10}" for i, p in enumerate(multiplicities)}
    for ax, (column, label) in zip(axes, RESOLUTIONS):
        for (backend, particles), g in summary.groupby(["backend", "particles"]):
            g = g.sort_values("layers")
            marker, line = backend_style(backend)
            ax.errorbar(g["layers"], g[column], yerr=width_error(g[column], g["matched_tracks"]),
                        marker=marker, ls=line, ms=4, capsize=2, color=colours[particles],
                        label=f"{backend}, {particles:g} particles")
        ax.set_xlabel("Barrel layers")
        ax.set_xticks(sorted(summary["layers"].unique()))
        ax.set_ylabel(label)
        ax.set_yscale("log")
        ax.set_title(label)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle("Resolution against the number of layers (matched tracks, half of the "
                 "16-84% interval); colour: particles, marker: backend", fontsize=11)
    fig.tight_layout()
    return fig


def plot_quality_layers(summary):
    """Track length, purity and pulls against the layers.

    Parameters
    ----------
    summary : pandas.DataFrame

    Returns
    -------
    matplotlib.figure.Figure
    """
    panels = [("mean_measurements", "Measurements per track (mean)"),
              ("mean_purity", "Purity of the matched tracks (mean)")]
    with_pulls = "pull_qop_sigma" in summary and summary["pull_qop_sigma"].notna().any()
    fig, axes = plt.subplots(1, 3 if with_pulls else 2, figsize=(16 if with_pulls else 11, 5))
    multiplicities = sorted(summary["particles"].unique())
    colours = {p: f"C{i % 10}" for i, p in enumerate(multiplicities)}
    for ax, (column, label) in zip(axes, panels):
        for (backend, particles), g in summary.groupby(["backend", "particles"]):
            g = g.sort_values("layers")
            marker, line = backend_style(backend)
            ax.plot(g["layers"], g[column], marker=marker, ls=line, ms=4,
                    color=colours[particles], label=f"{backend}, {particles:g} particles")
        ax.set_ylabel(label)
        ax.set_title(label)
    if with_pulls:
        ax = axes[2]
        pulls = summary.dropna(subset=["pull_qop_sigma"])
        for i, (column, name) in enumerate(rp.PULLS):
            col = f"{column}_sigma"
            if col not in pulls:
                continue
            for backend, b in pulls.groupby("backend"):
                # Mean over the multiplicities: the pulls do not depend on them
                g = b.groupby("layers")[col].agg(["mean", "std"]).reset_index()
                marker, line = backend_style(backend)
                ax.errorbar(g["layers"], g["mean"], yerr=g["std"].fillna(0), marker=marker,
                            ls=line, capsize=2, color=f"C{i}", label=f"{name} ({backend})")
        ax.axhline(1, color="k", ls=":", lw=1)
        ax.set_ylabel(r"Pull $\sigma$ (Gaussian fit)")
        ax.set_title(r"Pull widths (mean $\pm$ spread over the multiplicities)")
    for ax in axes:
        ax.set_xlabel("Barrel layers")
        ax.set_xticks(sorted(summary["layers"].unique()))
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=6, ncol=2)
    fig.suptitle("Track quality against the number of layers", fontsize=12)
    fig.tight_layout()
    return fig


def detail_pages(runs, backend, particles):
    """Distributions for one multiplicity, one line per detector.

    Parameters
    ----------
    runs : list of (int, dict)
        (layers, tables of `reduce_run` with the summary in ``summary``), in
        order of layers.
    backend : str
    particles : int

    Returns
    -------
    list of matplotlib.figure.Figure
    """
    if not runs:
        return []
    labelled = [(f"{layers} layers", run) for layers, run in runs]
    eff = [(label, run["tables"]["particles"]) for label, run in labelled]
    res = [(label, run["tables"]["residuals"]) for label, run in labelled]
    figs = [rp.plot_binned(eff, "pt", rp.variable_edges(eff, "pt", 12, log=True),
                           r"$p_T$ [GeV]", r"$p_T$", log_x=True),
            rp.plot_binned(eff, "eta", rp.variable_edges(eff, "eta", 10), r"$\eta$", r"$\eta$")]
    figs += [rp.plot_residual(res, column, xlabel, title)
             for column, xlabel, title in rp.RESIDUALS]
    n_meas = pd.concat([t["n_meas"] for _, t in res]).dropna()
    if len(n_meas):
        edges = np.arange(n_meas.min(), n_meas.max() + 2) - 0.5
        figs.append(rp.plot_resolution_vs(res, "n_meas", edges, "Measurements on the track"))
    pt_hit = pd.concat([t["pt_hit"] for _, t in res]).dropna()
    if len(pt_hit):
        figs.append(rp.plot_resolution_vs(
            res, "pt_hit", np.geomspace(pt_hit.min(), pt_hit.max() * 1.0001, 9),
            r"True $p_T$ at the first measurement [GeV]", log_x=True))
    quality = [(label, run["tables"]["fitted"],
                {k: run["summary"].get(k, np.nan) for k in FIT_CHECKS})
               for label, run in labelled]
    figs.append(rp.plot_fit_quality(quality))
    figs.append(rp.plot_track_length([(label, run["tables"]["tracks"])
                                      for label, run in labelled]))
    pulls = [(label, t) for label, t in res if "pull_phi" in t]
    if pulls:
        figs.append(rp.plot_pulls(pulls))
    title = f"{backend}, {particles} particles per event"
    for fig in figs:
        if fig is not None:
            suptitle = fig.get_suptitle()
            fig.suptitle(f"{title}" + (f"\n{suptitle}" if suptitle else ""), fontsize=10)
            fig.tight_layout()
    return figs


# --- comparison of the backends ---------------------------------------------------------

def backend_differences(summary, numerator, denominator):
    """Differences of two backends on every detector and multiplicity.

    Parameters
    ----------
    summary : pandas.DataFrame
    numerator, denominator : str
        Backends, e.g. "gpu" and "hough".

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


def plot_backend_differences(diff, numerator, denominator):
    """Maps of the differences of two backends on layers x particles.

    Parameters
    ----------
    diff : pandas.DataFrame
        From `backend_differences`.
    numerator, denominator : str

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without common runs.
    """
    if diff.empty:
        return None
    layers = sorted(diff["layers"].unique())
    particles = sorted(diff["particles"].unique())
    panels = (("efficiency_diff", "Efficiency difference", False),
              ("fake_rate_diff", "Fake rate difference", False),
              ("duplicate_rate_diff", "Duplicate rate difference", False),
              ("res_pt_ratio", r"Relative $p_T$ resolution ratio", True))
    fig, axes = plt.subplots(2, 2, figsize=(13, 0.9 * len(layers) + 6))
    for ax, (column, title, ratio) in zip(axes.flat, panels):
        grid = (diff.pivot(index="layers", columns="particles", values=column)
                .reindex(index=layers, columns=particles))
        values = grid.to_numpy(dtype=float)
        shown = np.log10(values) if ratio else values
        limit = np.nanmax(np.abs(shown)) if np.isfinite(shown).any() else 1.0
        limit = max(limit, 1e-3)
        image = ax.imshow(shown, cmap="RdBu_r", aspect="auto", origin="lower",
                          norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit))
        for i in range(len(layers)):
            for j in range(len(particles)):
                if np.isfinite(values[i, j]):
                    ax.text(j, i, f"{values[i, j]:.3g}" if ratio else f"{values[i, j]:+.3f}",
                            ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(particles)), [f"{p:g}" for p in particles])
        ax.set_yticks(range(len(layers)), [f"{n}" for n in layers])
        ax.set_xlabel("Particles per event")
        ax.set_ylabel("Barrel layers")
        ax.set_title(f"{title}, {numerator} " + ("/" if ratio else "-") + f" {denominator}",
                     fontsize=10)
        fig.colorbar(image, ax=ax, label="log10 of the ratio" if ratio else "difference")
    fig.suptitle(f"Physics performance, {numerator} against {denominator}: red where "
                 f"{numerator} is higher", fontsize=12)
    fig.tight_layout()
    return fig


def cost_table(timing, summary):
    """Time per event, throughput and physics performance of every run.

    Parameters
    ----------
    timing : pandas.DataFrame
        Summaries of the timing study (``timing_performance.load_series``
        with backend, layers, threads).
    summary : pandas.DataFrame
        Physics summaries (backend, layers, particles).

    Returns
    -------
    pandas.DataFrame
        backend, layers, particles, t_reco_ms (fewest threads),
        best_events_per_s and the physics numbers; only the runs present in
        both.
    """
    keys = ["backend", "layers", "particles"]
    single = timing[timing["threads"] == timing.groupby("backend")["threads"].transform("min")]
    best = (timing.dropna(subset=["events_per_s"]).groupby(keys)["events_per_s"].max()
            .rename("best_events_per_s"))
    time = single.set_index(keys)[["t_reco_ms"]].join(best)
    physics = summary.set_index(keys)[["efficiency", "fake_rate", "duplicate_rate",
                                       "res_pt_rel", "res_phi_mrad"]]
    return time.join(physics, how="inner").reset_index()


def plot_cost_performance(costs):
    """Physics performance against the time per event, every backend and detector.

    Colour: particles per event; marker and line style: backend; the points
    of one backend and multiplicity are joined in order of layers, and the
    number of layers is written next to every point.

    Parameters
    ----------
    costs : pandas.DataFrame
        From `cost_table`.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without runs.
    """
    if costs.empty:
        return None
    panels = (("efficiency", "Efficiency", False),
              ("fake_and_duplicate", "Fake + duplicate rate", False),
              ("res_pt_rel", r"Relative $p_T$ resolution", True))
    costs = costs.assign(fake_and_duplicate=costs["fake_rate"] + costs["duplicate_rate"])
    multiplicities = sorted(costs["particles"].unique())
    colours = {p: f"C{i % 10}" for i, p in enumerate(multiplicities)}
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    for ax, (column, label, log_y) in zip(axes, panels):
        for (backend, particles), g in costs.groupby(["backend", "particles"]):
            g = g.sort_values("layers")
            marker, line = backend_style(backend)
            ax.plot(g["t_reco_ms"], g[column], marker=marker, ls=line, ms=5,
                    color=colours[particles], label=f"{backend}, {particles:g} particles")
            for _, r in g.iterrows():
                ax.annotate(f"{r['layers']}", (r["t_reco_ms"], r[column]),
                            textcoords="offset points", xytext=(3, 3), fontsize=6,
                            color=colours[particles])
        ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel("Reconstruction time per event, fewest threads [ms]")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle("Physics performance against its cost (numbers: barrel layers); "
                 "colour: particles, marker: backend", fontsize=11)
    fig.tight_layout()
    return fig


def plot_cost_table(costs, particles):
    """Final table: time, throughput and physics of every backend and detector.

    Parameters
    ----------
    costs : pandas.DataFrame
        From `cost_table`.
    particles : int
        Multiplicity of the table.

    Returns
    -------
    matplotlib.figure.Figure or None
    """
    c = costs[costs["particles"] == particles].sort_values(["layers", "backend"])
    if c.empty:
        return None
    headers = ["Layers", "Backend", "Time per event\n1 thread [ms]",
               "Best throughput\n[events/s]", "Efficiency", "Fake rate", "Duplicate rate",
               "Rel. $p_T$\nresolution", r"$\phi$ res." "\n[mrad]"]
    cells = [[f"{r['layers']}", r["backend"], fmt(r["t_reco_ms"]),
              fmt(r["best_events_per_s"]), fmt(r["efficiency"], ".4f"),
              fmt(r["fake_rate"], ".4f"), fmt(r["duplicate_rate"], ".4f"),
              fmt(r["res_pt_rel"]), fmt(r["res_phi_mrad"])]
             for _, r in c.iterrows()]
    note = (f"{particles} particles per event. Time per event: reconstruction steps only, "
            "fewest threads; best throughput over the threads, file reading included.")
    return draw_table(headers, cells, "Timing and physics performance: summary", note,
                      col_width=1.4)
