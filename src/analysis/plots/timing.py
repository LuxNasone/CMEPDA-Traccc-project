"""Pages of the timing of one backend: against the event size and against the layers."""

from functools import partial

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

import timing
from plots import primitives as draw
from plots.style import fmt, retitle, shared_legend

## Colour of every step of the reconstruction, the same on all the pages
STEP_COLOURS = {step: f"C{i}" for i, step in enumerate(timing.BREAKDOWN_STEPS)}

## Bars of the time per step: file reading, then the steps of the chain
BARS = {"t_read_ms": {"label": "File reading", "color": "lightgrey", "hatch": "//",
                      "edgecolor": "grey"},
        **{step: {"label": name, "color": STEP_COLOURS[step]}
           for step, name in timing.BREAKDOWN_STEPS.items()}}

## Distance between two extra axes of the event size, in inches
AXIS_SPACING = 0.62


def threads_label(threads):
    """Name of a series of the study against the event size.

    Examples
    --------
    >>> threads_label(1), threads_label(8)
    ('1 thread', '8 threads')
    """
    return f"{threads:g} thread" + ("s" if threads > 1 else "")


# --- against the event size ----------------------------------------------------------------

def key_results(results):
    """Table of `timing.key_results`.

    Parameters
    ----------
    results : pandas.DataFrame

    Returns
    -------
    matplotlib.figure.Figure
    """
    def number(value, spec):
        return fmt(value, ",.0f" if np.isfinite(value) and abs(value) >= 1000 else spec)

    headers = ["Series", "Runs", "Events\nper run",
               "Time per event\nsmallest run [ms]", "Time per event\nlargest run [ms]",
               "Best throughput\n[events/s]", "Speed-up vs\nfirst series",
               "Busy threads\nlargest run"]
    cells = [[r["series"], f"{r['particles_min']:g}-{r['particles_max']:g} particles",
              str(r["events"]), number(r["t_small_ms"], ".3g"), number(r["t_large_ms"], ".3g"),
              number(r["best_events_per_s"], ".3g"), number(r["speedup"], ".3g"),
              number(r["thread_usage"], ".2f")]
             for _, r in results.iterrows()]
    note = ("Medians over the events of each run, first event of every thread excluded. "
            "Time per event: reconstruction steps only, file reading and copies excluded. "
            "Throughput: file reading included.\n"
            "Speed-up: throughput of the largest run over the one of the first series of the "
            "same reconstruction. Busy threads: time spent on events over threads x wall time.")
    return draw.table_page(headers, cells, "Timing study: key results", note, col_width=1.6)


def loglog_interp(x, xp, fp):
    """Interpolation in log-log scale, extrapolated with the closest slope.

    Parameters
    ----------
    x : array_like
        Points where to evaluate (> 0).
    xp, fp : numpy.ndarray
        Points of the curve (> 0, ``xp`` increasing).

    Returns
    -------
    numpy.ndarray
    """
    x = np.clip(np.asarray(x, dtype=float), 1e-12, None)
    lx, lxp, lfp = np.log10(x), np.log10(xp), np.log10(fp)
    out = np.interp(lx, lxp, lfp)
    if len(lxp) > 1:
        lo, hi = lx < lxp[0], lx > lxp[-1]
        slope_lo = (lfp[1] - lfp[0]) / (lxp[1] - lxp[0])
        slope_hi = (lfp[-1] - lfp[-2]) / (lxp[-1] - lxp[-2])
        out[lo] = lfp[0] + slope_lo * (lx[lo] - lxp[0])
        out[hi] = lfp[-1] + slope_hi * (lx[hi] - lxp[-1])
    return 10. ** out


def add_size_axes(ax, mappings):
    """Extra x axes under the size axis, one per other size of the event.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes with a size on x (log scale), in its final position.
    mappings : dict
        From `timing.size_mappings`.
    """
    axes_height = ax.get_position().height * ax.figure.get_figheight()
    for k, (column, (xp, values)) in enumerate(mappings.items(), start=1):
        secondary = ax.secondary_xaxis(
            -AXIS_SPACING * k / axes_height,
            functions=(partial(loglog_interp, xp=xp, fp=values),
                       partial(loglog_interp, xp=values, fp=xp)))
        secondary.set_xlabel(f"{timing.SIZE_VARIABLES[column]} per event (median)")


def time_and_throughput(series):
    """Time per event and throughput against the event size, one line per series.

    The x axis is the first size of the chain that every series has
    (measurements for traccc, spacepoints for the Hough transform); the
    following ones are extra axes under it.

    Parameters
    ----------
    series : dict
        Label -> summary of the runs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    x = timing.size_axis(series)
    mappings = timing.size_mappings(series, x)
    table = pd.concat([s.assign(group=label) for label, s in series.items()],
                      ignore_index=True)
    panels = [("t_reco_ms", "Reconstruction time per event [ms]",
               "Time per event, file reading excluded")]
    if "events_per_s" in table and table["events_per_s"].notna().any():
        panels.append(("events_per_s", "Throughput [events/s]",
                       "Events per second, file reading included"))
    height = 4.8 + AXIS_SPACING * len(mappings)
    fig, axes = plt.subplots(1, len(panels), figsize=(12 if len(panels) == 2 else 7, height),
                             squeeze=False)
    # The same colour for a series on both panels, even if it misses on one
    colours = {label: f"C{i % 10}" for i, label in enumerate(series)}
    for ax, (y, ylabel, title) in zip(axes[0], panels):
        draw.curves(ax, table.dropna(subset=[x, y]), x=x, y=y, colours=colours)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"{timing.SIZE_VARIABLES[x]} per event (median)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("Reconstruction time and throughput")
    fig.tight_layout()
    if mappings:
        fig.subplots_adjust(bottom=fig.subplotpars.bottom + AXIS_SPACING * len(mappings) / height)
        for ax in axes[0]:
            add_size_axes(ax, mappings)
    shared_legend(fig, axes[0])
    return fig


def breakdowns(series, ncols=4):
    """Time of every step of every run, one panel per series.

    Parameters
    ----------
    series : dict
        Label -> summary of the runs.
    ncols : int, optional
        Panels per row.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n = len(series)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.4 * nrows), squeeze=False)
    for ax, (label, s) in zip(axes.flat, series.items()):
        draw.stacked_bars(ax, s, BARS, [f"{p}" for p in s["particles"]])
        ax.tick_params(axis="x", labelrotation=45, labelsize=8)
        ax.set_xlabel("Particles per event")
        ax.set_title(label)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Median time per event [ms]")
    fig.suptitle("Time per step")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    shared_legend(fig, axes.flat[:n])
    return fig


def size_pages(table, backend):
    """Pages of the study against the event size, one group per detector.

    Key results, time and throughput and, except for the Hough transform (a
    single step), time per step; one line per number of threads.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of the runs of one backend.
    backend : str

    Returns
    -------
    list of matplotlib.figure.Figure
    """
    figs = []
    for layers, t in table.groupby("layers"):
        series = {threads_label(threads): s.sort_values("n_spacepoints").reset_index(drop=True)
                  for threads, s in t.groupby("threads")}
        pages = [key_results(timing.key_results(series)), time_and_throughput(series)]
        if backend != "hough":
            pages.append(breakdowns(series))
        for fig in pages:
            retitle(fig, suffix=f", {layers} layers")
        figs += pages
    return figs


# --- against the number of layers ----------------------------------------------------------

def layer_summary(summary):
    """Table of `timing.layer_summary`.

    Parameters
    ----------
    summary : pandas.DataFrame

    Returns
    -------
    matplotlib.figure.Figure
    """
    headers = ["Layers", "Particles", "Time/event smallest\nrun, 1 thread [ms]",
               "Time/event largest\nrun, 1 thread [ms]", "Best throughput\nlargest run [ev/s]",
               "Threads of\nthe best", "Speed-up over\n1 thread"]
    cells = [[f"{r['layers']:g}", f"{r['particles_min']:g}-{r['particles_max']:g}",
              fmt(r["t_small_ms"]), fmt(r["t_large_ms"]), fmt(r["best_events_per_s"]),
              fmt(r["best_threads"], ".0f"), fmt(r["speedup"])]
             for _, r in summary.iterrows()]
    return draw.table_page(headers, cells, "Timing against the number of layers: key results",
                           col_width=1.6)


def layers_time(table, threads):
    """Time per event against the particles and against the layers.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of the runs of one backend.
    threads : int

    Returns
    -------
    matplotlib.figure.Figure
    """
    t = table[table["threads"] == threads]
    fig, (ax_p, ax_l) = plt.subplots(1, 2, figsize=(13, 5))
    draw.curves(ax_p, t.sort_values("layers"), x="particles", y="t_reco_ms", group="layers",
                label="{} layers", err="t_reco_err_ms")
    draw.curves(ax_l, t.sort_values("particles"), x="layers", y="t_reco_ms", group="particles",
                label="{:g} particles", err="t_reco_err_ms")
    ax_p.set_xscale("log")
    ax_p.set_xlabel("Particles per event")
    ax_p.set_title("Against the particles")
    ax_l.set_xlabel("Barrel layers")
    ax_l.set_xticks(sorted(t["layers"].unique()))
    ax_l.set_title("Against the layers")
    for ax in (ax_p, ax_l):
        ax.set_yscale("log")
        ax.set_ylabel("Median reconstruction time per event [ms]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    steps = ", ".join(name.lower() for c, name in timing.STEPS.items()
                      if c in t.columns and t[c].notna().any())
    fig.suptitle(f"Time per event, {threads} thread(s): {steps}\n"
                 "(file reading, copies, clusterization, spacepoints and output excluded; "
                 "error: of the median)")
    fig.tight_layout()
    return fig


def layers_steps(table, threads, particles):
    """Time of every step against the layers, for one particle multiplicity.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of the runs of one backend.
    threads, particles : int

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without such runs.
    """
    t = table[(table["threads"] == threads)
              & (table["particles"] == particles)].sort_values("layers")
    if t.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 5))
    draw.stacked_bars(ax, t, BARS, [f"{n}" for n in t["layers"]])
    ax.set_xlabel("Barrel layers")
    ax.set_ylabel("Median time per event [ms]")
    ax.legend(ncol=2)
    fig.suptitle(f"Time per step against the layers, {particles:g} particles, "
                 f"{threads} thread(s)")
    fig.tight_layout()
    return fig


def layers_throughput(best):
    """Best throughput over the threads against the layers.

    Parameters
    ----------
    best : pandas.DataFrame
        `timing.best_throughput` of one backend.

    Returns
    -------
    matplotlib.figure.Figure
    """
    b = best.sort_values("particles")
    fig, ax = plt.subplots(figsize=(7, 5))
    draw.curves(ax, b, x="layers", y="best_events_per_s", group="particles",
                label="{:g} particles")
    colours = {p: f"C{i % 10}" for i, p in enumerate(dict.fromkeys(b["particles"]))}
    for _, r in b.iterrows():
        ax.annotate(f"{r['best_threads']}", (r["layers"], r["best_events_per_s"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=7,
                    color=colours[r["particles"]])
    ax.set_yscale("log")
    ax.set_xlabel("Barrel layers")
    ax.set_ylabel("Best throughput [events/s]")
    ax.set_xticks(sorted(b["layers"].unique()))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    ax.set_title("Number: threads that give it")
    fig.suptitle("Best throughput against the number of layers")
    fig.tight_layout()
    return fig


def gpu_occupancy(occupancy):
    """Particle throughput and time per event against the particles on the GPU at once.

    Parameters
    ----------
    occupancy : pandas.DataFrame
        From `timing.gpu_occupancy`.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without runs.
    """
    if occupancy.empty:
        return None
    fig, (ax_r, ax_l) = plt.subplots(1, 2, figsize=(13, 5))
    for ax, y in ((ax_r, "particles_per_s"), (ax_l, "time_ratio")):
        draw.curves(ax, occupancy, x="in_flight", y=y, group="particles",
                    label="{:g} particles/event")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Particles on the GPU at once (particles/event x active threads)")
        ax.grid(True, which="both", alpha=0.3)
    ax_r.set_ylabel("Throughput [particles/s]")
    ax_r.set_title("The throughput follows the product until the GPU is full")
    ax_l.set_ylabel("Time per event / time with 1 thread")
    ax_l.set_title("Beyond saturation the events are serialized")
    fig.suptitle(f"GPU occupancy, {occupancy['layers'].iloc[0]} barrel layers "
                 "(one point per number of threads)")
    fig.tight_layout()
    shared_legend(fig)
    return fig


def layer_pages(table, best, backend):
    """Pages of the study against the number of layers.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of the runs of one backend.
    best : pandas.DataFrame
        `timing.best_throughput` of the same backend.
    backend : str

    Returns
    -------
    list of matplotlib.figure.Figure
    """
    threads = int(table["threads"].min())
    figs = [layer_summary(timing.layer_summary(table, best)), layers_time(table, threads)]
    # The Hough transform is a single step on the CPU: no breakdown, no GPU
    if backend != "hough":
        figs.append(layers_steps(table, threads, table["particles"].max()))
    figs.append(layers_throughput(best))
    if backend != "hough":
        figs.append(gpu_occupancy(timing.gpu_occupancy(table)))
    return [f for f in figs if f is not None]
