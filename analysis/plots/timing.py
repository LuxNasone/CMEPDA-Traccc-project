"""Pages of the timing of one backend: against the threads and against the layers."""

import numpy as np
from matplotlib import pyplot as plt

import timing
from plots import primitives as draw
from plots.style import retitle, shared_legend

## Colour of every step of the reconstruction, the same on all the pages
STEP_COLOURS = {step: f"C{i}" for i, step in enumerate(timing.BREAKDOWN_STEPS)}

## Bars of the time per step: file reading, then the steps of the chain
BARS = {"t_read_ms": {"label": "File reading", "color": "lightgrey", "hatch": "//",
                      "edgecolor": "grey"},
        **{step: {"label": name, "color": STEP_COLOURS[step]}
           for step, name in timing.BREAKDOWN_STEPS.items()}}

def threads_label(threads):
    """Name of a series of the study of the threads.

    Examples
    --------
    >>> threads_label(1), threads_label(8)
    ('1 thread', '8 threads')
    """
    return f"{threads:g} thread" + ("s" if threads > 1 else "")


# --- one line per number of threads --------------------------------------------------------

def time_and_throughput(table, x):
    """Time per event and throughput, one line per number of threads.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of the runs of one backend: of one detector for the study
        against the particles, of one multiplicity against the layers.
    x : {"particles", "layers"}
        Variable of the x axis.

    Returns
    -------
    matplotlib.figure.Figure
    """
    table = table.sort_values("threads").assign(group=lambda t: t["threads"].map(threads_label))
    panels = [("t_reco_ms", "Reconstruction time per event [ms]",
               "Time per event, file reading excluded")]
    if "events_per_s" in table and table["events_per_s"].notna().any():
        panels.append(("events_per_s", "Throughput [events/s]",
                       "Events per second, file reading included"))
    fig, axes = plt.subplots(1, len(panels), figsize=(12 if len(panels) == 2 else 7, 4.8),
                             squeeze=False)
    # The same colour for a number of threads on both panels, even if it misses on one
    colours = {label: f"C{i % 10}" for i, label in enumerate(dict.fromkeys(table["group"]))}
    for ax, (y, ylabel, title) in zip(axes[0], panels):
        draw.curves(ax, table.dropna(subset=[y]), x=x, y=y, colours=colours)
        if x == "particles":
            ax.set_xscale("log")
            ax.set_xlabel("Generated particles per event")
        else:
            ax.set_xticks(sorted(table["layers"].unique()))
            ax.set_xlabel("Barrel layers")
        ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle(f"Reconstruction time and throughput against the {x}")
    fig.tight_layout()
    shared_legend(fig, axes[0])
    return fig


def breakdowns(series, ncols=2):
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
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 3.2 * nrows), squeeze=False)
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
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    shared_legend(fig, axes.flat[:n], max_columns=5)
    return fig


def thread_pages(table, layers, particles, backend):
    """Pages of the study of the threads, one line or panel per number of threads.

    Time and throughput against the particles, for every detector chosen, and
    against the layers, for one multiplicity; then, except for the Hough
    transform (a single step), the time per step of every detector chosen.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of the runs of one backend.
    layers : list of int
        Detectors of the pages against the particles; all if empty.
    particles : int
        Multiplicity of the page against the layers.
    backend : str

    Returns
    -------
    list of matplotlib.figure.Figure
    """
    detectors = {n: t for n, t in table.groupby("layers") if not layers or n in layers}
    figs = []
    for n, t in detectors.items():
        figs.append(time_and_throughput(t, "particles"))
        retitle(figs[-1], suffix=f", {n} layers")
    figs.append(time_and_throughput(table[table["particles"] == particles], "layers"))
    retitle(figs[-1], suffix=f", {particles} particles per event")
    if backend != "hough":
        for n, t in detectors.items():
            figs.append(breakdowns({threads_label(threads): s.sort_values("particles")
                                    for threads, s in t.groupby("threads")}))
            retitle(figs[-1], suffix=f", {n} layers")
    return figs


# --- one line per number of layers ---------------------------------------------------------

def layers_time(table, threads):
    """Time per event against the particles, one line per detector.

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
    fig, ax = plt.subplots(figsize=(8, 5))
    draw.curves(ax, t.sort_values("layers"), x="particles", y="t_reco_ms", group="layers",
                label="{} layers", err="t_reco_err_ms")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Generated particles per event")
    ax.set_ylabel("Median reconstruction time per event [ms]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    steps = ", ".join(name.lower() for c, name in timing.STEPS.items()
                      if c in t.columns and t[c].notna().any())
    ax.set_title(f"{steps}\n(file reading, copies, clusterization, spacepoints and output "
                 "excluded; error: of the median)")
    fig.suptitle(f"Time per event, {threads_label(threads)}")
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


def best_threads_text(best):
    """Threads that give the best throughput of one detector, for the legend.

    Parameters
    ----------
    best : pandas.DataFrame
        Rows of `timing.best_throughput` of one detector.

    Returns
    -------
    str
        One number if it is the same for all the particles, otherwise every
        change with the particles from which it holds.

    Examples
    --------
    >>> import pandas as pd
    >>> best_threads_text(pd.DataFrame({"particles": [5, 10], "best_threads": [16, 16]}))
    '16 threads'
    >>> best_threads_text(pd.DataFrame({"particles": [5, 10, 50], "best_threads": [8, 16, 16]}))
    '8 threads, 16 from 10 particles'
    """
    b = best.sort_values("particles")
    first, *changes = b[b["best_threads"] != b["best_threads"].shift()].itertuples()
    return ", ".join([threads_label(first.best_threads),
                      *(f"{r.best_threads:g} from {r.particles:g} particles" for r in changes)])


def layers_throughput(best):
    """Best throughput over the threads against the particles, one line per detector.

    The legend tells the threads that give it.

    Parameters
    ----------
    best : pandas.DataFrame
        `timing.best_throughput` of one backend.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = {n: f"{n} layers: {best_threads_text(b)}" for n, b in best.groupby("layers")}
    table = best.sort_values("layers").assign(group=lambda b: b["layers"].map(labels))
    draw.curves(ax, table, x="particles", y="best_events_per_s")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Generated particles per event")
    ax.set_ylabel("Best throughput over the threads [events/s]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(title="Threads of the best throughput")
    fig.suptitle("Best throughput against the particles")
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
    """Pages of the study of the detectors, one line or bar per number of layers.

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
    figs = [layers_time(table, threads)]
    # The Hough transform is a single step on the CPU: no breakdown, no GPU
    if backend != "hough":
        figs.append(layers_steps(table, threads, table["particles"].max()))
    figs.append(layers_throughput(best))
    if backend != "hough":
        figs.append(gpu_occupancy(timing.gpu_occupancy(table)))
    return [f for f in figs if f is not None]
