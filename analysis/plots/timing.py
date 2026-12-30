"""Pages of the timing of one backend: against the threads and against the layers."""

import numpy as np
from matplotlib import pyplot as plt

import timing
from plots import primitives as draw
from plots.style import retitle, shared_legend

## Colour of every step of the reconstruction, the same on all the pages
STEP_COLOURS = {step: f"C{i}" for i, step in enumerate(timing.BREAKDOWN_STEPS)}

## Bars of the time per step: file reading, the steps of the chain, output
BARS = {"t_read_ms": {"label": timing.EVENT_STEPS["t_read_ms"], "color": "gold"},
        **{step: {"label": name, "color": STEP_COLOURS[step]}
           for step, name in timing.BREAKDOWN_STEPS.items()},
        "t_output_ms": {"label": "Output", "color": "navy"}}

## Panels of the sizes of an event, in the order of the chain: column -> name
SIZES = {"n_spacepoints": "Spacepoints", "n_seeds": "Seeds",
         "n_found_tracks": "Found tracks", "n_fitted_tracks": "Fitted tracks"}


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
    panels = [("t_event_ms", "Time per event [ms]",
               "Time per event (file reading and output included)")]
    if "events_per_s" in table and table["events_per_s"].notna().any():
        panels.append(("events_per_s", "Throughput [events/s]",
                       "Throughput (file reading and output included)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(13 if len(panels) == 2 else 7, 5),
                             squeeze=False)
    # The same colour for a number of threads on both panels, even if it misses on one
    colours = {label: f"C{i % 10}" for i, label in enumerate(dict.fromkeys(table["group"]))}
    for ax, (y, ylabel, title) in zip(axes[0], panels):
        draw.curves(ax, table.dropna(subset=[y]), x=x, y=y, colours=colours)
        if x == "particles":
            ax.set_xscale("log")
            ax.set_xlabel("Particles per event")
        else:
            ax.set_xticks(sorted(table["layers"].unique()))
            ax.set_xlabel("Barrel layers")
        ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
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
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.2 * nrows), squeeze=False)
    for ax, (label, s) in zip(axes.flat, series.items()):
        draw.stacked_bars(ax, s, BARS, [f"{p}" for p in s["particles"]])
        ax.tick_params(axis="x", labelrotation=45)
        ax.set_xlabel("Particles per event")
        ax.set_title(f"Time per step, {label}")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Time per event [ms]")
    fig.tight_layout()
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
        retitle(figs[-1], suffix=f"\n{n} layers")
    figs.append(time_and_throughput(table[table["particles"] == particles], "layers"))
    retitle(figs[-1], suffix=f"\n{particles} particles per event")
    if backend != "hough":
        for n, t in detectors.items():
            figs.append(breakdowns({threads_label(threads): s.sort_values("particles")
                                    for threads, s in t.groupby("threads")}))
            retitle(figs[-1], suffix=f"\n{n} layers")
    return figs


# --- one line per number of layers ---------------------------------------------------------

def layers_sizes(table, threads):
    """Spacepoints, seeds, found and fitted tracks against the particles.

    One panel per quantity, one line per detector: medians over the events.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of the runs of one backend.
    threads : int
        The sizes do not depend on the threads: one series is enough.

    Returns
    -------
    matplotlib.figure.Figure
    """
    t = table[table["threads"] == threads].sort_values("layers")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (column, name) in zip(axes.flat, SIZES.items()):
        draw.curves(ax, t, x="particles", y=column, group="layers", label="{} layers")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Particles per event")
        ax.set_ylabel(f"{name} per event")
        ax.grid(True, which="both", alpha=0.3)
        ax.set_title(name)
    fig.tight_layout()
    shared_legend(fig)
    return fig


def layers_time(table, threads):
    """Time per event and throughput against the particles, one line per detector.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of the runs of one backend.
    threads : int
        Threads of the runs drawn, the same on both panels.

    Returns
    -------
    matplotlib.figure.Figure
        Only the panel of the time without the throughput in the table.
    """
    t = table[table["threads"] == threads].sort_values("layers")
    panels = [("t_event_ms", "t_event_err_ms", "Time per event [ms]", "Median time per event")]
    if "events_per_s" in t and t["events_per_s"].notna().any():
        panels.append(("events_per_s", None, "Throughput [events/s]", "Throughput"))
    fig, axes = plt.subplots(1, len(panels), figsize=(13 if len(panels) == 2 else 8, 5),
                             squeeze=False)
    # The same colour for a detector on both panels, even if it misses on one
    colours = {n: f"C{i % 10}" for i, n in enumerate(t["layers"].unique())}
    for ax, (y, err, ylabel, title) in zip(axes[0], panels):
        draw.curves(ax, t.dropna(subset=[y]), x="particles", y=y, group="layers",
                    label="{} layers", err=err, colours=colours)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Particles per event")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", alpha=0.3)
        ax.set_title(f"{title}, {threads_label(threads)}\n(file reading and output included)")
    fig.tight_layout()
    shared_legend(fig, axes[0])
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
    ax.set_ylabel("Time per event [ms]")
    ax.set_title(f"Time per step, {threads_label(threads)}\n{particles:g} particles per event")
    fig.tight_layout()
    shared_legend(fig, max_columns=3)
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
    ax.set_xlabel("Particles per event")
    ax.set_ylabel("Throughput [events/s]")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(title="Threads of the best throughput")
    ax.set_title("Best throughput over the threads")
    fig.tight_layout()
    return fig


def gpu_occupancy(occupancy):
    """Particle throughput and time per event against the occupancy of the GPU.

    The occupancy is the number of particles on the GPU at once: particles
    per event x active threads. One point per number of threads.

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
                    label="{:g} particles per event")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Occupancy")
        ax.grid(True, which="both", alpha=0.3)
        ax.set_title(f"GPU occupancy, {occupancy['layers'].iloc[0]} layers")
    ax_r.set_ylabel("Throughput [particles/s]")
    ax_l.set_ylabel("Time per event / time with 1 thread")
    fig.tight_layout()
    shared_legend(fig, max_columns=3)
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
    # The Hough transform is a single step on the CPU: no seeds, no breakdown, no GPU
    figs = [layers_sizes(table, threads)] if backend != "hough" else []
    figs.append(layers_time(table, threads))
    if backend != "hough":
        figs.append(layers_steps(table, threads, table["particles"].max()))
    figs.append(layers_throughput(best))
    if backend != "hough":
        figs.append(gpu_occupancy(timing.gpu_occupancy(table)))
    return [f for f in figs if f is not None]
