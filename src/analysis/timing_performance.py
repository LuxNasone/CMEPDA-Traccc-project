"""Timing study of the reconstructions: time per event, throughput, scaling.

Every folder given on the command line is a *series* (e.g. ``threads_8``);
every series has one performance file per run (``run_<N>``). The script draws

1. a table of the key results;
2. time per event and throughput against the event size (spacepoints, with
   extra axes for measurements, seeds and found tracks);
3. the time of every step of the chain;
4. the scaling with the threads: speed-up ``S(n) = X(n) / X(1)`` from the
   throughputs X, parallel efficiency ``E = S / n`` and a fit of Amdahl's law
   ``S = 1 / (F + (1 - F) / n)`` that gives the serial fraction F;
5. the use of the threads (load balancing): busy time of the threads over the
   wall-clock time;
6. with more than one reconstruction (``-b gpu hough``), the ratio of their
   throughputs, i.e. where one backend is faster than the other.

With ``--by-layers`` every folder is a detector with a different number of
barrel layers, read from its path (``layers_<N>``), and the pages show the
dependence on the number of layers instead:

1. table of the key numbers of every detector;
2. time per event against the particles, one line per detector, and against
   the layers, one line per particle multiplicity;
3. size of the events against the layers: spacepoints per event, spacepoints
   per particle and seeds per event, i.e. how the detector makes the events
   more complex; and, for traccc, measurements, spacepoints, seeds and found
   tracks per event against the cells per event, one line per detector;
4. time of every step against the layers, to see which step grows;
5. best throughput over the threads, and its speed-up over one thread,
   against the layers;
6. with two reconstructions (``-b gpu hough``), the ratio of their times per
   event (one thread, latency) and of their best throughputs as a map of
   layers and particles: where the GPU is worth it.

Usage::

    python src/analysis/timing_performance.py results/reco_traccc results/reco_hough \\
        -b gpu hough --cores 16
    python src/analysis/timing_performance.py results/layers_*/reco_traccc \\
        results/layers_*/reco_hough -b gpu hough --by-layers -n layers
"""

import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from common import amdahl, fit_amdahl, save_plots, save_provenance, tqdm

## Reconstruction steps, in chain order, with their labels: their sum is the
## reconstruction time, the same steps for traccc and for the Hough transform
## (both start from the spacepoints). File reading is kept apart: it is the
## same for every algorithm and depends on the disk.
STEPS = {
    "t_seeding_ms": "Seeding",
    "t_params_ms": "Track params",
    "t_finding_ms": "Track finding",
    "t_fitting_ms": "Track fitting",
    "t_hough_ms": "Hough transform",
}

## Steps drawn in the breakdown when the files have them, but not added to the
## reconstruction time: the host-device copies measure the PCIe link, not the
## algorithm, and the Hough transform has no clusterization
EXTRA_STEPS = {
    "t_h2d_ms": "H2D copy",
    "t_clusterization_ms": "Clusterization",
    "t_spacepoints_ms": "Spacepoint formation",
    "t_d2h_ms": "D2H copy",
}

## All the steps drawn in the breakdown, with one colour each
BREAKDOWN_STEPS = {**EXTRA_STEPS, **STEPS}
STEP_COLOURS = {step: f"C{i}" for i, step in enumerate(BREAKDOWN_STEPS)}

## Other measures of the event size, written by traccc_reco in its performance
## file, with their names for the plots: they are drawn as extra x axes under
## the spacepoint axis (the Hough transform has none of them)
SIZE_VARIABLES = {
    "n_measurements": "Measurements",
    "n_seeds": "Seeds",
    "n_found_tracks": "Found tracks",
}

## Fewer events than this per thread make the throughput unreliable: the
## first event of every thread is dropped and the tail of the run, when some
## threads are already idle, weighs too much
MIN_EVENTS_PER_THREAD = 5


def run_name(path):
    """Name of the run a performance file belongs to.

    Two layouts are accepted: one file per run, named after it
    (``gpu_run_500.csv`` -> ``gpu_run_500``), and the layout of
    ``run_reco.sh``, one folder per run (``run_500/logs/gpu_performance.csv``
    or ``run_500/hough/performance.csv`` -> ``run_500``).

    Parameters
    ----------
    path : pathlib.Path
        Performance file.

    Returns
    -------
    str or None
        Name of the run, ``None`` if the file belongs to none.
    """
    # Only names ending in run_<N>: the summary tables written by this script
    # (e.g. threads_8.csv) must not be taken for runs
    if re.search(r"run_\d+$", path.stem):
        return path.stem
    if path.parent.name in ("logs", "hough") and \
            re.fullmatch(r"run_\d+", path.parent.parent.name):
        return path.parent.parent.name
    return None


def run_number(path):
    """Number of particles of a run, read from its name.

    Parameters
    ----------
    path : pathlib.Path
        Performance file.

    Returns
    -------
    int or None
        The number at the end of the run name, ``None`` if there is none.

    Examples
    --------
    >>> run_number(Path("run_500/logs/gpu_performance.csv"))
    500
    """
    name = run_name(path)
    match = re.search(r"(\d+)$", name) if name else None
    return int(match.group(1)) if match else None


def performance_files(folder, backend="gpu"):
    """Performance files of the runs of a series.

    Parameters
    ----------
    folder : str or pathlib.Path
        Folder of the series, with one ``<backend>_run_<N>.csv`` per run or one
        ``run_<N>/`` folder per run (layout of ``run_reco.sh``).
    backend : {"gpu", "cpu", "hough"}, optional
        Reconstruction: traccc (gpu, cpu) or the Hough transform.

    Returns
    -------
    list of pathlib.Path
    """
    folder = Path(folder)
    if backend == "hough":
        return [p for p in folder.glob("run_*/hough/performance.csv")
                if run_number(p) is not None]
    flat = folder.glob(f"{backend}_run_*.csv")
    nested = folder.glob(f"run_*/logs/{backend}_performance.csv")
    return [p for p in (*flat, *nested) if run_number(p) is not None]


def drop_warmup(data):
    """Remove the warm-up events.

    The first event of every thread pays the start-up costs (CUDA context,
    caches, memory pools) and is not representative.

    Parameters
    ----------
    data : pandas.DataFrame
        Events of one performance file.

    Returns
    -------
    pandas.DataFrame
        The events without the first one of every thread.
    """
    if {"thread", "t_start_ms"}.issubset(data.columns):
        first = data.groupby("thread")["t_start_ms"].idxmin()
        return data.drop(index=first)
    return data.iloc[1:]


def thread_usage(data):
    """Fraction of the wall-clock time in which the threads are busy.

    ``sum(t_end - t_start) / (n_threads * span)``: 1 if every thread works
    from the first to the last event, lower if some threads wait, for instance
    at the end of the run when the last events are processed by a few threads
    only (load imbalance), or while they wait for a shared resource that is
    not timed (a lock).

    Parameters
    ----------
    data : pandas.DataFrame
        Events of one performance file, with ``thread``, ``t_start_ms`` and
        ``t_end_ms``.

    Returns
    -------
    float
        The busy fraction, NaN without the needed columns.
    """
    if not {"thread", "t_start_ms", "t_end_ms"}.issubset(data.columns) or data.empty:
        return np.nan
    span = data["t_end_ms"].max() - data["t_start_ms"].min()
    busy = (data["t_end_ms"] - data["t_start_ms"]).sum()
    n_threads = data["thread"].nunique()
    return busy / (n_threads * span) if span > 0 else np.nan


def summarize(path):
    """Read one performance file and summarize its events.

    Parameters
    ----------
    path : pathlib.Path
        Performance file.

    Returns
    -------
    dict
        Run name and particles, events, median spacepoints (and the other
        sizes of ``SIZE_VARIABLES`` for traccc), median and 16-84% band of the
        reconstruction time, median of every step, throughput, threads used
        and their busy fraction.

    Raises
    ------
    ValueError
        If no event is left after removing the warm-up.
    """
    data = drop_warmup(pd.read_csv(path))
    if data.empty:
        raise ValueError(f"{path}: no events left after removing the warm-up")

    reco_steps = [c for c in STEPS if c in data.columns]
    t_reco = data[reco_steps].sum(axis=1)

    row = {
        "run": run_name(path),
        "particles": run_number(path),
        "events": len(data),
        "n_spacepoints": data["n_spacepoints"].median(),
        "n_cells": data["n_cells"].median() if "n_cells" in data else np.nan,
        "t_reco_ms": t_reco.median(),
        "t_reco_lo_ms": t_reco.quantile(0.16),
        "t_reco_hi_ms": t_reco.quantile(0.84),
        "t_read_ms": data["t_read_ms"].median() if "t_read_ms" in data else np.nan,
    }
    for column in SIZE_VARIABLES:
        if column in data.columns:
            row[column] = data[column].median()
    for step in BREAKDOWN_STEPS:
        if step in data.columns:
            row[step] = data[step].median()

    if {"t_start_ms", "t_end_ms"}.issubset(data.columns):
        span = data["t_end_ms"].max() - data["t_start_ms"].min()
        row["events_per_s"] = 1000. * len(data) / span if span > 0 else np.nan
    if "thread" in data.columns:
        row["threads_used"] = data["thread"].nunique()
        row["events_per_thread"] = len(data) / row["threads_used"]
    row["thread_usage"] = thread_usage(data)
    return row


def threads_of(folder):
    """Number of threads of a series, from its folder name (``threads_N``).

    Parameters
    ----------
    folder : pathlib.Path
        Folder of the series.

    Returns
    -------
    int or None
    """
    match = re.fullmatch(r"threads_(\d+)", Path(folder).name)
    return int(match.group(1)) if match else None


def load_series(folder, backend="gpu"):
    """Summarize every performance file of a series, one row per run.

    Parameters
    ----------
    folder : str or pathlib.Path
        Folder of the series (see `performance_files`).
    backend : {"gpu", "cpu", "hough"}, optional
        Reconstruction.

    Returns
    -------
    pandas.DataFrame
        One row per run, sorted by number of spacepoints, with the columns
        ``backend`` and ``threads`` added.
    """
    files = performance_files(folder, backend)
    if not files:
        raise SystemExit(f"No performance .csv files in {folder}")
    rows = [summarize(p) for p in tqdm(files, desc=f"Reading {Path(folder).name:12s}")]
    table = pd.DataFrame(rows).sort_values("n_spacepoints")
    table["backend"] = backend
    table["threads"] = threads_of(folder)
    return table


def warn_low_statistics(series):
    """Warn about the runs with too few events per thread.

    Parameters
    ----------
    series : dict
        Label -> summary DataFrame.
    """
    for label, s in series.items():
        if "events_per_thread" not in s:
            continue
        low = s[s["events_per_thread"] < MIN_EVENTS_PER_THREAD]
        for _, r in low.iterrows():
            warnings.warn(f"{label}, {r['run']}: {r['events_per_thread']:.1f} events per "
                          f"thread (< {MIN_EVENTS_PER_THREAD}), the throughput is not reliable: "
                          "process more events", stacklevel=2)


def natural_key(path):
    """Sorting key that compares the numbers in a name as numbers.

    Parameters
    ----------
    path : pathlib.Path

    Returns
    -------
    list
        Strings and integers (``threads_2`` sorts before ``threads_16``).
    """
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path.name)]


def expand_folders(folders, backend="gpu"):
    """Turn the folders of the command line into the list of series.

    A folder with performance files is one series, and each of its
    subfolders with performance files (``threads_2``, ``threads_4``, ...) is
    one more, in natural order.

    Parameters
    ----------
    folders : list of str
        Folder names.
    backend : {"gpu", "cpu", "hough"}, optional
        Reconstruction.

    Returns
    -------
    list of pathlib.Path
        Series folders, without repetitions.

    Raises
    ------
    SystemExit
        If no folder has performance files of this backend.
    """
    found = []
    for folder in map(Path, folders):
        if performance_files(folder, backend):
            found.append(folder)
        if folder.is_dir():
            found += sorted((d for d in folder.iterdir()
                             if d.is_dir() and performance_files(d, backend)),
                            key=natural_key)
    unique = list(dict.fromkeys(p.resolve() for p in found))
    if not unique:
        raise SystemExit(f"No {backend} performance .csv files in {' '.join(map(str, folders))}")
    return unique


def series_label(folder):
    """Legend label of a series: ``N threads`` or the folder name.

    Parameters
    ----------
    folder : pathlib.Path

    Returns
    -------
    str
    """
    n = threads_of(folder)
    if n is not None:
        return f"{n} thread" + ("s" if n > 1 else "")
    return folder.name


def plot_reco_time(ax, series, x="n_spacepoints", xlabel="Spacepoints per event (median)"):
    """Median reconstruction time per event against the event size.

    One line per series, with the 16-84% band of the events as error bars.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    series : dict
        Label -> summary DataFrame; the series without the column ``x`` are
        skipped but keep their colour.
    x : str, optional
        Column of the event size.
    xlabel : str, optional
        Label of the x axis.
    """
    for i, (label, s) in enumerate(series.items()):
        if x not in s or s[x].isna().all():
            continue
        err = [s["t_reco_ms"] - s["t_reco_lo_ms"], s["t_reco_hi_ms"] - s["t_reco_ms"]]
        ax.errorbar(s[x], s["t_reco_ms"], yerr=err, marker="o", capsize=3,
                    color=f"C{i % 10}", label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Reconstruction time per event [ms]")
    ax.set_title("Time per event, file reading excluded")
    ax.grid(True, which="both", alpha=0.3)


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
        The values at ``x``.
    """
    # matplotlib can ask for x <= 0 when it sets up the axis: kept positive
    x = np.clip(np.asarray(x, dtype=float), 1e-12, None)
    lx, lxp, lfp = np.log10(x), np.log10(xp), np.log10(fp)
    out = np.interp(lx, lxp, lfp)
    if len(lxp) > 1:
        lo = lx < lxp[0]
        hi = lx > lxp[-1]
        slope_lo = (lfp[1] - lfp[0]) / (lxp[1] - lxp[0])
        slope_hi = (lfp[-1] - lfp[-2]) / (lxp[-1] - lxp[-2])
        out[lo] = lfp[0] + slope_lo * (lx[lo] - lxp[0])
        out[hi] = lfp[-1] + slope_hi * (lx[hi] - lxp[-1])
    return 10. ** out


def size_mappings(series):
    """Relation between the spacepoints and the other measures of the size.

    The same events give the same sizes whatever the number of threads, so
    the first series that has them is used.

    Parameters
    ----------
    series : dict
        Label -> summary DataFrame.

    Returns
    -------
    dict
        Column -> (spacepoints, values), both increasing and > 0.
    """
    mappings = {}
    for column in SIZE_VARIABLES:
        for s in series.values():
            if column not in s:
                continue
            good = s[(s["n_spacepoints"] > 0) & (s[column] > 0)].sort_values("n_spacepoints")
            if len(good) < 2:
                continue
            sp = good["n_spacepoints"].to_numpy(dtype=float)
            values = good[column].to_numpy(dtype=float)
            # A flat or decreasing point would make the axis not invertible
            if np.all(np.diff(sp) > 0) and np.all(np.diff(values) > 0):
                mappings[column] = (sp, values)
                break
    return mappings


def add_size_axes(ax, mappings, spacing=0.62):
    """Extra x axes under the spacepoint axis, one per measure of the size.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes with the spacepoints on x (log scale), in its final position.
    mappings : dict
        From `size_mappings`.
    spacing : float, optional
        Distance between two axes, in inches.
    """
    axes_height = ax.get_position().height * ax.figure.get_figheight()
    for k, (column, (sp, values)) in enumerate(mappings.items(), start=1):
        secondary = ax.secondary_xaxis(
            -spacing * k / axes_height,
            functions=(lambda x, sp=sp, v=values: loglog_interp(x, sp, v),
                       lambda y, sp=sp, v=values: loglog_interp(y, v, sp)))
        secondary.set_xlabel(f"{SIZE_VARIABLES[column]} per event (median)", fontsize=9)


def plot_breakdown(ax, label, s):
    """Time of every step for every run of a series, as stacked bars.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    label : str
        Name of the series, used as title.
    s : pandas.DataFrame
        Summary of the series.
    """
    x = np.arange(len(s))
    bottom = np.zeros(len(s))
    if s["t_read_ms"].notna().any():
        # File reading first, hatched: part of the event, not of the reconstruction
        ax.bar(x, s["t_read_ms"], color="lightgrey", hatch="//", edgecolor="grey",
               label="File reading")
        bottom += s["t_read_ms"].fillna(0).to_numpy()
    for step in (c for c in BREAKDOWN_STEPS if c in s.columns):
        ax.bar(x, s[step], bottom=bottom, color=STEP_COLOURS[step],
               label=BREAKDOWN_STEPS[step])
        bottom += s[step].fillna(0).to_numpy()
    ax.set_xticks(x, [f"{p}" if pd.notna(p) else r for p, r in zip(s["particles"], s["run"])],
                  rotation=45, fontsize=8)
    ax.set_xlabel("Particles per event")
    ax.set_title(label)


def plot_breakdowns(series, ncols=4):
    """Time per step of every series, one panel per series.

    Parameters
    ----------
    series : dict
        Label -> summary DataFrame.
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
        plot_breakdown(ax, label, s)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Median time per event [ms]")
    handles = {}
    for ax in axes.flat[:n]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.suptitle("Time per step", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(handles.values(), handles.keys(), loc="upper center",
               bbox_to_anchor=(0.5, 0.0), ncol=min(len(handles), 6), fontsize=9,
               frameon=False)
    return fig


def plot_throughput(ax, series, x="n_spacepoints", xlabel="Spacepoints per event (median)"):
    """Events per second against the event size, one line per series.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    series : dict
        Label -> summary DataFrame.
    x : str, optional
        Column of the event size.
    xlabel : str, optional
        Label of the x axis.
    """
    for i, (label, s) in enumerate(series.items()):
        if "events_per_s" not in s or s["events_per_s"].isna().all():
            continue
        if x not in s or s[x].isna().all():
            continue
        ax.plot(s[x], s["events_per_s"], marker="o", color=f"C{i % 10}", label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Throughput [events/s]")
    ax.set_title("Events per second, file reading included")
    ax.grid(True, which="both", alpha=0.3)


def plot_time_and_throughput(series):
    """Time per event and throughput side by side, with the size axes.

    Parameters
    ----------
    series : dict
        Label -> summary DataFrame.

    Returns
    -------
    matplotlib.figure.Figure
    """
    mappings = size_mappings(series)
    extra = len(mappings)
    height = 4.8 + 0.62 * extra
    with_throughput = any("events_per_s" in s and s["events_per_s"].notna().any()
                          for s in series.values())
    if with_throughput:
        fig, (ax_time, ax_rate) = plt.subplots(1, 2, figsize=(12, height))
        plot_throughput(ax_rate, series)
        axes = (ax_time, ax_rate)
    else:
        fig, ax_time = plt.subplots(figsize=(7, height))
        axes = (ax_time,)
    plot_reco_time(ax_time, series)
    fig.suptitle("Reconstruction time and throughput", fontsize=14, fontweight="bold")
    fig.tight_layout()
    if mappings:
        fig.subplots_adjust(bottom=fig.subplotpars.bottom + 0.62 * extra / height)
        for ax in axes:
            add_size_axes(ax, mappings)
    handles, names = ax_time.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncol=min(len(names), 4), fontsize=9, frameon=False)
    return fig


def speedup(run, reference):
    """How many times a run is processed faster than the reference.

    Ratio of the throughputs, which counts the events processed in parallel
    too, or of the times per event if there is no throughput.

    Parameters
    ----------
    run, reference : pandas.Series
        Rows of two summaries for the same run.

    Returns
    -------
    float
        The speed-up, NaN if it cannot be computed.
    """
    rate, ref_rate = run.get("events_per_s", np.nan), reference.get("events_per_s", np.nan)
    if np.isfinite(rate) and np.isfinite(ref_rate) and ref_rate > 0:
        return rate / ref_rate
    if run["t_reco_ms"] > 0:
        return reference["t_reco_ms"] / run["t_reco_ms"]
    return np.nan


def key_results(series):
    """Main numbers of the timing study, one row per series.

    Parameters
    ----------
    series : dict
        Label -> summary DataFrame (sorted by spacepoints).

    Returns
    -------
    pandas.DataFrame
        Time per event of the smallest and largest run, best throughput,
        speed-up of the largest run with respect to the first series of the
        same backend, busy fraction of the threads.
    """
    rows = []
    references = {}
    for label, s in series.items():
        small, large = s.iloc[0], s.iloc[-1]
        backend = s["backend"].iloc[0] if "backend" in s else None
        reference = references.setdefault(backend, large)
        same_run = large["run"] == reference["run"]
        rows.append({
            "series": label,
            "runs": f"{s['particles'].min():g}-{s['particles'].max():g} particles"
                    if s["particles"].notna().all() else f"{len(s)} runs",
            "events": int(s["events"].median()),
            "t_small_ms": small["t_reco_ms"],
            "t_large_ms": large["t_reco_ms"],
            "best_events_per_s": (s["events_per_s"].max()
                                  if "events_per_s" in s and s["events_per_s"].notna().any()
                                  else np.nan),
            "speedup": speedup(large, reference) if same_run else np.nan,
            "thread_usage": large.get("thread_usage", np.nan),
        })
    return pd.DataFrame(rows)


def plot_key_results(results):
    """Page with the table of `key_results`.

    Parameters
    ----------
    results : pandas.DataFrame

    Returns
    -------
    matplotlib.figure.Figure
    """
    def number(value, fmt):
        if not np.isfinite(value):
            return "-"
        return f"{value:,.0f}" if abs(value) >= 1000 else format(value, fmt)

    headers = ["Series", "Runs", "Events\nper run",
               "Time per event\nsmallest run [ms]", "Time per event\nlargest run [ms]",
               "Best throughput\n[events/s]", "Speed-up vs\nfirst series",
               "Busy threads\nlargest run"]
    cells = [[r["series"], r["runs"], str(r["events"]), number(r["t_small_ms"], ".3g"),
              number(r["t_large_ms"], ".3g"), number(r["best_events_per_s"], ".3g"),
              number(r["speedup"], ".3g"), number(r["thread_usage"], ".2f")]
             for _, r in results.iterrows()]

    fig, ax = plt.subplots(figsize=(13, 0.38 * len(cells) + 1.0))
    ax.axis("off")
    table = ax.table(cellText=cells, colLabels=headers, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    for (i, _), cell in table.get_celld().items():
        cell.set_edgecolor("0.75")
        if i == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("0.93")
            cell.set_height(cell.get_height() * 1.8)
    ax.set_title("Timing study: key results", fontsize=14, fontweight="bold", pad=14)
    note = ("Medians over the events of each run, first event of every thread excluded. "
            "Time per event: reconstruction steps only, file reading and copies excluded. "
            "Throughput: file reading included.\n"
            "Speed-up: throughput of the largest run over the one of the first series of the "
            "same reconstruction. Busy threads: time spent on events over threads x wall time.")
    ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top",
            fontsize=8, color="0.3")
    return fig


def scaling_table(series):
    """Speed-up and parallel efficiency of every run against the threads.

    The reference of a run is the same run, with the same backend, on the
    series with the fewest threads (normally 1).

    Parameters
    ----------
    series : dict
        Label -> summary DataFrame, with the columns ``threads`` and
        ``events_per_s``.

    Returns
    -------
    pandas.DataFrame
        backend, run, particles, threads, events_per_s, speedup, efficiency;
        empty if fewer than two thread counts are available.
    """
    table = pd.concat(series.values(), ignore_index=True)
    table = table.dropna(subset=["threads", "events_per_s"])
    if table["threads"].nunique() < 2:
        return pd.DataFrame()
    table = table.sort_values(["backend", "particles", "threads"])
    first = table.groupby(["backend", "run"])["threads"].transform("min")
    reference = table[table["threads"] == first].set_index(["backend", "run"])
    ref_rate = reference["events_per_s"]
    ref_threads = reference["threads"]
    keys = pd.MultiIndex.from_frame(table[["backend", "run"]])
    table["speedup"] = table["events_per_s"].to_numpy() / ref_rate.reindex(keys).to_numpy()
    # With a reference of n0 > 1 threads the ideal speed-up is n / n0
    table["ideal"] = table["threads"].to_numpy() / ref_threads.reindex(keys).to_numpy()
    table["efficiency"] = table["speedup"] / table["ideal"]
    return table[["backend", "run", "particles", "threads", "events_per_s",
                  "speedup", "ideal", "efficiency", "thread_usage"]]


def amdahl_fits(scaling):
    """Serial fraction of every run, from a fit of Amdahl's law.

    Parameters
    ----------
    scaling : pandas.DataFrame
        From `scaling_table`.

    Returns
    -------
    pandas.DataFrame
        backend, run, particles, serial_fraction, its error and the maximum
        speed-up it implies, ``1 / F``.
    """
    rows = []
    for (backend, run), s in scaling.groupby(["backend", "run"], sort=False):
        f, f_err = fit_amdahl(s["ideal"], s["speedup"])
        rows.append({"backend": backend, "run": run, "particles": s["particles"].iloc[0],
                     "serial_fraction": f, "serial_fraction_err": f_err,
                     "max_speedup": 1.0 / f if f > 0 else np.inf})
    return pd.DataFrame(rows)


def plot_scaling(scaling, fits, cores=None):
    """Speed-up, parallel efficiency and busy threads against the threads.

    Parameters
    ----------
    scaling : pandas.DataFrame
        From `scaling_table`.
    fits : pandas.DataFrame
        From `amdahl_fits`.
    cores : int, optional
        Physical cores of the machine, drawn as a vertical line: beyond it the
        threads share the cores (hyper-threading) and no linear gain is
        expected.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, (ax_s, ax_e, ax_u) = plt.subplots(1, 3, figsize=(16, 5))
    n_max = scaling["ideal"].max()
    grid = np.geomspace(1, n_max, 100)
    ax_s.plot(grid, grid, "k:", lw=1, label="ideal")
    markers = dict(zip(scaling["backend"].unique(), "osD^v"))
    for i, ((backend, run), s) in enumerate(scaling.groupby(["backend", "run"], sort=False)):
        colour = f"C{i % 10}"
        name = f"{backend} {run}" if scaling["backend"].nunique() > 1 else run
        fit = fits[(fits["backend"] == backend) & (fits["run"] == run)].iloc[0]
        label = name
        if np.isfinite(fit["serial_fraction"]):
            label += (f" (F = {fit['serial_fraction']:.3f}"
                      f" $\\pm$ {fit['serial_fraction_err']:.3f})")
            ax_s.plot(grid, amdahl(grid, fit["serial_fraction"]), color=colour, lw=0.8, ls="--")
        marker = markers[backend]
        ax_s.plot(s["ideal"], s["speedup"], marker=marker, ls="none", color=colour, label=label)
        ax_e.plot(s["ideal"], s["efficiency"], marker=marker, color=colour, label=name)
        if s["thread_usage"].notna().any():
            ax_u.plot(s["threads"], s["thread_usage"], marker=marker, color=colour, label=name)
    for ax in (ax_s, ax_e, ax_u):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Threads (relative to the reference series)" if ax is not ax_u
                      else "Threads")
        ax.grid(True, which="both", alpha=0.3)
        if cores:
            ax.axvline(cores, color="grey", lw=1, ls="-.")
    if cores:
        ax_s.text(cores, 0.02, " physical cores", rotation=90, va="bottom", fontsize=8,
                  color="grey", transform=ax_s.get_xaxis_transform())
    ax_s.set_yscale("log", base=2)
    ax_s.set_ylabel("Speed-up of the throughput")
    ax_s.set_title("Speed-up, with the fit of Amdahl's law (dashed)")
    ax_s.legend(fontsize=7)
    ax_e.set_ylim(0, 1.1)
    ax_e.axhline(1, color="k", ls=":", lw=1)
    ax_e.set_ylabel("Parallel efficiency  E = S / n")
    ax_e.set_title("Parallel efficiency")
    ax_u.set_ylim(0, 1.1)
    ax_u.set_ylabel("Busy time / (threads x wall time)")
    ax_u.set_title("Use of the threads (load balancing)")
    fig.suptitle("Scaling with the threads", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_backend_ratio(scaling, numerator, denominator):
    """Throughput of one reconstruction over another, same run and threads.

    Above 1 the numerator processes more events per second: the plot shows
    where (event size, threads) one backend is better than the other.

    Parameters
    ----------
    scaling : pandas.DataFrame
        From `scaling_table` (needs both backends).
    numerator, denominator : str
        Backends to compare, e.g. ``"gpu"`` and ``"hough"``.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` if the two backends have no run in common.
    """
    keys = ["run", "particles", "threads"]
    top = scaling[scaling["backend"] == numerator].set_index(keys)["events_per_s"]
    bottom = scaling[scaling["backend"] == denominator].set_index(keys)["events_per_s"]
    ratio = (top / bottom).dropna().rename("ratio").reset_index()
    if ratio.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (run, r) in enumerate(ratio.sort_values("particles").groupby("run", sort=False)):
        ax.plot(r["threads"], r["ratio"], marker="o", color=f"C{i % 10}", label=run)
    ax.axhline(1, color="k", lw=1, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Threads")
    ax.set_ylabel(f"Throughput {numerator} / {denominator}")
    ax.set_title(f"Where {numerator} is faster (> 1) or slower (< 1) than {denominator}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def layers_of(path):
    """Number of barrel layers of a detector, from its path.

    Parameters
    ----------
    path : str or pathlib.Path
        Any path below a ``layers_<N>`` folder.

    Returns
    -------
    int or None
        N, ``None`` if no folder of the path is called ``layers_<N>``.

    Examples
    --------
    >>> layers_of("results/layers_6/reco_traccc/threads_4")
    6
    """
    for part in reversed(Path(path).parts):
        match = re.fullmatch(r"layers_(\d+)", part)
        if match:
            return int(match.group(1))
    return None


def median_error(row):
    """Statistical error of the median time per event of a run.

    For a sample of n events the error of the median is about
    1.2533 sigma / sqrt(n); sigma is taken as half of the 16-84% band.

    Parameters
    ----------
    row : pandas.Series or pandas.DataFrame
        Summary with t_reco_lo_ms, t_reco_hi_ms and events.

    Returns
    -------
    float or pandas.Series
    """
    sigma = 0.5 * (row["t_reco_hi_ms"] - row["t_reco_lo_ms"])
    return 1.2533 * sigma / np.sqrt(row["events"])


def best_throughput(table):
    """Best throughput over the threads of every detector, run and backend.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of all the runs, with layers, backend, threads, particles
        and events_per_s.

    Returns
    -------
    pandas.DataFrame
        backend, layers, particles, the best events per second, the threads
        that give it, the throughput with the fewest threads and the speed-up
        of the best over it.
    """
    t = table.dropna(subset=["events_per_s", "threads"])
    rows = []
    for (backend, layers, particles), g in t.groupby(["backend", "layers", "particles"]):
        best = g.loc[g["events_per_s"].idxmax()]
        single = g.loc[g["threads"].idxmin()]
        rows.append({"backend": backend, "layers": layers, "particles": particles,
                     "best_events_per_s": best["events_per_s"],
                     "best_threads": int(best["threads"]),
                     "single_events_per_s": single["events_per_s"],
                     "speedup": best["events_per_s"] / single["events_per_s"]})
    return pd.DataFrame(rows)


def plot_layer_summary(table, best, backend):
    """Page with the key numbers of every detector, for one backend.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of all the runs.
    best : pandas.DataFrame
        From `best_throughput`.
    backend : str

    Returns
    -------
    matplotlib.figure.Figure
    """
    cells = []
    for layers, g in table[table["backend"] == backend].groupby("layers"):
        single = g[g["threads"] == g["threads"].min()].sort_values("particles")
        b = best[(best["backend"] == backend) & (best["layers"] == layers)]
        largest = b.loc[b["particles"].idxmax()] if not b.empty else None
        cells.append([f"{layers}",
                      f"{single['particles'].min():g}-{single['particles'].max():g}",
                      f"{single['t_reco_ms'].iloc[0]:.3g}", f"{single['t_reco_ms'].iloc[-1]:.3g}",
                      f"{largest['best_events_per_s']:.3g}" if largest is not None else "-",
                      f"{largest['best_threads']}" if largest is not None else "-",
                      f"{largest['speedup']:.3g}" if largest is not None else "-"])
    headers = ["Layers", "Particles", "Time/event smallest\nrun, 1 thread [ms]",
               "Time/event largest\nrun, 1 thread [ms]", "Best throughput\nlargest run [ev/s]",
               "Threads of\nthe best", "Speed-up over\n1 thread"]
    fig, ax = plt.subplots(figsize=(13, 0.38 * len(cells) + 1.2))
    ax.axis("off")
    tab = ax.table(cellText=cells, colLabels=headers, cellLoc="center", loc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.5)
    for (i, _), cell in tab.get_celld().items():
        cell.set_edgecolor("0.75")
        if i == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("0.93")
            cell.set_height(cell.get_height() * 1.8)
    ax.set_title(f"Timing against the number of layers, {backend}: key results", fontsize=14,
                 fontweight="bold", pad=14)
    return fig


def plot_layers_time(table, backend, threads):
    """Time per event against the particles and against the layers.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of all the runs.
    backend : str
    threads : int

    Returns
    -------
    matplotlib.figure.Figure
    """
    t = table[(table["backend"] == backend) & (table["threads"] == threads)]
    fig, (ax_p, ax_l) = plt.subplots(1, 2, figsize=(13, 5))
    for i, (layers, g) in enumerate(t.groupby("layers")):
        g = g.sort_values("particles")
        ax_p.errorbar(g["particles"], g["t_reco_ms"], yerr=median_error(g), marker="o",
                      capsize=3, color=f"C{i % 10}", label=f"{layers} layers")
    for i, (particles, g) in enumerate(t.groupby("particles")):
        g = g.sort_values("layers")
        ax_l.errorbar(g["layers"], g["t_reco_ms"], yerr=median_error(g), marker="o",
                      capsize=3, color=f"C{i % 10}", label=f"{particles:g} particles")
    ax_p.set_xscale("log")
    ax_p.set_yscale("log")
    ax_p.set_xlabel("Particles per event")
    ax_p.set_title("Against the particles")
    ax_l.set_yscale("log")
    ax_l.set_xlabel("Barrel layers")
    ax_l.set_xticks(sorted(t["layers"].unique()))
    ax_l.set_title("Against the layers")
    for ax in (ax_p, ax_l):
        ax.set_ylabel("Median reconstruction time per event [ms]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    steps = ", ".join(STEPS[c].lower() for c in STEPS if c in t.columns and t[c].notna().any())
    fig.suptitle(f"Time per event, {backend}, {threads} thread(s): {steps}\n"
                 "(file reading, copies, clusterization, spacepoints and output excluded; "
                 "error: of the median)", fontsize=10)
    fig.tight_layout()
    return fig


def plot_layers_size(table, backend):
    """Size of the events against the number of layers.

    The sizes of an event do not depend on the threads, so the runs with the
    fewest threads are used.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of all the runs, with n_spacepoints and, for traccc,
        n_seeds.
    backend : str

    Returns
    -------
    matplotlib.figure.Figure
    """
    b = table[table["backend"] == backend]
    t = b[b["threads"] == b["threads"].min()]
    panels = [("n_spacepoints", "Spacepoints per event")]
    if "n_seeds" in t and t["n_seeds"].notna().any():
        panels.append(("n_seeds", "Seeds per event"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.8), squeeze=False)
    for ax, (column, label) in zip(axes[0], panels):
        for i, (particles, g) in enumerate(t.groupby("particles")):
            g = g.sort_values("layers")
            ax.plot(g["layers"], g[column], marker="o", color=f"C{i % 10}",
                    label=f"{particles:g} particles")
        ax.set_xlabel("Barrel layers")
        ax.set_xticks(sorted(t["layers"].unique()))
        ax.set_ylabel(f"{label} (median)")
        ax.set_title(label)
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(f"Complexity of the events against the number of layers, {backend}")
    fig.tight_layout()
    return fig


def plot_layers_chain(table, backend):
    """Objects of every stage of the chain against the cells of the event.

    Measurements, spacepoints, seeds and found tracks per event against the
    cells per event, one line per detector: how many objects every stage
    makes out of the same raw input, and how the layers change it. The sizes
    do not depend on the threads, so the runs with the fewest threads are
    used.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of all the runs, with n_cells and the other sizes.
    backend : str

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` if the backend has no cells (Hough transform) or no other
        size.
    """
    b = table[table["backend"] == backend]
    t = b[b["threads"] == b["threads"].min()]
    if "n_cells" not in t or t["n_cells"].isna().all():
        return None
    chain = {"n_measurements": "Measurements", "n_spacepoints": "Spacepoints",
             "n_seeds": "Seeds", "n_found_tracks": "Found tracks"}
    panels = [(c, label) for c, label in chain.items() if c in t and t[c].notna().any()]
    if not panels:
        return None
    ncols = min(2, len(panels))
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 4.6 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(panels):]:
        ax.remove()
    for ax, (column, label) in zip(axes, panels):
        for i, (layers, g) in enumerate(t.groupby("layers")):
            g = g.sort_values("n_cells")
            ax.plot(g["n_cells"], g[column], marker="o", color=f"C{i % 10}",
                    label=f"{layers} layers")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Cells per event (median)")
        ax.set_ylabel(f"{label} per event (median)")
        ax.set_title(label)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(f"Objects of the reconstruction chain against the cells, {backend} "
                 "(one point per particle multiplicity)")
    fig.tight_layout()
    return fig


def plot_layers_steps(table, backend, threads, particles):
    """Time of every step against the layers, for one particle multiplicity.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of all the runs.
    backend : str
    threads : int
    particles : int
        Particles per event of the runs drawn.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` if there are no such runs.
    """
    t = table[(table["backend"] == backend) & (table["threads"] == threads)
              & (table["particles"] == particles)].sort_values("layers")
    if t.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(t))
    bottom = np.zeros(len(t))
    if t["t_read_ms"].notna().any():
        ax.bar(x, t["t_read_ms"].fillna(0), color="lightgrey", hatch="//", edgecolor="grey",
               label="File reading")
        bottom += t["t_read_ms"].fillna(0).to_numpy()
    for step in (c for c in BREAKDOWN_STEPS if c in t.columns and t[c].notna().any()):
        ax.bar(x, t[step].fillna(0), bottom=bottom, color=STEP_COLOURS[step],
               label=BREAKDOWN_STEPS[step])
        bottom += t[step].fillna(0).to_numpy()
    ax.set_xticks(x, [f"{n}" for n in t["layers"]])
    ax.set_xlabel("Barrel layers")
    ax.set_ylabel("Median time per event [ms]")
    ax.set_title(f"Time per step, {backend}, {particles:g} particles, {threads} thread(s)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def plot_layers_throughput(best, backend):
    """Best throughput and its speed-up over one thread against the layers.

    Parameters
    ----------
    best : pandas.DataFrame
        From `best_throughput`.
    backend : str

    Returns
    -------
    matplotlib.figure.Figure
    """
    b = best[best["backend"] == backend]
    fig, (ax_r, ax_s) = plt.subplots(1, 2, figsize=(13, 5))
    for i, (particles, g) in enumerate(b.groupby("particles")):
        g = g.sort_values("layers")
        colour = f"C{i % 10}"
        ax_r.plot(g["layers"], g["best_events_per_s"], marker="o", color=colour,
                  label=f"{particles:g} particles")
        for _, r in g.iterrows():
            ax_r.annotate(f"{r['best_threads']}", (r["layers"], r["best_events_per_s"]),
                          textcoords="offset points", xytext=(4, 4), fontsize=7, color=colour)
        ax_s.plot(g["layers"], g["speedup"], marker="o", color=colour,
                  label=f"{particles:g} particles")
    ax_r.set_yscale("log")
    ax_r.set_ylabel("Best throughput [events/s]")
    ax_r.set_title("Best throughput (number: threads that give it)")
    ax_s.set_ylabel("Best throughput / throughput with 1 thread")
    ax_s.set_title("Gain of processing events in parallel")
    for ax in (ax_r, ax_s):
        ax.set_xlabel("Barrel layers")
        ax.set_xticks(sorted(b["layers"].unique()))
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Throughput against the number of layers, {backend}")
    fig.tight_layout()
    return fig


def ratio_map(table, best, numerator, denominator):
    """Ratios of two reconstructions on every detector and particle count.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of all the runs.
    best : pandas.DataFrame
        From `best_throughput`.
    numerator, denominator : str
        Backends, e.g. "gpu" and "hough".

    Returns
    -------
    pandas.DataFrame
        layers, particles, latency_gain (time per event of the denominator
        over the one of the numerator, with the fewest threads) and
        throughput_gain (best throughput of the numerator over the one of
        the denominator); above 1 the numerator is faster.
    """
    keys = ["layers", "particles"]
    single = table[table["threads"] == table.groupby("backend")["threads"].transform("min")]
    t_num = single[single["backend"] == numerator].set_index(keys)["t_reco_ms"]
    t_den = single[single["backend"] == denominator].set_index(keys)["t_reco_ms"]
    r_num = best[best["backend"] == numerator].set_index(keys)["best_events_per_s"]
    r_den = best[best["backend"] == denominator].set_index(keys)["best_events_per_s"]
    out = pd.DataFrame({"latency_gain": t_den / t_num, "throughput_gain": r_num / r_den})
    return out.dropna(how="all").reset_index()


def plot_ratio_map(ratios, numerator, denominator):
    """Maps of where one reconstruction is faster than the other.

    Parameters
    ----------
    ratios : pandas.DataFrame
        From `ratio_map`.
    numerator, denominator : str

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without common runs.
    """
    if ratios.empty:
        return None
    layers = sorted(ratios["layers"].unique())
    particles = sorted(ratios["particles"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.5 * len(layers) + 3.5))
    titles = {"latency_gain": "Time per event, fewest threads (latency)",
              "throughput_gain": "Best throughput over the threads"}
    for ax, column in zip(axes, ("latency_gain", "throughput_gain")):
        grid = (ratios.pivot(index="layers", columns="particles", values=column)
                .reindex(index=layers, columns=particles))
        values = np.log10(grid.to_numpy(dtype=float))
        limit = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 1.0
        limit = max(limit, 0.05)
        # pcolormesh, not imshow: matplotlib 3.6 can draw small images in the PDF
        # as diagonal bands that do not match the cells
        image = ax.pcolormesh(np.arange(len(particles) + 1) - 0.5,
                              np.arange(len(layers) + 1) - 0.5, values, cmap="RdBu",
                              norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit))
        for i in range(len(layers)):
            for j in range(len(particles)):
                if np.isfinite(values[i, j]):
                    ax.text(j, i, f"{grid.iloc[i, j]:.2g}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(particles)), [f"{p:g}" for p in particles])
        ax.set_yticks(range(len(layers)), [f"{n}" for n in layers])
        ax.set_xlabel("Particles per event")
        ax.set_ylabel("Barrel layers")
        ax.set_title(titles[column], fontsize=10)
        fig.colorbar(image, ax=ax, label=f"log10 gain of {numerator} over {denominator}")
    fig.suptitle(f"Where {numerator} is faster (blue, > 1) or slower (red, < 1) "
                 f"than {denominator}")
    fig.tight_layout()
    return fig


def layer_pages(table, cores=None):
    """All the pages of the study against the number of layers.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of all the runs, with the columns layers, backend, threads.
    cores : int, optional
        Not used yet; kept for symmetry with the thread study.

    Returns
    -------
    (list, dict)
        The figures and the tables behind them (best throughputs, ratios)
        to save as CSV.
    """
    del cores
    best = best_throughput(table)
    figs = []
    tables = {"best": best}
    backends = list(dict.fromkeys(table["backend"]))
    for backend in backends:
        t = table[table["backend"] == backend]
        threads = int(t["threads"].min())
        figs.append(plot_layer_summary(table, best, backend))
        figs.append(plot_layers_time(table, backend, threads))
        # The spacepoints come from the same simulation for every backend: draw
        # them once, and again only with something more (the traccc seeds)
        has_seeds = "n_seeds" in t and t["n_seeds"].notna().any()
        if backend == backends[0] or has_seeds:
            figs.append(plot_layers_size(table, backend))
        figs.append(plot_layers_chain(table, backend))
        # The Hough transform is a single step: its breakdown says nothing more
        if backend != "hough":
            figs.append(plot_layers_steps(table, backend, threads, t["particles"].max()))
        figs.append(plot_layers_throughput(best, backend))
    for other in backends[1:]:
        ratios = ratio_map(table, best, backends[0], other)
        tables[f"ratio_{backends[0]}_{other}"] = ratios
        figs.append(plot_ratio_map(ratios, backends[0], other))
    return figs, tables


def layer_main(args, series, pairs):
    """Study against the number of layers (option --by-layers).

    Parameters
    ----------
    args : argparse.Namespace
        Command line options.
    series : dict
        Label -> summary DataFrame, one per (folder, backend).
    pairs : list of (pathlib.Path, str)
        Folder and backend of every series, in the order of series.
    """
    tables = []
    for (folder, _), s in zip(pairs, series.values()):
        layers = layers_of(folder)
        if layers is None:
            raise SystemExit(f"--by-layers: no layers_<N> folder in the path {folder}")
        tables.append(s.assign(layers=layers))
    table = pd.concat(tables, ignore_index=True)
    figs, extra = layer_pages(table, args.cores)
    output = Path(args.output) / f"{args.name or 'layers'}.pdf"
    save_plots(figs, output)
    save_provenance(output, args, series={str(f): b for f, b in pairs})
    table.to_csv(output.with_suffix(".csv"), index=False, float_format="%.4g")
    for name, t in extra.items():
        t.to_csv(output.with_name(f"{output.stem}_{name}.csv"), index=False,
                 float_format="%.4g")
    print(f"Tables saved in {output.parent}/{output.stem}*.csv")
    for name, t in extra.items():
        print(f"--- {name}")
        print(t.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="Plots the performance files of the runs. Every folder is "
                    "one series (e.g. cpu, gpu, gpu with 4 threads).")
    parser.add_argument("folders", nargs="+",
                        help="folders with performance files; the subfolders with "
                             "performance files (e.g. threads_N) are added too")
    parser.add_argument("-b", "--backend", nargs="+", default=["gpu"],
                        choices=["gpu", "cpu", "hough"],
                        help="reconstructions to read (default: gpu); with more than "
                             "one, the ratio of their throughputs is drawn too")
    parser.add_argument("-l", "--labels", nargs="+",
                        help="legend label of every series (default: 'N threads')")
    parser.add_argument("--cores", type=int, default=None,
                        help="physical cores of the machine, marked on the scaling plots")
    parser.add_argument("--by-layers", action="store_true",
                        help="every folder is a detector, its number of layers read from a "
                             "layers_<N> folder in its path: pages against the layers")
    parser.add_argument("-n", "--name", default=None,
                        help="name of the PDF (default: names of the series)")
    parser.add_argument("-o", "--output", default="results",
                        help="output folder of the PDF (default: results)")
    parser.add_argument("--show", action="store_true", help="also open the plots on screen")
    args = parser.parse_args()

    pairs = [(f, b) for b in args.backend for f in expand_folders(args.folders, b)]
    if args.labels:
        labels = args.labels
    elif args.by_layers:
        labels = [f"{layers_of(f)} layers, {series_label(f)} ({b})" for f, b in pairs]
    elif len(args.backend) > 1:
        labels = [f"{series_label(f)} ({b})" for f, b in pairs]
    else:
        labels = [series_label(f) for f, _ in pairs]
    if len(labels) != len(pairs):
        raise SystemExit(f"Give one label per series: found {len(pairs)} series ("
                         + ", ".join(f"{f} ({b})" for f, b in pairs) + ")")
    print("Series:")
    for label, (folder, backend) in zip(labels, pairs):
        print(f"  {label:20s} {folder} ({backend})")

    series = {label: load_series(folder, backend)
              for label, (folder, backend) in zip(labels, pairs)}
    warn_low_statistics(series)

    if args.by_layers:
        layer_main(args, series, pairs)
        return

    results = key_results(series)
    figs = [plot_key_results(results), plot_time_and_throughput(series),
            plot_breakdowns(series)]

    scaling = scaling_table(series)
    fits = pd.DataFrame()
    if not scaling.empty:
        fits = amdahl_fits(scaling)
        figs.append(plot_scaling(scaling, fits, args.cores))
        backends = list(scaling["backend"].unique())
        for other in backends[1:]:
            figs.append(plot_backend_ratio(scaling, backends[0], other))

    if args.name:
        name = args.name
    elif len(args.folders) == 1:
        name = Path(args.folders[0]).resolve().name
    else:
        name = "_vs_".join(l.replace(" ", "") for l in labels)
    output = Path(args.output) / f"{name}.pdf"
    save_plots(figs, output)
    save_provenance(output, args, series={l: str(f) for l, (f, _) in zip(labels, pairs)})

    # The numbers behind the plots, for the report
    table = pd.concat(series, names=["series"]).reset_index(level=0)
    table.to_csv(output.with_suffix(".csv"), index=False, float_format="%.4g")
    print(f"Summary table saved in {output.with_suffix('.csv')}")
    if not scaling.empty:
        scaling.to_csv(output.with_name(f"{name}_scaling.csv"), index=False,
                       float_format="%.4g")
        print(fits.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(results.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()