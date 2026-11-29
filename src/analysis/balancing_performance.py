"""Effect of the order of the events (load balancing) on the GPU.

Compares reconstructions of the same mixed sample (events of very different
size) run without grouping (``order = input``) and with the events grouped by
complexity (``--groups=N``, ``order = grouped``):

1. table of the key numbers: total time of the sample, throughput, gain with
   respect to the first run, busy fraction of the threads, idle tail at the
   end of the run, spread of the load on the GPU in time;
2. total time and throughput of every order, with the spread of the
   repetitions when the same order is given more than once;
3. timeline of every thread: one bar per event, coloured by its cells;
4. load on the GPU in time: total cells of the events being processed at
   every moment, i.e. how evenly the GPU is fed;
5. for the grouped runs, one row per group of complexity: its events and
   cells, duration, throughput, and time lost at the barrier at its end;
6. number of measurements, spacepoints, seeds and tracks, and reconstruction
   time, against the number of cells of the event, with the Spearman rank
   correlation and a power-law fit: the cells, known before the
   reconstruction, are a good measure of the complexity of the event.

Usage::

    python src/analysis/balancing_performance.py \\
        results/reco_mixed_input results/reco_mixed_grouped -o results
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator
from scipy import stats

from common import save_plots, save_provenance
from timing_performance import thread_usage

## Measures of the complexity of an event compared with its cells: column,
## label of the axis
COMPLEXITY = (("n_measurements", "Measurements"),
              ("n_spacepoints", "Spacepoints"),
              ("n_seeds", "Seeds"),
              ("n_found_tracks", "Found tracks"),
              ("t_reco_ms", "Reconstruction time [ms]"))


def performance_files(paths):
    """Performance files given on the command line.

    Parameters
    ----------
    paths : list of str
        Performance ``.csv`` files, or folders searched (with their
        subfolders) for ``*performance.csv``.

    Returns
    -------
    list of pathlib.Path
        The files, in the order given (folders in sorted order).

    Raises
    ------
    SystemExit
        If a path does not exist or a folder has no performance file.
    """
    files = []
    for path in map(Path, paths):
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            found = sorted(path.rglob("*performance.csv"))
            if not found:
                raise SystemExit(f"No performance file in {path}")
            files += found
        else:
            raise SystemExit(f"Not found: {path}")
    return files


def read_run(path):
    """Read the performance file of one reconstruction.

    Files written before ``--order`` existed have no ``order`` and
    ``queue_pos`` columns: their order was the input one, and the position in
    the queue is the order in which the events started.

    Parameters
    ----------
    path : pathlib.Path
        Performance file (one row per event).

    Returns
    -------
    pandas.DataFrame
        The events, with the columns ``order``, ``queue_pos`` and
        ``t_reco_ms`` (wall time of the chain without the file reading).
    """
    data = pd.read_csv(path)
    missing = {"event", "thread", "t_start_ms", "t_end_ms", "n_cells"} - set(data.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if "order" not in data:
        data["order"] = "input"
    if "queue_pos" not in data:
        data["queue_pos"] = data["t_start_ms"].rank(method="first").astype(int) - 1
    if "t_wall_ms" in data:
        read = data["t_read_ms"] if "t_read_ms" in data else 0.0
        data["t_reco_ms"] = data["t_wall_ms"] - read
    return data


def in_flight_load(data, column="n_cells"):
    """Total size of the events being processed, as a function of time.

    Parameters
    ----------
    data : pandas.DataFrame
        Events with ``t_start_ms``, ``t_end_ms`` and ``column``.
    column : str, optional
        Size of an event; ``None`` counts the events.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        Times (ms) where the load changes and the load from each of them to
        the next (the last value is 0, after the last event).
    """
    size = data[column].to_numpy(float) if column else np.ones(len(data))
    times = np.concatenate([data["t_start_ms"].to_numpy(float),
                            data["t_end_ms"].to_numpy(float)])
    steps = np.concatenate([size, -size])
    order = np.argsort(times, kind="stable")
    times, steps = times[order], steps[order]
    load = np.cumsum(steps)
    # Several changes at the same time: keep only the last value
    last = np.append(times[1:] != times[:-1], True)
    return times[last], np.clip(load[last], 0.0, None)


def load_spread(times, load):
    """Time-weighted mean and relative spread of the load.

    Parameters
    ----------
    times, load : numpy.ndarray
        From `in_flight_load`.

    Returns
    -------
    (float, float)
        Mean load and coefficient of variation (standard deviation over
        mean), weighting every value with the time it lasts: 0 for a GPU
        always fed with the same load.
    """
    durations = np.diff(times)
    values = load[:-1]
    if durations.sum() <= 0:
        return np.nan, np.nan
    mean = np.average(values, weights=durations)
    std = np.sqrt(np.average((values - mean) ** 2, weights=durations))
    return mean, std / mean if mean > 0 else np.nan


def run_metrics(data):
    """Key numbers of one reconstruction.

    Parameters
    ----------
    data : pandas.DataFrame
        Events of the run (`read_run`).

    Returns
    -------
    dict
        events, threads, total time of the sample (first start to last end,
        all the events), throughput, busy fraction of the threads, idle tail
        (from the first thread that finishes its last event to the last
        one), median time per event, coefficient of variation of the load.
    """
    start, end = data["t_start_ms"].min(), data["t_end_ms"].max()
    last_end = data.groupby("thread")["t_end_ms"].max()
    times, load = in_flight_load(data)
    _, spread = load_spread(times, load)
    return {"events": len(data),
            "threads": data["thread"].nunique(),
            "total_s": (end - start) / 1000.0,
            "events_per_s": 1000.0 * len(data) / (end - start) if end > start else np.nan,
            "thread_usage": thread_usage(data),
            "tail_s": (last_end.max() - last_end.min()) / 1000.0,
            "median_event_ms": (data["t_end_ms"] - data["t_start_ms"]).median(),
            "load_cv": spread}


def compare(runs):
    """Key numbers of every order, averaged over its repetitions.

    Parameters
    ----------
    runs : list of (str, pandas.DataFrame)
        (label, events) of every reconstruction; repeated labels are
        repetitions of the same order.

    Returns
    -------
    pandas.DataFrame
        One row per label, in the order of first appearance: the means of
        `run_metrics`, the standard deviation of the total time
        (``total_s_std``, NaN for a single run), the repetitions and the
        gain, total time of the first label over the one of this label.
    """
    rows = pd.DataFrame([{"label": label, **run_metrics(data)} for label, data in runs])
    labels = list(dict.fromkeys(rows["label"]))
    grouped = rows.groupby("label", sort=False)
    table = grouped.mean(numeric_only=True)
    table["total_s_std"] = grouped["total_s"].std()
    table["repetitions"] = grouped.size()
    table = table.loc[labels].reset_index()
    table["gain"] = table["total_s"].iloc[0] / table["total_s"]
    return table


def group_metrics(data):
    """Key numbers of every group of complexity of a grouped run.

    Parameters
    ----------
    data : pandas.DataFrame
        Events of the run, with the column ``group``.

    Returns
    -------
    pandas.DataFrame
        One row per group: events, smallest and largest cells, threads used,
        duration (first start to last end of the group), throughput, busy
        fraction of its threads, and time lost at the barrier, from the first
        thread that finishes the group to the last one. Empty without the
        column ``group`` or with a single group.
    """
    if "group" not in data or data["group"].nunique() < 2:
        return pd.DataFrame()
    rows = []
    for group, g in data.groupby("group"):
        start, end = g["t_start_ms"].min(), g["t_end_ms"].max()
        last_end = g.groupby("thread")["t_end_ms"].max()
        rows.append({"group": int(group), "events": len(g),
                     "cells_min": int(g["n_cells"].min()), "cells_max": int(g["n_cells"].max()),
                     "threads": g["thread"].nunique(),
                     "duration_s": (end - start) / 1000.0,
                     "events_per_s": 1000.0 * len(g) / (end - start) if end > start else np.nan,
                     "thread_usage": thread_usage(g),
                     "barrier_s": (last_end.max() - last_end.min()) / 1000.0})
    return pd.DataFrame(rows)


def plot_groups(runs):
    """Page with the table of `group_metrics` of every grouped run.

    Parameters
    ----------
    runs : list of (str, pandas.DataFrame)
        The first run of every label is used.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` if no run is grouped.
    """
    first = {}
    for label, data in runs:
        first.setdefault(label, data)
    tables = {label: group_metrics(data) for label, data in first.items()}
    tables = {label: t for label, t in tables.items() if not t.empty}
    if not tables:
        return None
    headers = ["Run", "Group", "Events", "Cells", "Threads", "Duration [s]", "Events/s",
               "Busy threads", "Barrier wait [s]"]
    cells = []
    for label, t in tables.items():
        for _, r in t.iterrows():
            cells.append([label, f"{r['group']:.0f}", f"{r['events']:.0f}",
                          f"{r['cells_min']:.0f}-{r['cells_max']:.0f}", f"{r['threads']:.0f}",
                          f"{r['duration_s']:.2f}", f"{r['events_per_s']:.3g}",
                          f"{r['thread_usage']:.3f}", f"{r['barrier_s']:.3f}"])
        cells.append([label, "all", f"{t['events'].sum():.0f}", "", "",
                      f"{t['duration_s'].sum():.2f}", "", "", f"{t['barrier_s'].sum():.3f}"])
    fig, ax = plt.subplots(figsize=(12, 0.35 * len(cells) + 1.3))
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
    ax.set_title("Groups of complexity (group 0 = largest events)", fontsize=13,
                 fontweight="bold", pad=12)
    note = ("Duration: first start to last end of the group. Barrier wait: from the first "
            "thread that finishes the group to the last one,\ntime in which some threads "
            "wait for the others before the next group starts (the cost of grouping).")
    ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top",
            fontsize=8, color="0.3")
    return fig


def correlations(data):
    """Correlation of the measures of complexity with the cells of the event.

    Parameters
    ----------
    data : pandas.DataFrame
        Events with ``n_cells`` and the columns of `COMPLEXITY`.

    Returns
    -------
    pandas.DataFrame
        One row per measure: Spearman rank correlation with its p-value,
        Pearson correlation of the logarithms, and exponent of the power law
        ``y = A n_cells^b`` from a fit of the logarithms, with its error.
    """
    rows = []
    for column, label in COMPLEXITY:
        if column not in data:
            continue
        pair = data[["n_cells", column]].dropna()
        pair = pair[(pair["n_cells"] > 0) & (pair[column] > 0)]
        if len(pair) < 3:
            continue
        rho, p_value = stats.spearmanr(pair["n_cells"], pair[column])
        lx, ly = np.log10(pair["n_cells"]), np.log10(pair[column])
        fit = stats.linregress(lx, ly)
        rows.append({"measure": label, "column": column, "events": len(pair),
                     "spearman": rho, "spearman_p": p_value, "pearson_log": fit.rvalue,
                     "exponent": fit.slope, "exponent_err": fit.stderr,
                     "log_amplitude": fit.intercept})
    return pd.DataFrame(rows)


def plot_key_results(table):
    """Page with the table of `compare`.

    Parameters
    ----------
    table : pandas.DataFrame

    Returns
    -------
    matplotlib.figure.Figure
    """
    def total(r):
        if np.isfinite(r["total_s_std"]):
            return f"{r['total_s']:.2f} $\\pm$ {r['total_s_std']:.2f}"
        return f"{r['total_s']:.2f}"

    headers = ["Order", "Runs", "Events", "Threads", "Total time [s]", "Events/s",
               "Gain", "Busy threads", "Idle tail [s]", "Load spread (CV)"]
    cells = [[r["label"], f"{int(r['repetitions'])}", f"{r['events']:.0f}",
              f"{r['threads']:.0f}", total(r), f"{r['events_per_s']:.3g}",
              f"{r['gain']:.3f}", f"{r['thread_usage']:.3f}", f"{r['tail_s']:.2f}",
              f"{r['load_cv']:.3f}"] for _, r in table.iterrows()]
    fig, ax = plt.subplots(figsize=(13, 0.4 * len(cells) + 1.2))
    ax.axis("off")
    tab = ax.table(cellText=cells, colLabels=headers, cellLoc="center", loc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.6)
    for (i, _), cell in tab.get_celld().items():
        cell.set_edgecolor("0.75")
        if i == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("0.93")
    ax.set_title("Load balancing: key results", fontsize=14, fontweight="bold", pad=14)
    note = ("Total time: first start to last end, all the events. Gain: total time of the "
            f"first order ({table['label'].iloc[0]}) over the one of the row.\n"
            "Busy threads: time spent on events over threads x total time. Idle tail: from "
            "the first thread that finishes to the last one.\n"
            "Load spread: relative standard deviation in time of the cells being processed "
            "(0 = GPU always fed with the same load).")
    ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top",
            fontsize=8, color="0.3")
    return fig


def plot_totals(table):
    """Total time and throughput of every order.

    Parameters
    ----------
    table : pandas.DataFrame
        From `compare`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, (ax_t, ax_r) = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(table))
    colours = [f"C{i % 10}" for i in x]
    err = table["total_s_std"].fillna(0.0)
    ax_t.bar(x, table["total_s"], yerr=err, color=colours, capsize=4)
    ax_r.bar(x, table["events_per_s"], color=colours)
    for ax in (ax_t, ax_r):
        ax.set_xticks(x, table["label"])
        ax.grid(True, axis="y", alpha=0.3)
    for i, r in table.iterrows():
        ax_t.annotate(f"gain {r['gain']:.3f}", (i, r["total_s"]), textcoords="offset points",
                      xytext=(0, 4), ha="center", fontsize=8)
    ax_t.set_ylabel("Total time of the sample [s]")
    ax_t.set_title("Total time (spread of the repetitions as error)")
    ax_r.set_ylabel("Throughput [events/s]")
    ax_r.set_title("Throughput")
    fig.tight_layout()
    return fig


def plot_timelines(runs):
    """Timeline of every thread, one panel per order.

    Every event is a bar from its start to its end on the row of its thread,
    coloured by its number of cells: idle threads and the tail at the end of
    the run are visible at a glance.

    Parameters
    ----------
    runs : list of (str, pandas.DataFrame)
        The first run of every label is drawn.

    Returns
    -------
    matplotlib.figure.Figure
    """
    first = {}
    for label, data in runs:
        first.setdefault(label, data)
    cells = pd.concat([d["n_cells"] for d in first.values()])
    norm = LogNorm(vmin=max(cells.min(), 1), vmax=max(cells.max(), 2))
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(len(first), 1, figsize=(12, 2.6 * len(first) + 0.6),
                             sharex=True, squeeze=False)
    t_max = max((d["t_end_ms"].max() - d["t_start_ms"].min()) / 1000.0 for d in first.values())
    for ax, (label, data) in zip(axes[:, 0], first.items()):
        t0 = data["t_start_ms"].min()
        for thread, events in data.groupby("thread"):
            spans = [((s - t0) / 1000.0, (e - s) / 1000.0)
                     for s, e in zip(events["t_start_ms"], events["t_end_ms"])]
            ax.broken_barh(spans, (thread - 0.4, 0.8),
                           facecolors=cmap(norm(events["n_cells"].clip(lower=1))))
        ax.set_ylabel("Thread")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_xlim(0, t_max * 1.01)
    axes[-1, 0].set_xlabel("Time from the start of the event loop [s]")
    fig.suptitle("Timeline of the threads (colour: cells of the event)")
    fig.tight_layout(rect=(0, 0, 0.92, 0.97))
    bar_ax = fig.add_axes((0.93, 0.15, 0.015, 0.7))
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar_ax, label="Cells")
    return fig


def plot_load(runs):
    """Load on the GPU in time: cells and events being processed.

    Parameters
    ----------
    runs : list of (str, pandas.DataFrame)
        The first run of every label is drawn.

    Returns
    -------
    matplotlib.figure.Figure
    """
    first = {}
    for label, data in runs:
        first.setdefault(label, data)
    fig, (ax_c, ax_n) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for i, (label, data) in enumerate(first.items()):
        t0 = data["t_start_ms"].min()
        times, load = in_flight_load(data)
        mean, spread = load_spread(times, load)
        ax_c.step((times - t0) / 1000.0, load, where="post", color=f"C{i % 10}", lw=1,
                  label=f"{label}: mean {mean:.3g}, CV {spread:.2f}")
        times_n, events = in_flight_load(data, column=None)
        ax_n.step((times_n - t0) / 1000.0, events, where="post", color=f"C{i % 10}", lw=1,
                  label=label)
    ax_c.set_ylabel("Cells being processed")
    ax_c.set_title("Load on the GPU in time (flat = evenly fed)")
    ax_n.set_ylabel("Events being processed")
    ax_n.set_xlabel("Time from the start of the event loop [s]")
    for ax in (ax_c, ax_n):
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_correlations(data, corr):
    """Measures of complexity and reconstruction time against the cells.

    Parameters
    ----------
    data : pandas.DataFrame
        Events, one row per event.
    corr : pandas.DataFrame
        From `correlations`.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without correlations.
    """
    if corr.empty:
        return None
    ncols = 3
    nrows = int(np.ceil(len(corr) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.0 * nrows), squeeze=False)
    for ax, (_, c) in zip(axes.flat, corr.iterrows()):
        pair = data[["n_cells", c["column"]]]
        pair = pair[(pair["n_cells"] > 0) & (pair[c["column"]] > 0)]
        ax.scatter(pair["n_cells"], pair[c["column"]], s=6, alpha=0.5)
        x = np.geomspace(pair["n_cells"].min(), pair["n_cells"].max(), 50)
        ax.plot(x, 10 ** c["log_amplitude"] * x ** c["exponent"], "k--", lw=1,
                label=f"$\\propto$ cells$^{{{c['exponent']:.2f} \\pm {c['exponent_err']:.2f}}}$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Cells per event")
        ax.set_ylabel(c["measure"])
        ax.set_title(f"Spearman $\\rho$ = {c['spearman']:.3f}", fontsize=10)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes.flat[len(corr):]:
        ax.set_visible(False)
    fig.suptitle("Complexity of the event against its cells (known before the reconstruction)")
    fig.tight_layout()
    return fig


def default_label(data, path):
    """Legend label of a run: its order, or the name of its folder.

    Parameters
    ----------
    data : pandas.DataFrame
        Events of the run.
    path : pathlib.Path
        Its performance file.

    Returns
    -------
    str
    """
    orders = data["order"].dropna().unique()
    return str(orders[0]) if len(orders) == 1 else path.parent.name


def main(argv=None):
    """Command line entry point.

    Parameters
    ----------
    argv : list of str, optional
        Arguments; ``sys.argv`` by default.
    """
    parser = argparse.ArgumentParser(
        description="Compares reconstructions of the same sample run with different orders "
                    "of the events, and correlates the cells with the complexity.")
    parser.add_argument("paths", nargs="+",
                        help="performance files, or folders searched for *performance.csv; "
                             "the first order is the reference of the gains")
    parser.add_argument("-l", "--labels", nargs="+",
                        help="label of every file (default: its --order); the same label "
                             "for several files makes them repetitions")
    parser.add_argument("-n", "--name", default="balancing", help="name of the PDF")
    parser.add_argument("-o", "--output", type=Path, default=Path("results"),
                        help="output folder (default: results)")
    args = parser.parse_args(argv)

    files = performance_files(args.paths)
    if args.labels and len(args.labels) != len(files):
        parser.error(f"{len(files)} files found, {len(args.labels)} labels given: "
                     + ", ".join(map(str, files)))
    runs = []
    for i, path in enumerate(files):
        data = read_run(path)
        label = args.labels[i] if args.labels else default_label(data, path)
        runs.append((label, data))
        print(f"  {label:10s} {path} ({len(data)} events)")

    samples = {frozenset(d["event"]) for _, d in runs}
    if len(samples) > 1:
        print("Warning: the runs do not process the same events, the comparison is not fair")

    table = compare(runs)
    # The counts of an event do not depend on the order: the first run is enough
    corr = correlations(runs[0][1])
    figs = [plot_key_results(table), plot_totals(table), plot_timelines(runs),
            plot_load(runs), plot_groups(runs), plot_correlations(runs[0][1], corr)]

    pdf = args.output / f"{args.name}.pdf"
    save_plots(figs, pdf)
    save_provenance(pdf, args, files=[str(f) for f in files])
    table.to_csv(pdf.with_suffix(".csv"), index=False, float_format="%.5g")
    corr.to_csv(pdf.with_name(f"{args.name}_correlations.csv"), index=False,
                float_format="%.5g")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(corr[["measure", "spearman", "exponent", "exponent_err"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()