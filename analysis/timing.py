"""Timing of the reconstructions: time per event, throughput, use of the threads.

Every run writes one performance file, with one row per event: its sizes
(cells, measurements, spacepoints, seeds, tracks), the time of every step and
when it started and ended on which thread. `load_series` reduces the files
of a timing series (one backend, detector and number of threads) to one row
per run (`summarize`); the report caches it. The other functions combine
these rows into what the pages draw: best throughput over the threads,
occupancy of the GPU, ratios of two backends. Nothing here draws.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

from layout import particles_of
from stats import median_error

## Steps from the spacepoints to the tracks (the Hough transform starts from the
## spacepoints): column -> name
STEPS = {
    "t_seeding_ms": "Seeding",
    "t_params_ms": "Track params",
    "t_finding_ms": "Track finding",
    "t_fitting_ms": "Track fitting",
    "t_hough_ms": "Hough transform",
}

## Steps of the complete chain, in their order: column -> name
BREAKDOWN_STEPS = {
    "t_h2d_ms": "H2D copy",
    "t_clusterization_ms": "Clusterization",
    "t_spacepoints_ms": "Spacepoint formation",
    **STEPS,
    "t_d2h_ms": "D2H copy",
}

## Sizes of an event whose median is kept, in the order of the chain
SIZE_COLUMNS = ("n_measurements", "n_spacepoints", "n_seeds", "n_found_tracks",
                "n_fitted_tracks")


## Steps of an event with a timer of their own: the reading of the input file, then
## the chain (the output has none, see `summarize`): column -> name
EVENT_STEPS = {
    "t_read_ms": "File reading",
    **BREAKDOWN_STEPS,
}


# --- performance files ---------------------------------------------------------------------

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
        Events of one performance file, with thread, t_start_ms, t_end_ms.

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
        Performance file, in a ``run_<N>`` folder.

    Returns
    -------
    dict
        Run name and particles, events, median sizes, median, 16-84% band
        and error of the median of the time of the event (``t_event``, from
        its start to its end: file reading, complete chain and output),
        median of the time from the spacepoints to the tracks (``t_reco``,
        the `STEPS`, the only ones shared by the backends), median of every
        step and of the output (``t_output``, the part of ``t_event`` outside
        the `EVENT_STEPS`: the writing of the files and the little untimed
        work between the steps), throughput, threads used
        and their busy fraction. Without the start and end of the events
        ``t_event`` is the sum of the steps, without the output.

    Raises
    ------
    ValueError
        If no event is left after removing the warm-up.
    """
    data = drop_warmup(pd.read_csv(path))
    if data.empty:
        raise ValueError(f"{path}: no events left after removing the warm-up")
    row = {
        "run": f"run_{particles_of(path)}",
        "particles": particles_of(path),
        "events": len(data),
    }
    time = data[[c for c in EVENT_STEPS if c in data.columns]].sum(axis=1)
    if {"t_start_ms", "t_end_ms"}.issubset(data.columns):
        steps, time = time, data["t_end_ms"] - data["t_start_ms"]
        row["t_output_ms"] = (time - steps).median()
    low, high = time.quantile(0.16), time.quantile(0.84)
    row.update({"t_event_ms": time.median(), "t_event_lo_ms": low, "t_event_hi_ms": high,
                "t_event_err_ms": float(median_error(0.5 * (high - low), len(data)))})
    row["t_reco_ms"] = data[[c for c in STEPS if c in data.columns]].sum(axis=1).median()
    for column in [*SIZE_COLUMNS, *EVENT_STEPS]:
        if column in data.columns:
            row[column] = data[column].median()
    if {"t_start_ms", "t_end_ms"}.issubset(data.columns):
        span = data["t_end_ms"].max() - data["t_start_ms"].min()
        row["events_per_s"] = 1000. * len(data) / span if span > 0 else np.nan
    if "thread" in data.columns:
        row["threads_used"] = data["thread"].nunique()
    row["thread_usage"] = thread_usage(data)
    return row


def load_series(series):
    """Summary of every run of a timing series.

    Parameters
    ----------
    series : layout.TimingSeries

    Returns
    -------
    pandas.DataFrame
        One row per run (`summarize`), sorted by spacepoints, with backend,
        layers and threads.

    Raises
    ------
    FileNotFoundError
        Without performance files.
    """
    files = series.files
    if not files:
        raise FileNotFoundError(f"No performance files in {series.folder}")
    rows = [summarize(p) for p in tqdm(files, desc=f"{series.backend} {series.folder.name:10s}",
                                       leave=False)]
    table = pd.DataFrame(rows).sort_values("n_spacepoints", kind="stable")
    return table.assign(backend=series.backend, layers=series.layers,
                        threads=series.threads).reset_index(drop=True)


# --- throughput and occupancy --------------------------------------------------------------

def best_throughput(table):
    """Best throughput over the threads of every backend, detector and run.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of all the runs, with backend, layers, threads, particles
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


def fewest_threads(table):
    """The runs with the fewest threads of their backend (the latency).

    Parameters
    ----------
    table : pandas.DataFrame

    Returns
    -------
    pandas.DataFrame
    """
    return table[table["threads"] == table.groupby("backend")["threads"].transform("min")]


def gpu_occupancy(table, layers=None):
    """Particle throughput against the particles processed at the same time.

    Every thread runs one event on its own stream, so ``particles x active
    threads`` measures how much work is on the GPU at once. If the GPU is the
    limit, the throughput in particles/s depends on this product only, and not
    on how it is split between event size and threads: the curves of the
    different event sizes lie on the same line and stop growing when the GPU
    is full (it then serializes the kernels of the events), and the time per
    event over the one with a single thread grows like the number of threads.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of the runs of one backend.
    layers : int, optional
        Detector; default the one with the most layers.

    Returns
    -------
    pandas.DataFrame
        For every run of the detector: particles, threads_used, in_flight
        (particles x threads), particles_per_s and time_ratio (time per
        event over the one with the fewest threads); sorted by particles and
        threads.
    """
    if table.empty:
        return pd.DataFrame()
    layers = int(table["layers"].max()) if layers is None else layers
    t = table[table["layers"] == layers].sort_values(["particles", "threads_used"]).copy()
    t["in_flight"] = t["particles"] * t["threads_used"]
    t["particles_per_s"] = t["events_per_s"] * t["particles"]
    t["time_ratio"] = t["t_event_ms"] / t.groupby("particles")["t_event_ms"].transform("first")
    return t[["layers", "particles", "threads_used", "in_flight", "particles_per_s",
              "time_ratio"]].reset_index(drop=True)


# --- comparison of the backends ------------------------------------------------------------

def ratio_map(table, best, numerator, denominator):
    """Ratios of two backends on every detector and particle count.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of all the runs.
    best : pandas.DataFrame
        From `best_throughput`.
    numerator, denominator : str
        Backends.

    Returns
    -------
    pandas.DataFrame
        layers, particles, latency_gain (time per event of the denominator
        over the one of the numerator, with the fewest threads, only for the
        `STEPS` from the spacepoints to the tracks, shared by the backends) and
        throughput_gain (best throughput of the numerator over the one of
        the denominator); above 1 the numerator is faster.
    """
    keys = ["layers", "particles"]
    single = fewest_threads(table)
    t_num = single[single["backend"] == numerator].set_index(keys)["t_reco_ms"]
    t_den = single[single["backend"] == denominator].set_index(keys)["t_reco_ms"]
    r_num = best[best["backend"] == numerator].set_index(keys)["best_events_per_s"]
    r_den = best[best["backend"] == denominator].set_index(keys)["best_events_per_s"]
    out = pd.DataFrame({"latency_gain": t_den / t_num, "throughput_gain": r_num / r_den})
    return out.dropna(how="all").reset_index()
