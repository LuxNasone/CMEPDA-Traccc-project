"""Timing of the reconstructions: time per event, throughput, use of the threads.

Every run writes one performance file, with one row per event: its sizes
(cells, measurements, spacepoints, seeds, tracks), the time of every step and
when it started and ended on which thread. `load_series` reduces the files
of a timing series (one backend, detector and number of threads) to one row
per run (`summarize`); the report caches it. The other functions combine
these rows into what the pages draw: best throughput over the threads, key
results, occupancy of the GPU, ratios of two backends. Nothing here draws.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

from layout import particles_of
from stats import median_error

## Steps of the reconstruction timed as such: column -> name
STEPS = {
    "t_seeding_ms": "Seeding",
    "t_params_ms": "Track params",
    "t_finding_ms": "Track finding",
    "t_fitting_ms": "Track fitting",
    "t_hough_ms": "Hough transform",
}

## Steps of the breakdown of the time, in the order of the chain: column -> name
BREAKDOWN_STEPS = {
    "t_h2d_ms": "H2D copy",
    "t_clusterization_ms": "Clusterization",
    "t_spacepoints_ms": "Spacepoint formation",
    **STEPS,
    "t_d2h_ms": "D2H copy",
}

## Sizes of an event, in the order of the chain: the first one that every series
## has is the x axis of the time and throughput, the others are extra axes
SIZE_VARIABLES = {
    "n_measurements": "Measurements",
    "n_spacepoints": "Spacepoints",
    "n_seeds": "Seeds",
    "n_found_tracks": "Found tracks",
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
        and error of the median of the reconstruction time, median of every
        step, throughput, threads used and their busy fraction.

    Raises
    ------
    ValueError
        If no event is left after removing the warm-up.
    """
    data = drop_warmup(pd.read_csv(path))
    if data.empty:
        raise ValueError(f"{path}: no events left after removing the warm-up")
    t_reco = data[[c for c in STEPS if c in data.columns]].sum(axis=1)
    row = {
        "run": f"run_{particles_of(path)}",
        "particles": particles_of(path),
        "events": len(data),
        "t_reco_ms": t_reco.median(),
        "t_reco_lo_ms": t_reco.quantile(0.16),
        "t_reco_hi_ms": t_reco.quantile(0.84),
        "t_read_ms": data["t_read_ms"].median() if "t_read_ms" in data else np.nan,
    }
    row["t_reco_err_ms"] = float(median_error(0.5 * (row["t_reco_hi_ms"] - row["t_reco_lo_ms"]),
                                              row["events"]))
    for column in [*SIZE_VARIABLES, *BREAKDOWN_STEPS]:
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


# --- against the event size ----------------------------------------------------------------

def size_axis(series):
    """Size drawn on the x axis: the first of the chain that every series has.

    Parameters
    ----------
    series : dict
        Label -> summary of the runs.

    Returns
    -------
    str
        A column of `SIZE_VARIABLES`; the spacepoints if no other is common.
    """
    for column in SIZE_VARIABLES:
        if all(column in s and s[column].notna().any() for s in series.values()):
            return column
    return "n_spacepoints"


def size_mappings(series, x):
    """Relation between the size on the x axis and the other sizes of an event.

    The same events give the same sizes whatever the number of threads, so
    the first series that has them is used.

    Parameters
    ----------
    series : dict
        Label -> summary of the runs.
    x : str
        Column of the x axis.

    Returns
    -------
    dict
        Column -> (x values, values), both increasing and > 0, in the order
        of `SIZE_VARIABLES`.
    """
    mappings = {}
    for column in (c for c in SIZE_VARIABLES if c != x):
        for s in series.values():
            if column not in s or x not in s:
                continue
            good = s[(s[x] > 0) & (s[column] > 0)].sort_values(x)
            if len(good) < 2:
                continue
            xp = good[x].to_numpy(dtype=float)
            values = good[column].to_numpy(dtype=float)
            if np.all(np.diff(xp) > 0) and np.all(np.diff(values) > 0):
                mappings[column] = (xp, values)
                break
    return mappings


def speedup(run, reference):
    """How many times a run is processed faster than the reference.

    Ratio of the throughputs, which counts the events processed in parallel
    too, or of the times per event if there is no throughput.

    Parameters
    ----------
    run, reference : pandas.Series
        Summaries of the same run.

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
    """Main numbers of the study against the event size, one row per series.

    Parameters
    ----------
    series : dict
        Label -> summary of the runs (sorted by spacepoints).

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
        reference = references.setdefault(s["backend"].iloc[0], large)
        rows.append({
            "series": label,
            "particles_min": s["particles"].min(),
            "particles_max": s["particles"].max(),
            "events": int(s["events"].median()),
            "t_small_ms": small["t_reco_ms"],
            "t_large_ms": large["t_reco_ms"],
            "best_events_per_s": (s["events_per_s"].max()
                                  if "events_per_s" in s and s["events_per_s"].notna().any()
                                  else np.nan),
            "speedup": speedup(large, reference) if large["run"] == reference["run"] else np.nan,
            "thread_usage": large.get("thread_usage", np.nan),
        })
    return pd.DataFrame(rows)


# --- against the number of layers ----------------------------------------------------------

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


def layer_summary(table, best):
    """Key numbers of every detector of one backend.

    Parameters
    ----------
    table : pandas.DataFrame
        Summaries of the runs of one backend.
    best : pandas.DataFrame
        `best_throughput` of the same backend.

    Returns
    -------
    pandas.DataFrame
        layers, particles_min, particles_max, time per event of the smallest
        and largest run with the fewest threads, and of the largest run the
        best throughput, its threads and its speed-up over the fewest.
    """
    rows = []
    for layers, g in table.groupby("layers"):
        single = g[g["threads"] == g["threads"].min()].sort_values("particles")
        b = best[best["layers"] == layers]
        largest = b.loc[b["particles"].idxmax()] if not b.empty else {}
        rows.append({"layers": layers, "particles_min": single["particles"].min(),
                     "particles_max": single["particles"].max(),
                     "t_small_ms": single["t_reco_ms"].iloc[0],
                     "t_large_ms": single["t_reco_ms"].iloc[-1],
                     "best_events_per_s": largest.get("best_events_per_s", np.nan),
                     "best_threads": largest.get("best_threads", np.nan),
                     "speedup": largest.get("speedup", np.nan)})
    return pd.DataFrame(rows)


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
    t["time_ratio"] = t["t_reco_ms"] / t.groupby("particles")["t_reco_ms"].transform("first")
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
        over the one of the numerator, with the fewest threads) and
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


def cost_table(table, summary):
    """Time per event, throughput and physics performance of every run.

    Parameters
    ----------
    table : pandas.DataFrame
        Timing summaries of all the runs.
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
    best = (table.dropna(subset=["events_per_s"]).groupby(keys)["events_per_s"].max()
            .rename("best_events_per_s"))
    time = fewest_threads(table).set_index(keys)[["t_reco_ms"]].join(best)
    physics = summary.set_index(keys)[["efficiency", "fake_rate", "duplicate_rate",
                                       "res_pt_rel", "res_phi_mrad"]]
    return time.join(physics, how="inner").reset_index()
