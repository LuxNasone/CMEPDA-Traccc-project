"""Tests of the timing study (timing.py)."""

import numpy as np
import pandas as pd
import pytest

import layout
import timing
from synthetic import write_performance, write_series


# --- performance files ---------------------------------------------------------------------

def test_drop_warmup_removes_the_first_event_of_every_thread():
    data = pd.DataFrame({"thread": [0, 0, 1, 1], "t_start_ms": [0, 10, 1, 12]})
    assert timing.drop_warmup(data)["t_start_ms"].tolist() == [10, 12]
    # Without thread information only the first event is dropped
    assert timing.drop_warmup(pd.DataFrame({"t": [9.0, 1.0, 1.0]}))["t"].tolist() == [1.0, 1.0]


def test_thread_usage():
    """Two threads busy half of the time each give 0.5; without columns NaN."""
    data = pd.DataFrame({"thread": [0, 1], "t_start_ms": [0.0, 50.0], "t_end_ms": [50.0, 100.0]})
    assert timing.thread_usage(data) == pytest.approx(0.5)
    assert np.isnan(timing.thread_usage(pd.DataFrame({"thread": [0]})))


def test_summarize(tmp_path):
    """Medians, throughput and threads; reading in t_event and t_reco, copies only in t_event."""
    path = write_performance(tmp_path / "run_100" / "logs" / "gpu_performance.csv", 100,
                             threads=2, events=12)
    row = timing.summarize(path)
    data = timing.drop_warmup(pd.read_csv(path))
    t_reco = data[["t_read_ms", "t_seeding_ms", "t_finding_ms", "t_fitting_ms"]].sum(axis=1)
    assert row["run"] == "run_100" and row["particles"] == 100 and row["events"] == 10
    assert row["t_reco_ms"] == pytest.approx(t_reco.median())
    assert row["t_reco_lo_ms"] <= row["t_reco_ms"] <= row["t_reco_hi_ms"]
    assert row["t_reco_err_ms"] == pytest.approx(
        1.2533 * 0.5 * (row["t_reco_hi_ms"] - row["t_reco_lo_ms"]) / np.sqrt(10))
    # Clusterization (0.2 ms) and copy (0.1 ms) only in the time of the event
    assert row["t_read_ms"] == 1.0
    assert row["t_event_ms"] == pytest.approx(row["t_reco_ms"] + 0.3)
    span = data["t_end_ms"].max() - data["t_start_ms"].min()
    assert row["events_per_s"] == pytest.approx(1000 * 10 / span)
    assert row["threads_used"] == 2 and 0 < row["thread_usage"] <= 1
    assert row["n_seeds"] == 200 and row["t_h2d_ms"] == pytest.approx(0.1)


def test_summarize_hough(tmp_path):
    """The Hough transform: one step, no sizes of traccc."""
    path = write_performance(tmp_path / "run_10" / "logs" / "hough_performance.csv", 10,
                             traccc=False)
    row = timing.summarize(path)
    assert "n_seeds" not in row and row["t_reco_ms"] == pytest.approx(row["t_hough_ms"] + 1)
    assert row["t_event_ms"] == row["t_reco_ms"]


def test_summarize_only_warmup_is_an_error(tmp_path):
    path = write_performance(tmp_path / "run_1" / "logs" / "gpu_performance.csv", 1,
                             threads=2, events=2)
    with pytest.raises(ValueError, match="no events left"):
        timing.summarize(path)


def test_load_series(tmp_path):
    """One row per run, sorted by spacepoints, with backend, layers and threads."""
    write_series(tmp_path / "layers_6" / "reco" / "threads_4", 4, (1000, 10, 100))
    series = layout.find_timing_series("traccc", str(tmp_path / "layers_*" / "reco"), "gpu")[0]
    table = timing.load_series(series)
    assert table["particles"].tolist() == [10, 100, 1000]
    assert set(zip(table["backend"], table["layers"], table["threads"])) == {("traccc", 6, 4)}


def test_load_series_without_files(tmp_path):
    series = layout.TimingSeries("traccc", 6, 4, tmp_path, "gpu")
    with pytest.raises(FileNotFoundError):
        timing.load_series(series)


# --- throughput, occupancy, comparison -----------------------------------------------------

def summaries():
    """Summaries of two backends, two detectors, two multiplicities, two thread counts."""
    rows = []
    for backend, scale in (("traccc", 1.0), ("hough", 4.0)):
        for layers in (4, 6):
            for particles in (10, 100):
                for threads, rate in ((1, 10.0), (8, 50.0)):
                    rows.append({"backend": backend, "layers": layers, "particles": particles,
                                 "threads": threads, "threads_used": threads,
                                 "t_reco_ms": scale * (5.0 + layers + 0.1 * particles) * threads,
                                 "events_per_s": rate / scale})
    # The whole event takes twice the time of the shared steps
    return pd.DataFrame(rows).assign(t_event_ms=lambda t: 2 * t["t_reco_ms"])


def test_best_throughput():
    best = timing.best_throughput(summaries())
    row = best[(best["backend"] == "traccc") & (best["layers"] == 4)
               & (best["particles"] == 10)].iloc[0]
    assert row["best_events_per_s"] == pytest.approx(50.0)
    assert row["best_threads"] == 8 and row["speedup"] == pytest.approx(5.0)


def test_gpu_occupancy():
    """Particles in flight = particles x threads; time relative to the fewest threads."""
    table = summaries()
    occupancy = timing.gpu_occupancy(table[table["backend"] == "traccc"])
    assert set(occupancy["layers"]) == {6}                    # the most layers
    row = occupancy[(occupancy["particles"] == 100) & (occupancy["threads_used"] == 8)].iloc[0]
    assert row["in_flight"] == 800 and row["time_ratio"] == pytest.approx(8.0)
    assert row["particles_per_s"] == pytest.approx(5000.0)
    assert timing.gpu_occupancy(pd.DataFrame()).empty


def test_ratio_map():
    """traccc is 4 times faster in time per event and in throughput."""
    table = summaries()
    ratios = timing.ratio_map(table, timing.best_throughput(table), "traccc", "hough")
    assert len(ratios) == 4
    assert ratios["latency_gain"].tolist() == pytest.approx([4.0] * 4)
    assert ratios["throughput_gain"].tolist() == pytest.approx([4.0] * 4)
