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
    """Medians, throughput and threads of a run; reading and copies not in t_reco."""
    path = write_performance(tmp_path / "run_100" / "logs" / "gpu_performance.csv", 100,
                             threads=2, events=12)
    row = timing.summarize(path)
    data = timing.drop_warmup(pd.read_csv(path))
    t_reco = data[["t_seeding_ms", "t_finding_ms", "t_fitting_ms"]].sum(axis=1)
    assert row["run"] == "run_100" and row["particles"] == 100 and row["events"] == 10
    assert row["t_reco_ms"] == pytest.approx(t_reco.median())
    assert row["t_reco_lo_ms"] <= row["t_reco_ms"] <= row["t_reco_hi_ms"]
    assert row["t_reco_err_ms"] == pytest.approx(
        1.2533 * 0.5 * (row["t_reco_hi_ms"] - row["t_reco_lo_ms"]) / np.sqrt(10))
    span = data["t_end_ms"].max() - data["t_start_ms"].min()
    assert row["events_per_s"] == pytest.approx(1000 * 10 / span)
    assert row["threads_used"] == 2 and 0 < row["thread_usage"] <= 1
    assert row["n_seeds"] == 200 and row["t_h2d_ms"] == pytest.approx(0.1)


def test_summarize_hough(tmp_path):
    """The Hough transform: one step, no sizes of traccc."""
    path = write_performance(tmp_path / "run_10" / "logs" / "hough_performance.csv", 10,
                             traccc=False)
    row = timing.summarize(path)
    assert "n_seeds" not in row and row["t_reco_ms"] == pytest.approx(row["t_hough_ms"])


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


# --- against the event size ----------------------------------------------------------------

def series_dict():
    """Four thread counts of one backend, two runs each, Amdahl scaling with F = 0.1."""
    out = {}
    for threads in (1, 2, 4, 8):
        rate = 10.0 / (0.1 + 0.9 / threads)
        out[f"{threads} threads"] = pd.DataFrame({
            "backend": "traccc", "run": ["run_10", "run_100"], "particles": [10, 100],
            "threads": threads, "events": 100, "events_per_s": [rate, rate / 5],
            "t_reco_ms": [1.0, 5.0], "thread_usage": 0.9, "n_spacepoints": [90, 900],
            "n_measurements": [100, 1000], "n_seeds": [20, 300]})
    return out


def test_size_axis_follows_the_chain():
    """Measurements first (traccc), spacepoints without them (Hough)."""
    series = series_dict()
    assert timing.size_axis(series) == "n_measurements"
    assert list(timing.size_mappings(series, "n_measurements")) == ["n_spacepoints", "n_seeds"]
    hough = {"a": series["1 threads"][["n_spacepoints"]]}
    assert timing.size_axis(hough) == "n_spacepoints"


def test_size_mappings_skip_non_monotonic():
    s = pd.DataFrame({"n_spacepoints": [10, 100, 1000], "n_seeds": [2, 30, 400],
                      "n_measurements": [10, 5, 1000]})
    assert list(timing.size_mappings({"a": s}, "n_spacepoints")) == ["n_seeds"]


def test_speedup_throughput_then_time():
    fast = pd.Series({"events_per_s": 40.0, "t_reco_ms": 5.0})
    slow = pd.Series({"events_per_s": 10.0, "t_reco_ms": 10.0})
    assert timing.speedup(fast, slow) == pytest.approx(4.0)
    assert timing.speedup(pd.Series({"t_reco_ms": 5.0}),
                          pd.Series({"t_reco_ms": 10.0})) == pytest.approx(2.0)
    assert np.isnan(timing.speedup(pd.Series({"t_reco_ms": 0.0}), slow.drop("events_per_s")))


def test_key_results():
    """Times of the smallest and largest run, speed-up against the first series."""
    results = timing.key_results(series_dict()).set_index("series")
    assert results.loc["1 threads", "speedup"] == pytest.approx(1.0)
    assert results.loc["8 threads", "speedup"] == pytest.approx(1 / (0.1 + 0.9 / 8))
    assert results.loc["8 threads", ["particles_min", "particles_max"]].tolist() == [10, 100]
    assert results.loc["8 threads", ["t_small_ms", "t_large_ms"]].tolist() == [1.0, 5.0]


# --- against the layers and comparison -----------------------------------------------------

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
    return pd.DataFrame(rows)


def test_best_throughput():
    best = timing.best_throughput(summaries())
    row = best[(best["backend"] == "traccc") & (best["layers"] == 4)
               & (best["particles"] == 10)].iloc[0]
    assert row["best_events_per_s"] == pytest.approx(50.0)
    assert row["best_threads"] == 8 and row["speedup"] == pytest.approx(5.0)


def test_layer_summary():
    table = summaries()
    table = table[table["backend"] == "traccc"]
    summary = timing.layer_summary(table, timing.best_throughput(table)).set_index("layers")
    assert summary.loc[4, "t_small_ms"] == pytest.approx(10.0)
    assert summary.loc[4, "t_large_ms"] == pytest.approx(19.0)
    assert summary.loc[6, "best_threads"] == 8 and summary.loc[6, "speedup"] == 5.0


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


def test_cost_table_uses_the_fewest_threads():
    physics = pd.DataFrame([{"backend": b, "layers": 4, "particles": 10, "efficiency": 0.9,
                             "fake_rate": 0.0, "duplicate_rate": 0.1, "res_pt_rel": 0.01,
                             "res_phi_mrad": 0.1} for b in ("traccc", "hough")])
    costs = timing.cost_table(summaries(), physics).set_index("backend")
    assert len(costs) == 2                   # only the runs with physics
    assert costs.loc["traccc", "t_reco_ms"] == pytest.approx(10.0)
    assert costs.loc["hough", "best_events_per_s"] == pytest.approx(12.5)
