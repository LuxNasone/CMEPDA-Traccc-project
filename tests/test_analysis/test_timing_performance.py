"""Unit tests of the study against the number of layers (timing_performance.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve()
for candidate in (HERE.parents[2] / "src" / "analysis", HERE.parents[1]):
    if (candidate / "timing_performance.py").is_file():
        sys.path.insert(0, str(candidate))
        break

# pylint: disable=wrong-import-position
import timing_performance as perf  # noqa: E402


@pytest.mark.parametrize("path, layers", [
    ("results/layers_6/reco_traccc/threads_4", 6),
    ("results/layers_10/reco_hough", 10),
    ("results/reco_traccc/threads_4", None),
    ("results/old_layers_6/threads_4", None),
])
def test_layers_of(path, layers):
    """The layers come from a folder called exactly layers_<N>."""
    assert perf.layers_of(path) == layers


def test_median_error():
    """1.2533 sigma / sqrt(n), sigma = half of the 16-84% band."""
    row = pd.Series({"t_reco_lo_ms": 8.0, "t_reco_hi_ms": 12.0, "events": 100})
    assert perf.median_error(row) == pytest.approx(1.2533 * 2.0 / 10.0)


def summaries():
    """Summaries of two backends, two detectors, two multiplicities, two thread counts."""
    rows = []
    for backend, scale in (("gpu", 1.0), ("hough", 4.0)):
        for layers in (4, 6):
            for particles in (10, 100):
                for threads, rate in ((1, 10.0), (8, 50.0)):
                    t = scale * (5.0 + layers + 0.1 * particles)
                    rows.append({"backend": backend, "layers": layers, "particles": particles,
                                 "threads": threads, "t_reco_ms": t, "t_reco_lo_ms": t - 1,
                                 "t_reco_hi_ms": t + 1, "events": 100,
                                 "events_per_s": rate / scale})
    return pd.DataFrame(rows)


def test_best_throughput():
    """The best throughput, its threads and the speed-up over one thread."""
    best = perf.best_throughput(summaries())
    row = best[(best["backend"] == "gpu") & (best["layers"] == 4)
               & (best["particles"] == 10)].iloc[0]
    assert row["best_events_per_s"] == pytest.approx(50.0)
    assert row["best_threads"] == 8
    assert row["speedup"] == pytest.approx(5.0)


def test_ratio_map():
    """The GPU is 4 times faster in time per event and in throughput."""
    table = summaries()
    ratios = perf.ratio_map(table, perf.best_throughput(table), "gpu", "hough")
    assert len(ratios) == 4
    assert ratios["latency_gain"].tolist() == pytest.approx([4.0] * 4)
    assert ratios["throughput_gain"].tolist() == pytest.approx([4.0] * 4)


def test_plot_layers_size_panels():
    """Three panels with the seeds (traccc), two without them (Hough)."""
    table = summaries().assign(n_spacepoints=lambda d: 9.0 * d["particles"] * d["layers"],
                               n_seeds=lambda d: d["particles"] ** 1.3)
    assert len(perf.plot_layers_size(table, "gpu").axes) == 3
    assert len(perf.plot_layers_size(table.drop(columns="n_seeds"), "hough").axes) == 2


def test_plot_layers_chain_panels():
    """One panel per stage of the chain; no page without the cells (Hough)."""
    table = summaries().assign(n_cells=lambda d: 30.0 * d["particles"] * d["layers"],
                               n_measurements=lambda d: 10.0 * d["particles"] * d["layers"],
                               n_spacepoints=lambda d: 9.0 * d["particles"] * d["layers"],
                               n_seeds=lambda d: d["particles"] ** 1.3,
                               n_found_tracks=lambda d: 0.9 * d["particles"])
    assert len(perf.plot_layers_chain(table, "gpu").axes) == 4
    assert perf.plot_layers_chain(table.drop(columns="n_cells"), "hough") is None