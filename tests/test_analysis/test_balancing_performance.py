"""Unit tests of balancing_performance.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve()
for candidate in (HERE.parents[2] / "src" / "analysis", HERE.parents[1]):
    if (candidate / "balancing_performance.py").is_file():
        sys.path.insert(0, str(candidate))
        break

# pylint: disable=wrong-import-position
import balancing_performance as bp  # noqa: E402


def events(rows):
    """DataFrame of events from (thread, start, end, cells) tuples."""
    data = pd.DataFrame(rows, columns=["thread", "t_start_ms", "t_end_ms", "n_cells"])
    data["event"] = np.arange(len(data))
    return data


def test_in_flight_load():
    """The load is the sum of the cells of the events running at each time."""
    data = events([(0, 0.0, 10.0, 5), (1, 5.0, 15.0, 3)])
    times, load = bp.in_flight_load(data)
    assert times.tolist() == [0.0, 5.0, 10.0, 15.0]
    assert load.tolist() == [5.0, 8.0, 3.0, 0.0]
    _, count = bp.in_flight_load(data, column=None)
    assert count.tolist() == [1.0, 2.0, 1.0, 0.0]


def test_load_spread_of_a_constant_load():
    """A load that never changes has no spread."""
    mean, spread = bp.load_spread(np.array([0.0, 10.0, 20.0]), np.array([4.0, 4.0, 0.0]))
    assert mean == pytest.approx(4.0)
    assert spread == pytest.approx(0.0)


def test_run_metrics():
    """Total time, throughput, busy fraction and idle tail of a small run."""
    data = events([(0, 0.0, 1000.0, 5), (1, 0.0, 500.0, 5), (1, 500.0, 2000.0, 5)])
    m = bp.run_metrics(data)
    assert m["total_s"] == pytest.approx(2.0)
    assert m["events_per_s"] == pytest.approx(1.5)
    assert m["tail_s"] == pytest.approx(1.0)
    assert m["thread_usage"] == pytest.approx(3000.0 / (2 * 2000.0))


def test_compare_averages_repetitions_and_computes_gain():
    """Repeated labels are averaged; the gain refers to the first label."""
    slow = events([(0, 0.0, 2000.0, 5)])
    fast = events([(0, 0.0, 1000.0, 5)])
    faster = events([(0, 0.0, 800.0, 5)])
    table = bp.compare([("input", slow), ("balanced", fast), ("balanced", faster)])
    assert table["label"].tolist() == ["input", "balanced"]
    assert table.loc[1, "repetitions"] == 2
    assert table.loc[1, "total_s"] == pytest.approx(0.9)
    assert table.loc[1, "gain"] == pytest.approx(2.0 / 0.9)
    assert np.isnan(table.loc[0, "total_s_std"])


def test_correlations_recover_a_power_law():
    """y = 3 cells^1.5 gives exponent 1.5 and Spearman 1."""
    cells = np.geomspace(100, 100000, 50)
    data = pd.DataFrame({"n_cells": cells, "n_seeds": 3 * cells ** 1.5})
    corr = bp.correlations(data).set_index("column")
    assert corr.loc["n_seeds", "exponent"] == pytest.approx(1.5)
    assert corr.loc["n_seeds", "spearman"] == pytest.approx(1.0)
    assert "n_spacepoints" not in corr.index


def test_read_run_without_order_columns(tmp_path):
    """Files written before --order get order=input and the start order."""
    path = tmp_path / "gpu_performance.csv"
    pd.DataFrame({"event": [0, 1], "thread": [0, 0], "t_start_ms": [5.0, 1.0],
                  "t_end_ms": [6.0, 4.0], "n_cells": [3, 4], "t_wall_ms": [1.0, 3.0],
                  "t_read_ms": [0.5, 0.5]}).to_csv(path, index=False)
    data = bp.read_run(path)
    assert data["order"].tolist() == ["input", "input"]
    assert data["queue_pos"].tolist() == [1, 0]
    assert data["t_reco_ms"].tolist() == pytest.approx([0.5, 2.5])


def test_performance_files(tmp_path):
    """Folders are searched for performance files; missing paths stop."""
    (tmp_path / "a" / "logs").mkdir(parents=True)
    (tmp_path / "a" / "logs" / "gpu_performance.csv").write_text("x\n")
    (tmp_path / "a" / "logs" / "gpu_reco.log").write_text("x\n")
    assert [p.name for p in bp.performance_files([str(tmp_path)])] == ["gpu_performance.csv"]
    with pytest.raises(SystemExit):
        bp.performance_files([str(tmp_path / "missing")])


def test_group_metrics():
    """Duration, throughput and barrier wait of every group."""
    data = events([(0, 0.0, 1000.0, 90), (1, 0.0, 600.0, 80),
                   (0, 1000.0, 1500.0, 10), (1, 1000.0, 1200.0, 5)])
    data["group"] = [0, 0, 1, 1]
    table = bp.group_metrics(data).set_index("group")
    assert table.loc[0, "duration_s"] == pytest.approx(1.0)
    assert table.loc[0, "barrier_s"] == pytest.approx(0.4)
    assert table.loc[1, "events_per_s"] == pytest.approx(4.0)
    assert (table.loc[1, "cells_min"], table.loc[1, "cells_max"]) == (5, 10)


def test_group_metrics_without_groups():
    """A run without groups (or with one group) has no group table."""
    data = events([(0, 0.0, 1.0, 5)])
    assert bp.group_metrics(data).empty
    data["group"] = 0
    assert bp.group_metrics(data).empty