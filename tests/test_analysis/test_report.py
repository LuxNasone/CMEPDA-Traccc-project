"""Tests of the cache, of the physics study against the layers and of the report.

The end-to-end tests build a small report from synthetic data (two detectors,
two backends, the test event of ``test_reconstruction_performance.py``) and
check that a second build recomputes nothing and that touching the files of
one run makes only that run be analysed again.
"""

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve()
for candidate in (HERE.parents[2] / "src" / "analysis", HERE.parents[1]):
    if (candidate / "report.py").is_file():
        sys.path.insert(0, str(candidate))
        break
sys.path.insert(0, str(HERE.parent))

# pylint: disable=wrong-import-position
import cache as ch  # noqa: E402
import reconstruction_layers as rl  # noqa: E402
import reconstruction_performance as rp  # noqa: E402
import report  # noqa: E402
from test_reconstruction_performance import ARGS, write_event  # noqa: E402


# --- cache --------------------------------------------------------------------------------

def test_digest_ignores_the_order_of_the_keys():
    """Two dicts with the same content have the same hash."""
    assert ch.digest({"a": 1, "b": [1, 2]}) == ch.digest({"b": [1, 2], "a": 1})
    assert ch.digest({"a": 1}) != ch.digest({"a": 2})


def test_fingerprint_follows_the_files(tmp_path):
    """A new, removed or rewritten file changes the fingerprint; others do not."""
    (tmp_path / "event1.csv").write_text("x\n1\n")
    first = ch.fingerprint(tmp_path, "event*.csv")
    (tmp_path / "other.txt").write_text("not matched")
    assert ch.fingerprint(tmp_path, "event*.csv") == first
    (tmp_path / "event2.csv").write_text("x\n2\n")
    second = ch.fingerprint(tmp_path, "event*.csv")
    assert second != first
    stat = (tmp_path / "event1.csv").stat()
    os.utime(tmp_path / "event1.csv", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert ch.fingerprint(tmp_path, "event*.csv") != second


def test_fingerprint_of_a_missing_folder(tmp_path):
    """A missing folder is an empty list of files, not an error."""
    assert ch.fingerprint(tmp_path / "nowhere") == ch.digest([])


def test_cache_computes_once_per_key(tmp_path):
    """The value is computed on the first call and on a change of key only."""
    calls = []
    store = ch.Cache(tmp_path)

    def compute():
        calls.append(1)
        return {"value": len(calls)}

    assert store.get("a/b", "k1", compute) == {"value": 1}
    assert store.get("a/b", "k1", compute) == {"value": 1}
    assert store.get("a/b", "k2", compute) == {"value": 2}
    assert len(calls) == 2
    assert store.is_fresh("a/b", "k2") and not store.is_fresh("a/b", "k1")


def test_disabled_cache_recomputes_but_stores(tmp_path):
    """A disabled cache never answers, but what it stores can be read back."""
    ch.Cache(tmp_path).store("x", "k", 1)
    disabled = ch.Cache(tmp_path, enabled=False)
    assert disabled.load("x", "k") is None
    assert disabled.read("x", "k") == 1


def test_unpicklable_value_is_not_stored(tmp_path):
    """A value that cannot be pickled leaves no file behind."""
    store = ch.Cache(tmp_path)
    assert not store.store("f", "k", lambda: None)
    assert not store.path("f").exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_corrupted_file_is_a_miss(tmp_path):
    """A broken cache file is recomputed, not a crash."""
    store = ch.Cache(tmp_path)
    store.path("x").write_bytes(b"not a pickle")
    assert store.load("x", "k") is None
    store.path("x").write_bytes(pickle.dumps({"format": -1, "key": "k"}))
    assert store.load("x", "k") is None


# --- physics against the layers -----------------------------------------------------------

@pytest.fixture
def reduced(tmp_path):
    """The test event analysed and reduced."""
    write_event(tmp_path / "run_5", tmp_path / "tracks")
    tracks, particles = rp.analyse_event(tmp_path / "tracks", tmp_path / "run_5", 0, ARGS)
    return rl.reduce_run(tracks, particles)


def test_reduce_run_keeps_the_summary(reduced):
    """The summary of the reduced run is the one of the full analysis."""
    summary = reduced["summary"]
    assert summary["efficiency"] == pytest.approx(2 / 3)
    assert summary["fake_rate"] == pytest.approx(1 / 4)
    assert summary["matched_tracks"] == 2


def test_reduce_run_tables(reduced):
    """Only the reconstructable particles and compact types are kept."""
    tables = reduced["tables"]
    assert len(tables["particles"]) == 3
    assert tables["particles"]["reconstructable"].all()
    assert len(tables["residuals"]) == 2
    assert tables["residuals"].dtypes.eq(np.float32).all()
    assert sorted(tables["tracks"]["category"]) == ["duplicate", "fake", "matched", "matched"]


def test_width_error():
    """width / sqrt(2 (n - 1)), NaN below two tracks."""
    errors = rl.width_error([0.1, 0.1], [51, 1])
    assert errors[0] == pytest.approx(0.01)
    assert np.isnan(errors[1])


def physics_summary():
    """Summaries of two backends on two detectors and two multiplicities."""
    rows = []
    for backend, eff, res in (("gpu", 0.99, 0.02), ("hough", 0.95, 0.04)):
        for layers in (4, 6):
            for particles in (10, 100):
                rows.append({"backend": backend, "layers": layers, "particles": particles,
                             "efficiency": eff, "fake_rate": 0.01, "duplicate_rate": 0.1,
                             "res_pt_rel": res, "res_phi_mrad": 0.2})
    return pd.DataFrame(rows)


def test_backend_differences():
    """Differences of the rates and ratio of the resolutions, on every grid point."""
    diff = rl.backend_differences(physics_summary(), "gpu", "hough")
    assert len(diff) == 4
    assert diff["efficiency_diff"].tolist() == pytest.approx([0.04] * 4)
    assert diff["fake_rate_diff"].tolist() == pytest.approx([0.0] * 4)
    assert diff["res_pt_ratio"].tolist() == pytest.approx([0.5] * 4)


def test_cost_table_uses_the_fewest_threads():
    """Time per event of the fewest threads, best throughput over the threads."""
    rows = []
    for backend in ("gpu", "hough"):
        for threads, t, rate in ((1, 10.0, 100.0), (4, 30.0, 300.0)):
            rows.append({"backend": backend, "layers": 4, "particles": 10, "threads": threads,
                         "t_reco_ms": t, "events_per_s": rate})
    costs = rl.cost_table(pd.DataFrame(rows), physics_summary())
    assert len(costs) == 2                      # 6 layers and 100 particles: no timing
    assert costs["t_reco_ms"].tolist() == [10.0, 10.0]
    assert costs["best_events_per_s"].tolist() == [300.0, 300.0]


# --- the report ---------------------------------------------------------------------------

@pytest.mark.parametrize("path, particles", [
    ("data/GPU/layers_4/reco_traccc/threads_1/run_500/tracks", 500),
    ("data/simulation/layers_4/run_5", 5),
    ("data/simulation/layers_4/myrun_5", None),
])
def test_particles_of(path, particles):
    """The multiplicity comes from a folder called exactly run_<N>."""
    assert report.particles_of(path) == particles


def test_reference_particles_takes_the_closest(tmp_path):
    """The configured multiplicity, or the closest in log scale."""
    path = tmp_path / "r.conf"
    path.write_text("[report]\n[reconstruction]\nreference_particles = 90\n")
    config = report.read_config(path)
    assert report.reference_particles(config, "reconstruction", [10, 100, 1000]) == 100
    assert report.reference_particles(config, "reconstruction", []) is None


def write_performance(path, n_events=20):
    """Performance file of a run, as written by the reconstruction."""
    path.parent.mkdir(parents=True, exist_ok=True)
    events = np.arange(n_events)
    pd.DataFrame({"event": events, "thread": 0, "n_spacepoints": 50,
                  "t_read_ms": 0.5, "t_seeding_ms": 1.0, "t_finding_ms": 2.0,
                  "t_fitting_ms": 1.0, "t_start_ms": 10.0 * events,
                  "t_end_ms": 10.0 * events + 8.0}).to_csv(path, index=False)


def make_project(root):
    """Synthetic data of two detectors and two backends, and their configuration."""
    for layers in (4, 6):
        truth = root / "data" / "simulation" / f"layers_{layers}" / "run_5"
        for backend, folder, perf in (("GPU", "reco_traccc", "logs/gpu_performance.csv"),
                                      ("Hough", "reco_hough", "hough/performance.csv")):
            run = root / "data" / backend / f"layers_{layers}" / folder / "threads_1" / "run_5"
            tracks = run / ("tracks" if backend == "GPU" else "hough")
            write_event(truth, tracks)
            write_performance(run / perf)
    config = root / "report.conf"
    config.write_text(f"""
[report]
title = Test report
output = {root}/out/report.pdf
cache = {root}/out/cache
sections = timing, reconstruction, comparison
backends = gpu, hough

[timing]
gpu = {root}/data/GPU/layers_*/reco_traccc
hough = {root}/data/Hough/layers_*/reco_hough

[reconstruction]
gpu = {root}/data/GPU/layers_*/reco_traccc/threads_1/run_*/tracks
hough = {root}/data/Hough/layers_*/reco_hough/threads_1/run_*/hough
truth = {root}/data/simulation/layers_{{layers}}/run_{{particles}}
reference_particles = 5

[comparison]
reference_particles = 5
""")
    return config


def build(config):
    """Build the report and return its record."""
    report.main(["-c", str(config), "-j", "1"])
    return __import__("json").loads((config.parent / "out" / "report.json").read_text())


def test_report_is_built_and_then_reused(tmp_path):
    """First build: everything analysed; second build: nothing redone."""
    config = make_project(tmp_path)
    first = build(config)
    assert len(first["runs_analysed_again"]) == 4
    assert (tmp_path / "out" / "report.pdf").stat().st_size > 0
    summary = pd.read_csv(tmp_path / "out" / "report_tables" / "reconstruction_summary.csv")
    assert summary["efficiency"].tolist() == pytest.approx([2 / 3] * 4, abs=1e-3)

    second = build(config)
    assert second["runs_analysed_again"] == []
    assert all(s["status"] == "cached" for s in second["sections"].values())
    assert {s: v["pages"] for s, v in second["sections"].items()} == \
        {s: v["pages"] for s, v in first["sections"].items()}


def test_report_redoes_only_what_changed(tmp_path):
    """Rewriting the tracks of one run reanalyses that run only."""
    config = make_project(tmp_path)
    build(config)
    changed = (tmp_path / "data" / "Hough" / "layers_6" / "reco_hough" / "threads_1" / "run_5"
               / "hough" / "event000000000-tracks.csv")
    stat = changed.stat()
    os.utime(changed, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    record = build(config)
    assert record["runs_analysed_again"] == ["reco/hough_layers6_run5"]
    assert record["sections"]["timing"]["status"] == "cached"
    assert record["sections"]["reconstruction"]["status"].startswith("rebuilt")


def test_report_rejects_unknown_sections(tmp_path):
    """A typo in the list of sections is an error, not an empty report."""
    path = tmp_path / "r.conf"
    path.write_text("[report]\nsections = timing, timming\n")
    with pytest.raises(SystemExit):
        report.main(["-c", str(path), "--status"])
