"""Tests of the layout of the files (layout.py)."""

from pathlib import Path

import pytest

import layout
from synthetic import write_detector, write_event, write_series


def test_event_file_and_events_in(tmp_path):
    """Nine digits; only the files of the kind asked for count."""
    assert layout.event_file(tmp_path, 3, "hits") == tmp_path / "event000000003-hits.csv"
    write_detector(tmp_path, n_events=3)
    (tmp_path / "event000000007-hits-old.csv").write_text("x\n")
    (tmp_path / "notes.csv").write_text("x\n")
    assert layout.events_in(tmp_path, "hits") == [0, 1, 2]
    assert layout.events_in(tmp_path, "tracks") == []
    assert layout.events_in(tmp_path / "missing", "hits") == []


@pytest.mark.parametrize("path, layers, particles, threads", [
    ("data/gpu/layers_6/reco_traccc/threads_4/run_500/tracks", 6, 500, 4),
    ("data/simulation/layers_10/run_5", 10, 5, None),
    ("results/old_layers_6/myrun_5/threads_x", None, None, None),
])
def test_numbers_in_the_path(path, layers, particles, threads):
    """Only folders called exactly <name>_<N> count."""
    assert layout.layers_of(path) == layers
    assert layout.particles_of(Path(path)) == particles
    assert layout.threads_of(path) == threads


def test_performance_files_in_order_of_particles(tmp_path):
    """The files of one prefix only, sorted by particles, not by name."""
    write_series(tmp_path, 1, (1000, 5, 50))
    write_series(tmp_path, 1, (10,), prefix="hough")
    (tmp_path / "run_x" / "logs").mkdir(parents=True)
    (tmp_path / "run_x" / "logs" / "gpu_performance.csv").write_text("x\n")
    files = layout.performance_files(tmp_path, "gpu")
    assert [layout.particles_of(p) for p in files] == [5, 50, 1000]
    assert len(layout.performance_files(tmp_path, "hough")) == 1


def test_find_detectors(tmp_path):
    """The detectors with the run asked for, in order of layers."""
    for layers in (10, 4):
        write_detector(tmp_path / f"layers_{layers}" / "run_10", n_events=1)
    (tmp_path / "layers_6").mkdir()
    found = layout.find_detectors(str(tmp_path / "layers_*"), "run_10")
    assert [d.layers for d in found] == [4, 10]
    assert found[0].run == tmp_path / "layers_4" / "run_10"
    assert layout.find_detectors("", "run_10") == []


def test_find_timing_series(tmp_path):
    """One series per threads_<T> with files, in order of layers and threads."""
    for layers in (6, 4):
        for threads in (16, 2):
            write_series(tmp_path / f"layers_{layers}" / "reco" / f"threads_{threads}", threads,
                         (5,))
    (tmp_path / "layers_4" / "reco" / "threads_8").mkdir()       # no files
    (tmp_path / "nolayers" / "reco").mkdir(parents=True)         # no layers_<N>
    series = layout.find_timing_series("traccc", str(tmp_path / "*" / "reco"), "gpu")
    assert [(s.layers, s.threads) for s in series] == [(4, 2), (4, 16), (6, 2), (6, 16)]
    assert series[0].name == "timing/traccc_layers4_threads2"
    assert [p.name for p in series[0].files] == ["gpu_performance.csv"]
    assert layout.find_timing_series("traccc", str(tmp_path / "*" / "reco"), "hough") == []


def test_find_reco_runs(tmp_path):
    """Every folder of tracks with its truth; those without are skipped."""
    for particles in (5, 50):
        write_event(tmp_path / "sim" / "layers_4" / f"run_{particles}",
                    tmp_path / "reco" / "layers_4" / f"run_{particles}" / "tracks")
    (tmp_path / "reco" / "layers_4" / "run_7" / "tracks").mkdir(parents=True)   # no truth
    runs = layout.find_reco_runs("traccc", str(tmp_path / "reco" / "layers_*" / "run_*" / "tracks"),
                                 str(tmp_path / "sim" / "layers_{layers}" / "run_{particles}"))
    assert [(r.layers, r.particles) for r in runs] == [(4, 5), (4, 50)]
    assert runs[0].truth == tmp_path / "sim" / "layers_4" / "run_5"
    assert runs[1].name == "reco/traccc_layers4_run50"
