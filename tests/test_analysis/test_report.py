"""Tests of the report (report.py), end to end on the synthetic project of synthetic.py."""

import json
import os

import pandas as pd
import pytest

import report
from synthetic import make_project


def build(config, *options):
    """Build the report and return its record."""
    report.main(["-c", str(config), "-j", "1", *options])
    return json.loads((config.parent / "out" / "report.json").read_text())


def test_report_is_built_and_then_reused(tmp_path):
    """First build: every run analysed; second build: none, the same pages."""
    config = make_project(tmp_path)
    first = build(config)
    assert sorted(first["runs_analysed_again"]) == [
        f"reco/{b}_layers{n}_run5" for b in ("hough", "traccc") for n in (4, 6)]
    assert (tmp_path / "out" / "report.pdf").stat().st_size > 0
    # Fixed order: the simulation, every backend after the other, the comparison last
    assert list(first["sections"]) == ["detector", "reconstruction_traccc", "timing_traccc",
                                       "reconstruction_hough", "timing_hough", "comparison"]
    assert all(pages > 0 for pages in first["sections"].values())
    tables = tmp_path / "out" / "report_tables"
    summary = pd.read_csv(tables / "reconstruction_traccc_summary.csv")
    assert summary["efficiency"].tolist() == pytest.approx([2 / 3] * 2, abs=1e-3)
    assert (tables / "comparison_timing_ratio_traccc_hough.csv").is_file()

    second = build(config)
    assert second["runs_analysed_again"] == []
    assert second["sections"] == first["sections"]


def test_report_redoes_only_what_changed(tmp_path):
    """Rewriting the tracks of one run analyses that run only."""
    config = make_project(tmp_path, sections="reconstruction")
    build(config)
    changed = (tmp_path / "data" / "hough" / "layers_6" / "reco_hough" / "threads_1" / "run_5"
               / "hough" / "event000000000-tracks.csv")
    stat = changed.stat()
    os.utime(changed, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert build(config)["runs_analysed_again"] == ["reco/hough_layers6_run5"]
    # A change of the options analyses every run again
    config.write_text(config.read_text().replace("min_fraction = 0.5", "min_fraction = 0.6"))
    assert len(build(config)["runs_analysed_again"]) == 4


def test_reanalyse_and_sections_from_the_command_line(tmp_path):
    config = make_project(tmp_path)
    build(config, "--sections", "reconstruction")
    record = build(config, "--sections", "timing", "reconstruction", "--reanalyse")
    assert len(record["runs_analysed_again"]) == 4
    assert list(record["sections"]) == ["reconstruction_traccc", "timing_traccc",
                                        "reconstruction_hough", "timing_hough"]


def test_status_tells_what_would_be_done(tmp_path, capsys):
    config = make_project(tmp_path)
    report.main(["-c", str(config), "--status"])
    out = capsys.readouterr().out
    assert "Reconstructed runs: 4, to analyse: 4" in out
    assert "Timing series: 8, to read: 8" in out
    assert not (tmp_path / "out" / "report.pdf").exists()
    # Only the items of the sections asked for
    report.main(["-c", str(config), "--status", "-s", "timing"])
    out = capsys.readouterr().out
    assert "to analyse: 0" in out and "to read: 8" in out


def test_report_rejects_unknown_sections(tmp_path):
    """A typo in the list of sections is an error, not an empty report."""
    path = tmp_path / "r.conf"
    path.write_text("[report]\nsections = timing, timming\n")
    with pytest.raises(SystemExit, match="timming"):
        report.main(["-c", str(path)])


def test_configuration_errors(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        report.read_config(tmp_path / "missing.conf")
    (tmp_path / "r.conf").write_text("[other]\n")
    with pytest.raises(SystemExit, match="no \\[report\\]"):
        report.read_config(tmp_path / "r.conf")


def test_reference_particles_takes_the_closest(tmp_path):
    """The configured multiplicity, or the closest in log scale."""
    path = tmp_path / "r.conf"
    path.write_text("[report]\n[reconstruction]\nreference_particles = 90\n")
    config = report.read_config(path)
    assert report.reference_particles(config, "reconstruction", [10, 100, 1000]) == 100
    assert report.reference_particles(config, "reconstruction", []) is None


def test_cuts_of_the_configuration(tmp_path):
    path = tmp_path / "r.conf"
    path.write_text("[report]\n[reconstruction]\ntolerance_mm = 0.05\nmin_hits = 4\n")
    cuts = report.cuts_of(report.read_config(path))
    assert (cuts.tolerance_mm, cuts.min_fraction, cuts.min_hits) == (0.05, 0.5, 4)
