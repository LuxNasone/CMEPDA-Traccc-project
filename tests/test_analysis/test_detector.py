"""Tests of the description of the detectors from their hits (detector.py)."""

import numpy as np
import pandas as pd
import pytest

import detector
import layout
from synthetic import RADII, write_detector


def test_read_hits(tmp_path):
    """The hits of the events asked for, with event, r and phi."""
    write_detector(tmp_path, n_events=3, n_particles=2)
    hits = detector.read_hits(tmp_path, [0, 2, 7])
    assert sorted(hits["event"].unique()) == [0, 2]
    assert hits["r"].to_numpy() == pytest.approx(np.hypot(hits["tx"], hits["ty"]))
    assert hits["phi"].to_numpy() == pytest.approx(np.arctan2(hits["ty"], hits["tx"]))
    with pytest.raises(FileNotFoundError):
        detector.read_hits(tmp_path, [9])


def test_find_barrel_layers(tmp_path):
    write_detector(tmp_path, n_events=20, n_particles=10)
    hits = detector.read_hits(tmp_path, range(20))
    layers, radii = detector.find_barrel_layers(hits, min_hits=2)
    assert len(layers) == len(RADII)
    assert radii == pytest.approx(RADII, abs=2.0)
    # Every module of a layer belongs to that layer of the synthetic detector
    for index, modules in layers.items():
        assert {gid // 1_000_000 - 1 for gid in modules} == {index}


def test_find_barrel_layers_without_barrel():
    """Endcap-like modules: spread in r, not in z."""
    hits = pd.DataFrame({"geometry_id": [1] * 4, "tz": [500.0] * 4,
                         "r": [40.0, 60.0, 80.0, 100.0]})
    assert detector.find_barrel_layers(hits) == ({}, [])


def test_particle_pt(tmp_path):
    write_detector(tmp_path, n_events=1, n_particles=3)
    pt = detector.particle_pt(tmp_path, 0)
    assert list(pt.index) == [0, 1, 2] and ((pt > 0.5) & (pt < 5)).all()


def test_describe(tmp_path):
    write_detector(tmp_path / "layers_3" / "run_10", n_events=25, n_particles=10)
    det = layout.find_detectors(str(tmp_path / "layers_*"), "run_10")[0]
    row, hits, radii = detector.describe(det, n_events=20)
    assert row["layers"] == 3 and row["run"] == "run_10"
    assert row["barrel_layers_found"] == 3 and len(radii) == 3
    assert row["hits_per_particle"] == 3
    assert hits["event"].nunique() == 20
