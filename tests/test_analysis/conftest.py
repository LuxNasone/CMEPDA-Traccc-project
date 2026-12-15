"""Fixtures shared by the tests of the analysis."""

import matplotlib
import pytest
from matplotlib import pyplot as plt

import matching
from plots.style import apply_style
from synthetic import write_event

matplotlib.use("Agg")
apply_style()


@pytest.fixture(autouse=True)
def close_figures():
    """Close the figures of every test."""
    yield
    plt.close("all")


@pytest.fixture
def cuts():
    """Options of the matching of the tests."""
    return matching.Cuts(tolerance_mm=0.25, min_fraction=0.5, min_pt=0.6, min_hits=3)


@pytest.fixture
def event_folders(tmp_path):
    """Folders of the truth and of the tracks of the test event of `synthetic`."""
    truth, tracks = tmp_path / "layers_4" / "run_5", tmp_path / "reco" / "run_5" / "tracks"
    write_event(truth, tracks)
    return truth, tracks


@pytest.fixture
def event(event_folders, cuts):
    """The test event analysed: (tracks, particles)."""
    truth, tracks = event_folders
    return matching.analyse_event(tracks, truth, 0, cuts)


@pytest.fixture
def result(event_folders, cuts):
    """The test event analysed and reduced (`matching.analyse`)."""
    truth, tracks = event_folders
    return matching.analyse(tracks, truth, cuts)
