"""Where the files of the analysis are: the only module that knows the folders.

The data follow the layout written by the simulation and by the
reconstruction scripts::

    <simulation>/layers_<L>/run_<N>/event<9 digits>-<kind>.csv
    <reco>/layers_<L>/reco_<backend>/threads_<T>/run_<N>/
        logs/<prefix>_performance.csv               (timing)
        tracks/event<9 digits>-tracks.csv           (traccc)
        hough/event<9 digits>-tracks.csv            (Hough transform)

``L`` barrel layers, ``N`` particles per event, ``T`` threads. Everything
else of the analysis receives the folders from here, as `Detector`,
`TimingSeries` and `RecoRun` objects.
"""

import glob
import logging
import re
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger(__name__)

## Name of the event files: `event000000003-<kind>.csv`
EVENT_FILE = re.compile(r"event(\d+)-(.+)\.csv")


def event_file(folder, event, kind):
    """Path of one file of an event.

    Parameters
    ----------
    folder : str or pathlib.Path
        Folder of the event files.
    event : int
        Event number.
    kind : str
        hits, measurements, tracks, ...

    Returns
    -------
    pathlib.Path

    Examples
    --------
    >>> event_file("run_10", 3, "hits").name
    'event000000003-hits.csv'
    """
    return Path(folder) / f"event{event:09d}-{kind}.csv"


def events_in(folder, kind):
    """Numbers of the events of a folder that have a file of one kind.

    Parameters
    ----------
    folder : str or pathlib.Path
    kind : str
        E.g. ``"hits"`` or ``"tracks"``.

    Returns
    -------
    list of int
        Sorted; empty if the folder does not exist.
    """
    events = []
    for path in Path(folder).glob(f"event*-{kind}.csv"):
        match = EVENT_FILE.fullmatch(path.name)
        if match and match.group(2) == kind:
            events.append(int(match.group(1)))
    return sorted(events)


def number_in_path(path, name):
    """Number of the innermost ``<name>_<N>`` folder of a path.

    Parameters
    ----------
    path : str or pathlib.Path
    name : str
        E.g. ``"layers"``, ``"run"``, ``"threads"``.

    Returns
    -------
    int or None
        ``None`` if no part of the path is called ``<name>_<N>``.

    Examples
    --------
    >>> number_in_path("data/gpu/layers_6/reco_traccc/threads_4/run_500/tracks", "run")
    500
    """
    for part in reversed(Path(path).parts):
        match = re.fullmatch(rf"{name}_(\d+)", part)
        if match:
            return int(match.group(1))
    return None


def layers_of(path):
    """Barrel layers of the detector of a path (``layers_<L>``).

    Examples
    --------
    >>> layers_of("results/layers_6/reco_traccc/threads_4")
    6
    """
    return number_in_path(path, "layers")


def particles_of(path):
    """Particles per event of the run of a path (``run_<N>``).

    Examples
    --------
    >>> particles_of("data/gpu/layers_4/reco_traccc/threads_1/run_500/tracks")
    500
    """
    return number_in_path(path, "run")


def threads_of(path):
    """Threads of the timing series of a path (``threads_<T>``).

    Examples
    --------
    >>> threads_of("data/gpu/layers_4/reco_traccc/threads_8")
    8
    """
    return number_in_path(path, "threads")


def performance_files(folder, prefix):
    """Performance files of the runs of a timing series, in order of particles.

    Parameters
    ----------
    folder : str or pathlib.Path
        Folder of the series (``threads_<T>``), with one ``run_<N>`` folder per
        run.
    prefix : str
        Prefix of the files: ``gpu`` for ``gpu_performance.csv``.

    Returns
    -------
    list of pathlib.Path
    """
    files = Path(folder).glob(f"run_*/logs/{prefix}_performance.csv")
    return sorted((p for p in files if particles_of(p) is not None), key=particles_of)


# --- the inputs of the report -------------------------------------------------------------

@dataclass
class Detector:
    """A simulated detector: its barrel layers and the run drawn."""

    layers: int
    run: Path


@dataclass
class TimingSeries:
    """The timing of one backend, detector and number of threads."""

    backend: str
    layers: int
    threads: int
    folder: Path
    prefix: str
    key: str = ""

    @property
    def name(self):
        """Name of the item in the cache."""
        return f"timing/{self.backend}_layers{self.layers}_threads{self.threads}"

    @property
    def files(self):
        """Performance files of the runs, in order of particles."""
        return performance_files(self.folder, self.prefix)


@dataclass
class RecoRun:
    """One reconstructed run: backend, detector, multiplicity and its folders."""

    backend: str
    layers: int
    particles: int
    tracks: Path
    truth: Path
    key: str = ""

    @property
    def name(self):
        """Name of the item in the cache."""
        return f"reco/{self.backend}_layers{self.layers}_run{self.particles}"


def find_detectors(pattern, run):
    """Simulated detectors: the folders of a pattern that have a given run.

    Parameters
    ----------
    pattern : str
        Glob pattern of the ``layers_<L>`` folders.
    run : str
        Name of the run, e.g. ``"run_10"``.

    Returns
    -------
    list of Detector
        In order of layers.
    """
    found = []
    for folder in sorted(glob.glob(pattern)) if pattern else []:
        layers = layers_of(folder)
        if layers is not None and (Path(folder) / run).is_dir():
            found.append(Detector(layers, Path(folder) / run))
    return sorted(found, key=lambda d: d.layers)


def find_timing_series(backend, pattern, prefix):
    """Timing series of one backend: every ``threads_<T>`` of every detector.

    Parameters
    ----------
    backend : str
    pattern : str
        Glob pattern of the ``layers_<L>/reco_<backend>`` folders.
    prefix : str
        Prefix of the performance files.

    Returns
    -------
    list of TimingSeries
        In order of detector and threads; only the folders with performance
        files.
    """
    folders = sorted(glob.glob(pattern)) if pattern else []
    if not folders:
        LOGGER.warning("timing: no folder matches %s = %s", backend, pattern)
    series = []
    for folder in map(Path, folders):
        layers = layers_of(folder)
        if layers is None:
            LOGGER.warning("timing: no layers_<N> in %s, skipped", folder)
            continue
        found = [(threads_of(d), d) for d in folder.glob("threads_*") if d.is_dir()]
        for threads, sub in sorted((t, d) for t, d in found if t is not None):
            if performance_files(sub, prefix):
                series.append(TimingSeries(backend, layers, threads, sub, prefix))
    return series


def find_reco_runs(backend, pattern, truth_pattern):
    """Reconstructed runs of one backend, with their simulated run.

    Parameters
    ----------
    backend : str
    pattern : str
        Glob pattern of the folders of the tracks.
    truth_pattern : str
        Folder of the simulated run of every one of them, with ``{layers}``
        and ``{particles}``.

    Returns
    -------
    list of RecoRun
        Those whose layers, particles and simulated run are found.
    """
    folders = sorted(glob.glob(pattern)) if pattern else []
    if not folders:
        LOGGER.warning("reconstruction: no folder matches %s = %s", backend, pattern)
    runs = []
    for folder in map(Path, folders):
        layers, particles = layers_of(folder), particles_of(folder)
        if layers is None or particles is None:
            LOGGER.warning("reconstruction: no layers_<N> or run_<N> in %s, skipped", folder)
            continue
        truth = Path(truth_pattern.format(layers=layers, particles=particles))
        if not truth.is_dir():
            LOGGER.warning("reconstruction: no truth %s for %s, skipped", truth, folder)
            continue
        runs.append(RecoRun(backend, layers, particles, folder, truth))
    return runs
