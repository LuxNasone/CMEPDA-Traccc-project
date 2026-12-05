"""Final report: all the plots of the analysis in one PDF, rebuilt incrementally.

The report is made of *sections*, listed in a configuration file
(``src/analysis/report.conf`` by default):

``detector``
    the simulation: a table of the geometry of the detectors (one per number
    of barrel layers), then one simulated event and the hit density of the
    detectors of ``[detector] layers``;
``timing``
    the timing study against the number of layers
    (``timing_performance.py --by-layers``);
``reconstruction``
    the physics performance against the number of layers
    (``reconstruction_layers.py``): every backend after its table, then the
    pages that compare them;
``comparison``
    timing and physics together: a summary table.

Nothing is recomputed if it did not change. Two levels of cache, in the folder
``cache`` of the configuration:

1. *data*: the analysis of every reconstructed run (matching of the tracks to
   the truth, the slow part) and the summary of every timing series. An item
   is recomputed only if its input files (paths, sizes, modification times),
   the options of the analysis or the code that computes it changed;
2. *sections*: the figures and tables of every section, rebuilt only if one
   of their data items, the options of the section or the plotting code
   changed.

So after reconstructing again, say, the GPU runs with 6 layers, only those
runs are analysed again, and only the sections that use them are redrawn;
the PDF is then assembled from all the sections, with a title page and a
table of contents.

Usage::

    python src/analysis/report.py                      # build or update
    python src/analysis/report.py --status             # what would be redone
    python src/analysis/report.py -j 8                 # 8 processes for the events
    python src/analysis/report.py --rebuild            # redraw every section
    python src/analysis/report.py --reanalyse          # also redo every analysis
"""

import argparse
import configparser
import functools
import glob
import json
import logging
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import event_display as display
import reconstruction_layers as rl
import reconstruction_performance as rp
import timing_performance as timing
from cache import Cache, digest, fingerprint, source_hash

LOGGER = logging.getLogger("report")

## Default configuration file, next to this script
DEFAULT_CONFIG = Path(__file__).with_name("report.conf")

## Title of every section, in the default order
SECTION_TITLES = {
    "detector": "Simulation",
    "timing": "Timing against the number of layers",
    "reconstruction": "Physics performance against the number of layers",
    "comparison": "Timing and physics performance together",
}


# --- configuration ----------------------------------------------------------------------

def read_config(path):
    """Read the configuration file.

    Parameters
    ----------
    path : str or pathlib.Path

    Returns
    -------
    configparser.ConfigParser

    Raises
    ------
    SystemExit
        If the file does not exist or has no ``[report]`` section.
    """
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"Configuration file not found: {path}")
    config = configparser.ConfigParser(inline_comment_prefixes=("#", ";"),
                                       interpolation=None)
    config.read(path)
    if not config.has_section("report"):
        raise SystemExit(f"{path}: no [report] section")
    return config


def get_list(config, section, option, fallback=""):
    """Comma separated list of a configuration option.

    Parameters
    ----------
    config : configparser.ConfigParser
    section, option : str
    fallback : str, optional

    Returns
    -------
    list of str
        The non-empty items, stripped.
    """
    text = config.get(section, option, fallback=fallback)
    return [item.strip() for item in text.split(",") if item.strip()]


def section_options(config, section):
    """Options of a section, as a plain dict (part of the cache keys).

    Parameters
    ----------
    config : configparser.ConfigParser
    section : str

    Returns
    -------
    dict
    """
    return dict(config.items(section)) if config.has_section(section) else {}


def particles_of(path):
    """Particles per event of a run, from a ``run_<N>`` folder in its path.

    Parameters
    ----------
    path : str or pathlib.Path

    Returns
    -------
    int or None

    Examples
    --------
    >>> particles_of("data/GPU/layers_4/reco_traccc/threads_1/run_500/tracks")
    500
    """
    for part in reversed(Path(path).parts):
        match = re.fullmatch(r"run_(\d+)", part)
        if match:
            return int(match.group(1))
    return None


def files_fingerprint(paths):
    """Hash of a list of files: paths, sizes and modification times.

    Parameters
    ----------
    paths : iterable of pathlib.Path

    Returns
    -------
    str
    """
    entries = []
    for path in sorted(map(Path, paths)):
        stat = path.stat()
        entries.append((str(path), stat.st_size, stat.st_mtime_ns))
    return digest(entries)


# --- data: timing series ----------------------------------------------------------------

@dataclass
class TimingSeries:
    """One timing series: a backend, a detector and a number of threads."""

    backend: str
    layers: int
    folder: Path
    key: str = ""

    @property
    def name(self):
        """Name of the item in the cache."""
        return f"timing/{self.backend}_layers{self.layers}_{self.folder.name}"


## Code the summary of a timing series depends on
TIMING_CODE = (timing.summarize, timing.drop_warmup, timing.thread_usage, timing.run_name,
               timing.run_number, timing.load_series)


def plan_timing(config):
    """Timing series of the configuration, with their cache keys.

    Every option of ``[timing]`` named as a backend is a glob pattern of the
    folders of its detectors (``layers_<N>``), each with one subfolder per
    number of threads.

    Parameters
    ----------
    config : configparser.ConfigParser

    Returns
    -------
    list of TimingSeries
    """
    code = source_hash(*TIMING_CODE)
    series = []
    for backend in get_list(config, "report", "backends"):
        pattern = config.get("timing", backend, fallback="")
        folders = sorted(glob.glob(pattern)) if pattern else []
        if not folders:
            LOGGER.warning("timing: no folder matches %s = %s", backend, pattern)
            continue
        for folder in timing.expand_folders(folders, backend):
            layers = timing.layers_of(folder)
            if layers is None:
                LOGGER.warning("timing: no layers_<N> in %s, skipped", folder)
                continue
            files = timing.performance_files(folder, backend)
            s = TimingSeries(backend, layers, Path(folder))
            s.key = digest(code, files_fingerprint(files))
            series.append(s)
    return series


def load_timing(series, cache):
    """Summaries of the timing series, from the cache or read again.

    Parameters
    ----------
    series : list of TimingSeries
    cache : Cache

    Returns
    -------
    pandas.DataFrame
        One row per run and series, with backend, layers and threads.
    """
    tables = []
    for s in series:
        table = cache.get(s.name, s.key, lambda s=s: timing.load_series(s.folder, s.backend))
        tables.append(table.assign(layers=s.layers))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


# --- data: reconstructed runs -----------------------------------------------------------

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
        """Name of the item in the cache (the summary has ``_summary`` appended)."""
        return f"reco/{self.backend}_layers{self.layers}_run{self.particles}"


def analysis_options(config):
    """Options of the matching, from ``[reconstruction]``.

    Parameters
    ----------
    config : configparser.ConfigParser

    Returns
    -------
    dict
    """
    return {"tolerance_mm": config.getfloat("reconstruction", "tolerance_mm", fallback=0.25),
            "min_fraction": config.getfloat("reconstruction", "min_fraction", fallback=0.5),
            "min_pt": config.getfloat("reconstruction", "min_pt", fallback=0.6),
            "min_hits": config.getint("reconstruction", "min_hits", fallback=3)}


@functools.lru_cache(maxsize=None)
def truth_fingerprint(folder):
    """Fingerprint of the truth files of a simulated run, computed once per folder.

    The same simulated run is the truth of every backend; only the files
    read by the matching enter (not the cells).

    Parameters
    ----------
    folder : pathlib.Path

    Returns
    -------
    str
    """
    return digest([fingerprint(folder, f"event*-{kind}.csv")
                   for kind in ("measurements", "measurement-simhit-map", "hits",
                                "particles_initial")])


def plan_reco(config):
    """Reconstructed runs of the configuration, with their cache keys.

    Every option of ``[reconstruction]`` named as a backend is a glob pattern
    of the folders of the tracks; ``truth`` is the pattern of the simulated
    run of every one of them, with ``{layers}`` and ``{particles}``.

    Parameters
    ----------
    config : configparser.ConfigParser

    Returns
    -------
    list of RecoRun
    """
    code = source_hash(*rl.ANALYSIS_CODE)
    options = analysis_options(config)
    truth_pattern = config.get("reconstruction", "truth", fallback="")
    runs = []
    for backend in get_list(config, "report", "backends"):
        pattern = config.get("reconstruction", backend, fallback="")
        folders = sorted(glob.glob(pattern)) if pattern else []
        if not folders:
            LOGGER.warning("reconstruction: no folder matches %s = %s", backend, pattern)
        for folder in map(Path, folders):
            layers, particles = timing.layers_of(folder), particles_of(folder)
            if layers is None or particles is None:
                LOGGER.warning("reconstruction: no layers_<N> or run_<N> in %s, skipped", folder)
                continue
            truth = Path(truth_pattern.format(layers=layers, particles=particles))
            if not truth.is_dir():
                LOGGER.warning("reconstruction: no truth %s for %s, skipped", truth, folder)
                continue
            run = RecoRun(backend, layers, particles, folder, truth)
            run.key = digest(code, options, fingerprint(folder, "event*.csv"),
                             truth_fingerprint(truth))
            runs.append(run)
    return runs


def analyse_run(run, config, cache, jobs):
    """Analysis of one run, from the cache or done again (and stored).

    Parameters
    ----------
    run : RecoRun
    config : configparser.ConfigParser
    cache : Cache
    jobs : int

    Returns
    -------
    dict
        ``summary`` and ``tables`` (see `reconstruction_layers.reduce_run`).
    """
    result = cache.load(run.name, run.key)
    if result is None:
        LOGGER.info("Analysing %s %d layers %d particles (%s)", run.backend, run.layers,
                    run.particles, run.tracks)
        result = rl.analyse(run.tracks, run.truth, analysis_options(config), jobs)
        cache.store(run.name, run.key, result)
        cache.store(f"{run.name}_summary", run.key, result["summary"])
    return result


def reco_summary(run, config, cache, jobs):
    """Summary of one run: only the small summary is read if it is cached.

    Parameters
    ----------
    run : RecoRun
    config : configparser.ConfigParser
    cache : Cache
    jobs : int

    Returns
    -------
    dict
    """
    summary = cache.load(f"{run.name}_summary", run.key)
    if summary is None:
        summary = analyse_run(run, config, cache, jobs)["summary"]
    return summary


def summary_table(runs, config, cache, jobs):
    """Summaries of all the runs, one row each.

    Parameters
    ----------
    runs : list of RecoRun
    config : configparser.ConfigParser
    cache : Cache
    jobs : int

    Returns
    -------
    pandas.DataFrame
    """
    rows = [{"backend": r.backend, "layers": r.layers, "particles": r.particles,
             **reco_summary(r, config, cache, jobs)} for r in runs]
    return pd.DataFrame(rows)


def reference_particles(config, section, available):
    """Particle multiplicity of the detail pages and tables of a section.

    Parameters
    ----------
    config : configparser.ConfigParser
    section : str
    available : iterable of int
        Multiplicities of the runs.

    Returns
    -------
    int or None
        The configured one if available, otherwise the closest one.
    """
    available = sorted(set(available))
    if not available:
        return None
    wanted = config.getint(section, "reference_particles", fallback=available[0])
    return min(available, key=lambda p: (abs(np.log(p / wanted)), p))


# --- sections ---------------------------------------------------------------------------

@dataclass
class Section:
    """A section of the report: its figures and tables, and how fresh they are."""

    name: str
    key: str
    builder: object
    figures: list = field(default_factory=list)
    tables: dict = field(default_factory=dict)
    pages: int = 0
    status: str = ""


def detector_folders(config):
    """Simulation folders of the detector section, one per detector.

    Parameters
    ----------
    config : configparser.ConfigParser

    Returns
    -------
    list of (int, pathlib.Path)
        (layers, folder of the run drawn), in order of layers; all the
        detectors, also those not drawn (see `drawn_layers`).
    """
    pattern = config.get("detector", "simulation", fallback="")
    run = config.get("detector", "run", fallback="run_10")
    found = []
    for folder in sorted(glob.glob(pattern)) if pattern else []:
        layers = timing.layers_of(folder)
        if layers is not None and (Path(folder) / run).is_dir():
            found.append((layers, Path(folder) / run))
    return sorted(found)


def drawn_layers(config):
    """Detectors whose event and hit density are drawn.

    Parameters
    ----------
    config : configparser.ConfigParser

    Returns
    -------
    set of int or None
        From ``[detector] layers``; ``None`` (all) if it is empty.
    """
    layers = get_list(config, "detector", "layers")
    return {int(n) for n in layers} if layers else None


def build_detector(config):
    """Figures of the detector section.

    Parameters
    ----------
    config : configparser.ConfigParser

    Returns
    -------
    (list, dict)
        Figures and tables.
    """
    event = config.getint("detector", "event", fallback=0)
    n_maps = config.getint("detector", "map_events", fallback=20)
    drawn = drawn_layers(config)
    columns = ["particle_id", "geometry_id", "tx", "ty", "tz"]
    figs, rows = [], []
    for layers, folder in detector_folders(config):
        events = display.available_events(folder)
        if event not in events:
            LOGGER.warning("detector: no event %d in %s", event, folder)
            continue
        hits = display.add_cylindrical(display.read_many(folder, events[:n_maps], "hits",
                                                         columns))
        layer_map, radii = display.find_barrel_layers(hits)
        one = hits[hits["event"] == event]
        pt = display.particle_pt(pd.read_csv(display.event_file(folder, event,
                                                                "particles_initial")))
        per_particle = hits.groupby(["event", "particle_id"]).size()
        rows.append({"layers": layers, "run": folder.name, "barrel_layers_found": len(layer_map),
                     "radii_mm": " ".join(f"{r:.0f}" for r in radii),
                     "modules_with_hits": hits["geometry_id"].nunique(),
                     "hits_per_particle": per_particle.median()})
        if drawn is not None and layers not in drawn:
            continue
        first = len(figs)
        dense = folder.parent / config.get("detector", "density_run", fallback=folder.name)
        dense_events = display.available_events(dense)[:n_maps] if dense.is_dir() else []
        dense_hits = (display.add_cylindrical(display.read_many(dense, dense_events, "hits",
                                                                columns))
                      if dense_events else None)
        # Every view: the event, then the hit density below it
        for view in ("xy", "rz"):
            figs.append(display.draw_event(one, pt, radii, view))
            if dense_hits is not None:
                figs.append(display.draw_hit_density(dense_hits, view, len(dense_events)))
        for fig in figs[first:]:
            fig.suptitle(f"Detector with {layers} barrel layers", fontsize=11)
            fig.tight_layout()
    table = pd.DataFrame(rows)
    if not table.empty:
        cells = [[f"{r['layers']}", r["run"], f"{r['barrel_layers_found']}", r["radii_mm"],
                  f"{r['modules_with_hits']}", f"{r['hits_per_particle']:.0f}"]
                 for _, r in table.iterrows()]
        figs.insert(0, rl.draw_table(
            ["Detector\n(layers)", "Run drawn", "Barrel layers\nfound in the hits",
             "Barrel radii [mm]", "Modules\nwith hits", "Hits per particle\n(median)"],
            cells, "Detectors", f"Measured on the hits of the first {n_maps} events of the "
            "run drawn; hit density from the run of [detector] density_run.", col_width=2.0))
    return figs, {"detectors": table}


def detector_inputs(config):
    """Fingerprint of the files read by the detector section.

    Parameters
    ----------
    config : configparser.ConfigParser

    Returns
    -------
    list of str
    """
    dense = config.get("detector", "density_run", fallback="")
    keys = []
    for _, folder in detector_folders(config):
        keys.append(fingerprint(folder, "event*-hits.csv")
                    + fingerprint(folder, "*particles_initial.csv"))
        if dense:
            keys.append(fingerprint(folder.parent / dense, "event*-hits.csv"))
    return keys


def build_timing(config, cache):
    """Figures of the timing section.

    Parameters
    ----------
    config : configparser.ConfigParser
    cache : Cache

    Returns
    -------
    (list, dict)
    """
    table = load_timing(plan_timing(config), cache)
    if table.empty:
        return [], {}
    cores = config.get("timing", "cores", fallback="").strip()
    figs, extra = timing.layer_pages(table, int(cores) if cores else None)
    return figs, {"runs": table, **extra}


def build_reconstruction(config, cache, runs, jobs):
    """Figures of the physics section.

    Parameters
    ----------
    config : configparser.ConfigParser
    cache : Cache
    runs : list of RecoRun
    jobs : int

    Returns
    -------
    (list, dict)
    """
    if not runs:
        return [], {}
    summary = summary_table(runs, config, cache, jobs)
    reference = reference_particles(config, "reconstruction", summary["particles"])
    backends = list(dict.fromkeys(summary["backend"]))
    figs = []
    # Every backend after its own table, then the pages that compare them
    for backend in backends:
        figs.append(rl.plot_layer_table(summary, reference, backend))
        figs.append(rl.plot_rates_layers(summary, backend))
        selected = sorted((r for r in runs if r.backend == backend and r.particles == reference),
                          key=lambda r: r.layers)
        detail = [(r.layers, analyse_run(r, config, cache, jobs)) for r in selected]
        figs += rl.detail_pages(detail, backend, reference)
        del detail
    figs += [rl.plot_resolution_layers(summary), rl.plot_quality_layers(summary)]
    tables = {"summary": summary}
    for other in backends[1:]:
        diff = rl.backend_differences(summary, backends[0], other)
        tables[f"diff_{backends[0]}_{other}"] = diff
        figs.append(rl.plot_backend_differences(diff, backends[0], other))
    return figs, tables


def build_comparison(config, cache, runs, jobs):
    """Figures of the section with timing and physics together.

    Parameters
    ----------
    config : configparser.ConfigParser
    cache : Cache
    runs : list of RecoRun
    jobs : int

    Returns
    -------
    (list, dict)
    """
    time_table = load_timing(plan_timing(config), cache)
    if time_table.empty or not runs:
        return [], {}
    costs = rl.cost_table(time_table, summary_table(runs, config, cache, jobs))
    reference = reference_particles(config, "comparison", costs["particles"])
    return [rl.plot_cost_table(costs, reference)], {"costs": costs}


def plan_sections(config, cache, jobs):
    """Sections of the report, with their keys, in the order of the configuration.

    The key of a section hashes its options, the plotting code it uses, the
    version of matplotlib (the figures are cached as pickles) and the keys
    of its data.

    Parameters
    ----------
    config : configparser.ConfigParser
    cache : Cache
    jobs : int

    Returns
    -------
    list of Section
    """
    names = get_list(config, "report", "sections", ",".join(SECTION_TITLES))
    unknown = [n for n in names if n not in SECTION_TITLES]
    if unknown:
        raise SystemExit(f"Unknown sections {unknown}: choose among {list(SECTION_TITLES)}")
    base = [matplotlib.__version__, get_list(config, "report", "backends")]
    # Common plotting helpers: a change in them redraws every section
    common_code = source_hash(rl.draw_table, rl.fmt)
    needs_timing = {"timing", "comparison"} & set(names)
    needs_reco = {"reconstruction", "comparison"} & set(names)
    timing_series = plan_timing(config) if needs_timing else []
    reco_runs = plan_reco(config) if needs_reco else []
    timing_keys = [(s.name, s.key) for s in timing_series]
    reco_keys = [(r.name, r.key) for r in reco_runs]

    sections = []
    for name in names:
        if name == "detector":
            key = digest(base, section_options(config, "detector"), detector_inputs(config),
                         source_hash(display, build_detector), common_code)
            builder = lambda: build_detector(config)  # noqa: E731
        elif name == "timing":
            key = digest(base, section_options(config, "timing"), timing_keys,
                         source_hash(timing, build_timing))
            builder = lambda: build_timing(config, cache)  # noqa: E731
        elif name == "reconstruction":
            key = digest(base, section_options(config, "reconstruction"), reco_keys,
                         source_hash(rl, rp, build_reconstruction, reference_particles))
            builder = lambda: build_reconstruction(config, cache, reco_runs, jobs)  # noqa: E731
        else:
            key = digest(base, section_options(config, "comparison"), timing_keys, reco_keys,
                         source_hash(rl.cost_table, rl.plot_cost_table,
                                     build_comparison, reference_particles), common_code)
            builder = lambda: build_comparison(config, cache, reco_runs, jobs)  # noqa: E731
        sections.append(Section(name, key, builder))
    return sections, timing_series, reco_runs


def build_section(section, cache):
    """Make sure the figures of a section are up to date.

    A fresh section is only checked, not loaded; a stale one is built and
    stored. If its figures cannot be pickled they are kept in memory.

    Parameters
    ----------
    section : Section
    cache : Cache
    """
    name = f"sections/{section.name}"
    if cache.is_fresh(name, section.key):
        section.status = "cached"
        stored = cache.load(f"{name}_info", section.key)
        section.pages = stored["pages"] if stored else 0
        if stored:
            return
    start = time.time()
    LOGGER.info("Building section %s", section.name)
    figs, tables = section.builder()
    figs = [f for f in figs if f is not None]
    section.pages = len(figs)
    section.status = f"rebuilt in {time.time() - start:.0f} s"
    if cache.store(name, section.key, {"figures": figs, "tables": tables}):
        cache.store(f"{name}_info", section.key, {"pages": len(figs)})
        for fig in figs:
            plt.close(fig)
    else:
        section.figures, section.tables = figs, tables


def section_content(section, cache):
    """Figures and tables of a built section.

    Parameters
    ----------
    section : Section
    cache : Cache

    Returns
    -------
    (list, dict)
    """
    if section.figures:
        return section.figures, section.tables
    stored = cache.read(f"sections/{section.name}", section.key)
    if stored is None:
        raise RuntimeError(f"section {section.name} is neither in memory nor in the cache")
    return stored["figures"], stored["tables"]


# --- the PDF ----------------------------------------------------------------------------

def git_version():
    """Commit of the repository, with ``+`` if there are local changes.

    Returns
    -------
    str
        ``unknown`` outside a git repository.
    """
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("+" if dirty else "")


def title_page(config, config_path, sections):
    """Title page with the table of contents.

    Parameters
    ----------
    config : configparser.ConfigParser
    config_path : pathlib.Path
    sections : list of Section
        With the number of pages of each.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig = plt.figure(figsize=(8.27, 11.69))   # A4
    title = config.get("report", "title", fallback="Report")
    fig.text(0.5, 0.88, title, ha="center", va="top", fontsize=17, weight="bold", wrap=True)
    fig.text(0.5, 0.80, f"{datetime.now():%Y-%m-%d %H:%M}   ·   commit {git_version()}   ·   "
             f"configuration {config_path}", ha="center", fontsize=8, color="0.35")
    fig.text(0.12, 0.72, "Contents", fontsize=13, weight="bold")
    y, page = 0.68, 2
    for number, section in enumerate(sections, start=1):
        fig.text(0.12, y, f"{number}.  {SECTION_TITLES[section.name]}", fontsize=11)
        fig.text(0.88, y, f"{page}" if section.pages else "(empty)", ha="right", fontsize=11)
        y -= 0.035
        page += section.pages
    backends = ", ".join(get_list(config, "report", "backends"))
    fig.text(0.12, y - 0.04, f"Backends compared: {backends}.  Every page carries its section "
             "and page number at the bottom.", fontsize=8, color="0.35")
    return fig


def stamp(fig, text):
    """Write the footer of a page.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    text : str
    """
    fig.text(0.995, 0.002, text, ha="right", va="bottom", fontsize=7, color="0.5")


def write_report(output, config, config_path, sections, cache):
    """Assemble the PDF and write the tables of every section.

    Parameters
    ----------
    output : pathlib.Path
        PDF file.
    config : configparser.ConfigParser
    config_path : pathlib.Path
    sections : list of Section
    cache : Cache

    Returns
    -------
    int
        Number of pages.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    tables_dir = output.with_name(f"{output.stem}_tables")
    tables_dir.mkdir(exist_ok=True)
    total = 1 + sum(s.pages for s in sections)
    page = 1
    tmp = output.with_suffix(".tmp.pdf")
    with PdfPages(tmp) as pdf:
        info = pdf.infodict()
        info["Title"] = config.get("report", "title", fallback="Report")
        fig = title_page(config, config_path, sections)
        pdf.savefig(fig)
        plt.close(fig)
        for number, section in enumerate(sections, start=1):
            figs, tables = section_content(section, cache)
            for fig in figs:
                page += 1
                stamp(fig, f"{number}. {SECTION_TITLES[section.name]}   ·   page {page}/{total}")
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
            for name, table in tables.items():
                if isinstance(table, pd.DataFrame) and not table.empty:
                    table.to_csv(tables_dir / f"{section.name}_{name}.csv", index=False,
                                 float_format="%.5g")
            section.figures, section.tables = [], {}
    tmp.replace(output)
    return page


def print_status(sections, timing_series, reco_runs, cache):
    """Tell what is fresh and what would be recomputed, without doing it.

    Parameters
    ----------
    sections : list of Section
    timing_series : list of TimingSeries
    reco_runs : list of RecoRun
    cache : Cache
    """
    stale_runs = [r for r in reco_runs if not cache.is_fresh(f"{r.name}_summary", r.key)]
    stale_series = [s for s in timing_series if not cache.is_fresh(s.name, s.key)]
    print(f"Reconstructed runs: {len(reco_runs)}, to analyse: {len(stale_runs)}")
    for r in stale_runs:
        print(f"  {r.backend:6s} {r.layers} layers {r.particles:6d} particles  {r.tracks}")
    print(f"Timing series: {len(timing_series)}, to read: {len(stale_series)}")
    for s in stale_series:
        print(f"  {s.backend:6s} {s.layers} layers  {s.folder}")
    print("Sections:")
    for s in sections:
        fresh = cache.is_fresh(f"sections/{s.name}", s.key)
        print(f"  {s.name:15s} {'up to date' if fresh else 'to rebuild'}")


def parse_args(argv=None):
    """Command line options.

    Parameters
    ----------
    argv : list of str, optional

    Returns
    -------
    argparse.Namespace
    """
    parser = argparse.ArgumentParser(
        description="Builds or updates the final report: one PDF with all the plots, "
                    "recomputing only the sections whose inputs or code changed.")
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG,
                        help=f"configuration file (default: {DEFAULT_CONFIG.name} next to "
                             "this script)")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="output PDF (default: [report] output of the configuration)")
    parser.add_argument("-j", "--jobs", type=int, default=4,
                        help="processes used to analyse the events of a run (default 4)")
    parser.add_argument("--status", action="store_true",
                        help="only tell what is up to date and what would be recomputed")
    parser.add_argument("--rebuild", action="store_true",
                        help="redraw every section (the analyses stay cached)")
    parser.add_argument("--reanalyse", action="store_true",
                        help="redo every analysis and redraw every section")
    parser.add_argument("-v", "--verbose", action="store_true", help="more messages")
    return parser.parse_args(argv)


def main(argv=None):
    """Command line entry point.

    Parameters
    ----------
    argv : list of str, optional
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    matplotlib.use("Agg")
    # The figures of a section stay open until it is stored
    plt.rcParams["figure.max_open_warning"] = 0
    config = read_config(args.config)
    output = args.output or Path(config.get("report", "output", fallback="results/report.pdf"))
    root = Path(config.get("report", "cache", fallback="results/cache"))
    data_cache = Cache(root, enabled=not args.reanalyse)
    section_cache = Cache(root, enabled=not (args.rebuild or args.reanalyse))

    sections, timing_series, reco_runs = plan_sections(config, data_cache, args.jobs)
    if args.status:
        print_status(sections, timing_series, reco_runs, section_cache)
        return
    for section in sections:
        build_section(section, section_cache)
    pages = write_report(output, config, args.config, sections, section_cache)

    for section in sections:
        LOGGER.info("  %-15s %3d pages, %s", section.name, section.pages, section.status)
    # A miss of the full analysis (not of its summary) means it was redone
    analysed = sorted({n for n in data_cache.misses
                       if n.startswith("reco/") and not n.endswith("_summary")})
    LOGGER.info("Runs analysed again: %d; report: %s (%d pages)", len(analysed), output, pages)
    record = {"command": " ".join(sys.argv), "config": str(args.config),
              "config_content": {s: dict(config.items(s)) for s in config.sections()},
              "commit": git_version(), "date": datetime.now().isoformat(timespec="seconds"),
              "sections": {s.name: {"pages": s.pages, "status": s.status} for s in sections},
              "runs_analysed_again": analysed}
    output.with_suffix(".json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
