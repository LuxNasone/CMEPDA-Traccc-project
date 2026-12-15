"""Final report: all the plots of the analysis in one PDF.

The only program of the analysis. The configuration file
(``src/analysis/report.conf`` by default) says where the data are and which
sections are drawn; they come in this order, the middle two once for every
backend of ``[report] backends``:

``detector`` -> *Simulation*
    a table of the geometry of the detectors (one per number of barrel
    layers), then one simulated event and the hit density of the detectors
    of ``[detector] layers``;
``reconstruction`` -> *<Backend>: reconstruction performance*
    table of the detectors, rates against the particles, distributions of
    the reference multiplicity (efficiency, residuals, track length,
    resolutions, chi2, pulls);
``timing`` -> *<Backend>: timing performance*
    the study against the event size of the detectors of ``[timing]
    thread_layers`` (key results, time and throughput, time per step), then
    the study against the number of layers;
``comparison`` -> *<Backend> and <Backend> comparison*
    resolutions and purity of every backend together, maps of the ratios of
    their timing and of the differences of their physics on layers x
    particles, and a summary table of timing and physics.

The work is done in three stages, each in its own modules:

1. `layout` finds the inputs;
2. `matching` (the slow part: the matching of the tracks to the truth) and
   `timing.load_series` reduce every run to a summary and a few tables,
   cached in the folder ``[report] cache``: an item is recomputed only if
   its input files (paths, sizes, modification times), the options of the
   analysis or the code of these modules changed;
3. `physics` and `timing` turn them into the quantities of the plots, which
   `plots` draws; this takes seconds and is redone at every run.

Usage::

    python src/analysis/report.py                      # build or update
    python src/analysis/report.py --status             # what would be recomputed
    python src/analysis/report.py -j 8                 # 8 processes for the events
    python src/analysis/report.py --sections timing    # only some sections
    python src/analysis/report.py --reanalyse          # redo every analysis
"""

import argparse
import configparser
import functools
import json
import logging
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import detector
import layout
import matching
import physics
import stats
import timing
from cache import Cache, digest, fingerprint, source_hash
from plots import comparison as comparison_pages
from plots import detector as detector_pages
from plots import reconstruction as reconstruction_pages
from plots import timing as timing_pages
from plots.style import apply_style, display_name, retitle

LOGGER = logging.getLogger("report")

## Default configuration file, next to this script
DEFAULT_CONFIG = Path(__file__).with_name("report.conf")

## Kinds of section, in the order of the PDF
SECTION_KINDS = ("detector", "reconstruction", "timing", "comparison")

## Code whose results are cached: a change in it recomputes them
TIMING_CODE = (timing, stats)
MATCHING_CODE = (matching, stats)


# --- configuration -------------------------------------------------------------------------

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
    config = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), interpolation=None)
    config.read(path)
    if not config.has_section("report"):
        raise SystemExit(f"{path}: no [report] section")
    return config


def get_list(config, section, option, fallback=""):
    """Comma separated list of a configuration option, without empty items."""
    text = config.get(section, option, fallback=fallback)
    return [item.strip() for item in text.split(",") if item.strip()]


def cuts_of(config):
    """Options of the matching, from ``[reconstruction]``.

    Returns
    -------
    matching.Cuts
    """
    return matching.Cuts(
        tolerance_mm=config.getfloat("reconstruction", "tolerance_mm", fallback=0.25),
        min_fraction=config.getfloat("reconstruction", "min_fraction", fallback=0.5),
        min_pt=config.getfloat("reconstruction", "min_pt", fallback=0.6),
        min_hits=config.getint("reconstruction", "min_hits", fallback=3))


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


# --- data: the cached stage ----------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def truth_fingerprint(folder):
    """Fingerprint of the truth files of a simulated run, computed once per folder.

    The same simulated run is the truth of every backend; only the files
    read by the matching enter (not the cells).
    """
    return digest([fingerprint(folder, f"event*-{kind}.csv")
                   for kind in ("measurements", "measurement-simhit-map", "hits",
                                "particles_initial")])


def files_fingerprint(paths):
    """Hash of a list of files: paths, sizes and modification times."""
    entries = []
    for path in sorted(map(Path, paths)):
        stat = path.stat()
        entries.append((str(path), stat.st_size, stat.st_mtime_ns))
    return digest(entries)


class Data:
    """The summaries of the timing series and of the reconstructed runs.

    The inputs are found when first needed, and every item is taken from the
    cache or computed and stored.

    Parameters
    ----------
    config : configparser.ConfigParser
    cache : Cache
    jobs : int
        Processes for the events of a run.
    """

    def __init__(self, config, cache, jobs=1):
        self.config, self.cache, self.jobs = config, cache, jobs
        self.backends = get_list(config, "report", "backends")
        self.cuts = cuts_of(config)
        ## Runs analysed in this process
        self.analysed = []

    @functools.cached_property
    def series(self):
        """All the timing series (`layout.TimingSeries`), with their cache keys."""
        code = source_hash(*TIMING_CODE)
        found = []
        for backend in self.backends:
            pattern = self.config.get("timing", backend, fallback="")
            prefix = self.config.get("timing", f"{backend}_files", fallback=backend)
            for s in layout.find_timing_series(backend, pattern, prefix):
                s.key = digest(code, files_fingerprint(s.files))
                found.append(s)
        return found

    @functools.cached_property
    def runs(self):
        """All the reconstructed runs (`layout.RecoRun`), with their cache keys."""
        code = source_hash(*MATCHING_CODE)
        truth = self.config.get("reconstruction", "truth", fallback="")
        found = []
        for backend in self.backends:
            pattern = self.config.get("reconstruction", backend, fallback="")
            for run in layout.find_reco_runs(backend, pattern, truth):
                run.key = digest(code, asdict(self.cuts), fingerprint(run.tracks, "event*.csv"),
                                 truth_fingerprint(run.truth))
                found.append(run)
        return found

    @functools.cached_property
    def _timing(self):
        tables = [self.cache.get(s.name, s.key, functools.partial(timing.load_series, s))
                  for s in self.series]
        return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()

    def timing(self, backend=None):
        """Summaries of the runs of the timing series, of one backend or all.

        Returns
        -------
        pandas.DataFrame
            One row per run and series (`timing.load_series`).
        """
        table = self._timing
        if backend is None or table.empty:
            return table
        # Without the columns of the other backends (e.g. the steps of traccc)
        return (table[table["backend"] == backend].dropna(axis=1, how="all")
                .reset_index(drop=True))

    def result(self, run):
        """Analysis of a run (`matching.analyse`), from the cache or done again.

        Parameters
        ----------
        run : layout.RecoRun

        Returns
        -------
        dict
        """
        if run.name in self.analysed:   # just stored, even with the cache disabled
            return self.cache.read(run.name, run.key)
        result = self.cache.load(run.name, run.key)
        if result is None:
            LOGGER.info("Analysing %s, %d layers, %d particles (%s)", run.backend, run.layers,
                        run.particles, run.tracks)
            result = matching.analyse(run.tracks, run.truth, self.cuts, self.jobs)
            self.cache.store(run.name, run.key, result)
            self.cache.store(f"{run.name}_summary", run.key, result["summary"])
            self.analysed.append(run.name)
        return result

    def summary(self, backend=None):
        """Summaries of the reconstructed runs, of one backend or all.

        Only the small summary of a run is read if it is cached.

        Returns
        -------
        pandas.DataFrame
            One row per run, with backend, layers and particles.
        """
        rows = []
        for run in self.runs:
            if backend not in (None, run.backend):
                continue
            summary = None
            if run.name not in self.analysed:
                summary = self.cache.load(f"{run.name}_summary", run.key)
            if summary is None:
                summary = self.result(run)["summary"]
            rows.append({"backend": run.backend, "layers": run.layers,
                         "particles": run.particles, **summary})
        return pd.DataFrame(rows)

    def stale(self):
        """Runs and series that would be computed again.

        Returns
        -------
        (list of layout.RecoRun, list of layout.TimingSeries)
        """
        return ([r for r in self.runs if not self.cache.is_fresh(f"{r.name}_summary", r.key)],
                [s for s in self.series if not self.cache.is_fresh(s.name, s.key)])


# --- sections ------------------------------------------------------------------------------

def build_detector(config):
    """Figures and tables of the detector section.

    Parameters
    ----------
    config : configparser.ConfigParser

    Returns
    -------
    (list, dict)
    """
    event = config.getint("detector", "event", fallback=0)
    n_maps = config.getint("detector", "map_events", fallback=20)
    density_run = config.get("detector", "density_run", fallback="")
    drawn = {int(n) for n in get_list(config, "detector", "layers")}
    detectors = layout.find_detectors(config.get("detector", "simulation", fallback=""),
                                      config.get("detector", "run", fallback="run_10"))
    figs, rows = [], []
    for det in detectors:
        if event not in layout.events_in(det.run, "hits"):
            LOGGER.warning("detector: no event %d in %s", event, det.run)
            continue
        row, hits, radii = detector.describe(det, n_maps)
        rows.append(row)
        if drawn and det.layers not in drawn:
            continue
        one = detector.read_hits(det.run, [event])
        pt = detector.particle_pt(det.run, event)
        dense = det.run.parent / (density_run or det.run.name)
        dense_events = layout.events_in(dense, "hits")[:n_maps]
        dense_hits = detector.read_hits(dense, dense_events) if dense_events else None
        # Every view: the event, then the hit density below it
        for view in ("xy", "rz"):
            pages = [detector_pages.event(one, pt, radii, view)]
            if dense_hits is not None:
                pages.append(detector_pages.hit_density(dense_hits, view, len(dense_events)))
            for fig in pages:
                fig.suptitle(f"Detector with {det.layers} barrel layers")
                fig.tight_layout()
            figs += pages
    table = pd.DataFrame(rows)
    if not table.empty:
        figs.insert(0, detector_pages.detector_table(table, n_maps))
    return figs, {"detectors": table}


def build_reconstruction(config, data, backend):
    """Figures and tables of the reconstruction section of one backend."""
    summary = data.summary(backend)
    if summary.empty:
        return [], {}
    reference = reference_particles(config, "reconstruction", summary["particles"])
    selected = sorted((r for r in data.runs if r.backend == backend and r.particles == reference),
                      key=lambda r: r.layers)
    dist = physics.distributions({f"{r.layers} layers": data.result(r) for r in selected})
    figs = [reconstruction_pages.layer_table(summary, reference),
            reconstruction_pages.rates(summary),
            *reconstruction_pages.detail_pages(dist, reference)]
    return figs, {"summary": summary}


def build_timing(config, data, backend):
    """Figures and tables of the timing section of one backend."""
    table = data.timing(backend)
    if table.empty:
        return [], {}
    selected = [int(n) for n in get_list(config, "timing", "thread_layers")]
    best = timing.best_throughput(table)
    figs = (timing_pages.size_pages(table[table["layers"].isin(selected)] if selected
                                    else table, backend)
            + timing_pages.layer_pages(table, best, backend))
    return figs, {"runs": table, "best": best}


def build_comparison(config, data):
    """Figures and tables of the section that compares the backends.

    Resolutions and purity of every backend together, then for the first
    backend against each of the others the maps of the timing ratios and of
    the physics differences, and last the summary table of timing and
    physics.
    """
    first, *others = data.backends
    table = data.timing()
    summary = data.summary() if data.runs else pd.DataFrame()
    best = timing.best_throughput(table) if not table.empty else None
    figs, tables = [], {}
    if not summary.empty:
        figs += [comparison_pages.resolutions(summary), comparison_pages.purity(summary)]
    for other in others:
        if best is not None:
            ratios = timing.ratio_map(table, best, first, other)
            tables[f"timing_ratio_{first}_{other}"] = ratios
            figs.append(comparison_pages.timing_ratios(ratios, first, other))
        if not summary.empty:
            diff = physics.backend_differences(summary, first, other)
            tables[f"physics_diff_{first}_{other}"] = diff
            figs.append(comparison_pages.physics_differences(diff, first, other))
    if not summary.empty and not table.empty:
        costs = timing.cost_table(table, summary)
        figs.append(comparison_pages.cost_table(
            costs, reference_particles(config, "timing", costs["particles"])))
        tables["costs"] = costs
    return figs, tables


def plan_sections(config, data, names):
    """Sections of the report, in their order.

    Parameters
    ----------
    config : configparser.ConfigParser
    data : Data
    names : list of str
        Kinds of section drawn.

    Returns
    -------
    list of (str, str, str, callable)
        Name, title, prefix of the page titles and builder of every section.
    """
    unknown = [n for n in names if n not in SECTION_KINDS]
    if unknown:
        raise SystemExit(f"Unknown sections {unknown}: choose among {list(SECTION_KINDS)}")
    sections = []
    if "detector" in names:
        sections.append(("detector", "Simulation", "", lambda: build_detector(config)))
    for backend in data.backends:
        title = display_name(backend)
        if "reconstruction" in names:
            sections.append((f"reconstruction_{backend}", f"{title}: reconstruction performance",
                             title, functools.partial(build_reconstruction, config, data,
                                                      backend)))
        if "timing" in names:
            sections.append((f"timing_{backend}", f"{title}: timing performance", title,
                             functools.partial(build_timing, config, data, backend)))
    if "comparison" in names:
        title = " and ".join(map(display_name, data.backends))
        sections.append(("comparison", f"{title} comparison", title,
                         functools.partial(build_comparison, config, data)))
    return sections


# --- the PDF -------------------------------------------------------------------------------

def git_version():
    """Commit of the repository, with ``+`` if there are local changes (or ``unknown``)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("+" if dirty else "")


def title_page(title, contents):
    """Title page with the table of contents.

    Parameters
    ----------
    title : str
    contents : list of (str, int)
        Title and number of pages of every section.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig = plt.figure(figsize=(8.27, 11.69))   # A4
    fig.text(0.5, 0.88, title, ha="center", va="top", fontsize=17, weight="bold", wrap=True)
    fig.text(0.12, 0.72, "Contents", fontsize=13, weight="bold")
    y, page = 0.68, 2
    for number, (name, pages) in enumerate(contents, start=1):
        fig.text(0.12, y, f"{number}.  {name}", fontsize=11)
        fig.text(0.88, y, f"{page}" if pages else "(empty)", ha="right", fontsize=11)
        y -= 0.035
        page += pages
    return fig


def write_report(output, title, built):
    """Write the PDF and the tables of every section.

    Parameters
    ----------
    output : pathlib.Path
        PDF file; the tables go to the folder ``<name>_tables`` next to it.
    title : str
    built : list of (str, str, list, dict)
        Name, title, figures and tables of every section.

    Returns
    -------
    int
        Number of pages.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    tables_dir = output.with_name(f"{output.stem}_tables")
    tables_dir.mkdir(exist_ok=True)
    total = 1 + sum(len(figs) for _, _, figs, _ in built)
    tmp = output.with_suffix(".tmp.pdf")
    with PdfPages(tmp) as pdf:
        pdf.infodict()["Title"] = title
        fig = title_page(title, [(t, len(figs)) for _, t, figs, _ in built])
        pdf.savefig(fig)
        plt.close(fig)
        page = 1
        for number, (name, section_title, figs, tables) in enumerate(built, start=1):
            for fig in figs:
                page += 1
                fig.text(0.995, 0.002, f"{number}. {section_title}   ·   page {page}/{total}",
                         ha="right", va="bottom", fontsize=7, color="0.5")
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
            for table_name, table in tables.items():
                if isinstance(table, pd.DataFrame) and not table.empty:
                    table.to_csv(tables_dir / f"{name}_{table_name}.csv", index=False,
                                 float_format="%.5g")
    tmp.replace(output)
    return total


def print_status(data, names):
    """Tell what would be computed again, without doing it."""
    runs, series = data.stale() if {"reconstruction", "comparison"} & set(names) else ([], [])
    if not {"timing", "comparison"} & set(names):
        series = []
    print(f"Reconstructed runs: {len(data.runs)}, to analyse: {len(runs)}")
    for r in runs:
        print(f"  {r.backend:6s} {r.layers} layers {r.particles:6d} particles  {r.tracks}")
    print(f"Timing series: {len(data.series)}, to read: {len(series)}")
    for s in series:
        print(f"  {s.backend:6s} {s.layers} layers {s.threads:3d} threads  {s.folder}")


def parse_args(argv=None):
    """Command line options."""
    parser = argparse.ArgumentParser(
        description="Builds the final report: one PDF with all the plots, analysing again "
                    "only the runs whose inputs or code changed.")
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG,
                        help=f"configuration file (default: {DEFAULT_CONFIG.name} next to "
                             "this script)")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="output PDF (default: [report] output of the configuration)")
    parser.add_argument("-s", "--sections", nargs="+", choices=SECTION_KINDS,
                        help="sections drawn (default: [report] sections)")
    parser.add_argument("-j", "--jobs", type=int, default=4,
                        help="processes used to analyse the events of a run (default 4)")
    parser.add_argument("--status", action="store_true",
                        help="only tell what would be analysed again")
    parser.add_argument("--reanalyse", action="store_true",
                        help="analyse every run again, ignoring the cache")
    parser.add_argument("-v", "--verbose", action="store_true", help="more messages")
    return parser.parse_args(argv)


def main(argv=None):
    """Command line entry point."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    matplotlib.use("Agg")
    apply_style()
    plt.rcParams["figure.max_open_warning"] = 0   # the figures stay open until written

    config = read_config(args.config)
    output = args.output or Path(config.get("report", "output", fallback="results/report.pdf"))
    cache = Cache(config.get("report", "cache", fallback="results/cache"),
                  enabled=not args.reanalyse)
    names = args.sections or get_list(config, "report", "sections", ",".join(SECTION_KINDS))
    data = Data(config, cache, args.jobs)
    sections = plan_sections(config, data, names)
    if args.status:
        print_status(data, names)
        return

    built = []
    for name, title, prefix, builder in sections:
        LOGGER.info("Drawing %s", name)
        figs, tables = builder()
        figs = [f for f in figs if f is not None]
        for fig in figs:
            retitle(fig, prefix=prefix)
        built.append((name, title, figs, tables))
    report_title = config.get("report", "title", fallback="Report")
    pages = write_report(output, report_title, built)

    for name, _, figs, _ in built:
        LOGGER.info("  %-22s %3d pages", name, len(figs))
    LOGGER.info("Runs analysed again: %d; report: %s (%d pages)", len(data.analysed), output,
                pages)
    record = {"command": " ".join(sys.argv), "config": str(args.config),
              "config_content": {s: dict(config.items(s)) for s in config.sections()},
              "commit": git_version(), "date": datetime.now().isoformat(timespec="seconds"),
              "sections": {name: len(figs) for name, _, figs, _ in built},
              "runs_analysed_again": data.analysed}
    output.with_suffix(".json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
