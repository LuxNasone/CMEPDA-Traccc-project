# Analysis

All the scripts are in Python, assumed to be run in the `venv` with the `requirements.txt` installed:

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The analysis has a single program, `report.py`, which draws all the plots in one PDF:

```bash
python3 src/analysis/report.py                    # build, analysing only what changed
python3 src/analysis/report.py --status           # tell what would be analysed again
python3 src/analysis/report.py -j 8               # 8 processes for the events of a run
python3 src/analysis/report.py -s timing          # only some sections
python3 src/analysis/report.py --reanalyse        # analyse every run again
```

What goes in the report (folders, backends, sections, reference multiplicity,
matching cuts) is set in `src/analysis/report.conf`. Next to the PDF, the folder
`report_tables` holds the numbers of every section as CSV, and `report.json`
records how the report was made.

## Structure

The code is split by stage: the modules that compute never draw, and the ones
that draw never read a file.

| Module | Stage | What it does |
| --- | --- | --- |
| `layout.py` | inputs | where the files are: event files, `layers_<L>`, `run_<N>`, `threads_<T>` folders; finds the detectors, timing series and reconstructed runs of the configuration |
| `stats.py` | tools | robust width, Clopper-Pearson intervals, Gaussian fit of the core, error of the median, histograms |
| `matching.py` | slow, cached | matching of the tracks to the truth of one run; residuals, pulls, fit quality; reduces the run to a summary and compact tables |
| `timing.py` | cached + fast | summary of the performance files of a timing series; best throughput, key results, GPU occupancy, ratios of two backends |
| `physics.py` | fast | efficiency curves, histograms of residuals, pulls and chi2, resolution curves, differences of two backends |
| `detector.py` | fast | hits of the simulated detectors and their barrel layers |
| `plots/` | drawing | `style` and `primitives` (curves, histograms, maps, stacked bars, tables), then the pages of every section |
| `cache.py` | | cache of the slow stage, keyed by input files, options and code |
| `report.py` | | configuration, sections, PDF |

The fast stage returns tables of two shapes only, which the primitives draw:
*curves* (`group, x, y` and the errors) and *histograms* (`group, lo, hi, value`,
with a table of statistics per group).

The matching of the 48 runs takes a few minutes with `-j 12`; it is cached in
`results/cache` and redone only for the runs whose files, cuts or code of
`matching.py` changed. Everything else is redone at every build, in about 20 s.
