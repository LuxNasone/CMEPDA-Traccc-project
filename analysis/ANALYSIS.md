# Analysis

All the scripts are in Python and must run in the `venv` with the `requirements.txt` installed:

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The analysis has a single program, `report.py`, which draws all the plots in one PDF:

```bash
python3 analysis/report.py                    
python3 analysis/report.py --status           
python3 analysis/report.py -j 8              
python3 analysis/report.py -s timing          
python3 analysis/report.py --reanalyse        
```

Report contents (folders, backends, sections, reference multiplicity,
matching cuts) are set in `analysis/report.conf`. Next to the PDF, the folder
`report_tables` holds a summary of every section as CSV, and `report.json`
records that report configuration .

## Structure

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
*curves* (`group, x, y` and the errors) and *histograms* (`group, lo, hi, value`, with a table of statistics per group).

The matching is the slowest part: it is cached in `results/cache` and redone only for modified runs. 
Everything else is redone at every build.
