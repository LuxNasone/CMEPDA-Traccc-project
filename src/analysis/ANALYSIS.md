# Instruction on the data analysis programs

All the scripts are in Python, assumed to be runned in the `venv` with the `requirements.txt` installed:

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The scripts in the folder are the following:

| Script | What it draws |
| --- | --- |
| `event_display.py` | the detector and the simulated events of one run |
| `timing_performance.py` | time per event, throughput, scaling with the threads; with `--by-layers`, against the number of barrel layers |
| `reconstruction_performance.py` | efficiency, fake and duplicate rates, resolutions, pulls and fit quality, from the matching of the tracks to the truth |
| `reconstruction_layers.py` | the same physics performance against the number of layers (used by `report.py`) |
| `balancing_performance.py` | effect of the order of the events (load balancing) on the GPU |
| `report.py` | everything in one PDF, updated incrementally (below) |

More detailed information can be obrained in the documentation.

A final report can be obtained by running report.py
 
```bash
python3 src/analysis/report.py            # build, or update what changed
python3 src/analysis/report.py --status   # tell what would be redone
python3 src/analysis/report.py -j 8       # 8 processes for the events
```

What goes in the report (folders, backends, sections, reference multiplicity,
matching cuts) is set in `src/analysis/report.conf`.
