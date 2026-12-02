# CMEPDA Traccc performance project

[![CI](https://github.com/LuxNasone/CMEPDA-Traccc-project/actions/workflows/ci.yml/badge.svg)](https://github.com/LuxNasone/CMEPDA-Traccc-project/actions/workflows/ci.yml)

## Brief description

This project measures the performance of the [traccc](https://github.com/acts-project/traccc)
track reconstruction library on GPU and CPU. A toy Monte Carlo simulates the
events of a detector, a Python digitizer turns them into pixel cells, and a
reconstruction program runs the full traccc chain (clusterization, spacepoint
formation, seeding, track finding, track fitting) on each event.

## Requirements

- Linux, `git` and an internet connection (ACTS is downloaded by the build)
- CMake 3.25 or above
- C++20 compiler (e.g. GCC 11 or above)
- CUDA 12.6 or above, for the GPU programs (optional: without it only the CPU
  programs are built)
- Boost 1.78 or above
- Python 3 with the packages of `requirements.txt`:
  ```bash
  python3 -m venv venv && source venv/bin/activate
  pip install -r requirements.txt
  ```

ACTS, traccc and Alpaka do not need to be installed: `src/build.sh` takes care of them.

## Quick start

All commands are run from the project folder.

```bash
# 1. Build (the first time it downloads ACTS and compiles everything)
./src/build.sh

# 2. Simulate and digitize the events
./src/simulation/run_simulation.sh src/simulation/simulation.conf \
    gen-nparticles=500 output-directory=run_500

# 3. Reconstruct them, on the GPU with 4 threads
./src/reconstruction/traccc/run_reco.sh gpu data/run_500 -- --input-events=100 --threads=4

# 4. Plot the timing
python3 src/analysis/timing_performance.py results/reco -b gpu

# 5. All the plots in one PDF (see src/analysis/report.conf)
python3 src/analysis/report.py
```

## Workflow

### 1. Build — `src/build.sh`

Starting from a fresh clone, the script

1. downloads ACTS (which contains traccc) at the commit the project was
   developed with; ACTS is used as it is, without changes;
2. configures traccc in `traccc-build/` (only the first time);
3. compiles traccc and installs it in `traccc-install/`;
4. compiles the programs of the project (`src/CMakeLists.txt`) in `build/`:
   `traccc_toy_mc`, `traccc_reco_cpu`, `traccc_hough_reco` and, if CUDA is
   found, `traccc_reco_gpu`, all in `build/bin/`.

It can be run again at any time, e.g. after changing the code: only what changed is compiled.
Settings, through environment variables:

| Variable | Meaning | Default |
| --- | --- | --- |
| `CUDA_ROOT` | CUDA installation | `/usr/local/cuda-13.0` |
| `BOOST_ROOT` | Boost installation | `$HOME/local` |
| `BUILD_DIR` | build folder of traccc | `traccc-build` |
| `INSTALL_DIR` | installation folder of traccc | `traccc-install` |
| `PROJECT_BUILD_DIR` | build folder of the project programs | `build` |
| `JOBS` | parallel compilation jobs | number of cores |
| `RECONFIGURE` | `1` = run the CMake configuration again | `0` |

Example: `CUDA_ROOT=/usr/local/cuda-12.6 JOBS=4 ./src/build.sh`

`prebuilt-codegen/` holds code that ACTS would otherwise generate with Python
during the build; it avoids extra Python dependencies on the build machine.

### 2. Simulation and digitization — `src/simulation/run_simulation.sh`

```bash
./src/simulation/run_simulation.sh [config file] [key=value ...]
```

The options are read from `src/simulation/simulation.conf`; a `key=value` on the
command line replaces the value of that key. The events, the detector files and
the cells are written to `data/<output-directory>/`. Before the simulation the
tests of the digitization are run (`SKIP_TESTS=1` skips them). The toy MC is
taken from `build/bin/` (`PROJECT_BUILD_DIR` changes it).

A scan over the number of particles per event:

```bash
pytest -q tests/
for n in 10 50 100 500 1000 5000 10000; do
    SKIP_TESTS=1 ./src/simulation/run_simulation.sh src/simulation/simulation.conf \
        gen-nparticles=$n output-directory=run_100ev/run_$n
done
```

### 3. Reconstruction — `src/reconstruction/traccc/run_reco.sh`

```bash
./src/reconstruction/traccc/run_reco.sh <cpu|gpu> <data folder>... [-- extra options]
```

Runs `build/bin/traccc_reco_cpu` or `build/bin/traccc_reco_gpu` on one or more
data folders, with the options of `src/reconstruction/traccc/reco.conf` (or of
the file in `RECO_CONFIG`). Options after `--` are passed to the program and
replace those of the configuration file. The most useful ones:

| Option | Meaning |
| --- | --- |
| `--input-events=N` | number of events to reconstruct |
| `--threads=N` | events processed in parallel, each thread with its own CUDA stream (default 1) |
| `--write-spacepoints` | also write the spacepoints, the input of the Hough transform |

```bash
./src/reconstruction/traccc/run_reco.sh gpu data/run_100ev/run_* -- --input-events=100
./src/reconstruction/traccc/run_reco.sh gpu data/run_100ev/run_* -- --input-events=100 --threads=4
./src/reconstruction/traccc/run_reco.sh cpu data/run_100ev/run_* -- --input-events=100
```

For each data folder the script saves, in `results/reco/threads_N/<run>/`:

- `logs/<backend>_reco.log`: the output of the program, ending with the
  throughput (`Event loop: … events/s`);
- `logs/<backend>_performance.csv`: one row per event with its size (cells,
  measurements, spacepoints, seeds, tracks), the time of each reconstruction
  step, the thread that processed it and its start and end time;
- `tracks/`: the reconstructed tracks of every event;
- `spacepoints/`: the spacepoints, with `--write-spacepoints`.

The Hough transform runs on the spacepoints, with the options of
`src/reconstruction/hough/hough.conf`:

```bash
build/bin/traccc_hough_reco results/reco/threads_1/run_500/spacepoints \
    --output <folder> --threads 4
```

### 4. Analysis — `src/analysis/`

| Script | What it draws |
| --- | --- |
| `event_display.py` | the detector and the simulated events of one run |
| `timing_performance.py` | time per event, throughput, scaling with the threads; with `--by-layers`, against the number of barrel layers |
| `reconstruction_performance.py` | efficiency, fake and duplicate rates, resolutions, pulls and fit quality, from the matching of the tracks to the truth |
| `reconstruction_layers.py` | the same physics performance against the number of layers (used by `report.py`) |
| `balancing_performance.py` | effect of the order of the events (load balancing) on the GPU |
| `report.py` | everything in one PDF, updated incrementally (below) |

Every script writes a PDF in `results/`, with the numbers in a `.csv` and the
options in a `.json` next to it; `--help` lists the options. Examples:

```bash
python3 src/analysis/timing_performance.py results/reco/threads_1 results/reco/threads_4 -b gpu
python3 src/analysis/reconstruction_performance.py results/reco/threads_1 \
    --data data/run_100ev --jobs 8
```

To record the GPU utilization during the reconstruction of every run:

```bash
mkdir -p results/reco/gpu_util_t4
for run in data/run_100ev/run_*; do
    nvidia-smi dmon -s u -i 0 -o T > results/reco/gpu_util_t4/$(basename $run).log &
    dmon_pid=$!
    ./src/reconstruction/traccc/run_reco.sh gpu "$run" -- --input-events=100 --threads=4
    kill $dmon_pid
done
```

### 5. Final report — `src/analysis/report.py`

All the plots in one PDF, `results/report.pdf`, with a title page, a table of
contents and the section and page number on every page:

1. detectors and simulated events (one per number of barrel layers);
2. timing against the number of layers (as `timing_performance.py --by-layers`);
3. physics performance against the number of layers: efficiency, fake and
   duplicate rates, resolutions, pulls and fit quality of every backend, the
   distributions for one particle multiplicity, and maps of the differences
   between the backends;
4. timing and physics together: the physics performance against its cost.

```bash
python3 src/analysis/report.py            # build, or update what changed
python3 src/analysis/report.py --status   # tell what would be redone
python3 src/analysis/report.py -j 8       # 8 processes for the events
```

What goes in the report (folders, backends, sections, reference multiplicity,
matching cuts) is set in `src/analysis/report.conf`.

The report is incremental: the analysis of every run and the figures of every
section are cached in `results/cache/`, each with a hash of its input files
(paths, sizes, modification times), of its options and of the code that makes
it. After reconstructing again one set of runs, only those runs are analysed
again and only the sections that use them are redrawn; after changing a
plotting function, only the sections that use it are redrawn. `--rebuild`
redraws every section, `--reanalyse` also redoes every analysis. The numbers
behind the plots are written in `results/report_tables/`, and the options of
the build in `results/report.json`.

## Tests

```bash
pytest -q tests/
```

## Repository structure

```
src/
  build.sh           builds traccc and the programs of the project
  CMakeLists.txt     build of all the C++ programs
  simulation/        toy Monte Carlo (C++), simulation.conf, run_simulation.sh
  digitization/      digitizer: simulated hits -> pixel cells (Python)
  reconstruction/    traccc chain on CPU and GPU (traccc/: reco.conf, run_reco.sh)
                     and Hough transform (hough/: hough.conf)
  analysis/          plots and final report (report.conf)
prebuilt-codegen/    pregenerated ACTS code, used by build.sh
tests/               tests of the Python code
```

Generated folders, not in the repository: `acts/`, `traccc-build/`,
`traccc-install/`, `build/`, `data/`, `results/`, `logs/`, `venv/`.
