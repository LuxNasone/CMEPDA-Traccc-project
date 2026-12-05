# CMEPDA Traccc performance project

[![CI](https://github.com/LuxNasone/CMEPDA-Traccc-project/actions/workflows/ci.yml/badge.svg)](https://github.com/LuxNasone/CMEPDA-Traccc-project/actions/workflows/ci.yml)

- [Simulation](src/simulation/README.md)
- [Reconstruction](src/reconstruction/README.md)
- [Analysis](src/analysis/README.md)

## Brief description

This project measures the performance of the [traccc](https://github.com/acts-project/traccc)
track reconstruction library on GPU. The events are generated through a toy Montecarlo and a
reconstruction program runs the full traccc chain (clusterization, spacepoint
formation, seeding, track finding, track fitting) on each event.

## Requirements

- CMake 3.25 or above
- C++20 compiler (e.g. GCC 11 or above)
- CUDA 12.6 or above
- Boost 1.78 or above
- Python 3 with the packages of `requirements.txt`:
  ```bash
  python3 -m venv venv && source venv/bin/activate
  pip install -r requirements.txt
  ```

ACTS & traccc : `src/build.sh` takes care of them.

## Project build

Starting from a clone, the script

1. downloads ACTS (which contains traccc) at the commit the project was
   developed with; ACTS is used as it is, without changes;
2. configures traccc in `traccc-build/` (only the first time);
3. compiles traccc and installs it in `traccc-install/`;
4. compiles the programs of the project (`src/CMakeLists.txt`) in `build/`:
   `traccc_toy_mc`, `traccc_hough_reco` and `traccc_reco_gpu`, all in `build/bin/`.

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

## Tests

To run tests (in venv):

```bash
pytest -q tests/
```

