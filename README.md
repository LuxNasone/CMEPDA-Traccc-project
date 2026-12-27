# CMEPDA Traccc performance project

[![CI](https://github.com/LuxNasone/CMEPDA-Traccc-project/actions/workflows/ci.yml/badge.svg)](https://github.com/LuxNasone/CMEPDA-Traccc-project/actions/workflows/ci.yml)

## Brief description

This project includes a tool for usage and performance testing of [traccc](https://github.com/acts-project/traccc)
a tracking library on GPU. 
Includes:
- toy Monte Carlo, to simulate the test dataset 
- traccc reconstruction program
- Hough transform CPU algorithm (used for performance comparison) 
- analysis programs (creates a report with results plots).

## Requirements

- CMake 3.25 or above
- C++20 compiler (e.g. GCC 11 or above)
- CUDA 12.6 or above
- Boost 1.78 or above
- Python 3 with the packages of `requirements.txt`:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  pip install -r requirements.txt
  ```

ACTS & traccc: see next section.

## Project build

Starting from a clone, the script `build.sh`:

1. downloads ACTS (contains traccc)
2. configures traccc in `traccc-build/`;
3. compiles traccc and installs it in `traccc-install/`;
4. compiles the programs of the project (`CMakeLists.txt`) in `build/`: `toy_mc`, `hough_reco` and `traccc_reco`, all in `build/bin/`.

It can be run again at any change, only what changed is compiled.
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

Example: `CUDA_ROOT=/usr/local/cuda-12.6 JOBS=4 ./build.sh`

The first build needs an internet connection: ACTS downloads `uv` and Python to
generate part of its code.

## Tests

To run tests:

```bash
source venv/bin/activate
pytest -q tests/
```

