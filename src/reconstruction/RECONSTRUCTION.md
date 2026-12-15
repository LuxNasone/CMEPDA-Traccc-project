# Reconstruction

## Compilation

For compiling the reconstruction programs, you need to use `src/CMakeLists.txt` (requirements in `README.md`) in order to create the `traccc_hough_reco`
and `traccc_reco_gpu` executables in `build/bin/`:

```bash
cmake --build build --target traccc_hough_reco
cmake --build build --target traccc_reco_gpu
```

## Execution of the traccc reconstruction

In order to run the traccc algorithm you need to use the `src/reconstruction/traccc/run_reco.sh` command.
Reconstruction parameters can be configured in the `src/reconstruction/traccc/reco.conf` file.
Some examples:

```bash
./src/reconstruction/traccc/run_reco.sh gpu data/run_100ev/run_* -- --input-events=100
./src/reconstruction/traccc/run_reco.sh gpu data/run_100ev/run_* -- --input-events=100 --threads=4
```

For each data folder the script saves, in `results/reco/threads_N/<run>/`:
- `logs/<backend>_reco.log`: the output of the program, ending with the
  throughput (`Event loop: … events/s`);
- `logs/<backend>_performance.csv`: one row per event with its size (cells, measurements, spacepoints, seeds, tracks), the time of each reconstruction
  step, the thread that processed it and its start and end time;
- `tracks/`: the reconstructed tracks of every event;
- `spacepoints/`: the spacepoints, with `--write-spacepoints`.

The spacepoints are required in order to run the Hough transform algorithm. See the following section.

## Execution of the Hough transform algorithm

The Hough transform runs with `src/reconstruction/hough/run_hough.sh` on the spacepoints written by traccc (See above section).
Reconstruction parameters can be configured in the `src/reconstruction/hough/hough.conf` file.
Some examples:

```bash
./src/reconstruction/traccc/run_reco.sh gpu data/run_100ev/run_* -- --input-events=100 --write-spacepoints
./src/reconstruction/hough/run_hough.sh results/reco/threads_1/run_*
./src/reconstruction/hough/run_hough.sh results/reco/threads_1/run_* -- --input-events=100 --threads=4
```

For each run folder the script saves, in `results/reco_hough/threads_N/<run>/`:
- `logs/hough_reco.log`: the output of the program, ending with the throughput (`Event loop: … events/s`);
- `logs/hough_performance.csv`: one row per event with its number of spacepoints and tracks, the reading and Hough times, the thread that
  processed it and its start and end time (same column names as the traccc file);
- `hough/`: the reconstructed tracks of every event, in the same format as the traccc ones.

