# Reconstruction

## Compilation

For compiling the reconstruction programs, you need to use `CMakeLists.txt` (requirements in `README.md`) in order to create the `hough_reco`
and `traccc_reco` executables in `build/bin/`:

```bash
cmake --build build --target hough_reco
cmake --build build --target traccc_reco
```

## Execution of the traccc reconstruction

In order to run the traccc algorithm you need to use the `reconstruction/traccc/run_traccc.sh` command.
Reconstruction parameters can be configured in the `reconstruction/traccc/traccc.conf` file.
Some examples:

```bash
./reconstruction/traccc/run_traccc.sh data/run_100ev/simulation/layers_*/run_* -- --input-events=100
./reconstruction/traccc/run_traccc.sh data/run_100ev/simulation/layers_*/run_* -- --input-events=100 --threads=4
```

The input folders must be `data/<campaign>/simulation/layers_<L>/run_<P>`, as written by the simulation.
For each of them the script saves, in `data/<campaign>/gpu/layers_<L>/reco_traccc/threads_<N>/run_<P>/`
(replacing the results of a previous execution):
- `logs/gpu_reco.log`: the output of the program, ending with the
  throughput (`Event loop: … events/s`);
- `logs/gpu_performance.csv`: one row per event with its size (cells, measurements, spacepoints, seeds, tracks), the time of each reconstruction
  step, the thread that processed it and its start and end time;
- `tracks/`: the reconstructed tracks of every event;
- `spacepoints/`: the spacepoints, with `--write-spacepoints`.

The spacepoints are required in order to run the Hough transform algorithm. See the following section.

## Execution of the Hough transform algorithm

The Hough transform runs with `reconstruction/hough/run_hough.sh` on the spacepoints written by traccc (See above section).
Reconstruction parameters can be configured in the `reconstruction/hough/hough.conf` file.
Some examples:

```bash
./reconstruction/traccc/run_traccc.sh data/run_100ev/simulation/layers_*/run_* -- --input-events=100 --write-spacepoints
./reconstruction/hough/run_hough.sh data/run_100ev/gpu/layers_*/reco_traccc/threads_1/run_*
./reconstruction/hough/run_hough.sh data/run_100ev/gpu/layers_*/reco_traccc/threads_1/run_* -- --input-events=100 --threads=4
```

For each run folder the script saves, in `data/<campaign>/hough/layers_<L>/reco_hough/threads_<N>/run_<P>/`
(replacing the results of a previous execution):
- `logs/hough_reco.log`: the output of the program, ending with the throughput (`Event loop: … events/s`);
- `logs/hough_performance.csv`: one row per event with its number of spacepoints and tracks, the reading and Hough times, the thread that
  processed it and its start and end time (same column names as the traccc file);
- `hough/`: the reconstructed tracks of every event, in the same format as the traccc ones.

