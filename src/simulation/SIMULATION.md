# Instruction for generating data

# Compilation 

For compiling the simulation, you need to use `src/CMakeLists.txt` (requirements in README.md) to create the `traccc_toy_mc` executable in `build/bin/`:

```bash
cmake --build build --target traccc_toy_mc
```

# Execution

For executing a full simulation (Toy Montecarlo (C++) + Digitization (Python)) you need to use the `src/simulation/run_simulation.sh` command.
The simulation + digitization parameters can be configured in `src/simulation/simulation.conf`, or by command line using `--[argument]=[value]`.
The events, the detector files and the cells are written to `data/<output-directory>/`.
Some example: 

```bash
src/simulation/run_simulation.sh src/simulation/simulation.conf 
src/simulation/run_simulation.sh src/simulation/simulation.conf -- --input-events=100
src/simulation/run_simulation.sh src/simulation/simulation.conf -- --input-events=100 --output-directory=results/run_100
```
