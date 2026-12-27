# Simulation

## Compilation

For compiling the simulation, you use `CMakeLists.txt` (requirements in `README.md`): creates `toy_mc` executable in `build/bin/`:

```bash
cmake --build build --target toy_mc
```
Note: automatically done by `build.sh`.

## Execution

For executing the simulation (toy Monte Carlo (C++) + digitization (Python)) you need to use the `simulation/run_simulation.sh` command.

You must activate the `venv` with:

```bash
source venv/bin/activate
```

The simulation + digitization parameters can be configured in `simulation/simulation.conf`, or by command line using `key=value` (the key must exist in the configuration file).
The events, the detector files and the cells are written to `data/<campaign>/simulation/layers_<L>/run_<P>/`,
where `<campaign>` is `output-directory`, `<L>` is `barrel` (barrel layers) and `<P>` is `gen-nparticles` (particles per event).
Some examples:

```bash
simulation/run_simulation.sh simulation/simulation.conf
simulation/run_simulation.sh simulation/simulation.conf gen-events=100
simulation/run_simulation.sh simulation/simulation.conf gen-events=100 output-directory=run_1000_271126 gen-nparticles=500
```
