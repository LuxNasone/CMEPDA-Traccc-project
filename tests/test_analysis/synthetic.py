"""Synthetic data of the tests, written in the formats of the simulation and reconstruction.

- `write_event`: one simulated event and its reconstructed tracks, whose
  efficiency, fake and duplicate rates are known (below);
- `write_detector`: events of straight tracks crossing three barrel layers;
- `write_performance`: a performance file of the reconstruction;
- `make_project`: all of them in the layout of the data, with the
  configuration of the report.

The event of `write_event` has five particles and four tracks:

- particle 0: 4 hits, pT 2 GeV   -> track 0 (exact) and track 1 (its duplicate)
- particle 1: 4 hits, pT 2 GeV   -> track 2, made of 2 of its hits and 1 of
  particle 2: purity 2/3, matched to it
- particle 2: 4 hits, pT 2 GeV   -> no track of its own: lost
- particle 3: 4 hits, pT 0.3 GeV -> below the pT cut, not reconstructable
- particle 4: 2 hits, pT 2 GeV   -> too few hits, not reconstructable
- track 3: measurements far from any true one: fake

So: 3 reconstructable particles, 2 found (efficiency 2/3), 4 tracks of which
1 fake and 1 duplicate (rates 1/4 and 1/4).
"""

import numpy as np
import pandas as pd

## Particles of the test event: id -> (pT in GeV, phi, number of hits)
PARTICLES = {0: (2.0, 0.5, 4), 1: (2.0, 1.5, 4), 2: (2.0, -1.0, 4),
             3: (0.3, 2.5, 4), 4: (2.0, -2.5, 2)}

## Radii (mm) and modules in phi of the barrel layers of `write_detector`
RADII = (30.0, 70.0, 120.0)
MODULES_PHI = (8, 16, 24)


def module_of(particle, layer):
    """geometry_id of the module crossed by a particle on a layer."""
    return 1000 * (layer + 1) + particle


def local_of(particle, layer):
    """True local position of a particle on a layer, in mm."""
    return 0.5 * particle + 0.1 * layer, -1.0 * particle + 0.2 * layer


def _write(table, folder, event, kind):
    pd.DataFrame(table).to_csv(folder / f"event{event:09d}-{kind}.csv", index=False)


def write_event(truth_folder, tracks_folder, event=0):
    """Write the truth and the tracks of the test event described above.

    Parameters
    ----------
    truth_folder : pathlib.Path
        Simulated run folder.
    tracks_folder : pathlib.Path
        Folder of the reconstructed tracks.
    event : int, optional
    """
    truth_folder.mkdir(parents=True, exist_ok=True)
    tracks_folder.mkdir(parents=True, exist_ok=True)
    particles, hits, meas, links = [], [], [], []
    for pid, (pt, phi, n_hits) in PARTICLES.items():
        px, py, pz = pt * np.cos(phi), pt * np.sin(phi), 0.5 * pt
        particles.append({"particle_id": pid, "particle_type": 13, "process": 0,
                          "vx": 0, "vy": 0, "vz": 0, "vt": 0,
                          "px": px, "py": py, "pz": pz, "m": 0, "q": -1})
        for layer in range(n_hits):
            l0, l1 = local_of(pid, layer)
            links.append({"measurement_id": len(meas), "hit_id": len(hits)})
            meas.append({"measurement_id": len(meas), "geometry_id": module_of(pid, layer),
                         "local_key": "", "local0": l0, "local1": l1, "phi": phi,
                         "theta": 0, "time": 0, "var_local0": 0, "var_local1": 0,
                         "var_phi": 0, "var_theta": 0, "var_time": 0})
            radius = 30.0 * (layer + 1)
            hits.append({"particle_id": pid, "geometry_id": module_of(pid, layer),
                         "tx": radius * np.cos(phi), "ty": radius * np.sin(phi),
                         "tz": 0.5 * radius, "tt": 0, "tpx": px, "tpy": py,
                         "tpz": pz, "te": 0, "deltapx": 0, "deltapy": 0, "deltapz": 0,
                         "deltae": 0, "index": 0})

    # Track measurements: (track, particle, layer), the position a little off
    # the true one, as the centre of a cluster would be
    content = ([(0, 0, layer) for layer in range(4)] + [(1, 0, layer) for layer in range(4)]
               + [(2, 1, 0), (2, 1, 1), (2, 2, 2)])
    track_meas = []
    for track, pid, layer in content:
        l0, l1 = local_of(pid, layer)
        track_meas.append({"track_id": track, "geometry_id": module_of(pid, layer),
                           "local0": l0 + 0.02, "local1": l1 - 0.01})
    for layer in range(3):   # fake track: no true measurement nearby
        track_meas.append({"track_id": 3, "geometry_id": module_of(0, layer),
                           "local0": 50.0, "local1": 50.0})

    # Fitted parameters: exact for tracks 0 and 2, so their residuals are zero
    def params(pid):
        pt, phi, _ = PARTICLES[pid]
        p = np.hypot(pt, 0.5 * pt)
        return {"phi": phi, "theta": np.arccos(0.5 * pt / p), "qop": -1 / p}

    tracks = []
    for track, pid in ((0, 0), (1, 0), (2, 1), (3, 0)):
        n = sum(1 for t, _, _ in content if t == track) or 3
        tracks.append({"track_id": track, "fit_outcome": 1, "chi2": 1.0,
                       "ndf": 2 * n - 5, "pval": 0.5, "n_measurements": n,
                       "n_holes": 0, "loc0": 0, "loc1": 0, **params(pid)})

    _write(particles, truth_folder, event, "particles_initial")
    _write(hits, truth_folder, event, "hits")
    _write(meas, truth_folder, event, "measurements")
    _write(links, truth_folder, event, "measurement-simhit-map")
    _write(tracks, tracks_folder, event, "tracks")
    _write(track_meas, tracks_folder, event, "track-measurements")


def barrel_module(layer, phi_index, z_index):
    """geometry_id of a module of `write_detector`: layer, then index in phi and z."""
    return (layer + 1) * 1_000_000 + phi_index * 100 + (z_index + 50)


def write_detector(folder, n_events=4, n_particles=6, seed=0):
    """Write hits and particles of straight tracks crossing every barrel layer.

    Parameters
    ----------
    folder : pathlib.Path
        Simulated run folder.
    n_events, n_particles : int, optional
    seed : int, optional

    Returns
    -------
    pathlib.Path
        The folder.
    """
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    for event in range(n_events):
        hits, particles = [], []
        for pid in range(n_particles):
            phi = rng.uniform(-np.pi, np.pi)
            cot = rng.uniform(-1, 1)
            pt = rng.uniform(0.5, 5)
            particles.append({"particle_id": pid, "particle_type": 13, "process": 0,
                              "vx": 0, "vy": 0, "vz": 0, "vt": 0,
                              "px": pt * np.cos(phi), "py": pt * np.sin(phi),
                              "pz": pt * cot, "m": 0, "q": -1})
            for layer, (radius, n_phi) in enumerate(zip(RADII, MODULES_PHI)):
                # Flat modules: the radius changes a little across the module
                r = radius + rng.uniform(0, 2)
                z = r * cot
                gid = barrel_module(layer, int((phi + np.pi) / (2 * np.pi) * n_phi) % n_phi,
                                    int(z // 50))
                hits.append({"particle_id": pid, "geometry_id": gid,
                             "tx": r * np.cos(phi), "ty": r * np.sin(phi), "tz": z})
        _write(hits, folder, event, "hits")
        _write(particles, folder, event, "particles_initial")
    return folder


def write_performance(path, particles, threads=2, events=12, seed=0, traccc=True):
    """Write a performance file: ``events`` events on ``threads`` threads.

    The time per event grows with the particles; every thread processes its
    events one after the other, so the throughput is known.

    Returns
    -------
    pathlib.Path
        The file.
    """
    rng = np.random.default_rng(seed)
    rows = []
    clock = [0.0] * threads
    for i in range(events):
        thread = i % threads
        seeding = 0.01 * particles * (1 + 0.05 * rng.standard_normal())
        finding, fitting = 2 * seeding, 0.5 * seeding
        # Reading, steps, copy and clusterization (traccc only), 0.5 ms of output
        duration = 1.0 + seeding + finding + fitting + (0.3 if traccc else 0.0) + 0.5
        row = {"event": i, "thread": thread, "t_start_ms": clock[thread],
               "t_end_ms": clock[thread] + duration, "t_read_ms": 1.0,
               "n_spacepoints": 9 * particles + i % 3}
        if traccc:
            row.update({"n_cells": 30 * particles, "n_measurements": 10 * particles,
                        "n_seeds": 2 * particles, "n_found_tracks": particles,
                        "n_fitted_tracks": particles,
                        "t_clusterization_ms": 0.2, "t_h2d_ms": 0.1,
                        "t_seeding_ms": seeding, "t_finding_ms": finding,
                        "t_fitting_ms": fitting})
        else:
            row["t_hough_ms"] = 3.5 * seeding
        clock[thread] += duration
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def write_series(folder, threads, particles=(10, 100, 1000), prefix="gpu"):
    """A timing series: ``run_<N>/logs/<prefix>_performance.csv`` for every N.

    Returns
    -------
    pathlib.Path
        The folder.
    """
    for n in particles:
        write_performance(folder / f"run_{n}" / "logs" / f"{prefix}_performance.csv", n,
                          threads=threads, traccc=prefix != "hough")
    return folder


def make_project(root, sections="detector, reconstruction, timing, comparison"):
    """Data of two detectors and two backends in the layout of the data, and their configuration.

    Two detectors (4 and 6 layers); for each, the simulated runs ``run_5``
    (the test event) and ``run_10`` (straight tracks, drawn by the detector
    section), and for both backends the tracks of ``run_5`` and two timing
    series of runs of 5 and 10 particles.

    Parameters
    ----------
    root : pathlib.Path
    sections : str, optional
        ``[report] sections``.

    Returns
    -------
    pathlib.Path
        The configuration file.
    """
    for layers in (4, 6):
        simulation = root / "data" / "simulation" / f"layers_{layers}"
        write_detector(simulation / "run_10")
        for backend, folder, prefix, sub in (("gpu", "reco_traccc", "gpu", "tracks"),
                                             ("hough", "reco_hough", "hough", "hough")):
            reco = root / "data" / backend / f"layers_{layers}" / folder
            write_event(simulation / "run_5", reco / "threads_1" / "run_5" / sub)
            for threads in (1, 2):
                write_series(reco / f"threads_{threads}", threads, (5, 10), prefix)
    config = root / "report.conf"
    config.write_text(f"""
[report]
title = Test report
output = {root}/out/report.pdf
cache = {root}/out/cache
sections = {sections}
backends = traccc, hough

[detector]
simulation = {root}/data/simulation/layers_*
layers = 6
run = run_10
event = 0
density_run = run_10
map_events = 4

[timing]
traccc = {root}/data/gpu/layers_*/reco_traccc
hough = {root}/data/hough/layers_*/reco_hough
traccc_files = gpu
thread_layers = 6
reference_particles = 5

[reconstruction]
traccc = {root}/data/gpu/layers_*/reco_traccc/threads_1/run_*/tracks
hough = {root}/data/hough/layers_*/reco_hough/threads_1/run_*/hough
truth = {root}/data/simulation/layers_{{layers}}/run_{{particles}}
reference_particles = 5
tolerance_mm = 0.25
min_fraction = 0.5
""")
    return config
