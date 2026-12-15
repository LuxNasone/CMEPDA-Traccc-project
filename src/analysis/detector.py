"""The simulated detectors, as seen from their hits.

The barrel layers are found from the hits themselves: the modules
(geometry_id) whose hits spread more along z than along r are barrel
modules, and modules at similar radius form a layer. Nothing here draws.
"""

import numpy as np
import pandas as pd

from layout import event_file, events_in

## Minimum radial gap (mm) between two barrel layers
LAYER_GAP_MM = 10.0

## Columns of the hits files that are read
HIT_COLUMNS = ["particle_id", "geometry_id", "tx", "ty", "tz"]


def read_hits(folder, events):
    """Hits of some events of a run, with their cylindrical coordinates.

    Parameters
    ----------
    folder : pathlib.Path
        Simulated run folder.
    events : list of int

    Returns
    -------
    pandas.DataFrame
        `HIT_COLUMNS`, event, r and phi.

    Raises
    ------
    FileNotFoundError
        If none of the events has a hits file.
    """
    tables = []
    for event in events:
        path = event_file(folder, event, "hits")
        if path.exists():
            tables.append(pd.read_csv(path, usecols=HIT_COLUMNS).assign(event=event))
    if not tables:
        raise FileNotFoundError(f"No hits files in {folder}")
    hits = pd.concat(tables, ignore_index=True)
    hits["r"] = np.hypot(hits["tx"], hits["ty"])
    hits["phi"] = np.arctan2(hits["ty"], hits["tx"])
    return hits


def find_barrel_layers(hits, min_hits=3):
    """Group the barrel modules into layers.

    Parameters
    ----------
    hits : pandas.DataFrame
        Hits of many events, with r.
    min_hits : int, optional
        Modules with fewer hits are not classified.

    Returns
    -------
    (dict, list)
        Layer index (0 = innermost) -> set of geometry_id; median radius of
        every layer.
    """
    modules = hits.groupby("geometry_id").agg(
        r=("r", "median"), r_range=("r", np.ptp), z_range=("tz", np.ptp),
        n=("r", "size"))
    modules = modules[modules["n"] >= min_hits]
    # A barrel module is a surface of (almost) fixed radius, long along z
    barrel = modules[modules["z_range"] > modules["r_range"]].sort_values("r")
    if barrel.empty:
        return {}, []
    # New layer wherever the radius jumps by more than LAYER_GAP_MM
    layer_of = np.concatenate([[0], np.cumsum(np.diff(barrel["r"]) > LAYER_GAP_MM)])
    layers, radii = {}, []
    for index in np.unique(layer_of):
        members = barrel[layer_of == index]
        layers[int(index)] = set(members.index)
        radii.append(float(members["r"].median()))
    return layers, radii


def particle_pt(folder, event):
    """Transverse momentum of the particles of an event.

    Parameters
    ----------
    folder : pathlib.Path
        Simulated run folder.
    event : int

    Returns
    -------
    pandas.Series
        pT in GeV, indexed by particle_id.
    """
    particles = pd.read_csv(event_file(folder, event, "particles_initial"))
    return pd.Series(np.hypot(particles["px"], particles["py"]).to_numpy(),
                     index=particles["particle_id"])


def describe(detector, n_events):
    """What the hits of the first events of a detector show.

    Parameters
    ----------
    detector : layout.Detector
    n_events : int
        Events read.

    Returns
    -------
    (dict, pandas.DataFrame, list)
        One row of the table of the detectors (layers, run,
        barrel_layers_found, radii_mm, modules_with_hits,
        hits_per_particle), the hits read and the radii of the barrel layers.
    """
    hits = read_hits(detector.run, events_in(detector.run, "hits")[:n_events])
    layers, radii = find_barrel_layers(hits)
    row = {"layers": detector.layers, "run": detector.run.name,
           "barrel_layers_found": len(layers),
           "radii_mm": " ".join(f"{r:.0f}" for r in radii),
           "modules_with_hits": hits["geometry_id"].nunique(),
           "hits_per_particle": hits.groupby(["event", "particle_id"]).size().median()}
    return row, hits, radii
