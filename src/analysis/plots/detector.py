"""Pages of the simulated detectors: their table, one event and the hit density."""

import numpy as np
from matplotlib import colors, pyplot as plt, ticker

from plots import primitives as draw

## Names of the views
VIEWS = {"xy": "transverse", "rz": "longitudinal"}


def detector_table(table, n_events):
    """Table of the detectors (`detector.describe`, one row each).

    Parameters
    ----------
    table : pandas.DataFrame
    n_events : int
        Events whose hits were read.

    Returns
    -------
    matplotlib.figure.Figure
    """
    cells = [[f"{r['layers']:g}", r["run"], f"{r['barrel_layers_found']}", r["radii_mm"],
              f"{r['modules_with_hits']}", f"{r['hits_per_particle']:.0f}"]
             for _, r in table.iterrows()]
    return draw.table_page(
        ["Detector\n(layers)", "Run drawn", "Barrel layers\nfound in the hits",
         "Barrel radii [mm]", "Modules\nwith hits", "Hits per particle\n(median)"],
        cells, "Detectors", f"Measured on the hits of the first {n_events} events of the "
        "run drawn; hit density from the run of [detector] density_run.", col_width=2.0)


def _coordinates(hits, view):
    """Horizontal and vertical coordinates of the hits in a view."""
    return (hits["tx"], hits["ty"]) if view == "xy" else (hits["tz"], hits["r"])


def _axes(ax, view):
    """Labels and aspect of a view."""
    if view == "xy":
        ax.set_aspect("equal")
    ax.set_xlabel("x [mm]" if view == "xy" else "z [mm]")
    ax.set_ylabel("y [mm]" if view == "xy" else "r [mm]")


def event(hits, pt, radii, view):
    """One event: the hits of every particle joined in order, coloured by its pT.

    Parameters
    ----------
    hits : pandas.DataFrame
        Hits of one event, with r.
    pt : pandas.Series
        pT of the particles, by particle_id.
    radii : list of float
        Radii of the barrel layers, drawn as references.
    view : {"xy", "rz"}

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(6.5, 6) if view == "xy" else (8, 5))
    norm = colors.LogNorm(vmin=max(pt.min(), 1e-3), vmax=max(pt.max(), 1e-3 * 1.01))
    cmap = plt.get_cmap("viridis")
    for radius in radii:
        if view == "xy":
            ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="lightgrey", lw=0.8))
        else:
            ax.axhline(radius, color="lightgrey", lw=0.8)
    distance = np.sqrt(hits["tx"] ** 2 + hits["ty"] ** 2 + hits["tz"] ** 2)
    for pid, track in hits.assign(d=distance).sort_values("d").groupby("particle_id"):
        colour = cmap(norm(pt.get(pid, pt.min())))
        x, y = _coordinates(track, view)
        # The track starts at the vertex (the origin of the toy MC)
        ax.plot(np.r_[0, x], np.r_[0, y], color=colour, lw=1, alpha=0.8)
        ax.scatter(x, y, color=colour, s=8, zorder=3)
    _axes(ax, view)
    ax.set_title(f"Event {int(hits['event'].iloc[0])}: {hits['particle_id'].nunique()} "
                 f"particles, {len(hits)} hits ({VIEWS[view]} view)")
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="pT [GeV]")
    bar.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    bar.ax.yaxis.set_minor_formatter(ticker.FormatStrFormatter("%g"))
    fig.tight_layout()
    return fig


def hit_density(hits, view, n_events):
    """Hits of many events as a 2D histogram: where the detector is.

    Parameters
    ----------
    hits : pandas.DataFrame
        Hits, with r.
    view : {"xy", "rz"}
    n_events : int
        Events, for the title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(6.5, 6) if view == "xy" else (8, 5))
    _, _, _, image = ax.hist2d(*_coordinates(hits, view), bins=400, norm=colors.LogNorm(),
                               cmap="magma", rasterized=True)  # an image, not 160000 paths
    _axes(ax, view)
    ax.set_title(f"Hits of {n_events} events ({VIEWS[view]} view)")
    fig.colorbar(image, ax=ax, label="hits per bin")
    fig.tight_layout()
    return fig
