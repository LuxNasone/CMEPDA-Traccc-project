"""Pages that compare the backends: physics and timing side by side."""

from matplotlib import pyplot as plt

from plots import primitives as draw
from plots.style import signed

## Resolutions drawn against the particles: column, axis label, title
RESOLUTIONS = (("res_pt_rel", r"Relative $p_T$ resolution", r"Relative $p_T$ resolution"),
               ("res_phi_mrad", r"$\phi$ resolution [mrad]", r"$\phi$ resolution"),
               ("res_theta_mrad", r"$\theta$ resolution [mrad]", r"$\theta$ resolution"))


def against_particles(summary, panels, figsize):
    """Summary numbers against the particles, every backend and detector.

    Colour: barrel layers; marker and line style: backend.

    Parameters
    ----------
    summary : pandas.DataFrame
        Physics summaries of all the runs.
    panels : sequence of (str, str, str, bool)
        Column, label of the y axis, title and log scale of every panel.
    figsize : (float, float)

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, squeeze=False)
    colours = {n: f"C{i % 10}" for i, n in enumerate(sorted(summary["layers"].unique()))}
    for ax, (column, label, title, log) in zip(axes[0], panels):
        draw.curves(ax, summary, x="particles", y=column, group="layers", colours=colours,
                    style_by="backend", ms=4)
        ax.set_xscale("log")
        ax.set_xlabel("Particles per event")
        ax.set_ylabel(label)
        # Zero values (e.g. exact tracks) cannot be drawn in log scale
        if log and (summary[column] > 0).any():
            ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
    draw.colour_style_legend(fig, colours, list(dict.fromkeys(summary["backend"])), "layers")
    fig.tight_layout()
    return fig


def resolutions(summary):
    """Resolutions of pT, phi and theta against the particles, every backend."""
    return against_particles(
        summary, [(column, label, f"{title}\n(matched tracks, half of the 16-84% interval)", True)
                  for column, label, title in RESOLUTIONS], (18, 5.5))


def purity(summary):
    """Mean purity of the matched tracks against the particles, every backend."""
    return against_particles(
        summary, [("mean_purity", "Purity", "Mean purity of the matched tracks", False)], (8, 5))


def _grid(table, column):
    """Values of a column on layers x particles."""
    return table.pivot(index="layers", columns="particles", values=column).sort_index() \
                .sort_index(axis=1)


def timing_ratios(ratios, numerator, denominator):
    """Maps of where one backend is faster than the other.

    Parameters
    ----------
    ratios : pandas.DataFrame
        From `timing.ratio_map`.
    numerator, denominator : str

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without common runs.
    """
    if ratios.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.6 * ratios["layers"].nunique() + 3.5))
    titles = {"latency_gain": "Time per event, fewest threads",
              "throughput_gain": "Best throughput"}
    for ax, (column, title) in zip(axes, titles.items()):
        draw.heatmap(ax, _grid(ratios, column), text=lambda v: f"{v:.2g}", log=True,
                     cmap="RdBu", min_limit=0.05,
                     colorbar="log10 of the gain")
        ax.set_title(f"{title}: gain of {numerator} over {denominator}\n"
                     f"(blue, > 1: {numerator} faster; red, < 1: slower)")
    fig.tight_layout()
    return fig


def physics_differences(diff, numerator, denominator):
    """Maps of the differences of the physics performance of two backends.

    Parameters
    ----------
    diff : pandas.DataFrame
        From `physics.backend_differences`.
    numerator, denominator : str

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without common runs.
    """
    if diff.empty:
        return None
    panels = (("efficiency_diff", "Efficiency difference", False),
              ("fake_rate_diff", "Fake rate difference", False),
              ("duplicate_rate_diff", "Duplicate rate difference", False),
              ("res_pt_ratio", r"Relative $p_T$ resolution ratio", True))
    fig, axes = plt.subplots(2, 2, figsize=(15, 0.9 * diff["layers"].nunique() + 6))
    for ax, (column, title, ratio) in zip(axes.flat, panels):
        draw.heatmap(ax, _grid(diff, column), text=(lambda v: f"{v:.3g}") if ratio else signed,
                     log=ratio, colorbar="log10 of the ratio" if ratio else "Difference")
        ax.set_title(f"{title}, {numerator} " + ("/" if ratio else "-") + f" {denominator}\n"
                     f"(red: {numerator} higher)")
    fig.tight_layout()
    return fig
