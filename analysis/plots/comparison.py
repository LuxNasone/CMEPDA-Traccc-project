"""Pages that compare the backends: physics and timing side by side."""

from matplotlib import pyplot as plt

from plots import primitives as draw


def purity(summary):
    """Mean purity of the matched tracks against the particles, every backend and detector.

    Colour: barrel layers; marker and line style: backend.

    Parameters
    ----------
    summary : pandas.DataFrame
        Physics summaries of all the runs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    colours = {n: f"C{i % 10}" for i, n in enumerate(sorted(summary["layers"].unique()))}
    draw.curves(ax, summary, x="particles", y="mean_purity", group="layers", colours=colours,
                style_by="backend", ms=4)
    ax.set_xscale("log")
    ax.set_xlabel("Particles per event")
    ax.set_ylabel("Purity")
    ax.set_title("Mean purity of the matched tracks")
    ax.grid(True, which="both", alpha=0.3)
    draw.colour_style_legend(fig, colours, list(dict.fromkeys(summary["backend"])), "layers")
    fig.tight_layout()
    return fig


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
    titles = {"latency_gain": "Time of reading and shared steps, fewest threads",
              "throughput_gain": "Best throughput"}
    for ax, (column, title) in zip(axes, titles.items()):
        draw.heatmap(ax, _grid(ratios, column), log=True, cmap="RdBu", min_limit=0.05,
                     colorbar="log10 of the gain")
        ax.set_title(f"{title}: gain of {numerator} over {denominator}")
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
              ("res_pt_ratio", r"$\sigma(p_T)\,/\,p_T$ ratio", True))
    fig, axes = plt.subplots(2, 2, figsize=(15, 0.9 * diff["layers"].nunique() + 6))
    for ax, (column, title, ratio) in zip(axes.flat, panels):
        draw.heatmap(ax, _grid(diff, column), log=ratio,
                     colorbar="log10 of the ratio" if ratio else "Difference")
        ax.set_title(f"{title}, {numerator} " + ("/" if ratio else "-") + f" {denominator}")
    fig.tight_layout()
    return fig
