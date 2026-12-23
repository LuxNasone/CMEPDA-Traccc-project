"""Pages that compare the backends: physics and timing side by side."""

from matplotlib import pyplot as plt

from plots import primitives as draw
from plots.style import fmt, signed

## Resolutions drawn against the particles: column, label
RESOLUTIONS = (("res_pt_rel", r"Relative $p_T$ resolution"),
               ("res_phi_mrad", r"$\phi$ resolution [mrad]"),
               ("res_theta_mrad", r"$\theta$ resolution [mrad]"))


def against_particles(summary, panels, title, figsize):
    """Summary numbers against the particles, every backend and detector.

    Colour: barrel layers; marker and line style: backend.

    Parameters
    ----------
    summary : pandas.DataFrame
        Physics summaries of all the runs.
    panels : sequence of (str, str, bool)
        Column, label and log scale of every panel.
    title : str
    figsize : (float, float)

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, len(panels), figsize=figsize, squeeze=False)
    colours = {n: f"C{i % 10}" for i, n in enumerate(sorted(summary["layers"].unique()))}
    for ax, (column, label, log) in zip(axes[0], panels):
        draw.curves(ax, summary, x="particles", y=column, group="layers", colours=colours,
                    style_by="backend", ms=4)
        ax.set_xscale("log")
        ax.set_xlabel("Particles per event")
        ax.set_ylabel(label)
        # Zero values (e.g. exact tracks) cannot be drawn in log scale
        if log and (summary[column] > 0).any():
            ax.set_yscale("log")
        ax.set_title(label)
        ax.grid(True, which="both", alpha=0.3)
    draw.colour_style_legend(fig, colours, list(dict.fromkeys(summary["backend"])), "layers")
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig


def resolutions(summary):
    """Resolutions of pT, phi and theta against the particles, every backend."""
    return against_particles(
        summary, [(column, label, True) for column, label in RESOLUTIONS],
        "Resolution against the particles (matched tracks, half of the 16-84% interval); "
        "colour: layers, line and marker: backend", (16, 5))


def purity(summary):
    """Mean purity of the matched tracks against the particles, every backend."""
    return against_particles(
        summary, [("mean_purity", "Purity of the matched tracks (mean)", False)],
        "Purity against the particles; colour: layers, line and marker: backend", (8, 5))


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
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.5 * ratios["layers"].nunique() + 3.5))
    titles = {"latency_gain": "Time per event, fewest threads (latency)",
              "throughput_gain": "Best throughput over the threads"}
    for ax, (column, title) in zip(axes, titles.items()):
        draw.heatmap(ax, _grid(ratios, column), text=lambda v: f"{v:.2g}", log=True,
                     cmap="RdBu", min_limit=0.05,
                     colorbar=f"log10 gain of {numerator} over {denominator}")
        ax.set_title(title)
    fig.suptitle(f"Where {numerator} is faster (blue, > 1) or slower (red, < 1) "
                 f"than {denominator}")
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
    fig, axes = plt.subplots(2, 2, figsize=(13, 0.9 * diff["layers"].nunique() + 6))
    for ax, (column, title, ratio) in zip(axes.flat, panels):
        draw.heatmap(ax, _grid(diff, column), text=(lambda v: f"{v:.3g}") if ratio else signed,
                     log=ratio, colorbar="log10 of the ratio" if ratio else "difference")
        ax.set_title(f"{title}, {numerator} " + ("/" if ratio else "-") + f" {denominator}")
    fig.suptitle(f"Physics performance, {numerator} against {denominator}: red where "
                 f"{numerator} is higher")
    fig.tight_layout()
    return fig


def cost_table(costs, particles):
    """Final table: time, throughput and physics of every backend and detector.

    Parameters
    ----------
    costs : pandas.DataFrame
        From `timing.cost_table`.
    particles : int
        Multiplicity of the table.

    Returns
    -------
    matplotlib.figure.Figure or None
    """
    c = costs[costs["particles"] == particles].sort_values(["layers", "backend"])
    if c.empty:
        return None
    headers = ["Layers", "Backend", "Time per event\n1 thread [ms]",
               "Best throughput\n[events/s]", "Efficiency", "Fake rate", "Duplicate rate",
               "Rel. $p_T$\nresolution", r"$\phi$ res." "\n[mrad]"]
    cells = [[f"{r['layers']:g}", r["backend"], fmt(r["t_reco_ms"]),
              fmt(r["best_events_per_s"]), fmt(r["efficiency"], ".4f"),
              fmt(r["fake_rate"], ".4f"), fmt(r["duplicate_rate"], ".4f"),
              fmt(r["res_pt_rel"]), fmt(r["res_phi_mrad"])]
             for _, r in c.iterrows()]
    note = (f"{particles} particles per event. Time per event: reconstruction steps only, "
            "fewest threads; best throughput over the threads, file reading included.")
    return draw.table_page(headers, cells, "Timing and physics performance: summary", note,
                           col_width=1.4)
