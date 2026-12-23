"""The few kinds of panel the pages are made of.

Every function draws one kind of panel from a table in one of the shapes of
`physics` (curves: ``group, x, y``; histograms: ``group, lo, hi, value``) or
from a summary table, so that all the pages look the same. They take the
axes to draw on and return nothing, except `table_page`, a whole page.
"""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from plots.style import TABLE_TITLE, backend_style


def _colour(colours, name, index):
    """Colour of a line: from the mapping if given, else the colour cycle."""
    return colours[name] if colours and name in colours else f"C{index % 10}"


def curves(ax, table, x="x", y="y", group="group", label="{}", err=None, colours=None,
           style_by=None, **kwargs):
    """One line per group, in the order in which the groups first appear.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    table : pandas.DataFrame
    x, y : str, optional
        Columns of the coordinates.
    group : str, optional
        Column of the groups; one line, one colour each.
    label : str or None, optional
        Legend entry, ``{}`` replaced by the group; ``None`` for no entry.
    err : str or (str, str), optional
        Column of the symmetric error, or columns of the lower and upper
        errors: drawn as error bars.
    colours : dict, optional
        Group -> colour; the colour cycle by default.
    style_by : str, optional
        Column (the backend) that sets marker and line style
        (`plots.style.backend_style`); one line per group and value.
    **kwargs
        Options of the lines (default marker ``o``).
    """
    kwargs = {"marker": "o", **kwargs}
    keys = [group] if style_by is None else [group, style_by]
    names = list(dict.fromkeys(table[group]))
    for key, g in table.groupby(keys, sort=False):
        name = key[0] if isinstance(key, tuple) else key
        g = g.sort_values(x, kind="stable")
        style = dict(kwargs, color=_colour(colours, name, names.index(name)))
        if style_by is not None:
            style["marker"], style["ls"] = backend_style(key[1])
        if label is not None and style_by is None:
            style["label"] = label.format(name)
        if err is None:
            ax.plot(g[x], g[y], **style)
        else:
            yerr = g[err] if isinstance(err, str) else [g[err[0]], g[err[1]]]
            ax.errorbar(g[x], g[y], yerr=yerr, capsize=3, **style)


def histograms(ax, table, labels=None, colours=None, **kwargs):
    """One step histogram per group.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    table : pandas.DataFrame
        group, lo, hi, value.
    labels : dict, optional
        Group -> legend entry (``None`` for none); the group by default.
    colours : dict, optional
        Group -> colour; the colour cycle by default.
    **kwargs
        Options of ``ax.stairs``.
    """
    for i, (name, g) in enumerate(table.groupby("group", sort=False)):
        edges = np.append(g["lo"].to_numpy(), g["hi"].iloc[-1])
        ax.stairs(g["value"].to_numpy(), edges, linewidth=1.5,
                  label=labels.get(name) if labels is not None else name,
                  color=_colour(colours, name, i), **kwargs)


def heatmap(ax, grid, text, log=False, cmap="RdBu_r", min_limit=1e-3, colorbar=""):
    """Map of a quantity on two variables, with the value written in every cell.

    The colour scale is symmetric around zero (around one for ``log``).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    grid : pandas.DataFrame
        Values; the index is drawn on y (barrel layers), the columns on x
        (particles per event).
    text : callable
        Value -> text written in its cell.
    log : bool, optional
        Colour by the log10 of the values (for ratios).
    cmap : str, optional
    min_limit : float, optional
        Smallest half range of the colour scale.
    colorbar : str, optional
        Label of the colour bar.
    """
    values = grid.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        shown = np.log10(values) if log else values
    limit = np.nanmax(np.abs(shown)) if np.isfinite(shown).any() else 1.0
    limit = max(limit, min_limit)
    # pcolormesh, not imshow: matplotlib can draw these small images in the PDF
    # as diagonal bands that do not match the cells
    image = ax.pcolormesh(np.arange(grid.shape[1] + 1) - 0.5, np.arange(grid.shape[0] + 1) - 0.5,
                          shown, cmap=cmap,
                          norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit))
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if np.isfinite(values[i, j]):
                ax.text(j, i, text(values[i, j]), ha="center", va="center", fontsize=8)
    ax.set_xticks(range(grid.shape[1]), [f"{p:g}" for p in grid.columns])
    ax.set_yticks(range(grid.shape[0]), [f"{n}" for n in grid.index])
    ax.set_xlabel("Particles per event")
    ax.set_ylabel("Barrel layers")
    ax.figure.colorbar(image, ax=ax, label=colorbar)


def stacked_bars(ax, table, components, labels):
    """One bar per row of a table, stacked from its components.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    table : pandas.DataFrame
    components : dict
        Column -> options of ``ax.bar`` (label, color, ...); the columns
        missing or empty in the table are skipped.
    labels : list of str
        Text under every bar.
    """
    x = np.arange(len(table))
    bottom = np.zeros(len(table))
    for column, options in components.items():
        if column in table and table[column].notna().any():
            height = table[column].fillna(0).to_numpy()
            ax.bar(x, height, bottom=bottom, **options)
            bottom += height
    ax.set_xticks(x, labels)


def colour_style_legend(fig, colours, backends, colour_label):
    """Legend below the panels: colour = a variable, line style and marker = backend.

    One entry per colour and one per backend, instead of one per line.
    Call ``fig.tight_layout(rect=(0, 0.09, 1, 1))`` after it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    colours : dict
        Value (e.g. barrel layers) -> colour.
    backends : iterable of str
    colour_label : str
        Unit of the colour values, written after them.
    """
    by_colour = [Line2D([], [], color=c, lw=2, label=f"{v:g} {colour_label}")
                 for v, c in colours.items()]
    by_style = [Line2D([], [], color="k", marker=backend_style(b)[0], ls=backend_style(b)[1],
                       ms=4, label=b) for b in backends]
    fig.legend(handles=by_colour + by_style, loc="lower center", bbox_to_anchor=(0.5, 0.025),
               ncol=len(by_colour) + len(by_style), handlelength=3, frameon=False)


def table_page(headers, cells, title, note="", col_width=1.3):
    """Page with a table, one header row.

    Parameters
    ----------
    headers : list of str
    cells : list of list of str
    title : str
    note : str, optional
        Text under the table.
    col_width : float, optional
        Width of a column in inches.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(max(8.0, col_width * len(headers)),
                                    0.36 * len(cells) + 1.6))
    ax.axis("off")
    table = ax.table(cellText=cells, colLabels=headers, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.45)
    # Columns as wide as their longest text: the rates with their errors are long
    table.auto_set_column_width(list(range(len(headers))))
    for (i, _), cell in table.get_celld().items():
        cell.set_edgecolor("0.75")
        if i == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("0.93")
            cell.set_height(cell.get_height() * 1.9)
    ax.set_title(title, **TABLE_TITLE)
    if note:
        ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top",
                fontsize=8, color="0.3")
    return fig
