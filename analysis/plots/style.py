"""The look shared by all the pages of the report."""

import matplotlib

## Style of every plot: large text, legends without frame
STYLE = {
    "font.size": 14,
    "axes.titlesize": 15,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "legend.title_fontsize": 13,
    "legend.frameon": False,
    "legend.handlelength": 2.5,
    "lines.markersize": 4,
    "grid.alpha": 0.3,
}

## Marker and line style of every backend, the same on all the pages
BACKEND_STYLES = {"gpu": ("o", "-"), "traccc": ("o", "-"), "hough": ("D", "--")}


def apply_style():
    """Use `STYLE` for the plots drawn from now on."""
    matplotlib.rcParams.update(STYLE)


def backend_style(backend):
    """Marker and line style of a backend.

    Parameters
    ----------
    backend : str

    Returns
    -------
    (str, str)
    """
    return BACKEND_STYLES.get(backend, ("^", ":"))


def display_name(backend):
    """Name of a backend in the titles: with a capital letter.

    Examples
    --------
    >>> display_name("traccc")
    'Traccc'
    """
    return backend[:1].upper() + backend[1:]


def signed(value, digits=3):
    """Value with its sign, without a "-0.000" for what rounds to zero.

    Examples
    --------
    >>> signed(0.0123), signed(-0.00001)
    ('+0.012', '0.000')
    """
    text = f"{value:+.{digits}f}"
    return f"{0:.{digits}f}" if float(text) == 0 else text


def legend_text(label, stats_text=""):
    """Legend entry of a line: its name and its statistics.

    Parameters
    ----------
    label : str
        Name of the line, may be empty.
    stats_text : str, optional
        E.g. ``"width 0.01"``.

    Returns
    -------
    str or None
        ``None`` (no entry) if both are empty.

    Examples
    --------
    >>> legend_text("6 layers", "mean 1.02"), legend_text("", "")
    ('6 layers: mean 1.02', None)
    """
    return ": ".join(part for part in (label, stats_text) if part) or None


def finish_legend(ax, **kwargs):
    """Draw the legend of a panel only if some line has an entry.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    **kwargs
        Options of ``ax.legend``.
    """
    if ax.get_legend_handles_labels()[1]:
        ax.legend(**kwargs)


def shared_legend(fig, axes=None, max_columns=6):
    """One legend for all the panels of a page, centred below them.

    For the pages whose panels have the same entries: the legends of the
    panels are removed and every entry is shown once. Call it after
    ``fig.tight_layout()``; the legend is outside the figure, so the page
    must be saved with ``bbox_inches="tight"`` (as the report does).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    axes : iterable of matplotlib.axes.Axes, optional
        Panels whose entries are collected; all the axes by default.
    max_columns : int, optional
        Most entries in one row.
    """
    handles = {}
    for ax in fig.axes if axes is None else axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="upper center",
                   bbox_to_anchor=(0.5, 0.0), ncol=min(len(handles), max_columns))


def retitle(fig, prefix="", suffix=""):
    """Add text before and after the title of every panel of a page.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        A page; its axes without a title (the colour bars) are left as they are.
    prefix : str, optional
        Written before the titles, followed by ``": "``.
    suffix : str, optional
        Written after the titles, as it is.
    """
    for ax in fig.axes:
        if ax.get_title():
            ax.set_title(f"{prefix}: " * bool(prefix) + ax.get_title() + suffix)
    fig.tight_layout()
