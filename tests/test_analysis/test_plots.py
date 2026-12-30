"""Tests of the pages (plots/): what every page shows, from synthetic tables."""

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

import physics
import timing
from plots import comparison, primitives, reconstruction
from plots import timing as timing_pages
from plots.style import display_name, legend_text, retitle, shared_legend
from test_physics import fake_result
from test_timing import summaries


def titles(fig):
    """Titles of the panels of a page, without the axes that have none (colour bars)."""
    return [ax.get_title() for ax in fig.axes if ax.get_title()]


# --- style ---------------------------------------------------------------------------------

def test_formats():
    assert legend_text("a", "b") == "a: b" and legend_text("", "") is None
    assert display_name("hough") == "Hough"


def test_retitle():
    """Every panel with a title, not the others."""
    fig, axes = plt.subplots(1, 3)
    axes[0].set_title("Time per event")
    axes[1].set_title("Throughput")
    retitle(fig, prefix="Traccc", suffix=", 7 layers")
    assert [ax.get_title() for ax in axes] == ["Traccc: Time per event, 7 layers",
                                               "Traccc: Throughput, 7 layers", ""]


def test_shared_legend_one_entry_per_label():
    fig, axes = plt.subplots(1, 2)
    for ax in axes:
        ax.plot([0, 1], label="a")
        ax.plot([0, 1], label="b")
        ax.legend()
    shared_legend(fig)
    assert all(ax.get_legend() is None for ax in axes)
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["a", "b"]


# --- primitives ----------------------------------------------------------------------------

def test_curves_one_line_per_group():
    """In the order of the groups, sorted along x, with the colours asked for."""
    table = pd.DataFrame({"group": ["b", "b", "a", "a"], "x": [2, 1, 1, 2], "y": [4, 3, 2, 1]})
    _, ax = plt.subplots()
    primitives.curves(ax, table, label="run {}", colours={"a": "red"})
    assert [line.get_label() for line in ax.lines] == ["run b", "run a"]
    assert ax.lines[0].get_xdata().tolist() == [1, 2]
    assert ax.lines[1].get_color() == "red"


def test_curves_with_errors_and_styles():
    table = pd.DataFrame({"layers": [4, 4, 4, 4], "backend": ["traccc", "traccc", "hough", "hough"],
                          "x": [1, 2, 1, 2], "y": [1.0, 2.0, 3.0, 4.0], "e": 0.1})
    _, ax = plt.subplots()
    primitives.curves(ax, table, group="layers", style_by="backend", err="e")
    assert len(ax.containers) == 2                           # error bars
    assert [line.get_linestyle() for line in ax.lines[::3]] == ["-", "--"]


def test_histograms_and_heatmap():
    _, ax = plt.subplots()
    hist = physics.histograms({"a": [0.5, 1.5], "b": [1.5]}, [0, 1, 2])
    primitives.histograms(ax, hist, labels={"a": "A", "b": None})
    assert len(ax.patches) == 2
    assert ax.get_legend_handles_labels()[1] == ["A"]
    _, ax = plt.subplots()
    grid = pd.DataFrame([[1.0, np.nan], [0.5, 2.0]], index=[4, 6], columns=[10, 100])
    primitives.heatmap(ax, grid, log=True)
    assert not ax.texts                                      # colours only, no numbers
    assert [t.get_text() for t in ax.get_yticklabels()] == ["4", "6"]


def test_stacked_bars_skip_missing_components():
    _, ax = plt.subplots()
    table = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan], "c": [1.0, np.nan]})
    primitives.stacked_bars(ax, table, {"a": {}, "b": {}, "c": {}, "d": {}}, ["x", "y"])
    heights = [p.get_height() for p in ax.patches]
    assert heights == [1.0, 2.0, 1.0, 0.0]
    assert ax.patches[2].get_y() == 1.0                       # on top of "a"


# --- pages ---------------------------------------------------------------------------------

def physics_summary():
    rows = [{"backend": b, "layers": layers, "particles": p, "efficiency": 0.9,
             "fake_rate": 0.01, "duplicate_rate": 0.1, "reconstructable": 100,
             "mean_purity": 0.99, "mean_measurements": 7.0, "res_pt_rel": 0.01,
             "res_phi_mrad": 0.1, "res_theta_mrad": 0.2}
            for b in ("traccc", "hough") for layers in (4, 6) for p in (10, 100)]
    return pd.DataFrame(rows)


def test_rates():
    summary = physics_summary()
    rates = reconstruction.rates(summary[summary["backend"] == "traccc"])
    assert len(rates.axes) == 3
    assert [t.get_text() for t in rates.legends[0].get_texts()] == ["4 layers", "6 layers"]


def test_detail_pages():
    """All the pages with traccc; without chi2 for the Hough transform."""
    dist = physics.distributions({"4 layers": fake_result(seed=1), "6 layers": fake_result()})
    figs = reconstruction.detail_pages(dist, 100)
    assert len(figs) == 4
    assert all(t.endswith("\n100 particles per event") for f in figs for t in titles(f))
    assert all(ax.get_xscale() == "linear" for f in figs for ax in f.axes)
    hough = {"4 layers": fake_result(fitted=False)}
    assert len(reconstruction.detail_pages(physics.distributions(hough), 100)) == 3


def test_zoomed_limits():
    """A margin around the points, never below 0."""
    bottom, top = reconstruction.zoomed_limits(0.90, 0.99)
    assert bottom < 0.90 and 0.99 < top
    bottom, top = reconstruction.zoomed_limits(0.999, 0.9995)
    assert top - bottom >= 0.01
    assert reconstruction.zoomed_limits(np.nan, np.nan)[0] == 0.0


def timing_table(backend):
    """Runs of one backend, with the columns of the timing pages."""
    table = summaries().assign(t_event_err_ms=0.1, t_read_ms=1.0, t_seeding_ms=1.0,
                               t_output_ms=0.5)
    n = table["particles"]
    table = table.assign(n_spacepoints=9 * n, n_seeds=2 * n, n_found_tracks=n, n_fitted_tracks=n)
    return table[table["backend"] == backend]


def test_timing_thread_pages():
    """Against the particles and the layers, one line per threads; no steps for the Hough."""
    figs = timing_pages.thread_pages(timing_table("traccc"), [6], 100, "traccc")
    assert [titles(f) for f in figs] == [
        [f"Time per event (file reading and output included)\n{which}",
         f"Throughput (file reading and output included)\n{which}"]
        for which in ("6 layers", "100 particles per event")] + [
            ["Time per step, 1 thread\n6 layers", "Time per step, 8 threads\n6 layers"]]
    for fig, x in zip(figs, ([10, 100], [4, 6])):
        assert len(fig.axes) == 2 and not fig.axes[0].child_axes      # a single x axis
        assert [line.get_xdata().tolist() for line in fig.axes[0].lines] == [x, x]
        assert [t.get_text() for t in fig.legends[0].get_texts()] == ["1 thread", "8 threads"]
    assert len(timing_pages.thread_pages(timing_table("hough"), [6], 100, "hough")) == 2
    assert len(timing_pages.thread_pages(timing_table("hough"), [], 100, "hough")) == 3


def test_breakdowns_show_reading_and_output():
    fig = timing_pages.breakdowns({"1 thread": timing_table("traccc").head(2)})
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert {"File reading", "Seeding", "Output"} == set(labels)


def test_breakdowns_two_panels_per_row():
    """Eight numbers of threads: four rows of two panels."""
    table = timing_table("traccc")
    fig = timing_pages.breakdowns({f"{n} threads": table.head(2) for n in range(8)})
    grid = fig.axes[0].get_subplotspec().get_gridspec()
    assert (grid.nrows, grid.ncols) == (4, 2)


def test_timing_layer_pages():
    """Particles on x, one line per detector."""
    traccc = timing_table("traccc")
    figs = timing_pages.layer_pages(traccc, timing.best_throughput(traccc), "traccc")
    assert len(figs) == 5
    assert titles(figs[0]) == ["Spacepoints", "Seeds", "Found tracks", "Fitted tracks"]
    for ax, factor in zip(figs[0].axes, (9, 2, 1, 1)):
        assert ax.get_xlabel() == "Particles per event"
        assert [line.get_ydata().tolist() for line in ax.lines] == [[10 * factor, 100 * factor]] * 2
    assert [t.get_text() for t in figs[0].legends[0].get_texts()] == ["4 layers", "6 layers"]
    assert [ax.get_xlabel() for ax in figs[-1].axes] == ["Occupancy"] * 2
    assert titles(figs[1]) == [f"{name}, 1 thread\n(file reading and output included)"
                               for name in ("Median time per event", "Throughput")]
    single = traccc[traccc["threads"] == 1].sort_values(["layers", "particles"])
    assert [y for line in figs[1].axes[1].lines for y in line.get_ydata()] == \
        single["events_per_s"].tolist()
    assert [t.get_text() for t in figs[1].legends[0].get_texts()] == ["4 layers", "6 layers"]
    throughput = figs[3].axes[0]
    assert [line.get_label() for line in throughput.lines] == ["4 layers: 8 threads",
                                                                "6 layers: 8 threads"]
    assert throughput.lines[0].get_xdata().tolist() == [10, 100]
    hough = timing_table("hough")
    assert len(timing_pages.layer_pages(hough, timing.best_throughput(hough), "hough")) == 2


def test_best_threads_text():
    """One number if constant, otherwise where it changes."""
    best = pd.DataFrame({"particles": [50, 5, 10], "best_threads": [16, 8, 8]})
    assert timing_pages.best_threads_text(best) == "8 threads, 16 from 50 particles"
    assert timing_pages.best_threads_text(best.iloc[1:]) == "8 threads"


def test_comparison_pages():
    summary = physics_summary()
    fig = comparison.purity(summary)
    assert len(fig.axes) == 1
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["4 layers", "6 layers",
                                                                  "traccc", "hough"]
    diff = physics.backend_differences(summary, "traccc", "hough")
    assert len(comparison.physics_differences(diff, "traccc", "hough").axes) == 8   # + bars
    table = summaries()
    ratios = timing.ratio_map(table, timing.best_throughput(table), "traccc", "hough")
    assert len(comparison.timing_ratios(ratios, "traccc", "hough").axes) == 4
    assert comparison.timing_ratios(ratios.iloc[:0], "traccc", "hough") is None


@pytest.mark.parametrize("view", ["xy", "rz"])
def test_detector_pages(tmp_path, view):
    from plots import detector as detector_pages   # pylint: disable=import-outside-toplevel
    import detector                                 # pylint: disable=import-outside-toplevel
    from synthetic import write_detector            # pylint: disable=import-outside-toplevel
    write_detector(tmp_path, n_events=3)
    hits = detector.read_hits(tmp_path, [0, 1, 2])
    fig = detector_pages.event(hits[hits["event"] == 0], detector.particle_pt(tmp_path, 0),
                               [30.0, 70.0], view)
    assert "Event 0: 6 particles, 18 hits" in fig.axes[0].get_title()
    assert "3 events" in detector_pages.hit_density(hits, view, 3).axes[0].get_title()
