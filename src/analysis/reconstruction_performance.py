"""Physics performance of the reconstruction.

Efficiency, fake and duplicate rates, resolution of the track parameters and
quality of the fit, from the comparison of the reconstructed tracks with the
truth of the simulation:

1. every reconstructed measurement (module + local position) is matched to the
   closest true measurement on the same module, within ``--tolerance-mm``;
2. a true measurement leads to its simulated hit (measurement-simhit-map) and
   the hit to its particle;
3. a track belongs to the particle that produced at least ``--min-fraction``
   of its measurements; the best track of a particle (highest purity, then
   most measurements) is *matched*, the others are *duplicates*; a track with
   no such particle is a *fake*;
4. a particle is reconstructable if it is charged, has pT above ``--min-pt``
   and at least ``--min-hits`` true measurements; the efficiency is the
   fraction of them with a matched track.

The track parameters (phi, theta, q/p, hence pT) are those of the fit on the
surface of the first measurement of the track, and are compared with the true
momentum of the simulated hit on the same surface. With the covariance of the
fit in the tracks file (``cov_<a>_<b>``) the pulls are drawn and fitted with a
Gaussian. The quality of the fit is checked with the p-value (KS test against
the uniform distribution) and with the mean chi2 against ndf, which tells a
wrong count of the degrees of freedom from wrong measurement errors.

Rates and efficiencies have Clopper-Pearson (exact binomial) 68% intervals.

Usage::

    python src/analysis/reconstruction_performance.py \\
        --tracks data/GPU/layers_7/reco_traccc/threads_1/run_1000/tracks \\
        --truth data/simulation/layers_7/run_1000
    python src/analysis/reconstruction_performance.py data/GPU/layers_7/reco_traccc/threads_1 \\
        --data data/simulation/layers_7 --jobs 8
"""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy import stats

from common import (clopper_pearson, gaussian_core_fit, robust_width, save_plots,
                    save_provenance, tqdm)

## Name of the track folders of the old layout: <backend>_run_<N>_tracks
TRACKS_FOLDER = re.compile(r"(?P<backend>\w+?)_(?P<run>run_(?P<n>\d+))_tracks")

## Run folder of the layout of run_reco.sh (run_<N>/tracks) and of the Hough
## transform (run_<N>/hough)
RUN_FOLDER = re.compile(r"run_(?P<n>\d+)")
TRACK_SUBFOLDERS = ("tracks", "hough")

## Name of the event files: event000000003-<kind>.csv
EVENT_FILE = re.compile(r"event(\d+)-tracks\.csv")

## Parameters of the pulls: column, axis label
PULLS = (("pull_phi", r"$\phi$"), ("pull_theta", r"$\theta$"), ("pull_qop", r"$q/p$"),
         ("pull_pt", r"$p_T$"))

## Covariance columns needed by the pulls (pT also needs theta - q/p)
COV_COLUMNS = ("cov_phi_phi", "cov_theta_theta", "cov_qop_qop", "cov_theta_qop")

## Residuals of the fitted parameters: column, axis label, title, scale to the
## unit of the tables
RESIDUALS = (("rel_pt",
              r"$(p_T^{\mathrm{reco}} - p_T^{\mathrm{true}})\,/\,p_T^{\mathrm{true}}$",
              r"Relative $p_T$ resolution"),
             ("res_phi", r"$\phi_{\mathrm{reco}} - \phi_{\mathrm{true}}$ [rad]",
              r"$\phi$ resolution"),
             ("res_theta", r"$\theta_{\mathrm{reco}} - \theta_{\mathrm{true}}$ [rad]",
              r"$\theta$ resolution"))

## Smallest number of tracks in a bin of the resolution plots
MIN_TRACKS_PER_BIN = 50


def event_path(folder, event, kind):
    """Path of one file of an event.

    Parameters
    ----------
    folder : pathlib.Path
        Folder of the event files.
    event : int
        Event number.
    kind : str
        hits, measurements, tracks, ...

    Returns
    -------
    pathlib.Path

    Examples
    --------
    >>> event_path(Path("run_10"), 3, "hits").name
    'event000000003-hits.csv'
    """
    return folder / f"event{event:09d}-{kind}.csv"


def read_truth(folder, event):
    """Truth of one event: true measurements with their particle, and particles.

    Parameters
    ----------
    folder : pathlib.Path
        Simulated run folder.
    event : int
        Event number.

    Returns
    -------
    (pandas.DataFrame, pandas.DataFrame)
        Measurements with geometry_id, local0, local1, particle_id and the true
        momentum (tpx, tpy, tpz) of the hit; particles with particle_id, q, pt,
        eta, p and n_true_meas.
    """
    meas = pd.read_csv(event_path(folder, event, "measurements"),
                       usecols=["measurement_id", "geometry_id", "local0", "local1"])
    links = pd.read_csv(event_path(folder, event, "measurement-simhit-map"))
    hits = pd.read_csv(event_path(folder, event, "hits"),
                       usecols=["particle_id", "tpx", "tpy", "tpz"])
    hits["hit_id"] = np.arange(len(hits))   # hit_id = row of the hits file
    meas = meas.merge(links, on="measurement_id").merge(hits, on="hit_id")

    particles = pd.read_csv(event_path(folder, event, "particles_initial"),
                            usecols=["particle_id", "px", "py", "pz", "q"])
    particles["pt"] = np.hypot(particles["px"], particles["py"])
    particles["p"] = np.sqrt(particles["pt"] ** 2 + particles["pz"] ** 2)
    particles["eta"] = np.arcsinh(particles["pz"] / particles["pt"].where(particles["pt"] > 0))
    n_meas = meas.groupby("particle_id").size().rename("n_true_meas")
    particles = particles.merge(n_meas, left_on="particle_id", right_index=True, how="left")
    particles["n_true_meas"] = particles["n_true_meas"].fillna(0).astype(int)
    return meas, particles


def match_measurements(reco, truth, tolerance):
    """Match every reconstructed measurement to the closest true one.

    Parameters
    ----------
    reco : pandas.DataFrame
        Track measurements (track_id, geometry_id, local0, local1).
    truth : pandas.DataFrame
        True measurements (`read_truth`).
    tolerance : float
        Maximum distance in mm on the same module.

    Returns
    -------
    pandas.DataFrame
        ``reco`` with particle_id (NaN if not matched), dist and the true
        momentum of the matched hit.
    """
    reco = reco.reset_index(drop=True).rename_axis("reco_row").reset_index()
    pairs = reco.merge(truth, on="geometry_id", suffixes=("", "_true"))
    pairs["dist"] = np.hypot(pairs["local0"] - pairs["local0_true"],
                             pairs["local1"] - pairs["local1_true"])
    pairs = pairs[pairs["dist"] <= tolerance]
    best = pairs.loc[pairs.groupby("reco_row")["dist"].idxmin(),
                     ["reco_row", "particle_id", "dist", "tpx", "tpy", "tpz"]]
    return reco.merge(best, on="reco_row", how="left")


def classify_tracks(tracks, min_fraction):
    """Label every track as matched, duplicate or fake.

    Among the tracks of the same particle the matched one is the purest, and
    for the same purity the longest: the choice must not depend on the order
    in which the reconstruction writes the tracks.

    Parameters
    ----------
    tracks : pandas.DataFrame
        Tracks with particle_id (majority particle), purity and n_meas.
    min_fraction : float
        Minimum purity of a matched track.

    Returns
    -------
    pandas.DataFrame
        ``tracks`` with the columns matched and category, in the input order.
    """
    tracks = tracks.copy()
    tracks["matched"] = tracks["purity"] >= min_fraction
    tracks.loc[~tracks["matched"], "particle_id"] = np.nan
    tracks["category"] = np.where(tracks["matched"], "matched", "fake")
    ranked = tracks.sort_values(["purity", "n_meas"], ascending=False, kind="stable")
    dup = ranked["matched"] & ranked.duplicated("particle_id", keep="first")
    tracks.loc[dup[dup].index, "category"] = "duplicate"
    return tracks


def analyse_event(tracks_folder, truth_folder, event, args):
    """Match the tracks of one event to the particles.

    Parameters
    ----------
    tracks_folder : pathlib.Path
        Folder with the reconstructed tracks.
    truth_folder : pathlib.Path
        Simulated run folder.
    event : int
        Event number.
    args : argparse.Namespace
        Options tolerance_mm, min_fraction, min_pt, min_hits.

    Returns
    -------
    (pandas.DataFrame, pandas.DataFrame)
        One row per track with its particle, purity, category and true
        parameters; one row per particle with reconstructable and found.
    """
    truth, particles = read_truth(truth_folder, event)
    tracks = pd.read_csv(event_path(tracks_folder, event, "tracks"))
    reco = pd.read_csv(event_path(tracks_folder, event, "track-measurements"))
    reco = match_measurements(reco, truth, args.tolerance_mm)

    # Majority particle of every track and the fraction of its measurements
    counts = (reco.dropna(subset=["particle_id"])
                  .groupby(["track_id", "particle_id"]).size().rename("n").reset_index())
    best = counts.loc[counts.groupby("track_id")["n"].idxmax()]
    n_meas = reco.groupby("track_id").agg(n_meas=("geometry_id", "size"),
                                          n_meas_matched=("particle_id", "count"))
    tracks = (tracks.merge(n_meas, left_on="track_id", right_index=True, how="left")
                    .merge(best[["track_id", "particle_id", "n"]], on="track_id", how="left"))
    tracks["purity"] = (tracks["n"] / tracks["n_meas"]).fillna(0.0)
    tracks = classify_tracks(tracks, args.min_fraction)

    # Truth on the surface of the parameters: the first measurement of the track
    first = reco.groupby("track_id").first()[["tpx", "tpy", "tpz"]]
    tracks = tracks.merge(first, left_on="track_id", right_index=True, how="left")
    tracks = tracks.merge(particles[["particle_id", "q", "pt", "eta", "n_true_meas"]],
                          on="particle_id", how="left", suffixes=("", "_true"))

    particles["reconstructable"] = ((particles["q"] != 0)
                                    & (particles["pt"] > args.min_pt)
                                    & (particles["n_true_meas"] >= args.min_hits))
    found = set(tracks.loc[tracks["matched"], "particle_id"].dropna().astype(int))
    particles["found"] = particles["particle_id"].isin(found)
    tracks["event"] = event
    particles["event"] = event
    return tracks, particles


def _analyse_one(event, tracks_folder, truth_folder, args):
    """`analyse_event` with the event first, for `ProcessPoolExecutor.map`.

    Parameters
    ----------
    event : int
    tracks_folder, truth_folder : pathlib.Path
    args : argparse.Namespace

    Returns
    -------
    (pandas.DataFrame, pandas.DataFrame)
    """
    return analyse_event(tracks_folder, truth_folder, event, args)


def analyse_run(tracks_folder, truth_folder, args):
    """Analyse all the events of one run, in parallel processes if asked.

    The events are independent and the work is CPU bound (pandas merges), so
    processes rather than threads are used: threads would be serialized by
    the GIL.

    Parameters
    ----------
    tracks_folder : pathlib.Path
        Folder ``<backend>_run_<N>_tracks``.
    truth_folder : pathlib.Path
        Simulated run folder.
    args : argparse.Namespace
        Command line options (``jobs`` processes).

    Returns
    -------
    (pandas.DataFrame, pandas.DataFrame)
        Tracks and particles of all the events.
    """
    events = sorted(int(m.group(1)) for p in tracks_folder.glob("event*-tracks.csv")
                    if (m := EVENT_FILE.fullmatch(p.name)))
    if not events:
        raise SystemExit(f"No tracks in {tracks_folder}")
    work = partial(_analyse_one, tracks_folder=tracks_folder,
                   truth_folder=truth_folder, args=args)
    desc = f"{tracks_folder.name:24s}"
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(tqdm(pool.map(work, events, chunksize=4),
                                desc=desc, total=len(events)))
    else:
        results = [work(e) for e in tqdm(events, desc=desc)]
    tracks = pd.concat([r[0] for r in results], ignore_index=True)
    particles = pd.concat([r[1] for r in results], ignore_index=True)
    return tracks, particles


def add_residuals(tracks):
    """Residuals of the fitted parameters for the matched tracks.

    Parameters
    ----------
    tracks : pandas.DataFrame
        Tracks (`analyse_event`).

    Returns
    -------
    pandas.DataFrame
        The matched tracks with res_phi, res_theta (rad), rel_pt (relative
        pT) and pt_hit (true pT at the first measurement).
    """
    t = tracks[tracks["category"] == "matched"].dropna(subset=["tpx"]).copy()
    p_true = np.sqrt(t["tpx"] ** 2 + t["tpy"] ** 2 + t["tpz"] ** 2)
    phi_true = np.arctan2(t["tpy"], t["tpx"])
    theta_true = np.arccos(np.clip(t["tpz"] / p_true, -1, 1))
    t["res_phi"] = np.angle(np.exp(1j * (t["phi"] - phi_true)))   # wrapped to [-pi, pi]
    t["res_theta"] = t["theta"] - theta_true
    pt_reco = np.sin(t["theta"]) / np.abs(t["qop"])
    pt_true = np.hypot(t["tpx"], t["tpy"])
    t["rel_pt"] = (pt_reco - pt_true) / pt_true
    t["pt_hit"] = pt_true
    return t


def has_covariance(tracks):
    """Tell whether the tracks have the covariance of the fit.

    Parameters
    ----------
    tracks : pandas.DataFrame

    Returns
    -------
    bool
    """
    return set(COV_COLUMNS).issubset(tracks.columns)


def add_pulls(t):
    """Pulls of the fitted parameters, from the covariance of the fit.

    Parameters
    ----------
    t : pandas.DataFrame
        Matched tracks with residuals (`add_residuals`) and covariance.

    Returns
    -------
    pandas.DataFrame
        ``t`` with pull_phi, pull_theta, pull_qop and pull_pt; NaN for the
        tracks with a non positive variance.
    """
    t = t.copy()
    p_true = np.sqrt(t["tpx"] ** 2 + t["tpy"] ** 2 + t["tpz"] ** 2)
    t["res_qop"] = t["qop"] - t["q"] / p_true

    def error(name):
        var = t[f"cov_{name}_{name}"]
        return np.sqrt(var.where(var > 0))

    t["pull_phi"] = t["res_phi"] / error("phi")
    t["pull_theta"] = t["res_theta"] / error("theta")
    t["pull_qop"] = t["res_qop"] / error("qop")

    # pT = sin(theta) / |q/p|: error propagated with the theta - q/p block
    abs_qop = np.abs(t["qop"])
    d_theta = np.cos(t["theta"]) / abs_qop
    d_qop = -np.sin(t["theta"]) * np.sign(t["qop"]) / t["qop"] ** 2
    var_pt = (d_theta ** 2 * t["cov_theta_theta"] + d_qop ** 2 * t["cov_qop_qop"]
              + 2 * d_theta * d_qop * t["cov_theta_qop"])
    pt_reco = np.sin(t["theta"]) / abs_qop
    t["pull_pt"] = (pt_reco - t["pt_hit"]) / np.sqrt(var_pt.where(var_pt > 0))
    return t


def fit_quality(tracks):
    """Chi2 of the fitted tracks, with the checks of its distribution.

    If the tracks file has no chi2 column, it is recovered from the p-value
    as ``chi2 = isf(p, ndf)``, which is exact.

    Parameters
    ----------
    tracks : pandas.DataFrame
        Tracks with ndf and pval (chi2 optional) and n_meas.

    Returns
    -------
    (pandas.DataFrame, dict)
        The tracks with ndf > 0 and a p-value, with the column chi2 (and
        pt_fit, the pT given by the fit, if the tracks have qop and theta);
        and the checks: KS statistic and p-value of the p-values against the uniform
        distribution, mean chi2/ndf, slope and offset of the mean chi2 against
        ndf (1 and 0 if both the errors and ndf are right), most common
        ``ndf - 2 n_meas`` (-5 for 2D measurements and 5 parameters), and
        the largest difference between the p-value of the file and the one
        recomputed from chi2 (only with a chi2 column). Empty if no track
        has ndf > 0.
    """
    if not {"ndf", "pval"}.issubset(tracks.columns):
        return pd.DataFrame(), {}
    t = tracks[(tracks["ndf"] > 0) & tracks["pval"].notna()].copy()
    if t.empty:
        return t, {}
    checks = {}
    if "chi2" in t:
        checks["pval_mismatch"] = float(np.max(np.abs(stats.chi2.sf(t["chi2"], t["ndf"])
                                                      - t["pval"])))
    else:
        t["chi2"] = stats.chi2.isf(t["pval"].clip(1e-300, 1.0), t["ndf"])
    if {"qop", "theta"}.issubset(t.columns):
        t["pt_fit"] = np.sin(t["theta"]) / np.abs(t["qop"])
    ks = stats.kstest(t["pval"], "uniform")
    checks["ks_statistic"] = float(ks.statistic)
    checks["ks_pvalue"] = float(ks.pvalue)
    checks["chi2_ndf_mean"] = float((t["chi2"] / t["ndf"]).mean())
    # E[chi2] = ndf for a correct fit: a slope below 1 means overestimated
    # errors, an offset means a wrong count of the degrees of freedom
    means = t.groupby("ndf")["chi2"].agg(["mean", "std", "size"])
    means = means[means["size"] >= 10]
    if len(means) >= 2:
        weights = np.sqrt(means["size"]) / means["std"].clip(lower=1e-9)
        slope, offset = np.polyfit(means.index.to_numpy(float), means["mean"], 1, w=weights)
        checks["chi2_slope"], checks["chi2_offset"] = float(slope), float(offset)
    if "n_meas" in t:
        checks["ndf_minus_2nmeas"] = int((t["ndf"] - 2 * t["n_meas"]).mode().iloc[0])
    return t, checks


def fit_summary(residuals):
    """Resolutions and pulls of the matched tracks of one run.

    Parameters
    ----------
    residuals : pandas.DataFrame
        Matched tracks with residuals and, if available, pulls.

    Returns
    -------
    dict
        Robust widths of the residuals (pT relative, phi and theta in mrad);
        for every pull its robust width and median, and mean and sigma of a
        Gaussian fit of the core with their errors.
    """
    out = {"res_pt_rel": robust_width(residuals["rel_pt"]),
           "res_phi_mrad": 1e3 * robust_width(residuals["res_phi"]),
           "res_theta_mrad": 1e3 * robust_width(residuals["res_theta"])}
    for column, _ in PULLS:
        values = residuals[column] if column in residuals else pd.Series(dtype=float)
        out[f"{column}_width"] = robust_width(values)
        out[f"{column}_median"] = values.median() if len(values) else np.nan
        fit = gaussian_core_fit(values)
        out[f"{column}_mu"], out[f"{column}_mu_err"] = fit["mu"], fit["mu_err"]
        out[f"{column}_sigma"], out[f"{column}_sigma_err"] = fit["sigma"], fit["sigma_err"]
    return out


def summarize(tracks, particles):
    """Efficiency, fake and duplicate rates of one run.

    Parameters
    ----------
    tracks : pandas.DataFrame
    particles : pandas.DataFrame

    Returns
    -------
    dict
        Counts and rates; every rate has Clopper-Pearson 68% errors
        ``<rate>_lo`` and ``<rate>_hi``, and the normal-approximation
        binomial error ``<rate>_err``.
    """
    rec = particles[particles["reconstructable"]]
    n_rec, n_found = len(rec), int(rec["found"].sum())
    n_tracks = len(tracks)
    # fit_outcome = 1 is traccc's SUCCESS; without the column (Hough) every
    # track counts as fitted
    n_fit_ok = int((tracks["fit_outcome"] == 1).sum()) if "fit_outcome" in tracks else n_tracks

    out = {"events": particles["event"].nunique() if "event" in particles else 1,
           "particles_total": len(particles),
           "charged": (int((particles["q"] != 0).sum()) if "q" in particles
                       else len(particles)),
           "true_measurements": (int(particles["n_true_meas"].sum())
                                 if "n_true_meas" in particles else 0),
           "reco_measurements": int(tracks["n_meas"].sum()),
           "fit_success": n_fit_ok, "fit_failed": n_tracks - n_fit_ok,
           "reconstructable": n_rec, "found": n_found, "tracks": n_tracks,
           "mean_measurements": tracks["n_meas"].mean(),
           "mean_true_measurements": (rec["n_true_meas"].mean()
                                      if "n_true_meas" in rec else np.nan),
           # Sanity check of the matching: should be close to 1
           "measurement_match_fraction": (tracks["n_meas_matched"].sum() / tracks["n_meas"].sum()
                                          if tracks["n_meas"].sum() > 0 else np.nan),
           "mean_purity": tracks.loc[tracks["matched"], "purity"].mean()}
    for name, k, n in (("efficiency", n_found, n_rec),
                       ("fake_rate", int((tracks["category"] == "fake").sum()), n_tracks),
                       ("duplicate_rate", int((tracks["category"] == "duplicate").sum()),
                        n_tracks)):
        value, lo, hi = clopper_pearson(k, n)
        out[name], out[f"{name}_lo"], out[f"{name}_hi"] = float(value), float(lo), float(hi)
        # Normal-approximation binomial error sqrt(e(1-e)/n), kept for
        # compatibility; the plots and tables use the exact interval
        out[f"{name}_err"] = (float(np.sqrt(value * (1 - value) / n)) if n else np.nan)
    return out


def legend_text(label, stats_text=""):
    """Legend entry of a run: its name and its statistics.

    Parameters
    ----------
    label : str
        Name of the run, empty for a single run.
    stats_text : str, optional
        Statistics of the run, e.g. ``"RMS 0.01"``.

    Returns
    -------
    str or None
        The entry, ``None`` for no entry.
    """
    text = ": ".join(part for part in (label, stats_text) if part)
    return text or None


def finish_legend(ax, fontsize=7):
    """Draw the legend only if some line has an entry.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    fontsize : int, optional
    """
    if ax.get_legend_handles_labels()[1]:
        ax.legend(fontsize=fontsize, handlelength=3)


def binned_efficiency(particles, column, edges):
    """Efficiency in bins of a particle variable, with exact errors.

    Parameters
    ----------
    particles : pandas.DataFrame
        Particles with reconstructable and found.
    column : str
        Variable, e.g. ``"pt"`` or ``"eta"``.
    edges : numpy.ndarray
        Bin edges.

    Returns
    -------
    (centres, efficiency, errors) : tuple of numpy.ndarray
        ``errors`` has shape (2, n_bins): distances of the lower and upper
        Clopper-Pearson 68% bounds, as matplotlib wants for ``yerr``; NaN in
        the empty bins.
    """
    rec = particles[particles["reconstructable"]]
    total, _ = np.histogram(rec[column], edges)
    found, _ = np.histogram(rec.loc[rec["found"], column], edges)
    eff, lo, hi = clopper_pearson(found, total)
    return 0.5 * (edges[1:] + edges[:-1]), eff, np.vstack([lo, hi])


def variable_edges(runs, column, bins, log=False):
    """Bin edges that span the values of a particle variable in all the runs.

    Parameters
    ----------
    runs : list of (str, pandas.DataFrame)
        (label, particles) pairs.
    column : str
        Variable.
    bins : int
        Number of bins.
    log : bool, optional
        Logarithmic bins.

    Returns
    -------
    numpy.ndarray
    """
    values = pd.concat([p.loc[p["reconstructable"], column] for _, p in runs]).dropna()
    low, high = values.min(), values.max()
    if log:
        return np.geomspace(low, high * (1 + 1e-9), bins + 1)
    return np.linspace(low, high + 1e-9 * abs(high), bins + 1)


def plot_rates(summary):
    """Efficiency, fake and duplicate rates with their errors.

    One point per rate for a single run, the rates against the particles per
    event for several runs.

    Parameters
    ----------
    summary : pandas.DataFrame
        One row per run.

    Returns
    -------
    matplotlib.figure.Figure
    """
    rates = (("efficiency", "Efficiency"), ("fake_rate", "Fake rate"),
             ("duplicate_rate", "Duplicate rate"))
    fig, ax = plt.subplots(figsize=(7, 5))
    if len(summary) == 1:
        row = summary.iloc[0]
        x = np.arange(len(rates))
        for i, (col, _) in enumerate(rates):
            ax.stem([x[i]], [row[col]], linefmt="C0-", markerfmt="C0o", basefmt=" ")
            ax.errorbar([x[i]], [row[col]], yerr=[[row[f"{col}_lo"]], [row[f"{col}_hi"]]],
                        fmt="none", ecolor="C0", capsize=4)
            ax.annotate(f"{row[col]:.3f}", (x[i], row[col]), textcoords="offset points",
                        xytext=(8, 4), fontsize=9)
        ax.set_xticks(x, [label for _, label in rates])
        ax.set_xlim(-0.6, len(rates) - 0.4)
        ax.set_title("Tracking performance")
    else:
        series_list = list(dict.fromkeys(summary["series"]))
        for i, (col, label) in enumerate(rates):
            for j, series in enumerate(series_list):
                s = summary[summary["series"] == series]
                shift = 1.12 ** (i - 1 + 3 * j)
                name = label if len(series_list) == 1 else f"{label} ({series})"
                colour = f"C{(i + 3 * j) % 10}"
                ax.errorbar(s["particles"] * shift, s[col], yerr=[s[f"{col}_lo"], s[f"{col}_hi"]],
                            fmt="o-", color=colour, capsize=3, label=name)
        ax.set_xscale("log")
        ax.set_xlabel("Particles per event")
        ax.set_title("Tracking performance against the event size")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    fig.tight_layout()
    return fig


## Rows of the table of the run parameters (first page): column, name, format
TABLE_ROWS = (("events", "Events", "d"),
              ("particles", "Particles per event (simulated)", "d"),
              ("particles_total", "Particles (all events)", "d"),
              ("charged", "Charged particles", "d"),
              ("reconstructable", "Reconstructable particles", "d"),
              ("true_measurements", "True measurements", "d"),
              ("mean_true_measurements", "True measurements per particle", ".2f"),
              ("tracks", "Reconstructed tracks", "d"),
              ("reco_measurements", "Measurements on the tracks", "d"),
              ("mean_measurements", "Measurements per track", ".2f"),
              ("fit_success", "Successful fits", "d"),
              ("fit_failed", "Failed fits", "d"),
              ("measurement_match_fraction", "Measurements matched to the truth", ".3f"))

## Rows of the table of the results (second page). "rate": value with its
## asymmetric errors; "fit": Gaussian fit value with its error
RESULT_ROWS = (("found", "Particles found", "d"),
               ("efficiency", "Efficiency", "rate"),
               ("fake_rate", "Fake rate", "rate"),
               ("duplicate_rate", "Duplicate rate", "rate"),
               ("mean_purity", "Mean purity of the matched tracks", ".3f"),
               ("res_pt_rel", r"Relative $p_T$ resolution", ".3g"),
               ("res_phi_mrad", r"$\phi$ resolution [mrad]", ".3g"),
               ("res_theta_mrad", r"$\theta$ resolution [mrad]", ".3g"),
               ("pull_phi_sigma", r"Pull $\sigma$ (Gaussian fit), $\phi$", "fit"),
               ("pull_theta_sigma", r"Pull $\sigma$ (Gaussian fit), $\theta$", "fit"),
               ("pull_qop_sigma", r"Pull $\sigma$ (Gaussian fit), $q/p$", "fit"),
               ("pull_pt_sigma", r"Pull $\sigma$ (Gaussian fit), $p_T$", "fit"),
               ("pull_phi_mu", r"Pull mean (Gaussian fit), $\phi$", "fit"),
               ("pull_theta_mu", r"Pull mean (Gaussian fit), $\theta$", "fit"),
               ("pull_qop_mu", r"Pull mean (Gaussian fit), $q/p$", "fit"),
               ("pull_pt_mu", r"Pull mean (Gaussian fit), $p_T$", "fit"),
               ("ks_pvalue", "KS test of the fit p-values (p)", ".2g"),
               ("chi2_slope", r"Slope of $\langle\chi^2\rangle$ vs ndf", ".3f"),
               ("chi2_offset", r"Offset of $\langle\chi^2\rangle$ vs ndf", ".2f"),
               ("ndf_minus_2nmeas", r"Most common ndf $-$ 2 n$_{meas}$", "d"))


def table_cell(row, column, fmt):
    """Text of one cell of a summary table.

    Parameters
    ----------
    row : pandas.Series
        One run.
    column : str
        Summary column.
    fmt : str
        Format; ``"rate"`` for value and asymmetric errors, ``"fit"`` for
        value and error.

    Returns
    -------
    str
        The text, ``"-"`` if the value is missing.
    """
    value = row.get(column, np.nan)
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    if fmt == "rate":
        # Plain text: an exponent such as 2e-05 would break the math text
        return f"{value:.4f} (+{row[column + '_hi']:.2g} / -{row[column + '_lo']:.2g})"
    if fmt == "fit":
        return rf"{value:.3f} $\pm$ {row[column + '_err']:.3f}"
    if fmt == "d":
        return f"{int(value):d}"
    return format(value, fmt)


def draw_table(summary, rows, title, note):
    """One page with a table, one row per quantity and one column per run.

    Parameters
    ----------
    summary : pandas.DataFrame
        One row per run.
    rows : tuple of (str, str, str)
        (column, name, format), e.g. `TABLE_ROWS`.
    title : str
    note : str
        Text under the table.

    Returns
    -------
    matplotlib.figure.Figure
    """
    single_series = summary["series"].nunique() == 1
    headers = [r["run"] if single_series else f"{r['series']}\n{r['run']}"
               for _, r in summary.iterrows()]
    cells = [[table_cell(r, column, fmt) for _, r in summary.iterrows()]
             for column, _, fmt in rows]
    names = [name for _, name, _ in rows]

    width = 4.5 + 1.8 * len(headers)
    fig, ax = plt.subplots(figsize=(max(width, 7), 0.3 * len(rows) + 1.0))
    ax.axis("off")
    table = ax.table(cellText=cells, rowLabels=names, colLabels=headers,
                     cellLoc="center", rowLoc="left", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("0.75")
        if i == 0 or j == -1:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("0.93")
    if single_series:
        title += f" ({summary['series'].iloc[0]})"
    ax.set_title(title, fontsize=12, pad=12)
    ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top",
            fontsize=8, color="0.3")
    return fig


def plot_summary_table(summary, args):
    """First page: the characteristics of every run, with the cuts.

    Parameters
    ----------
    summary : pandas.DataFrame
    args : argparse.Namespace

    Returns
    -------
    matplotlib.figure.Figure
    """
    cuts = (rf"Matching: tolerance {args.tolerance_mm:g} mm, track matched with "
            rf"$\geq${args.min_fraction:.0%} of its measurements from one particle.  "
            "\n" rf"Reconstructable: charged, $p_T > {args.min_pt:g}$ GeV, "
            rf"$\geq${args.min_hits} true measurements.  "
            "Successful fit: fit_outcome = 1 (traccc SUCCESS).")
    return draw_table(summary, TABLE_ROWS, "Reconstructed runs", cuts)


def plot_results_table(summary):
    """Second page: rates, resolutions, pulls and fit checks of every run.

    Parameters
    ----------
    summary : pandas.DataFrame

    Returns
    -------
    matplotlib.figure.Figure
    """
    note = ("Efficiency over the reconstructable particles; fake and duplicate rates over all "
            "the tracks; Clopper-Pearson 68% intervals.\n"
            "Resolutions: half of the 16-84% interval (sigma for a Gaussian). Pulls: Gaussian "
            "fit of the core (median $\\pm$ 3 widths); correct errors give mean 0, sigma 1.\n"
            r"For a correct fit the p-values are uniform (KS p not small) and "
            r"$\langle\chi^2\rangle$ = ndf (slope 1, offset 0).")
    return draw_table(summary, RESULT_ROWS, "Physics performance: key results", note)


def zoomed_limits(low, high, min_span=0.01, max_value=1.0):
    """Y range of an efficiency plot around its points.

    Parameters
    ----------
    low, high : list of float
        Lowest and highest point of every run.
    min_span : float, optional
        Smallest range shown.
    max_value : float, optional
        Highest value shown, plus a margin.

    Returns
    -------
    (float, float)
        Bottom and top of the y axis.
    """
    low = np.nanmin(low) if np.isfinite(low).any() else 0.0
    high = np.nanmax(high) if np.isfinite(high).any() else 1.0
    margin = 0.15 * max(high - low, min_span)
    top = min(high + margin, max_value + 0.2 * margin)
    bottom = max(min(low - margin, top - min_span), 0.0)
    return bottom, top


def plot_binned(runs, column, edges, xlabel, name, log_x=False):
    """Efficiency against a particle variable, one line per run.

    Parameters
    ----------
    runs : list of (str, pandas.DataFrame)
        (label, particles) pairs.
    column : str
        Variable.
    edges : numpy.ndarray
        Bin edges.
    xlabel : str
        Label of the x axis.
    name : str
        Name of the variable in the title.
    log_x : bool, optional
        Logarithmic x axis.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    low, high = [], []
    for label, particles in runs:
        x, eff, _ = binned_efficiency(particles, column, edges)
        (line,) = ax.plot(x, eff, marker="o", ms=3, label=legend_text(label, "binned"))
        rec = particles[particles["reconstructable"]]
        if len(rec):
            ax.axhline(rec["found"].mean(), color=line.get_color(), lw=0.8, ls="--",
                       label=legend_text(label, f"integrated {rec['found'].mean():.3f}"))
        good = np.isfinite(eff)
        low.append(np.min(eff[good]) if good.any() else np.nan)
        high.append(np.max(eff[good]) if good.any() else np.nan)
    if log_x:
        ax.set_xscale("log")
    ax.set_ylim(*zoomed_limits(low, high))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Efficiency")
    ax.set_title(f"Efficiency against {name}")
    ax.grid(True, which="both", alpha=0.3)
    finish_legend(ax)
    fig.tight_layout()
    return fig


def plot_residual(runs, column, xlabel, title, n_widths=5.0):
    """Distribution of the residual of one fitted parameter.

    The range is ``median +- n_widths`` robust widths of all the runs, so the
    peak is visible even with long tails; the fraction of tracks outside it
    is written in the legend.

    Parameters
    ----------
    runs : list of (str, pandas.DataFrame)
        (label, matched tracks with residuals) pairs.
    column : str
        Residual column.
    xlabel, title : str
    n_widths : float, optional
        Half range in robust widths.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` without residuals.
    """
    values = pd.concat([t[column] for _, t in runs]).dropna()
    if values.empty:
        return None
    centre, width = values.median(), robust_width(values)
    edges = np.linspace(centre - n_widths * width, centre + n_widths * width, 61)
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, t in runs:
        v = t[column].dropna()
        outside = np.mean((v < edges[0]) | (v > edges[-1])) if len(v) else np.nan
        ax.hist(v, bins=edges, histtype="step", linewidth=1.5, density=True,
                label=legend_text(label, f"width {robust_width(v):.3g}, "
                                         f"{outside:.1%} outside, {len(v)} tracks"))
    ax.axvline(0, color="grey", lw=0.8, ls="--", label="zero residual")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("normalized tracks")
    ax.set_title(f"{title} (matched tracks)")
    finish_legend(ax)
    fig.tight_layout()
    return fig


def binned_width(t, column, by, edges):
    """Robust width of a residual in bins of another variable.

    Parameters
    ----------
    t : pandas.DataFrame
        Matched tracks with residuals.
    column : str
        Residual column.
    by : str
        Binning column.
    edges : numpy.ndarray
        Bin edges.

    Returns
    -------
    pandas.DataFrame
        x (mean of ``by`` in the bin), width and its error
        ``width / sqrt(2 (n - 1))``; only bins with at least
        `MIN_TRACKS_PER_BIN` tracks.
    """
    bins = pd.cut(t[by], edges)
    grouped = t.groupby(bins, observed=True)
    out = pd.DataFrame({"x": grouped[by].mean(), "n": grouped.size(),
                        "width": grouped[column].agg(robust_width)})
    out = out[out["n"] >= MIN_TRACKS_PER_BIN]
    out["err"] = out["width"] / np.sqrt(2 * (out["n"] - 1))
    return out


def plot_resolution_vs(runs, by, edges, xlabel, log_x=False):
    """Resolution of pT and phi against the track length or the pT.

    The relative pT resolution of a track depends strongly on its lever arm:
    short tracks (split or with missing layers) are much worse, and this plot
    tells whether they drive the integrated resolution.

    Parameters
    ----------
    runs : list of (str, pandas.DataFrame)
        (label, matched tracks with residuals) pairs.
    by : str
        Binning column, e.g. ``"n_meas"`` or ``"pt_hit"``.
    edges : numpy.ndarray
        Bin edges.
    xlabel : str
    log_x : bool, optional

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` if no bin has enough tracks.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    drawn = False
    for label, t in runs:
        for ax, (column, ylabel, scale) in zip(
                axes, (("rel_pt", r"Relative $p_T$ resolution", 1.0),
                       ("res_phi", r"$\phi$ resolution [mrad]", 1e3))):
            w = binned_width(t, column, by, edges)
            if w.empty:
                continue
            ax.plot(w["x"], scale * w["width"], marker="o", ms=3, label=legend_text(label))
            ax.set_ylabel(ylabel)
            drawn = True
    if not drawn:
        plt.close(fig)
        return None
    for ax in axes:
        ax.set_xlabel(xlabel)
        if log_x:
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
        finish_legend(ax)
    fig.suptitle(f"Resolution against {xlabel.lower()} (half of the 16-84% interval, "
                 f"bins with $\\geq${MIN_TRACKS_PER_BIN} tracks)")
    fig.tight_layout()
    return fig


def plot_fit_quality(runs, min_tracks=20):
    """Quality of the fit: chi2/ndf, mean chi2 against ndf and, if the tracks
    have pt_fit, mean chi2/ndf against the pT given by the fit.

    Parameters
    ----------
    runs : list of (str, pandas.DataFrame, dict)
        (label, tracks from `fit_quality`, checks) triples.
    min_tracks : int, optional
        Fewest tracks of a pT bin drawn.

    Returns
    -------
    matplotlib.figure.Figure or None
        ``None`` if no run has fitted tracks with ndf > 0 (e.g. the Hough
        transform).
    """
    runs = [(label, t, c) for label, t, c in runs if len(t)]
    if not runs:
        return None
    # Same logarithmic pT bins for every run
    pt = pd.concat([t["pt_fit"] for _, t, _ in runs if "pt_fit" in t] + [pd.Series(dtype=float)])
    pt = pt[np.isfinite(pt) & (pt > 0)]
    with_pt = len(pt) > 0 and pt.quantile(0.999) > pt.quantile(0.001)
    if with_pt:
        edges = np.geomspace(pt.quantile(0.001), pt.quantile(0.999), 13)
        centres = np.sqrt(edges[:-1] * edges[1:])
    fig, axes = plt.subplots(1, 3 if with_pt else 2, figsize=(17 if with_pt else 12, 4.8))
    ax_r, ax_m = axes[0], axes[1]
    for i, (label, t, checks) in enumerate(runs):
        colour = f"C{i % 10}"
        ratio = t["chi2"] / t["ndf"]
        ax_r.hist(ratio, bins=np.linspace(0, 4, 41), histtype="step", linewidth=1.5,
                  density=True, color=colour,
                  label=legend_text(label, f"mean {checks['chi2_ndf_mean']:.2f}"))
        means = t.groupby("ndf")["chi2"].agg(["mean", "size"])
        means = means[means["size"] >= 10]
        text = ""
        if "chi2_slope" in checks:
            text = (f"slope {checks['chi2_slope']:.2f}, "
                    f"offset {checks['chi2_offset']:.1f}")
        ax_m.plot(means.index, means["mean"], marker="o", ms=3, ls="none", color=colour,
                  label=legend_text(label, text))
        if with_pt and "pt_fit" in t:
            index = pd.Series(np.digitize(t["pt_fit"], edges) - 1, index=t.index)
            inside = (index >= 0) & (index < len(centres))
            by_pt = ratio[inside].groupby(index[inside]).agg(["mean", "std", "size"])
            by_pt = by_pt[by_pt["size"] >= min_tracks]
            axes[2].errorbar(centres[by_pt.index], by_pt["mean"],
                             yerr=by_pt["std"] / np.sqrt(by_pt["size"]), marker="o", ms=3,
                             capsize=2, color=colour, label=label)
    ax_r.set_xlabel(r"$\chi^2$ / ndf")
    ax_r.set_ylabel("normalized tracks")
    ax_r.set_title(r"$\chi^2$ / ndf (mean 1 for a correct fit)")
    lim = max(t["ndf"].max() for _, t, _ in runs)
    ax_m.plot([0, lim], [0, lim], "k:", lw=1,
              label=r"$\langle\chi^2\rangle$ = ndf (correct fit)")
    ax_m.set_xlabel("ndf")
    ax_m.set_ylabel(r"$\langle\chi^2\rangle$")
    ax_m.set_title(r"Mean $\chi^2$ against ndf")
    if with_pt:
        axes[2].axhline(1.0, color="k", ls=":", lw=1, label="correct fit")
        axes[2].set_xscale("log")
        axes[2].set_xlim(edges[0], edges[-1])
        axes[2].set_xlabel(r"$p_T$ given by the fit [GeV]")
        axes[2].set_ylabel(r"$\langle\chi^2$ / ndf$\rangle$")
        axes[2].set_title(r"Mean $\chi^2$ / ndf against the fitted $p_T$")
    for ax in axes:
        finish_legend(ax)
    fig.suptitle("Quality of the fit. Slope < 1: errors overestimated; "
                 "offset < 0: degrees of freedom overcounted", fontsize=10)
    fig.tight_layout()
    return fig


def plot_track_length(runs, categories=("matched", "duplicate")):
    """Measurements per track, separately for every category of tracks.

    Short duplicates point to tracks split in two pieces.

    Parameters
    ----------
    runs : list of (str, pandas.DataFrame)
        (label, tracks) pairs.
    categories : tuple of str, optional
        Categories drawn, one panel each (``"fake"`` can be added).

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, len(categories), figsize=(5 * len(categories), 4.5),
                             sharex=True, squeeze=False)
    n_all = pd.concat([t["n_meas"] for _, t in runs]).dropna().astype(int)
    edges = np.arange(n_all.min(), n_all.max() + 2) - 0.5
    for ax, category in zip(axes[0], categories):
        for label, t in runs:
            n = t.loc[t["category"] == category, "n_meas"].dropna()
            if len(n):
                ax.hist(n, bins=edges, histtype="step", linewidth=1.5,
                        label=legend_text(label, f"{len(n)} tracks, mean {n.mean():.2f}"))
        ax.set_xlabel("measurements per track")
        ax.set_ylabel("tracks")
        ax.set_title(f"{category.capitalize()} tracks")
        finish_legend(ax)
    fig.suptitle("Track length by category")
    fig.tight_layout()
    return fig


def plot_pulls(runs):
    """Pulls of phi, theta, q/p and pT, with a Gaussian fit of the core.

    Parameters
    ----------
    runs : list of (str, pandas.DataFrame)
        (label, matched tracks with pulls) pairs.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    edges = np.linspace(-5, 5, 51)
    x = np.linspace(-5, 5, 201)
    for ax, (column, name) in zip(axes.flat, PULLS):
        for i, (label, t) in enumerate(runs):
            v = t[column].dropna()
            if v.empty:
                continue
            fit = gaussian_core_fit(v)
            text = (f"$\\mu$ = {fit['mu']:.3f} $\\pm$ {fit['mu_err']:.3f}, "
                    f"$\\sigma$ = {fit['sigma']:.3f} $\\pm$ {fit['sigma_err']:.3f}")
            ax.hist(v, bins=edges, histtype="step", linewidth=1.5, density=True,
                    color=f"C{i % 10}", label=legend_text(label, text))
            if np.isfinite(fit["sigma"]):
                ax.plot(x, stats.norm.pdf(x, fit["mu"], fit["sigma"]), color=f"C{i % 10}",
                        lw=0.8)
        ax.plot(x, stats.norm.pdf(x), "k--", lw=0.8, label=r"$\mathcal{N}(0,1)$")
        ax.set_xlabel(rf"pull of {name} = (fit $-$ true) / $\sigma$")
        ax.set_ylabel("normalized tracks")
        ax.legend(fontsize=6, handlelength=3)
    fig.suptitle("Pulls of the fitted parameters (matched tracks), with a Gaussian fit "
                 "of the core (median $\\pm$ 3 widths)")
    fig.tight_layout()
    return fig


def export_root(path, tables):
    """Write DataFrames as TTrees in a ROOT file, with uproot.

    The trees can then be analysed with RDataFrame. Only the numeric and
    boolean columns are written; strings (the track category) are turned
    into integer codes.

    Parameters
    ----------
    path : pathlib.Path
        Output ROOT file.
    tables : dict
        Tree name -> DataFrame.
    """
    try:
        import uproot  # pylint: disable=import-outside-toplevel
    except ImportError:
        print("uproot is not installed (pip install uproot): no ROOT file written")
        return
    with uproot.recreate(path) as root_file:
        for name, table in tables.items():
            table = table.copy()
            if "category" in table:
                table["category"] = table["category"].map(
                    {"matched": 0, "duplicate": 1, "fake": 2}).astype("int32")
            numeric = table.select_dtypes(include=["number", "bool"])
            root_file[name] = {c: numeric[c].to_numpy() for c in numeric.columns}
    print(f"Trees {', '.join(tables)} saved in {path}")


def track_folder_run(path):
    """Run name and particles of a folder of reconstructed tracks.

    Two layouts: ``<backend>_run_<N>_tracks`` and ``run_<N>/tracks`` (or
    ``run_<N>/hough``), the one of ``run_reco.sh``.

    Parameters
    ----------
    path : pathlib.Path

    Returns
    -------
    (str, int) or None
        ``None`` if the folder follows neither layout.

    Examples
    --------
    >>> track_folder_run(Path("threads_1/run_500/tracks"))
    ('run_500', 500)
    >>> track_folder_run(Path("reco/gpu_run_10_tracks"))
    ('run_10', 10)
    """
    match = TRACKS_FOLDER.fullmatch(path.name)
    if match:
        return match["run"], int(match["n"])
    match = RUN_FOLDER.fullmatch(path.parent.name)
    if path.name in TRACK_SUBFOLDERS and match:
        return path.parent.name, int(match["n"])
    return None


def find_runs(folders, data_root):
    """Find the track folders and their truth folders.

    Parameters
    ----------
    folders : list of str
        Results folders (searched with their subfolders).
    data_root : pathlib.Path
        Folder with the simulated runs.

    Returns
    -------
    list of tuple
        (series, run name, particles, tracks folder, truth folder), sorted by
        series and number of particles.
    """
    found = []
    for folder in map(Path, folders):
        candidates = [folder] + sorted(folder.rglob("*_tracks"))
        candidates += sorted(p for sub in TRACK_SUBFOLDERS for p in folder.rglob(f"run_*/{sub}"))
        for path in dict.fromkeys(candidates):
            run = track_folder_run(path)
            if not (path.is_dir() and run):
                continue
            truth = data_root / run[0]
            if not truth.is_dir():
                print(f"Skipped {path}: no truth folder {truth}")
                continue
            # The series is the folder above the run: threads_N for run_reco.sh
            above = path.parent.parent if path.name in TRACK_SUBFOLDERS else path.parent
            series = above.name if above != folder.parent else folder.name
            found.append((series, run[0], run[1], path, truth))
    if not found:
        raise SystemExit("No run_<N>/tracks or <backend>_run_<N>_tracks folders found "
                         "(see src/reconstruction/traccc/run_reco.sh)")
    return sorted(found, key=lambda r: (r[0], r[2]))


def parse_args(argv=None):
    """Command line options.

    Parameters
    ----------
    argv : list of str, optional
        Arguments; ``sys.argv`` by default.

    Returns
    -------
    argparse.Namespace
    """
    parser = argparse.ArgumentParser(description="Efficiency, fake rate, resolution and fit "
                                                 "quality of the reconstructed tracks.")
    parser.add_argument("folders", nargs="*",
                        help="results folders with run_<N>/tracks (or run_<N>/hough, or "
                             "<backend>_run_<N>_tracks) subfolders")
    parser.add_argument("--data", type=Path,
                        help="folder with the simulated runs (run_<N>), e.g. "
                             "data/simulation/layers_7")
    parser.add_argument("--tracks", type=Path,
                        help="single run: folder with its tracks, e.g. .../threads_1/run_10/tracks")
    parser.add_argument("--truth", type=Path,
                        help="single run: its simulated run folder")
    parser.add_argument("--tolerance-mm", type=float, default=0.25,
                        help="max distance between reconstructed and true measurement (mm)")
    parser.add_argument("--min-fraction", type=float, default=0.5,
                        help="fraction of the measurements of a track from one particle "
                             "to match it (default 0.5)")
    parser.add_argument("--min-pt", type=float, default=0.6,
                        help="minimum pT of a reconstructable particle in GeV (default 0.6)")
    parser.add_argument("--min-hits", type=int, default=3,
                        help="minimum true measurements of a reconstructable particle")
    parser.add_argument("-j", "--jobs", type=int, default=1,
                        help="processes used to analyse the events (default 1)")
    parser.add_argument("--root", action="store_true",
                        help="also write the tracks and particles as TTrees (needs uproot)")
    parser.add_argument("-n", "--name", default="physics_performance", help="name of the PDF")
    parser.add_argument("-o", "--output", type=Path, default=Path("results"),
                        help="output folder (default: results)")
    args = parser.parse_args(argv)
    if args.tracks or args.truth:
        if not (args.tracks and args.truth) or args.folders:
            parser.error("a single run needs --tracks and --truth, and no other folder")
        for folder in (args.tracks, args.truth):
            if not folder.is_dir():
                parser.error(f"folder not found: {folder}")
    elif not args.folders or args.data is None:
        parser.error("give --tracks and --truth, or results folders and --data")
    return args


def main(argv=None):
    """Command line entry point.

    Parameters
    ----------
    argv : list of str, optional
        Arguments; ``sys.argv`` by default.
    """
    args = parse_args(argv)
    if args.tracks:
        n = int(m.group(1)) if (m := re.search(r"(\d+)$", args.truth.name)) else 0
        runs = [(args.tracks.name, args.truth.name, n, args.tracks, args.truth)]
    else:
        runs = find_runs(args.folders, args.data)

    rows, eff_runs, res_runs, fit_runs, quality_runs = [], [], [], [], []
    all_tracks, all_particles = [], []
    for series, run, n, tracks_folder, truth in runs:
        tracks, particles = analyse_run(tracks_folder, truth, args)
        if len(runs) == 1:
            label = ""
        elif len({r[0] for r in runs}) == 1:
            label = run
        else:
            label = f"{series} {run}"
        residuals = add_residuals(tracks)
        if has_covariance(residuals):
            residuals = add_pulls(residuals)
        fitted, checks = fit_quality(tracks)
        rows.append({"series": series, "run": run, "particles": n,
                     **summarize(tracks, particles), **fit_summary(residuals), **checks})
        eff_runs.append((label, particles))
        res_runs.append((label, residuals))
        fit_runs.append((label, tracks))
        quality_runs.append((label, fitted, checks))
        all_tracks.append(tracks.assign(series=series, run=run))
        all_particles.append(particles.assign(series=series, run=run))

    summary = pd.DataFrame(rows)
    n_meas = pd.concat([t["n_meas"] for _, t in res_runs]).dropna()
    meas_edges = np.arange(n_meas.min(), n_meas.max() + 2) - 0.5 if len(n_meas) else None
    pt_hit = pd.concat([t["pt_hit"] for _, t in res_runs]).dropna()
    figs = [plot_summary_table(summary, args),
            plot_results_table(summary),
            plot_rates(summary),
            plot_binned(eff_runs, "pt", variable_edges(eff_runs, "pt", 12, log=True),
                        r"$p_T$ [GeV]", r"$p_T$", log_x=True),
            plot_binned(eff_runs, "eta", variable_edges(eff_runs, "eta", 10),
                        r"$\eta$", r"$\eta$")]
    figs += [plot_residual(res_runs, column, xlabel, title)
             for column, xlabel, title in RESIDUALS]
    if meas_edges is not None:
        figs.append(plot_resolution_vs(res_runs, "n_meas", meas_edges,
                                       "Measurements on the track"))
    if len(pt_hit):
        figs.append(plot_resolution_vs(res_runs, "pt_hit",
                                       np.geomspace(pt_hit.min(), pt_hit.max() * 1.0001, 9),
                                       r"True $p_T$ at the first measurement [GeV]",
                                       log_x=True))
    figs.append(plot_fit_quality(quality_runs))
    figs.append(plot_track_length(fit_runs))

    pull_runs = [(label, t) for label, t in res_runs if "pull_phi" in t]
    if pull_runs:
        figs.append(plot_pulls(pull_runs))
    else:
        print("No covariance in the tracks files: the pulls are not drawn")

    pdf_path = args.output / f"{args.name}.pdf"
    save_plots(figs, pdf_path)
    save_provenance(pdf_path, args, runs=[str(r[3]) for r in runs])
    summary.to_csv(pdf_path.with_suffix(".csv"), index=False, float_format="%.4g")
    if args.root:
        export_root(pdf_path.with_suffix(".root"),
                    {"tracks": pd.concat(all_tracks, ignore_index=True),
                     "particles": pd.concat(all_particles, ignore_index=True)})
    columns = ["series", "run", "reconstructable", "tracks", "efficiency", "fake_rate",
               "duplicate_rate", "measurement_match_fraction"]
    print(summary[columns].to_string(index=False))
    for _, r in summary.iterrows():
        if np.isfinite(r.get("ks_pvalue", np.nan)):
            print(f"{r['run']}: KS p = {r['ks_pvalue']:.2g}, <chi2/ndf> = "
                  f"{r['chi2_ndf_mean']:.2f}, slope {r.get('chi2_slope', np.nan):.2f}, "
                  f"offset {r.get('chi2_offset', np.nan):.2f}, most common ndf - 2 n_meas = "
                  f"{r.get('ndf_minus_2nmeas', 'n/a')}")


if __name__ == "__main__":
    main()