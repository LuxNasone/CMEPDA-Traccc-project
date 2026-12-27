"""Physics analysis of one reconstructed run.

Reconstructed tracks are compared with ones from the toy:

1. every reconstructed measurement (module + local position) is matched to the
   closest true measurement on the same module, within ``tolerance_mm``;
2. a true measurement leads to its simulated hit (measurement-simhit-map) and
   the hit to its particle;
3. a track belongs to the particle whose measurements are matched with at least 
   ``min_fraction`` of the reconstructed measurements; The best track of a particle 
   (highest purity, then most measurements) is *matched*, others are *duplicates*; 
   a track with no found particle is a *fake*;
4. a particle is reconstructable if it is charged, has pT above ``min_pt``
   and at least ``min_hits`` true measurements; the efficiency is the
   fraction of them with a matched track.

The track parameters (phi, theta, q/p, hence pT) are those of the fit on the
surface of the first measurement of the track, and are compared with the true
momentum of the simulated hit on the same surface. With the covariance of the
fit in the tracks file (``cov_<a>_<b>``) the pulls are computed. The quality
of the fit is checked with the mean chi2 against ndf, which tells a wrong count
of the degrees of freedom from wrong measurement errors.

`analyse` returns the result of a run as a *summary* (one row of numbers:
rates with Clopper-Pearson 68% intervals, resolutions, pulls, fit checks) and
compact *tables* (reconstructable particles, residuals and pulls of the
matched tracks, fitted tracks, length of every track), from which `physics`
computes the distributions without reading the files again.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat

import numpy as np
import pandas as pd
from scipy import stats as sps
from tqdm import tqdm

from layout import event_file, events_in
from stats import clopper_pearson, gaussian_core_fit, robust_width

## Pulls of the fitted parameters
PULLS = ("pull_phi", "pull_theta", "pull_qop", "pull_pt")

## Covariance columns needed by the pulls (pT also needs theta - q/p)
COV_COLUMNS = ("cov_phi_phi", "cov_theta_theta", "cov_qop_qop", "cov_theta_qop")

## Columns of the matched tracks kept for the distributions
RESIDUAL_COLUMNS = ("rel_pt", "res_phi", "res_theta", "pt_hit", "n_meas", *PULLS)

## Columns of the fitted tracks kept for the distribution of chi2/ndf
FITTED_COLUMNS = ("chi2", "ndf")


@dataclass(frozen=True)
class Cuts:
    """Options of the matching and of the reconstructable particles."""

    ## Largest distance between a reconstructed and a true measurement [mm]
    tolerance_mm: float = 0.25
    ## Smallest fraction of the measurements of a track from its particle
    min_fraction: float = 0.5
    ## Smallest pT of a reconstructable particle [GeV]
    min_pt: float = 0.6
    ## Fewest true measurements of a reconstructable particle
    min_hits: int = 3


def read_truth(folder, event):
    """Truth for one event: true measurements with their particle, and particles.

    Parameters
    ----------
    folder : pathlib.Path, simulated run folder.
    event : int, ID of the event

    Returns
    -------
    (pandas.DataFrame, pandas.DataFrame)
        Measurements with geometry_id, local0, local1, particle_id and the true
        momentum (tpx, tpy, tpz) of the hit; particles with particle_id, q, pt,
        eta, p and n_true_meas.
    """

    # Imports measurements.csv, measurement-simhit-map.csv , hits.csv as pandas dataframe
    meas = pd.read_csv(event_file(folder, event, "measurements"), usecols=["measurement_id", "geometry_id", "local0", "local1"])
    links = pd.read_csv(event_file(folder, event, "measurement-simhit-map"))
    hits = pd.read_csv(event_file(folder, event, "hits"), usecols=["particle_id", "tpx", "tpy", "tpz"])

    # Calculates hit_id as the row of the hits file
    hits["hit_id"] = np.arange(len(hits))   

    # Merges meas with the association hit-measurement and the hit-ID
    meas = meas.merge(links, on="measurement_id").merge(hits, on="hit_id")


    # Imports particles_initial.csv and creates a column for pT, p and eta 
    particles = pd.read_csv(event_file(folder, event, "particles_initial"), usecols=["particle_id", "px", "py", "pz", "q"])
    particles["pt"] = np.hypot(particles["px"], particles["py"])
    particles["p"] = np.sqrt(particles["pt"] ** 2 + particles["pz"] ** 2)
    particles["eta"] = np.arcsinh(particles["pz"] / particles["pt"].where(particles["pt"] > 0))

    # For all different particles calculates the number of measurements associated with it. This data also updates the particles dataframe. 
    # If n_meas is NaN is substituted with zero at the end
    n_meas = meas.groupby("particle_id").size().rename("n_true_meas")
    particles = particles.merge(n_meas, left_on="particle_id", right_index=True, how="left")

    # If n_meas is NaN is substituted with zero at the end
    particles["n_true_meas"] = particles["n_true_meas"].fillna(0).astype(int)

    return meas, particles


def match_measurements(reco, truth, tolerance):
    """Match every reconstructed measurement to the closest true one.

    Parameters
    ----------
    reco : pandas.DataFrame, track measurements (track_id, geometry_id, local0, local1).
    truth : pandas.DataFrame, true measurements (assumed from `read_truth`).
    tolerance : float, largest distance in mm on the same module.

    Returns
    -------
    pandas.DataFrame
        ``reco`` with particle_id (NaN if not matched), dist and the true momentum of the matched hit.
    """

    # Renumbers the reconstructed rows and changes its name to reco_row 
    reco = reco.reset_index(drop=True).rename_axis("reco_row").reset_index()

    # Creates merges reco and truth creating two columns with real adn reconstructed geometric ID.
    # Calculates the distance of each hit and checks if its within tolerance
    pairs = reco.merge(truth, on="geometry_id", suffixes=("", "_true"))
    pairs["dist"] = np.hypot(pairs["local0"] - pairs["local0_true"], pairs["local1"] - pairs["local1_true"])
    pairs = pairs[pairs["dist"] <= tolerance]

    # Saves measurements with minimum distance, reco_row, p-ID, distance and momentum at first hit
    best = pairs.loc[pairs.groupby("reco_row")["dist"].idxmin(), ["reco_row", "particle_id", "dist", "tpx", "tpy", "tpz"]]

    return reco.merge(best, on="reco_row", how="left")


def classify_tracks(tracks, min_fraction):
    """Label every track as matched, duplicate or fake.

    Among the tracks of the same particle the matched one is the purest, and
    for the same purity the longest: the choice must not depend on the order
    in which the reconstruction writes the tracks.

    Parameters
    ----------
    tracks : pandas.DataFrame, tracks with particle_id (majority particle), purity and n_meas.
    min_fraction : float, smallest purity of a matched track.

    Returns
    -------
    pandas.DataFrame
        ``tracks`` with the columns matched and category, in the input order.
    """

    # Copies input, and checks within the matched tracks the ones with higher purity
    # Then with numpy where a matched track is labeled as matched, others as fake
    tracks = tracks.copy()
    tracks["matched"] = tracks["purity"] >= min_fraction
    tracks.loc[~tracks["matched"], "particle_id"] = np.nan
    tracks["category"] = np.where(tracks["matched"], "matched", "fake")

    # Matched tracks are sorted by purity and length. If the same ID is found more times the track is labeled as duplicated (except first occurence)
    ranked = tracks.sort_values(["purity", "n_meas"], ascending=False, kind="stable")
    dup = ranked["matched"] & ranked.duplicated("particle_id", keep="first")
    tracks.loc[dup[dup].index, "category"] = "duplicate"

    return tracks


def analyse_event(tracks_folder, truth_folder, event, cuts):
    """Match the tracks of one event to the particles.

    Parameters
    ----------
    tracks_folder : pathlib.Path, folder with the reconstructed tracks.
    truth_folder : pathlib.Path, simulated run folder.
    event : int, event ID
    cuts : Cuts, assumed taken from the .conf file 

    Returns
    -------
    (pandas.DataFrame, pandas.DataFrame)
        One row per track with its particle, purity, category and true
        parameters; one row per particle with reconstructable and found.
    """

    # Reads and processes the truth folder and the reco_folder (event_file just returns the path for the event .csv, see layout.py)
    # Then runs the matching for that event
    truth, particles = read_truth(truth_folder, event)
    tracks = pd.read_csv(event_file(tracks_folder, event, "tracks"))
    reco = pd.read_csv(event_file(tracks_folder, event, "track-measurements"))
    reco = match_measurements(reco, truth, cuts.tolerance_mm)

    # Majority particle of every track and the fraction of its measurements. We choose particles with highest contribution to that track ID
    counts = (reco.dropna(subset=["particle_id"]).groupby(["track_id", "particle_id"]).size().rename("n").reset_index())
    best = counts.loc[counts.groupby("track_id")["n"].idxmax()]
    n_meas = reco.groupby("track_id").agg(n_meas=("geometry_id", "size"), n_meas_matched=("particle_id", "count"))

    # Calculates purity first with the best kept tracks, then runs the classification
    tracks = (tracks.merge(n_meas, left_on="track_id", right_index=True, how="left").merge(best[["track_id", "particle_id", "n"]], on="track_id", how="left"))
    tracks["purity"] = (tracks["n"] / tracks["n_meas"]).fillna(0.0)
    tracks = classify_tracks(tracks, cuts.min_fraction)

    # Truth on the surface of the parameters: the first measurement of the track, then merges with the other parameter columns 
    first = reco.groupby("track_id").first()[["tpx", "tpy", "tpz"]]
    tracks = tracks.merge(first, left_on="track_id", right_index=True, how="left")
    tracks = tracks.merge(particles[["particle_id", "q", "pt", "eta", "n_true_meas"]], on="particle_id", how="left", suffixes=("", "_true"))

    # Determines the number of reconstructible particles (charge and  high enough pT and measurements)
    # Then labels the particles as found if their track is matched to one reconstructed in the algorithm
    particles["reconstructable"] = ((particles["q"] != 0) & (particles["pt"] > cuts.min_pt) & (particles["n_true_meas"] >= cuts.min_hits))
    found = set(tracks.loc[tracks["matched"], "particle_id"].dropna().astype(int))
    particles["found"] = particles["particle_id"].isin(found)
    tracks["event"] = event
    particles["event"] = event

    return tracks, particles


def analyse_events(tracks_folder, truth_folder, cuts, jobs=1):
    """Analyse all the events of one run, in parallel processes if asked.

    The events are independent and the work is CPU bound (pandas merges), so
    processes rather than threads are used: threads would be serialized by
    the GIL.

    Parameters
    ----------
    tracks_folder, truth_folder : pathlib.Path
    cuts : Cuts, cuts specified above
    jobs : int, optional processes.

    Returns
    -------
    (pandas.DataFrame, pandas.DataFrame)
        Tracks and particles of all the events.

    Raises
    ------
    FileNotFoundError
        If the folder has no tracks.
    """

    # events_in (see layout.py) the number of events inside the folder, returns an exception if its 0
    events = events_in(tracks_folder, "tracks")
    if not events:
        raise FileNotFoundError(f"No tracks in {tracks_folder}")

    # For every event (events[0], events[1]...) runs the analysis
    # It creates a filling slider for the run 
    args = (repeat(tracks_folder), repeat(truth_folder), events, repeat(cuts))
    desc = f"{tracks_folder.parent.name:10s}"
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(tqdm(pool.map(analyse_event, *args, chunksize=4), desc=desc, total=len(events)))
    else:
        results = [analyse_event(*a) for a in tqdm(zip(*args), desc=desc, total=len(events))]

    # All results are then retruned
    tracks = pd.concat([r[0] for r in results], ignore_index=True)
    particles = pd.concat([r[1] for r in results], ignore_index=True)
    
    return tracks, particles

def add_residuals(tracks):
    """Residuals of the fitted parameters for the matched tracks.

    Parameters
    ----------
    tracks : pandas.DataFrame, tracks (`analyse_event`).

    Returns
    -------
    pandas.DataFrame
        The matched tracks with res_phi, res_theta (rad), rel_pt (relative pT) 
        and pt_hit (true pT at the first measurement).
    """

    #Only for matched tracks calculates the diefference between true and reconstructed parameters
    t = tracks[tracks["category"] == "matched"].dropna(subset=["tpx"]).copy()
    p_true = np.sqrt(t["tpx"] ** 2 + t["tpy"] ** 2 + t["tpz"] ** 2)
    phi_true = np.arctan2(t["tpy"], t["tpx"])
    theta_true = np.arccos(np.clip(t["tpz"] / p_true, -1, 1))
    t["res_phi"] = np.angle(np.exp(1j * (t["phi"] - phi_true)))  
    t["res_theta"] = t["theta"] - theta_true
    pt_reco = np.sin(t["theta"]) / np.abs(t["qop"])
    pt_true = np.hypot(t["tpx"], t["tpy"])

    # pT also needs normalization to [0,1]
    t["rel_pt"] = (pt_reco - pt_true) / pt_true
    t["pt_hit"] = pt_true

    return t


def has_covariance(tracks):
    """Tell whether the tracks have the covariance of the fit. (expected only for traccc output)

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
    t : pandas.DataFrame, matched tracks with residuals (`add_residuals`) and covariance.

    Returns
    -------
    pandas.DataFrame
        ``t`` with pull_phi, pull_theta, pull_qop and pull_pt; NaN for the
        tracks with a non positive variance.
    """

    # Calculates the charge over momentum residual
    t = t.copy()
    p_true = np.sqrt(t["tpx"] ** 2 + t["tpy"] ** 2 + t["tpz"] ** 2)
    t["res_qop"] = t["qop"] - t["q"] / p_true

    # finds the error in the covariance matrix columns (in the .csv)
    def error(name):
        var = t[f"cov_{name}_{name}"]
        return np.sqrt(var.where(var > 0))

    #Calculates pulls
    t["pull_phi"] = t["res_phi"] / error("phi")
    t["pull_theta"] = t["res_theta"] / error("theta")
    t["pull_qop"] = t["res_qop"] / error("qop")

    # pT = sin(theta) / |q/p|: error propagated with the theta - q/p block
    abs_qop = np.abs(t["qop"])
    d_theta = np.cos(t["theta"]) / abs_qop
    d_qop = -np.sin(t["theta"]) * np.sign(t["qop"]) / t["qop"] ** 2
    var_pt = (d_theta ** 2 * t["cov_theta_theta"] + d_qop ** 2 * t["cov_qop_qop"] + 2 * d_theta * d_qop * t["cov_theta_qop"])
    pt_reco = np.sin(t["theta"]) / abs_qop
    t["pull_pt"] = (pt_reco - t["pt_hit"]) / np.sqrt(var_pt.where(var_pt > 0))
    return t


def fit_quality(tracks):
    """Chi2 of the fitted tracks, with the checks of its distribution.

    If the tracks file has no chi2 column, it is recovered from the p-value
    as ``chi2 = isf(p, ndf)``, which is exact.

    Parameters
    ----------
    tracks : pandas.DataFrame, tracks with ndf and pval (chi2 optional) and n_meas.

    Returns
    -------
    (pandas.DataFrame, dict)
        The tracks with ndf > 0, with the column chi2. ALso dictionary with checks
    """

    # If the relevant columns are not found gives empty dataframe
    if not {"ndf", "pval"}.issubset(tracks.columns):
        return pd.DataFrame(), {}

    # Selects only physical value for the parameters. if input is empty is returned along empty dictionary
    t = tracks[(tracks["ndf"] > 0) & tracks["pval"].notna()].copy()
    if t.empty:
        return t, {}

    # Checks if the chi2 value is off the p-value one (sf is the function that calculates p_value). 
    # If not found, if is defined with the inverse function
    checks = {}
    if "chi2" in t:
        checks["pval_mismatch"] = float(np.max(np.abs(sps.chi2.sf(t["chi2"], t["ndf"]) - t["pval"])))
    else:
        t["chi2"] = sps.chi2.isf(t["pval"].clip(1e-300, 1.0), t["ndf"])

    # Makes Kolmogorov-Smirnov test with the p-value distribution and a unifrom one 
    # Also calculates mean chi2 over degrees of freedom
    ks = sps.kstest(t["pval"], "uniform")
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
    residuals : pandas.DataFrame, matched tracks with residuals and, if available, pulls.

    Returns
    -------
    dict
        Robust widths of the residuals (pT relative, phi and theta in mrad);
        for every pull its robust width and median, and mean and sigma of a
        Gaussian fit of the core with their errors.
    """

    # robust_width is defined in stats.py, just returns 16% and 84% interval, also converts in mrad angles
    out = {"res_pt_rel": robust_width(residuals["rel_pt"]),
           "res_phi_mrad": 1e3 * robust_width(residuals["res_phi"]),
           "res_theta_mrad": 1e3 * robust_width(residuals["res_theta"])}

    # Adds to out the all pulls, median and results of the gaussian fit
    for column in PULLS:
        values = residuals[column] if column in residuals else pd.Series(dtype=float)
        out[f"{column}_width"] = robust_width(values)
        out[f"{column}_median"] = values.median() if len(values) else np.nan
        fit = gaussian_core_fit(values)
        out[f"{column}_mu"], out[f"{column}_mu_err"] = fit["mu"], fit["mu_err"]
        out[f"{column}_sigma"], out[f"{column}_sigma_err"] = fit["sigma"], fit["sigma_err"]

    return out

def summarize(tracks, particles):
    """Counts, efficiency, fake and duplicate rates of one run.

    Parameters
    ----------
    tracks, particles : pandas.DataFrame

    Returns
    -------
    dict
        Counts and rates; every rate has Clopper-Pearson 68% errors
        ``<rate>_lo`` and ``<rate>_hi``.
    """

    # Calculates number of reconstructible and found particles, also total tracks
    rec = particles[particles["reconstructable"]]
    n_rec, n_found = len(rec), int(rec["found"].sum())
    n_tracks = len(tracks)
    # fit_outcome = 1 is traccc's SUCCESS; without the column (Hough) every
    # track counts as fitted
    n_fit_ok = int((tracks["fit_outcome"] == 1).sum()) if "fit_outcome" in tracks else n_tracks

    # Creates a output dictionary, with events, particles (all and charged), measurements (reconstructed and true)
    # succesfull and failed fits, reconstructible and found particles, average number of true and reconstructed measurements
    # match fraction (sanity check, should be close to one, else NaN) and purity
    out = {"events": particles["event"].nunique() if "event" in particles else 1,
           "particles_total": len(particles),
           "charged": (int((particles["q"] != 0).sum()) if "q" in particles else len(particles)),
           "true_measurements": (int(particles["n_true_meas"].sum()) if "n_true_meas" in particles else 0),
           "reco_measurements": int(tracks["n_meas"].sum()),
           "fit_success": n_fit_ok, "fit_failed": n_tracks - n_fit_ok,
           "reconstructable": n_rec, "found": n_found, "tracks": n_tracks,
           "mean_measurements": tracks["n_meas"].mean(),
           "mean_true_measurements": (rec["n_true_meas"].mean() if "n_true_meas" in rec else np.nan),
           "measurement_match_fraction": (tracks["n_meas_matched"].sum() / tracks["n_meas"].sum() if tracks["n_meas"].sum() > 0 else np.nan),
           "mean_purity": tracks.loc[tracks["matched"], "purity"].mean()}

    # Calculates efficiency, fake rate and duplicate rate with a clopper pearson distribution. Then saves them in out
    for name, k, n in (("efficiency", n_found, n_rec),
                       ("fake_rate", int((tracks["category"] == "fake").sum()), n_tracks),
                       ("duplicate_rate", int((tracks["category"] == "duplicate").sum()),
                        n_tracks)):
        value, lo, hi = clopper_pearson(k, n)
        out[name], out[f"{name}_lo"], out[f"{name}_hi"] = float(value), float(lo), float(hi)

    return out

def reduce_run(tracks, particles):
    """Summary and compact tables of the analysis of one run.

    Parameters
    ----------
    tracks, particles : pandas.DataFrame, all the tracks and particles of the run (`analyse_events`).

    Returns
    -------
    dict
        ``summary`` (dict of numbers) and ``tables`` (dict of DataFrames):
        ``particles`` (pt, eta, found of the reconstructable ones),
        ``residuals`` (`RESIDUAL_COLUMNS` of the matched tracks), ``fitted``
        (chi2, ndf) and ``tracks`` (category, n_meas of every track).
    """

    # Adds residuals, pulls and fit quality to the summary table 
    residuals = add_residuals(tracks)
    if has_covariance(residuals):
        residuals = add_pulls(residuals)
    fitted, checks = fit_quality(tracks)
    summary = {**summarize(tracks, particles), **fit_summary(residuals), **checks, "matched_tracks": len(residuals)}

    # Only keeps columns set by the user, also casts as correct type the columns in particles
    rec = particles.loc[particles["reconstructable"], ["pt", "eta", "found"]]
    rec = rec.astype({"pt": "float32", "eta": "float32", "found": bool})
    kept = [c for c in RESIDUAL_COLUMNS if c in residuals]

    #Table updating (for the summary table)
    tables = {
        "particles": rec.reset_index(drop=True),
        "residuals": residuals[kept].astype("float32").reset_index(drop=True),
        "fitted": (fitted[[c for c in FITTED_COLUMNS if c in fitted]].astype("float32").reset_index(drop=True)
                   if len(fitted) else pd.DataFrame(columns=list(FITTED_COLUMNS))),
        "tracks": pd.DataFrame({"category": tracks["category"].astype("category"), "n_meas": tracks["n_meas"].astype("int16")}),
    }
    return {"summary": summary, "tables": tables}


def analyse(tracks_folder, truth_folder, cuts, jobs=1):
    """Analyse one reconstructed run: matching, then `reduce_run`.

    Parameters
    ----------
    tracks_folder, truth_folder : pathlib.Path, folders of the reconstructed tracks and of the simulated run.
    cuts : Cuts
    jobs : int, optional, processes used for the events.

    Returns
    -------
    dict
        See `reduce_run`.
    """
    return reduce_run(*analyse_events(tracks_folder, truth_folder, cuts, jobs))
