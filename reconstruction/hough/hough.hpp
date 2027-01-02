/**
 * @file hough.hpp
 * @brief Track finding with the Hough transform, and fit of the tracks found.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "fit.hpp"
#include "utils.hpp"

namespace hough {

/// @brief Configuration parameters of the algorithm (see reconstruction/hough/hough.conf)
struct config {
    double cot_theta_bin = 0.1;        ///< Binning in cot(theta) = z / s (s is the transverse arc length)
    double phi_bin_deg = 0.5;          ///< Binning in phi [deg]
    double kappa_bin_per_mm = 1.2e-4;  ///< Binning in kappa = 1/R [mm^{-1}]
    double min_pt_gev = 0.6;           ///< Minimum reconstructible pT [GeV]
    double bfield_tesla = 2.0;         ///< Strength of the z component of the magnetic field [T]
    unsigned int min_modules = 3;      ///< Minimum number of different modules among the votes of a track
    double max_residual_xy_mm = 0.5;   ///< Max distance of a point from the circle in the transverse plane [mm]
    double max_residual_z_mm = 2.0;    ///< Max distance of a point from the line in the longitudinal fit [mm]
    double max_z0_mm = 250.0;          ///< Max distance of the vertex from the origin along z [mm]
    double max_shared_fraction = 0.5;  ///< Max fraction of a track's hits already used by other tracks; above it the track is a duplicate

    double kappa_max_per_mm() const {return 0.3 * std::abs(bfield_tesla) / min_pt_gev / 1000.0;}
};

/// @brief Found track
struct track {
    std::vector<std::size_t> hits;  ///< Positions in the input vector, by radius
    int charge = 0;                 ///< Charge of the track
    double pt_gev = 0.;             ///< Transverse momentum [GeV]
    double phi = 0.;                ///< Direction at the first hit [rad]
    double theta = 0.;              ///< Polar angle [rad]
    double qop = 0.;                ///< Charge over momentum [GeV^{-1}]
    double z0_mm = 0.;              ///< Vertex z0 [mm]
    double radius_mm = 0.;          ///< Circle radius [mm]
    double rms_xy_mm = 0.;          ///< RMS distance of the hits from the circle [mm]
    double rms_z_mm = 0.;           ///< RMS distance of the hits from the line [mm]
};

namespace detail {

/**
* @brief Counts the different modules of some hits
* @param pts All the points; only those listed in @p hits are used.
*
*/
inline unsigned int count_modules(const std::vector<point>& pts, const std::vector<std::size_t>& hits) {

    std::vector<std::uint64_t> modules;
    modules.reserve(hits.size());
    for (std::size_t h : hits) { modules.push_back(pts[h].module);}
    std::sort(modules.begin(), modules.end());
    return static_cast<unsigned int>(std::unique(modules.begin(), modules.end()) - modules.begin());

}

/**
 * @brief Circle of a cell of the Hough transform: through the origin (d = 0), with direction phi0 and curvature kappa
 * @param phi0, kappa : cell parameters
 */
inline circle cell_circle(double phi0, double kappa) {
    return {-kappa, phi0, 0., true};
}

/**
 * @brief Keeps, for every module, the hit closest to a circle, if it is within a tolerance.
 * @param pts All the points; only those listed in @p hits are used.
 * @param c Circle from which the distances are computed.
 * @param tolerance Function that gives the max distance of a point from the circle [mm]
 * @return The hits kept, sorted by module
 */
template <typename F>
std::vector<std::size_t> closest_per_module(const std::vector<point>& pts, std::vector<std::size_t> hits, const circle& c, const F& tolerance) {
    std::sort(hits.begin(), hits.end(), [&](std::size_t a, std::size_t b) {
        if (pts[a].module != pts[b].module) {return pts[a].module < pts[b].module;}
        return residual_xy(pts[a], c) < residual_xy(pts[b], c);
    });

    std::vector<std::size_t> kept;
    for (std::size_t i = 0; i < hits.size(); ++i) {
        const bool first_of_module = i == 0 || pts[hits[i]].module != pts[hits[i - 1]].module;
        if (first_of_module && residual_xy(pts[hits[i]], c) <= tolerance(pts[hits[i]])) {kept.push_back(hits[i]);}
    }
    return kept;
}

/**
 * @brief Fits the hits of a candidate cell: keeps, for every module, the hit closest to the circle of the cell, then fits, removes the outliers and fits again; fills the track parameters.
 * @param phi0, kappa, phi_bin Parameters and width of the cell
 * @return false if too few hits are left or the track is outside the vertex region
 */
inline bool fit_track(const std::vector<point>& pts, std::vector<std::size_t> hits, double phi0, double kappa, double phi_bin, const config& cfg, track& out) {

    circle c = cell_circle(phi0, kappa);
    hits = closest_per_module(pts, std::move(hits), c, [&](const point& p) {return std::hypot(p.x, p.y) * phi_bin;});

    for (int iteration = 0; iteration < 5; ++iteration) {
        c = fit_circle(pts, hits);
        if (!c.valid) {return false;}

        std::vector<std::size_t> kept = closest_per_module(pts, hits, c, [&](const point&) {return cfg.max_residual_xy_mm;});
        const bool changed = kept.size() != hits.size();
        hits = std::move(kept);
        if (!changed) {break;}
    }
    if (count_modules(pts, hits) < cfg.min_modules) {return false;}

    line l;

    for (int iteration = 0; iteration < 5; ++iteration) {
        std::vector<double> s, z;
        for (std::size_t h : hits) {
            s.push_back(arc_length(pts[h], c));
            z.push_back(pts[h].z);
        }
        l = fit_line(s, z);
        if (!l.valid) {return false;}

        std::vector<std::size_t> kept;
        for (std::size_t i = 0; i < hits.size(); ++i) {
            if (std::abs(z[i] - (l.z0 + l.slope * s[i])) <= cfg.max_residual_z_mm) {kept.push_back(hits[i]);}
        }

        const bool changed = kept.size() != hits.size();
        hits = std::move(kept);
        if (!changed) {break;}
    }

    if (count_modules(pts, hits) < cfg.min_modules || std::abs(l.z0) > cfg.max_z0_mm) {return false;}

    std::sort(hits.begin(), hits.end(), [&](std::size_t a, std::size_t b) {return std::hypot(pts[a].x, pts[a].y) < std::hypot(pts[b].x, pts[b].y);});
    const point& first = pts[hits.front()];

    const bool straight = c.rho == 0.;
    const int charge = straight ? 0 : ((c.rho > 0.) == (cfg.bfield_tesla > 0.) ? +1 : -1);

    double sum_xy = 0., sum_z = 0.;
    for (std::size_t h : hits) {
        const double rxy = residual_xy(pts[h], c);
        const double rz = pts[h].z - (l.z0 + l.slope * arc_length(pts[h], c));
        sum_xy += rxy * rxy;
        sum_z += rz * rz;
    }
    const double n = static_cast<double>(hits.size());

    out.hits = std::move(hits);
    out.charge = charge;
    out.radius_mm = straight ? std::numeric_limits<double>::infinity() : 1. / std::abs(c.rho);
    out.pt_gev = straight ? std::numeric_limits<double>::infinity() : 0.3 * std::abs(cfg.bfield_tesla) * out.radius_mm / 1000.;
    out.phi = utils::wrap(c.phi - c.rho * arc_length(first, c));
    out.theta = std::atan2(1., l.slope);
    out.qop = straight ? 0. : charge * std::sin(out.theta) / out.pt_gev;
    out.z0_mm = l.z0;
    out.rms_xy_mm = std::sqrt(sum_xy / n);
    out.rms_z_mm = std::sqrt(sum_z / n);
    return true;
}

}  // namespace detail

/**
 * @brief Sets one parameter of the configuration from its option name.
 *
 * The names follow the traccc options where the two programs share a
 * parameter (--bfield-value, --finding-min-transverse-momentum); the old names
 * bfield-tesla and min-pt-gev are still accepted. A leading "--" is optional,
 * so the same names work in the configuration file and on the command line.
 *
 * @param cfg Configuration to change.
 * @param name Option name, with or without the leading "--".
 * @param value Value of the option, as text.
 * @return false if the name is not a parameter of the Hough transform.
 * @throws std::runtime_error if the value is not a valid number.
 */
inline bool set_option(config& cfg, std::string name, const std::string& value) {
    if (name.rfind("--", 0) == 0) {name.erase(0, 2);}

    if (name == "cot-theta-bin") {cfg.cot_theta_bin = utils::to_double(name, value);}
    else if (name == "phi-bin-deg") {cfg.phi_bin_deg = utils::to_double(name, value);}
    else if (name == "kappa-bin-per-mm") {cfg.kappa_bin_per_mm = utils::to_double(name, value);}
    else if (name == "finding-min-transverse-momentum" || name == "min-pt-gev") {cfg.min_pt_gev = utils::to_double(name, value);}
    else if (name == "bfield-value" || name == "bfield-tesla") {cfg.bfield_tesla = utils::to_double(name, value);}
    else if (name == "min-modules") {cfg.min_modules = utils::to_unsigned(name, value);}
    else if (name == "max-residual-xy-mm") {cfg.max_residual_xy_mm = utils::to_double(name, value);}
    else if (name == "max-residual-z-mm") {cfg.max_residual_z_mm = utils::to_double(name, value);}
    else if (name == "max-z0-mm") {cfg.max_z0_mm = utils::to_double(name, value);}
    else if (name == "max-shared-fraction") {cfg.max_shared_fraction = utils::to_double(name, value);}
    else {return false;}
    return true;
}

/**
 * @brief Checks that the configuration can be used by find_tracks().
 * @param cfg Configuration to check.
 * @param where Origin of the configuration, used in the error message.
 * @throws std::runtime_error if a bin width or the minimum pT is not positive, the field is 0 or min-modules is less than 3.
 */
inline void validate(const config& cfg, const std::string& where) {
    if (cfg.cot_theta_bin <= 0. || cfg.phi_bin_deg <= 0. || cfg.kappa_bin_per_mm <= 0. || cfg.min_pt_gev <= 0. || cfg.bfield_tesla == 0. || cfg.min_modules < 3) {
        throw std::runtime_error(where + ": bin widths and pT must be positive, B not 0, min-modules at least 3");}
}

/**
 * @brief Reads a configuration file of "key = value" lines ("#" for comments), the format of reconstruction/traccc/traccc.conf.
 *        The leading "--" is optional and spaces around "=" are allowed.
 * @param path File to read, e.g. reconstruction/hough/hough.conf
 * @param check If true (default), validate() the result.
 * @return The configuration; missing keys keep their default value.
 * @throws std::runtime_error if the file cannot be read, or a line, a key or a value is not valid.
 */
inline config read_config(const std::string& path, bool check = true) {
    std::ifstream file(path);
    if (!file) {throw std::runtime_error("Cannot open the Hough configuration " + path);}

    config cfg;
    const auto where = [&](unsigned int number) {return path + ":" + std::to_string(number);};
    utils::read_key_values(file,
        [&](unsigned int number, const std::string& key, const std::string& value) {
            if (!set_option(cfg, key, value)) {throw std::runtime_error(where(number) + ": unknown key: " + key);}
        },
        [&](unsigned int number, const std::string& line) {throw std::runtime_error(where(number) + ": invalid line: " + line);});
    if (check) {validate(cfg, path);}
    return cfg;
}

namespace detail {

// Binning: n_kappa rows (cell centres from -kappa_max to +kappa_max) times
// n_phi columns covering [-pi, pi); the slices of cot(theta) are unbounded.
struct binning {
    std::size_t n_phi;    ///< Number of columns (phi0)
    double phi_bin;       ///< Width of a column [rad]
    std::size_t half;     ///< Row of kappa = 0
    std::size_t n_kappa;  ///< Number of rows (kappa)
    double kappa_bin;     ///< Width of a row [mm^{-1}]

    explicit binning(const config& cfg)
        : n_phi(static_cast<std::size_t>(std::ceil(360. / cfg.phi_bin_deg))),
          phi_bin(2. * std::numbers::pi / static_cast<double>(n_phi)),
          half(static_cast<std::size_t>(std::ceil(cfg.kappa_max_per_mm() / cfg.kappa_bin_per_mm))),
          n_kappa(2 * half + 1),
          kappa_bin(cfg.kappa_bin_per_mm) {}

    /// @brief Curvature at the centre of row @p k [mm^{-1}]
    double kappa_of(std::size_t k) const {return (static_cast<double>(k) - static_cast<double>(half)) * kappa_bin;}

    /// @brief Direction at the centre of a column [rad]
    double phi_of(std::size_t column) const {return -std::numbers::pi + (static_cast<double>(column) + 0.5) * phi_bin;}

    /// @brief Key of a cell in its row
    std::int64_t key(long slice, std::size_t column) const {
        return static_cast<std::int64_t>(slice) * static_cast<std::int64_t>(n_phi) +
               static_cast<std::int64_t>(column);
    }
};

/// One cell of a row of the accumulator.
struct cell {
    long slice = 0;                    ///< Slice of cot(theta)
    std::size_t column = 0;            ///< Column of phi0
    std::vector<std::uint32_t> votes;  ///< Hits that voted for the cell
    unsigned int score = 0;            ///< Different modules among the votes
};
using row = std::unordered_map<std::int64_t, cell>;

// Votes of row k. A hit votes in its cell and in the neighbours closer to
// its exact phi0 and cot(theta), so that a track on a cell border is not split.
inline void fill_row(std::size_t k, const std::vector<point>& pts, const std::vector<double>& radius, const std::vector<double>& azimuth, const binning& bins, const config& cfg, row& cells) {
    constexpr double pi = std::numbers::pi;
    const std::size_t n_phi = bins.n_phi;

    cells.clear();
    const double kappa = bins.kappa_of(k);
    for (std::size_t h = 0; h < pts.size(); ++h) {

        const double r = radius[h];
        if (r <= 0.) {continue;}

        const double sine = r * kappa / 2.;
        if (std::abs(sine) >= 1.) {continue;}

        const double phi_position = (utils::wrap(azimuth[h] - std::asin(sine)) + pi) / bins.phi_bin;
        const std::size_t j = static_cast<std::size_t>(phi_position) % n_phi;
        const std::size_t j_other = phi_position - std::floor(phi_position) < 0.5 ? (j + n_phi - 1) % n_phi : (j + 1) % n_phi;
        
        const double arc = kappa == 0. ? r : 2. * std::asin(sine) / kappa;
        const double cot_position = pts[h].z / arc / cfg.cot_theta_bin;
        const long t = static_cast<long>(std::floor(cot_position));
        const long t_other = cot_position - std::floor(cot_position) < 0.5 ? t - 1 : t + 1;

        for (const long slice : {t, t_other}) {
            for (const std::size_t column : {j, j_other}) {
                cell& c = cells[bins.key(slice, column)];
                c.slice = slice;
                c.column = column;
                c.votes.push_back(static_cast<std::uint32_t>(h));
            }
        }
    }
    for (auto& entry : cells) {
        cell& c = entry.second;
        if (c.votes.size() >= cfg.min_modules) {
            std::vector<std::size_t> hits(c.votes.begin(), c.votes.end());
            c.score = count_modules(pts, hits);
        }
    }
}

/**
 * @brief Checks if a cell of row @p k is a local maximum among its neighbours in kappa and phi0, in the same slice of cot(theta).
 *        Between cells with the same score the first one wins.
 * @param previous, current, next : rows k - 1, k and k + 1
 */
inline bool is_peak(const cell& c, std::size_t k, const row& previous, const row& current, const row& next, const binning& bins) {
    const std::size_t n_phi = bins.n_phi;
    const std::size_t index = k * n_phi + c.column;
    for (int dk = -1; dk <= 1; ++dk) {
        if ((dk < 0 && k == 0) || (dk > 0 && k + 1 == bins.n_kappa)) {continue;}
        const row& neighbours = dk < 0 ? previous : (dk == 0 ? current : next);
        const std::size_t kk = static_cast<std::size_t>(static_cast<long>(k) + dk);
        for (int dj = -1; dj <= 1; ++dj) {
            if (dk == 0 && dj == 0) {continue;}
            const std::size_t jj = (c.column + n_phi + static_cast<std::size_t>(dj + 1) - 1) % n_phi;
            const auto found = neighbours.find(bins.key(c.slice, jj));
            if (found == neighbours.end()) {continue;}
            const unsigned int other = found->second.score;
            if (other > c.score || (other == c.score && kk * n_phi + jj < index)) {return false;}
        }
    }
    return true;
}

// Duplicates: best candidates first, then drop those sharing too many hits
// with the tracks already accepted. The last criterion (the hits) only
// makes the order, and so the result, independent of the order of the cells.
inline std::vector<track> remove_duplicates(std::vector<track> candidates, const config& cfg) {
    std::sort(candidates.begin(), candidates.end(), [](const track& a, const track& b) {
        
        if (a.hits.size() != b.hits.size()) {return a.hits.size() > b.hits.size();}

        if (a.rms_xy_mm != b.rms_xy_mm) {return a.rms_xy_mm < b.rms_xy_mm;}

        return a.hits < b.hits;
    });
    std::vector<track> accepted;
    std::unordered_set<std::size_t> used;
    for (track& t : candidates) {
        std::size_t shared = 0;
        for (std::size_t h : t.hits) {shared += used.count(h);}
        if (static_cast<double>(shared) > cfg.max_shared_fraction * static_cast<double>(t.hits.size())) {continue;}
        used.insert(t.hits.begin(), t.hits.end());
        accepted.push_back(std::move(t));
    }
    return accepted;
}

}  // namespace detail

/**
 * @brief Finds and fits the tracks of one event.
 *
 * The transform has three parameters: the curvature kappa, the direction phi0
 * at the origin and cot(theta). For every kappa a hit votes in the cells of
 * its phi0 and of its cot(theta) = z / s, where s is the transverse arc length
 * from the origin to the hit along the circle of that kappa (s = r only for a
 * straight track). The pattern recognition assumes tracks from the origin
 * (d0 = 0, z0 = 0); the fit that follows has no such constraint.
 *
 * The accumulator is sparse: only the cells with at least one vote exist, and
 * only three rows of kappa (k - 1, k, k + 1) are kept at a time, enough to
 * find the local maxima of row k.
 *
 * @param pts The hits of the event (global positions, modules).
 * @param cfg Parameters of the Hough transform and of the fit.
 * @return The tracks, best first (more hits, then smaller residuals).
 */
inline std::vector<track> find_tracks(const std::vector<point>& pts, const config& cfg) {

    // Transverse radius and azimuth of every hit, computed once.
    std::vector<double> radius(pts.size()), azimuth(pts.size());
    for (std::size_t h = 0; h < pts.size(); ++h) {
        radius[h] = std::hypot(pts[h].x, pts[h].y);
        azimuth[h] = std::atan2(pts[h].y, pts[h].x);
    }

    const detail::binning bins(cfg);
    const auto fill = [&](std::size_t k, detail::row& cells) {detail::fill_row(k, pts, radius, azimuth, bins, cfg, cells);};

    std::vector<track> candidates;
    detail::row previous, current, next;
    fill(0, current);
    if (bins.n_kappa > 1) {fill(1, next);}
    for (std::size_t k = 0; k < bins.n_kappa; ++k) {
        for (const auto& entry : current) {
            const detail::cell& c = entry.second;
            if (c.score < cfg.min_modules || !detail::is_peak(c, k, previous, current, next, bins)) {continue;}
            std::vector<std::size_t> hits(c.votes.begin(), c.votes.end());
            std::sort(hits.begin(), hits.end());
            hits.erase(std::unique(hits.begin(), hits.end()), hits.end());
            track t;
            if (detail::fit_track(pts, std::move(hits), bins.phi_of(c.column), bins.kappa_of(k), bins.phi_bin, cfg, t)) {candidates.push_back(std::move(t));}
        }
        std::swap(previous, current);
        std::swap(current, next);
        next.clear();
        if (k + 2 < bins.n_kappa) {
            fill(k + 2, next);
        }
    }

    return detail::remove_duplicates(std::move(candidates), cfg);
}

}  // namespace hough
