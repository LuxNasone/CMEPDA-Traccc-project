/**
 * @file fit.hpp
 * @brief Least squares fits used by the Hough transform (hough.hpp): circle in the transverse plane and straight line in the longitudinal one.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>

#include "utils.hpp"

namespace hough {

/// @brief Input spacepoint
struct point {
    double x = 0.;             ///< Space coordinate x [mm]
    double y = 0.;             ///< Space coordinate y [mm]
    double z = 0.;             ///< Space coordinate z [mm]
    std::uint64_t module = 0;  ///< Module of the hit
    std::size_t index = 0;     ///< Index of the hit
};

namespace detail {

/**
 * @brief Circle of a track in the transverse plane, by its parameters at the point of closest approach (PCA) to the beam line.
 */
struct circle {
    double rho = 0.;     ///< Curvature [mm^{-1}]
    double phi = 0.;     ///< Direction in the transverse plane [rad]
    double d = 0.;       ///< Signed DOCA [mm]
    bool valid = false;  ///< false if the fit failed
};

/**
 * @brief Least squares circle through some hits, with no constraint: the three parameters of the circle are all free, as in a track fit without a
 *        vertex. Karimaki's method : non-iterative, and valid also for straight tracks. It minimizes the distances of the hits from the circle to first
 *        order in rho * d, which is below 1e-3 here; every hit has the same weight.
 * @param pts All the points; only those listed in @p hits are used.
 * @return An invalid circle with fewer than 3 hits or with all of them at the same radius.
 */
inline circle fit_circle(const std::vector<point>& pts, const std::vector<std::size_t>& hits) {

    circle c;
    if (hits.size() < 3) {return c;}

    const double n = static_cast<double>(hits.size());
    double mx = 0., my = 0., mr = 0.;

    const point* inner = &pts[hits.front()];
    const point* outer = inner;
    for (std::size_t h : hits) {
        const point& p = pts[h];
        const double r2 = p.x * p.x + p.y * p.y;
        mx += p.x;
        my += p.y;
        mr += r2;
        if (r2 < inner->x * inner->x + inner->y * inner->y) {inner = &p;}
        if (r2 > outer->x * outer->x + outer->y * outer->y) {outer = &p;}
    }

    mx /= n;
    my /= n;
    mr /= n;

    double cxx = 0., cxy = 0., cyy = 0., cxr = 0., cyr = 0., crr = 0.;
    for (std::size_t h : hits) {
        const point& p = pts[h];
        const double dx = p.x - mx, dy = p.y - my;
        const double dr = p.x * p.x + p.y * p.y - mr;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
        cxr += dx * dr;
        cyr += dy * dr;
        crr += dr * dr;
    }
    if (crr <= 1e-12 * n * mr * mr) {return c;}

    const double q1 = crr * cxy - cxr * cyr;
    const double q2 = crr * (cxx - cyy) - cxr * cxr + cyr * cyr;
    
    double phi = 0.5 * std::atan2(2. * q1, q2);
    if ((outer->x - inner->x) * std::cos(phi) + (outer->y - inner->y) * std::sin(phi) < 0.) {phi += std::numbers::pi;}

    const double sine = std::sin(phi), cosine = std::cos(phi);
    const double kappa = (sine * cxr - cosine * cyr) / crr;
    const double delta = -kappa * mr + sine * mx - cosine * my;
    const double root = std::sqrt(std::max(0., 1. - 4. * delta * kappa));
    if (root <= 0.) {return c;}
    c.rho = 2. * kappa / root;
    c.d = 2. * delta / (1. + root);
    c.phi = utils::wrap(phi);
    c.valid = true;
    return c;
}

/**
 * @brief Computes the distance of a point from a circle 
 * @param p (const point): input point
 * @param c (const circle): input circle
 */
inline double residual_xy(const point& p, const circle& c) {

    const double sine = std::sin(c.phi), cosine = std::cos(c.phi);
    const double value = 0.5 * c.rho * (p.x * p.x + p.y * p.y) - (1. + c.rho * c.d) * (p.x * sine - p.y * cosine) + 0.5 * c.rho * c.d * c.d + c.d;

    return std::abs(2. * value / (1. + std::sqrt(std::max(0., 1. + 2. * c.rho * value))));
}

/**
 * @brief calculates the arc length 
 * @param p (const point): input point
 * @param c (const circle): input circle
 */
inline double arc_length(const point& p, const circle& c) {

    const double sine = std::sin(c.phi), cosine = std::cos(c.phi);
    const double dx = p.x - c.d * sine, dy = p.y + c.d * cosine;
    const double chord = std::hypot(dx, dy);
    const double arc = c.rho == 0. ? chord : 2. * std::asin(std::min(1., std::abs(c.rho) * chord / 2.)) / std::abs(c.rho);

    return dx * cosine + dy * sine < 0. ? -arc : arc;
}

/// @brief Straight line z = z0 + slope * s in the longitudinal plane
struct line {
    double z0 = 0.;      ///< Offset in z [mm]
    double slope = 0.;   ///< Slope of the line
    bool valid = false;  ///< false if the fit fails
};

/**
* @brief line fitting
* @param s, z (const std::vector<double>): longitudinal fit inputs (arc lengths and z of the hits)
*/

inline line fit_line(const std::vector<double>& s, const std::vector<double>& z) {
    const double n = static_cast<double>(s.size());
    double ss = 0., sz = 0., sss = 0., ssz = 0.;
    for (std::size_t i = 0; i < s.size(); ++i) {
        ss += s[i];
        sz += z[i];
        sss += s[i] * s[i];
        ssz += s[i] * z[i];
    }

    line l;
    const double det = n * sss - ss * ss;
    if (s.size() < 2 || std::abs(det) < 1e-9) {return l;}

    l.slope = (n * ssz - ss * sz) / det;
    l.z0 = (sz - l.slope * ss) / n;
    l.valid = true;

    return l;
}

}  // namespace detail

}  // namespace hough
