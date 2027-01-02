/**
 * @file traccc_csv_writer.hpp
 * @brief Writes the spacepoints and the reconstructed tracks of an event
 *        to CSV files, and the sizes and times of all the events to
 *        performance.csv and to the log.
 */
#pragma once

// Project include(s).
#include "traccc/definitions/qualifiers.hpp"
#include "traccc/definitions/primitives.hpp"
#include "traccc/definitions/track_parametrization.hpp"
#include "traccc/edm/track_constituent_link.hpp"
#include "traccc/edm/track_container.hpp"
#include "traccc/io/utils.hpp"
#include "traccc/utils/logging.hpp"

// System include(s).
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace reco {

/// @brief Times taken by each step of the traccc reconstruction of one event [ms]
struct event_times {
    double read = 0.;            ///< Reading the cells from file
    double h2d = 0.;             ///< Host -> device copy
    double clusterization = 0.;  ///< Clusterization of the cells
    double spacepoints = 0.;     ///< Spacepoint formation
    double seeding = 0.;         ///< Seeding
    double params = 0.;          ///< Track parameter estimation
    double finding = 0.;         ///< Track finding (CKF)
    double fitting = 0.;         ///< Track fitting
    double wall = 0.;            ///< Global time of the event, from reading to fitting
    double d2h = 0.;             ///< Device -> host copy
};

/// @brief Output structure: all the relevant information of one event for the data analysis
struct event_result {
    std::size_t event = 0;            ///< Event ID
    unsigned int thread = 0;          ///< Thread ID
    unsigned int device = 0;          ///< GPU on which the event was processed
    std::size_t n_cells = 0;          ///< Number of cells from the digitization
    std::size_t n_measurements = 0;   ///< Number of measurements from the clusterization
    std::size_t n_spacepoints = 0;    ///< Number of spacepoints
    std::size_t n_seeds = 0;          ///< Number of seeds
    std::size_t n_found_tracks = 0;   ///< Number of found tracks
    std::size_t n_fitted_tracks = 0;  ///< Number of fitted tracks
    event_times times;                ///< Times of the reconstruction steps
    double t_start = 0.;              ///< Start of the event, from the start of the event loop [ms]
    double t_end = 0.;                ///< End of the event, from the start of the event loop [ms]
};

/**
 * @brief Writes two files in @p directory for event @p event:
 *        - `event<N>-tracks.csv`: one row per track, with the fit results: the parameters on the surface of the first measurement and their
 *          covariance (the 15 elements of the upper triangle of the 5x5 matrix of loc0, loc1, phi, theta, qop, as `cov_<a>_<b>`)
 *        - `event<N>-track-measurements.csv`: one row per measurement of each track
 * @param directory Output folder (created if missing).
 * @param event Event number, used in the file names.
 * @param tracks_view Fitted tracks, with their states and measurements.
 * @throws std::runtime_error if a file cannot be opened or a track has an
 *         unknown constituent type.
 */
inline void write_tracks_csv(std::string_view directory, std::size_t event, traccc::edm::track_container<traccc::default_algebra>::const_view tracks_view) {
    const traccc::edm::track_container<traccc::default_algebra>::const_device tracks{tracks_view};

    std::filesystem::create_directories(directory);
    const auto path = [&](std::string_view suffix) {return (std::filesystem::path(directory) / traccc::io::get_event_filename(event, suffix)).string();};

    std::ofstream track_file{path("-tracks.csv")};
    std::ofstream meas_file{path("-track-measurements.csv")};
    if (!track_file || !meas_file) {throw std::runtime_error("Cannot open the track CSV files in " + std::string(directory));}

    track_file << std::setprecision(9);
    meas_file << std::setprecision(9);

    constexpr std::size_t n_cov = 5;
    constexpr const char* cov_names[n_cov] = {"loc0", "loc1", "phi", "theta", "qop"};
    constexpr unsigned int cov_index[n_cov] = {traccc::e_bound_loc0, traccc::e_bound_loc1, traccc::e_bound_phi, traccc::e_bound_theta, traccc::e_bound_qoverp};

    track_file << "track_id,fit_outcome,chi2,ndf,pval,n_measurements,n_holes,loc0,loc1,phi,theta,qop";
    for (std::size_t a = 0; a < n_cov; ++a) {
        for (std::size_t b = a; b < n_cov; ++b) {
            track_file << ",cov_" << cov_names[a] << '_' << cov_names[b];
        }
    }

    track_file << '\n';
    meas_file << "track_id,geometry_id,local0,local1\n";

    using size_type = decltype(tracks.tracks.size());
    for (size_type i = 0; i < tracks.tracks.size(); ++i) {
        const auto track = tracks.tracks.at(i);

        unsigned int n_measurements = 0;
        for (const auto& [type, idx] : track.constituent_links()) {
            unsigned int meas_index = 0;
            if (type == traccc::edm::track_constituent_link::measurement) {meas_index = idx;} 
            else if (type ==traccc::edm::track_constituent_link::track_state) {
                const auto state = tracks.states.at(idx);
                if (state.is_hole()) {continue;}
                meas_index = state.measurement_index();
            } 
            else {throw std::runtime_error("Unknown track constituent type");}

            const auto meas = tracks.measurements.at(meas_index);
            meas_file << i << ',' << meas.surface_link().value() << ','
                      << meas.local_position()[0] << ','
                      << meas.local_position()[1] << '\n';
            ++n_measurements;
        }

        const auto& params = track.params();
        const auto local = params.bound_local();
        track_file << i << ',' << static_cast<unsigned int>(track.fit_outcome())
                   << ',' << track.chi2() << ',' << track.ndf() << ','
                   << track.pval() << ',' << n_measurements << ','
                   << track.nholes() << ',' << local[0] << ',' << local[1]
                   << ',' << params.phi() << ',' << params.theta() << ','
                   << params.qop();

        const auto& cov = params.covariance();
        for (std::size_t a = 0; a < n_cov; ++a) {
            for (std::size_t b = a; b < n_cov; ++b) {
                track_file << ',' << traccc::getter::element(cov, cov_index[a], cov_index[b]);
            }
        }

        track_file << '\n';
    }
}

/**
 * @brief Writes `event<N>-spacepoints.csv` in @p directory: one row per spacepoint, with its global position and the module and local position of the measurement it comes from.
 * @param directory : Output folder (created if missing).
 * @param event : Event number, used in the file name.
 * @param spacepoints : Spacepoints of the event, in host memory.
 * @param measurements : Measurements of the event, in host memory.
 * @throws std::runtime_error if the file cannot be opened.
 */

template <typename spacepoint_collection_t, typename measurement_collection_t>
inline void write_spacepoints_csv(std::string_view directory, std::size_t event, const spacepoint_collection_t& spacepoints, const measurement_collection_t& measurements) {
    std::filesystem::create_directories(directory);
    const std::string path = (std::filesystem::path(directory) / traccc::io::get_event_filename(event, "-spacepoints.csv")).string();

    std::ofstream file{path};
    if (!file) {throw std::runtime_error("Cannot open " + path);}

    file << std::setprecision(9);

    file << "spacepoint_id,x,y,z,measurement_id,geometry_id,local0,local1\n";
    for (std::size_t i = 0; i < spacepoints.size(); ++i) {
        const auto sp = spacepoints.at(i);
        const auto meas_index = sp.measurement_index_1();
        const auto meas = measurements.at(meas_index);
        file << i << ',' << sp.x() << ',' << sp.y() << ',' << sp.z() << ','
             << meas_index << ',' << meas.surface_link().value() << ','
             << meas.local_position()[0] << ',' << meas.local_position()[1]
             << '\n';
    }
}

/**
 * @brief Writes `performance.csv` in @p output_dir: one row per event, with its sizes and times.
 * @param output_dir : Output folder (it must exist).
 * @param backend : Name of the backend.
 * @param results : Results of the events.
 * @param n_threads : Number of threads used.
 * @param n_gpus : Number of GPUs used.
 * @throws std::runtime_error if the file cannot be opened.
 */
inline void write_performance_csv(const std::string& output_dir, std::string_view backend, const std::vector<event_result>& results, unsigned int n_threads, unsigned int n_gpus) {
    const std::string perf_path = output_dir + "/performance.csv";
    std::ofstream perf_file{perf_path};
    if (!perf_file) {throw std::runtime_error("Cannot open " + perf_path);}

    perf_file << "backend,event,n_cells,n_measurements,n_spacepoints,n_seeds,n_found_tracks,n_fitted_tracks,t_read_ms,t_h2d_ms,t_clusterization_ms,t_spacepoints_ms,t_seeding_ms,t_params_ms,t_finding_ms,t_fitting_ms,t_wall_ms,t_d2h_ms,n_threads,thread,t_start_ms,t_end_ms,n_gpus,device\n";

    for (const event_result& r : results) {
        const event_times& t = r.times;
        perf_file << backend << ',' << r.event << ',' << r.n_cells << ',' << r.n_measurements << ',' << r.n_spacepoints << ',' << r.n_seeds << ',' << r.n_found_tracks << ','
                  << r.n_fitted_tracks << ',' << t.read << ',' << t.h2d << ',' << t.clusterization << ',' << t.spacepoints << ',' << t.seeding << ',' << t.params << ',' << t.finding << ','
                  << t.fitting << ',' << t.wall << ',' << t.d2h << ','<< n_threads << ',' << r.thread << ',' << r.t_start << ',' << r.t_end << ',' << n_gpus << ',' << r.device << '\n';
    }
}

/**
 * @brief Prints the total sizes and times of the events, and the speed of the event loop.
 * @param log : Logger on which the messages are printed.
 * @param backend : Name of the backend.
 * @param results : Results of the events.
 * @param loop_ms : Duration of the event loop [ms].
 * @param n_threads : Number of threads used.
 * @param n_gpus : Number of GPUs used.
 */
inline void print_summary(const traccc::Logger& log, std::string_view backend, const std::vector<event_result>& results, double loop_ms, unsigned int n_threads, unsigned int n_gpus) {
    // Name used by the TRACCC_INFO macro
    const auto logger = [&log]() -> const traccc::Logger& {return log;};

    std::uint64_t n_cells = 0, n_measurements = 0, n_spacepoints = 0, n_seeds = 0, n_found_tracks = 0, n_fitted_tracks = 0;
    event_times total;
    for (const event_result& r : results) {
        const event_times& t = r.times;
        n_cells += r.n_cells;
        n_measurements += r.n_measurements;
        n_spacepoints += r.n_spacepoints;
        n_seeds += r.n_seeds;
        n_found_tracks += r.n_found_tracks;
        n_fitted_tracks += r.n_fitted_tracks;
        total.read += t.read;
        total.h2d += t.h2d;
        total.clusterization += t.clusterization;
        total.spacepoints += t.spacepoints;
        total.seeding += t.seeding;
        total.params += t.params;
        total.finding += t.finding;
        total.fitting += t.fitting;
        total.wall += t.wall;
        total.d2h += t.d2h;
    }

    TRACCC_INFO("==> Statistics (" << backend << ") ... ");
    TRACCC_INFO("- read    " << n_cells << " cells");
    TRACCC_INFO("- created " << n_measurements << " measurements");
    TRACCC_INFO("- created " << n_spacepoints << " spacepoints");
    TRACCC_INFO("- created " << n_seeds << " seeds");
    TRACCC_INFO("- found   " << n_found_tracks << " tracks");
    TRACCC_INFO("- fitted  " << n_fitted_tracks << " tracks");
    TRACCC_INFO("==> Times summed over the events (ms):");
    TRACCC_INFO("  File reading         " << total.read);
    TRACCC_INFO("  H2D copy             " << total.h2d);
    TRACCC_INFO("  Clusterization       " << total.clusterization);
    TRACCC_INFO("  Spacepoint formation " << total.spacepoints);
    TRACCC_INFO("  Seeding              " << total.seeding);
    TRACCC_INFO("  Track params         " << total.params);
    TRACCC_INFO("  Track finding        " << total.finding);
    TRACCC_INFO("  Track fitting        " << total.fitting);
    TRACCC_INFO("  Wall time            " << total.wall);
    TRACCC_INFO("  D2H copy             " << total.d2h);
    TRACCC_INFO("==> Event loop: " << loop_ms << " ms for " << results.size()
                                   << " events with " << n_threads
                                   << " thread(s) on " << n_gpus << " GPU(s) -> "
                                   << (loop_ms > 0. ? 1000. * static_cast<double>(results.size()) / loop_ms
                                                    : 0.)
                                   << " events/s");
}

}  // namespace reco
