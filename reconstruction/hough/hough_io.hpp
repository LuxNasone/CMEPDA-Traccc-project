/**
 * @file hough_io.hpp
 * @brief Input and output files of the Hough transform program (hough.cpp): spacepoints, tracks and performance.csv.
 */
#pragma once

#include "hough.hpp"
#include "utils.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hough {

/// @brief One spacepoint of the input file
struct spacepoint_row {
    double x = 0.;                  ///< Space coordinate x [mm]
    double y = 0.;                  ///< Space coordinate y [mm]
    double z = 0.;                  ///< Space coordinate z [mm]
    std::uint64_t geometry_id = 0;  ///< ID of the hit module
    double local0 = 0.;             ///< Local coordinate 0 on the module [mm]
    double local1 = 0.;             ///< Local coordinate 1 on the module [mm]
};

/**
 * @brief Reads `event<N>-spacepoints.csv`. The columns are found by name in the header, so their order does not matter.
 * @param path File to read.
 * @return One row per spacepoint, in the order of the file.
 * @throws std::runtime_error if the file cannot be read or a column is missing.
 */
inline std::vector<spacepoint_row> read_spacepoints(const std::filesystem::path& path) {
    std::ifstream file(path);

    if (!file) {throw std::runtime_error("Cannot open " + path.string());}

    std::string line;
    std::getline(file, line);
    const std::vector<std::string> header = utils::split(utils::trim(line));
    const auto column = [&](const std::string& name) {
        for (std::size_t i = 0; i < header.size(); ++i) {
            if (header[i] == name) {return i;}
        }
        throw std::runtime_error(path.string() + ": no column " + name);};

    const std::size_t cx = column("x"), cy = column("y"), cz = column("z"), cg = column("geometry_id"), c0 = column("local0"), c1 = column("local1");

    std::vector<spacepoint_row> rows;
    while (std::getline(file, line)) {
        const std::vector<std::string> f = utils::split(utils::trim(line));
        if (f.size() < header.size()) {continue;}
        rows.push_back({std::stod(f[cx]), std::stod(f[cy]), std::stod(f[cz]), static_cast<std::uint64_t>(std::stoull(f[cg])), std::stod(f[c0]), std::stod(f[c1])});
    }
    return rows;
}

/**
 * @brief Writes the tracks of one event in a csv file.
 * @param folder Output folder (it must exist).
 * @param event Event number, used in the file names.
 * @param rows Spacepoints of the event, as read by read_spacepoints().
 * @param tracks Tracks found by hough::find_tracks(); their hits are indices into @p rows.
 * @throws std::runtime_error if a file cannot be opened.
 */

inline void write_tracks(const std::filesystem::path& folder, std::size_t event, const std::vector<spacepoint_row>& rows, const std::vector<track>& tracks) {
    char name[64];
    std::snprintf(name, sizeof(name), "event%09zu", event);
    std::ofstream track_file(folder / (std::string(name) + "-tracks.csv"));
    std::ofstream meas_file(folder / (std::string(name) + "-track-measurements.csv"));

    if (!track_file || !meas_file) {throw std::runtime_error("Cannot open the track files in " + folder.string());}

    track_file << std::setprecision(9);
    meas_file << std::setprecision(9);

    track_file << "track_id,fit_outcome,chi2,ndf,pval,n_measurements,n_holes,loc0,loc1,phi,theta,qop,pt_gev,z0_mm,rms_xy_mm,rms_z_mm\n";
    meas_file << "track_id,geometry_id,local0,local1\n";

    for (std::size_t t = 0; t < tracks.size(); ++t) {
        const track& tr = tracks[t];
        const spacepoint_row& first = rows[tr.hits.front()];

        track_file << t << ",1,nan,0,nan," << tr.hits.size() << ",0," << first.local0
                   << ',' << first.local1 << ',' << tr.phi << ',' << tr.theta << ','
                   << tr.qop << ',' << tr.pt_gev << ',' << tr.z0_mm << ','
                   << tr.rms_xy_mm << ',' << tr.rms_z_mm << '\n';
        for (std::size_t h : tr.hits) {meas_file << t << ',' << rows[h].geometry_id << ',' << rows[h].local0 << ',' << rows[h].local1 << '\n';}
    }
}

/// @brief Results of one event
struct event_result {
    std::size_t event = 0;          ///< Event ID
    unsigned int thread = 0;        ///< ID of the thread that processed the event
    std::size_t n_spacepoints = 0;  ///< Number of input spacepoints
    std::size_t n_tracks = 0;       ///< Number of found tracks
    double t_read_ms = 0.;          ///< Time of the spacepoint file reading [ms]
    double t_hough_ms = 0.;         ///< Time of the Hough transform (finding and fit) [ms]
    double t_start_ms = 0.;         ///< Start of the event, from the start of the event loop [ms]
    double t_end_ms = 0.;           ///< End of the event, from the start of the event loop [ms]
};

/**
 * @brief Looks for the files `event<N>-spacepoints.csv` of a folder.
 * @param input Spacepoints folder.
 * @param skip Events to skip.
 * @param n_events Events to process, 0 = all.
 * @return Number and file of the selected events, by event number.
 * @throws std::runtime_error if there are no events.
 */
inline std::vector<std::pair<std::size_t, std::filesystem::path>> find_events(const std::filesystem::path& input, std::size_t skip, std::size_t n_events) {
    std::map<std::size_t, std::filesystem::path> events;
    const std::regex pattern(R"(event(\d+)-spacepoints\.csv)");
    for (const auto& entry : std::filesystem::directory_iterator(input)) {
        std::smatch match;
        const std::string name = entry.path().filename().string();
        if (!std::regex_match(name, match, pattern)) {continue;}
        const std::size_t event = std::stoul(match[1].str());
        // Same selection as traccc: events skip, skip + 1, ..., skip + events - 1
        if (event < skip || (n_events > 0 && event >= skip + n_events)) {continue;}
        events[event] = entry.path();
    }

    if (events.empty()) {throw std::runtime_error("No event*-spacepoints.csv in " + input.string() + " (run traccc_reco with --write-spacepoints)");}
    if (n_events > 0 && events.size() < n_events) {
        std::cerr << "WARNING: " << n_events << " events requested, only " << events.size() << " found in " << input.string() << '\n';
    }

    return {events.begin(), events.end()};
}

/**
 * @brief Prepares the output folder: creates it if missing and removes the tracks of a previous run.
 * @param output Output folder.
 */
inline void prepare_output(const std::filesystem::path& output) {
    std::filesystem::create_directories(output);
    for (const auto& entry : std::filesystem::directory_iterator(output)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("event", 0) == 0 && name.find("-track") != std::string::npos) {std::filesystem::remove(entry.path());}
    }
}

/**
 * @brief Creates performance.csv, with only the header.
 * @param output Output folder (it must exist).
 * @return The open file, for write_performance().
 * @throws std::runtime_error if the file cannot be opened.
 */
inline std::ofstream open_performance(const std::filesystem::path& output) {
    std::ofstream perf(output / "performance.csv");
    if (!perf) {throw std::runtime_error("Cannot open " + (output / "performance.csv").string());}
    perf << "backend,event,n_spacepoints,n_fitted_tracks,t_read_ms,t_hough_ms,t_wall_ms,n_threads,thread,t_start_ms,t_end_ms\n";
    return perf;
}

/**
 * @brief Writes one row per event in performance.csv.
 * @param perf File made by open_performance().
 * @param results Results of the events.
 * @param n_threads Number of threads used.
 */
inline void write_performance(std::ofstream& perf, const std::vector<event_result>& results, unsigned int n_threads) {
    for (const event_result& r : results) {
        perf << "hough," << r.event << ',' << r.n_spacepoints << ',' << r.n_tracks << ',' << r.t_read_ms << ',' << r.t_hough_ms << ','
             << r.t_end_ms - r.t_start_ms << ',' << n_threads << ',' << r.thread << ',' << r.t_start_ms << ',' << r.t_end_ms << '\n';
    }
}

}  // namespace hough
