/**
 * @file hough_reco.cpp
 * @brief Track reconstruction with the Hough transform (hough.hpp), on the spacepoints written by `traccc_reco_gpu --write-spacepoints`.
 */

#include "utils.hpp"
#include "hough.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef RECO_DATA_DIR
#define RECO_DATA_DIR "data"
#endif

namespace {

using clock_type = utils::clock_type;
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
std::vector<spacepoint_row> read_spacepoints(const std::filesystem::path& path) {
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
 * @brief Writes the tracks of one event in the format of csv_writer.hpp, plus some columns of the Hough fit at the end of tracks.csv.
 * @param folder Output folder (it must exist).
 * @param event Event number, used in the file names.
 * @param rows Spacepoints of the event, as read by read_spacepoints().
 * @param tracks Tracks found by hough::find_tracks(); their hits are indices into @p rows.
 * @throws std::runtime_error if a file cannot be opened.
 */

void write_tracks(const std::filesystem::path& folder, std::size_t event, const std::vector<spacepoint_row>& rows, const std::vector<hough::track>& tracks) {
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
        const hough::track& tr = tracks[t];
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
 * @brief Processes one event: reads its spacepoints, finds the tracks and writes them. Each event has its own files, so several events can be
 *        processed at the same time.
 * @param event Event number.
 * @param path Spacepoint file of the event.
 * @param output Output folder of the tracks.
 * @param cfg Configuration of the Hough transform.
 * @param thread Index of the thread that processes the event.
 * @param loop_start Start of the event loop, origin of t_start_ms and t_end_ms.
 * @return Sizes and times of the event.
 * @throws std::runtime_error if a file cannot be read or written.
 */
event_result process_event(std::size_t event, const std::filesystem::path& path, const std::filesystem::path& output, const hough::config& cfg, unsigned int thread, clock_type::time_point loop_start) {
    event_result res;
    res.event = event;
    res.thread = thread;
    res.t_start_ms = utils::ms_since(loop_start);

    const auto start = clock_type::now();
    const std::vector<spacepoint_row> rows = read_spacepoints(path);
    res.t_read_ms = utils::ms_since(start);


    std::vector<hough::point> points;
    points.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {points.push_back({rows[i].x, rows[i].y, rows[i].z, rows[i].geometry_id, i});}

    const auto hough_start = clock_type::now();
    const std::vector<hough::track> tracks = hough::find_tracks(points, cfg);
    res.t_hough_ms = utils::ms_since(hough_start);

    write_tracks(output, event, rows, tracks);
    res.n_spacepoints = rows.size();
    res.n_tracks = tracks.size();
    res.t_end_ms = utils::ms_since(loop_start);
    return res;
}

/// @brief Command line of the program
struct command_line {
    std::filesystem::path input;                                                ///< Spacepoints folder (--input-directory or the first plain argument)
    std::filesystem::path config_path = "src/reconstruction/hough/hough.conf";  ///< Configuration file (--config)
    std::filesystem::path output = RECO_DATA_DIR "/reco_hough";                 ///< Output folder (--output)
    unsigned int n_threads = 1;                                                 ///< Events processed in parallel (--threads)
    std::size_t events = 0;                                                     ///< Events to process, 0 = all (--input-events)
    std::size_t skip = 0;                                                       ///< Events to skip (--input-skip)
    std::vector<std::pair<std::string, std::string>> overrides;                 ///< Parameters of the Hough transform, replacing the ones of the configuration file
};

/**
 * @brief Usage message of the program.
 * @param program Name of the executable (argv[0]).
 */
std::string usage(const std::string& program) {
    return "Usage: " + program + " <spacepoints folder> [options]\n"
           "Options (as --name=value or --name value):\n"
           "  --input-directory  spacepoints folder (instead of the first argument)\n"
           "  --input-events     number of events to process (default: all)\n"
           "  --input-skip       number of events to skip (default: 0)\n"
           "  --threads          events processed in parallel (default: 1)\n"
           "  --config           configuration file (default: src/reconstruction/hough/hough.conf)\n"
           "  --output           output folder (default: " RECO_DATA_DIR "/reco_hough)\n"
           "  --<key>            any key of the configuration file, e.g. --finding-min-transverse-momentum=0.8,\n"
           "                     replaces its value in the file\n";
}

/**
 * @brief Reads the command line. The options have the names of the traccc ones where the two programs share them (--input-directory, --input-events,
 *        --input-skip, --threads); the parameters of the Hough transform are checked later, against the configuration.
 * @param argc Number of command line arguments.
 * @param argv The arguments.
 * @return The parsed command line.
 * @throws std::invalid_argument on a wrong command line, with the reason as message.
 */
command_line parse_command_line(int argc, char* argv[]) {
    command_line cl;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--", 0) != 0) {
            if (!cl.input.empty()) {throw std::invalid_argument("unexpected argument " + arg);}
            cl.input = arg;
            continue;
        }

        std::string name = arg.substr(2), value;
        const auto equal = name.find('=');
        if (equal != std::string::npos) {
            value = name.substr(equal + 1);
            name.erase(equal);
        } else if (i + 1 < argc) {
            value = argv[++i];
        } else {
            throw std::invalid_argument("no value for --" + name);
        }

        if (name == "input-directory") {cl.input = value;}
        else if (name == "input-events") {cl.events = utils::to_unsigned(arg, value);}
        else if (name == "input-skip") {cl.skip = utils::to_unsigned(arg, value);}
        else if (name == "threads") {cl.n_threads = utils::to_unsigned("--threads", value);}
        else if (name == "config") {cl.config_path = value;}
        else if (name == "output") {cl.output = value;}
        else {cl.overrides.emplace_back(name, value);}
    }
    if (cl.input.empty()) {throw std::invalid_argument("no spacepoints folder");}
    if (cl.n_threads == 0) {throw std::invalid_argument("--threads must be at least 1");}
    return cl;
}

}  // namespace

/**
 * @brief Main routine: Hough transform on the events of a spacepoints folder.
 * @param argc Number of command line arguments.
 * @param argv The spacepoints folder and the options (see usage()).
 * @return 0 on success, 1 on a wrong command line or an error.
 */
int main(int argc, char* argv[]) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
            std::cout << usage(argv[0]);
            return 0;
        }
    }

    command_line cl;
    try {
        cl = parse_command_line(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n' << usage(argv[0]);
        return 1;
    }
    const std::filesystem::path& input = cl.input;
    const std::filesystem::path& output = cl.output;
    const unsigned int n_threads = cl.n_threads;

    try {
        hough::config cfg = hough::read_config(cl.config_path.string(), false);
        for (const auto& [name, value] : cl.overrides) {
            if (!hough::set_option(cfg, name, value)) {throw std::runtime_error("unknown option --" + name + " (see --help)");}
        }
        hough::validate(cfg, cl.config_path.string() + " and command line");

        std::map<std::size_t, std::filesystem::path> events;
        const std::regex pattern(R"(event(\d+)-spacepoints\.csv)");
        for (const auto& entry : std::filesystem::directory_iterator(input)) {
            std::smatch match;
            const std::string name = entry.path().filename().string();
            if (!std::regex_match(name, match, pattern)) {continue;}
            const std::size_t event = std::stoul(match[1].str());
            // Same selection as traccc: events skip, skip + 1, ..., skip + events - 1
            if (event < cl.skip || (cl.events > 0 && event >= cl.skip + cl.events)) {continue;}
            events[event] = entry.path();
        }

        if (events.empty()) {throw std::runtime_error("No event*-spacepoints.csv in " + input.string() + " (run traccc_reco_gpu with --write-spacepoints)");}
        if (cl.events > 0 && events.size() < cl.events) {
            std::cerr << "WARNING: " << cl.events << " events requested, only " << events.size() << " found in " << input.string() << '\n';
        }

        std::filesystem::create_directories(output);
        for (const auto& entry : std::filesystem::directory_iterator(output)) {
            const std::string name = entry.path().filename().string();
            if (name.rfind("event", 0) == 0 && name.find("-track") != std::string::npos) {std::filesystem::remove(entry.path());}
        }

        std::ofstream perf(output / "performance.csv");
        if (!perf) {throw std::runtime_error("Cannot open " + (output / "performance.csv").string());}
        perf << "backend,event,n_spacepoints,n_fitted_tracks,t_read_ms,t_hough_ms,t_wall_ms,n_threads,thread,t_start_ms,t_end_ms\n";

        const std::vector<std::pair<std::size_t, std::filesystem::path>> todo(events.begin(), events.end());
        std::vector<event_result> results(todo.size());
        std::atomic<std::size_t> next{0};
        std::atomic<bool> stop{false};
        std::exception_ptr first_error;
        std::mutex error_mutex;

        const unsigned int used_threads = static_cast<unsigned int>(std::min<std::size_t>(n_threads, todo.size()));
        const auto loop_start = clock_type::now();
        std::vector<std::thread> workers;
        for (unsigned int t = 0; t < used_threads; ++t) {
            workers.emplace_back([&, t] {
                try {
                    for (std::size_t i = next++; i < todo.size() && !stop; i = next++) {results[i] = process_event(todo[i].first, todo[i].second, output, cfg, t, loop_start);}
                } catch (...) {
                    const std::lock_guard<std::mutex> lock(error_mutex);
                    if (!first_error) {first_error = std::current_exception();}
                    stop = true;
                }
            });
        }
        for (std::thread& w : workers) {w.join();}
        const double loop_ms = utils::ms_since(loop_start);
        if (first_error) {std::rethrow_exception(first_error);}

        double total_hough = 0.;
        std::size_t total_tracks = 0;
        for (const event_result& r : results) {
            perf << "hough," << r.event << ',' << r.n_spacepoints << ',' << r.n_tracks << ',' << r.t_read_ms << ',' << r.t_hough_ms << ','
                 << r.t_end_ms - r.t_start_ms << ',' << used_threads << ',' << r.thread << ',' << r.t_start_ms << ',' << r.t_end_ms << '\n';
            total_hough += r.t_hough_ms;
            total_tracks += r.n_tracks;
        }

        const double n_events = static_cast<double>(results.size());
        std::cout << "Hough transform: " << results.size() << " events, " << total_tracks << " tracks, " << total_hough / n_events << " ms/event (Hough only). "
                  << "Event loop: " << loop_ms << " ms for " << results.size() << " events with " << used_threads << " thread(s) -> " << 1000. * n_events / loop_ms << " events/s.\n"
                  << "Tracks and performance.csv in " << output.string() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}