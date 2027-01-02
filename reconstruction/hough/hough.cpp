/**
 * @file hough.cpp
 * @brief Track reconstruction with the Hough transform (hough.hpp), on the spacepoints written by `traccc_reco --write-spacepoints`.
 */

#include "event_loop.hpp"
#include "hough.hpp"
#include "hough_io.hpp"
#include "utils.hpp"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef RECO_DATA_DIR
#define RECO_DATA_DIR "data"
#endif

namespace {

using clock_type = utils::clock_type;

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
hough::event_result process_event(std::size_t event, const std::filesystem::path& path, const std::filesystem::path& output, const hough::config& cfg, unsigned int thread, clock_type::time_point loop_start) {
    hough::event_result res;
    res.event = event;
    res.thread = thread;
    res.t_start_ms = utils::ms_since(loop_start);

    const auto start = clock_type::now();
    const std::vector<hough::spacepoint_row> rows = hough::read_spacepoints(path);
    res.t_read_ms = utils::ms_since(start);


    std::vector<hough::point> points;
    points.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {points.push_back({rows[i].x, rows[i].y, rows[i].z, rows[i].geometry_id, i});}

    const auto hough_start = clock_type::now();
    const std::vector<hough::track> tracks = hough::find_tracks(points, cfg);
    res.t_hough_ms = utils::ms_since(hough_start);

    hough::write_tracks(output, event, rows, tracks);
    res.n_spacepoints = rows.size();
    res.n_tracks = tracks.size();
    res.t_end_ms = utils::ms_since(loop_start);
    return res;
}

/// @brief Command line of the program
struct command_line {
    std::filesystem::path input;                                                ///< Spacepoints folder (--input-directory or the first plain argument)
    std::filesystem::path config_path = "reconstruction/hough/hough.conf";  ///< Configuration file (--config)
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
           "  --config           configuration file (default: reconstruction/hough/hough.conf)\n"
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

/**
 * @brief Prints the number of events and tracks and the times of the run.
 * @param results Results of the events.
 * @param loop_ms Duration of the event loop [ms].
 * @param n_threads Number of threads used.
 * @param output Output folder.
 */
void print_summary(const std::vector<hough::event_result>& results, double loop_ms, unsigned int n_threads, const std::filesystem::path& output) {
    double total_hough = 0.;
    std::size_t total_tracks = 0;
    for (const hough::event_result& r : results) {
        total_hough += r.t_hough_ms;
        total_tracks += r.n_tracks;
    }

    const double n_events = static_cast<double>(results.size());
    std::cout << "Hough transform: " << results.size() << " events, " << total_tracks << " tracks, " << total_hough / n_events << " ms/event (Hough only). "
              << "Event loop: " << loop_ms << " ms for " << results.size() << " events with " << n_threads << " thread(s) -> " << 1000. * n_events / loop_ms << " events/s.\n"
              << "Tracks and performance.csv in " << output.string() << '\n';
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
    const std::filesystem::path& output = cl.output;

    try {
        hough::config cfg = hough::read_config(cl.config_path.string(), false);
        for (const auto& [name, value] : cl.overrides) {
            if (!hough::set_option(cfg, name, value)) {throw std::runtime_error("unknown option --" + name + " (see --help)");}
        }
        hough::validate(cfg, cl.config_path.string() + " and command line");

        const std::vector<std::pair<std::size_t, std::filesystem::path>> events = hough::find_events(cl.input, cl.skip, cl.events);
        hough::prepare_output(output);
        std::ofstream perf = hough::open_performance(output);

        std::vector<hough::event_result> results(events.size());
        const unsigned int used_threads = static_cast<unsigned int>(std::min<std::size_t>(cl.n_threads, events.size()));

        utils::event_loop loop(events.size());
        const auto loop_start = clock_type::now();
        loop.start(used_threads, [&](unsigned int t) {
            loop.process([&](std::size_t i) {results[i] = process_event(events[i].first, events[i].second, output, cfg, t, loop_start);});
        });
        loop.join();
        const double loop_ms = utils::ms_since(loop_start);
        loop.rethrow_error();

        hough::write_performance(perf, results, used_threads);
        print_summary(results, loop_ms, used_threads, output);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}