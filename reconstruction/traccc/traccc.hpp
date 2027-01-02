/**
 * @file traccc.hpp
 * @brief Reconstruction chain of the GPU (CUDA) program (traccc.cpp).
 *        The backend-specific parts (algorithm types, queue/stream,
 *        memory resources, magnetic field) are provided by a Backend struct.
 *
 * Events can be processed in parallel with --threads=N: every thread owns a
 * complete copy of the backend (its own queue/stream, memory, device detector
 * and algorithms) and takes the next free event from a shared counter. With
 * N=1 the behaviour is the same as the original sequential example.
 *
 * With --gpus=M the threads are spread round-robin over M devices (thread t
 * runs on device t % M): the device is selected in the thread before its
 * worker is built, so all the worker's resources live on that device.
 *
 * With --write-spacepoints the spacepoints of every event are also written to
 * `event<N>-spacepoints.csv`, as input of the Hough transform (hough.cpp).
 *
 * The files are written to the folder given with --output=DIR (default: Backend::output_dir).
 */
#pragma once

#include "event_loop.hpp"
#include "traccc_csv_writer.hpp"
#include "utils.hpp"
#include "worker.hpp"

#include "traccc/finding/finding_config.hpp"
#include "traccc/fitting/fitting_config.hpp"
#include "traccc/seeding/detail/seeding_config.hpp"
#include "traccc/seeding/detail/track_params_estimation_config.hpp"
#include "traccc/utils/logging.hpp"
#include "traccc/efficiency/seeding_performance_writer.hpp"
#include "traccc/examples/make_magnetic_field.hpp"
#include "traccc/gbts_seeding/gbts_seeding_config.hpp"
#include "traccc/geometry/host_detector.hpp"
#include "traccc/io/read_detector.hpp"
#include "traccc/io/read_detector_description.hpp"
#include "traccc/options/accelerator.hpp"
#include "traccc/options/clusterization.hpp"
#include "traccc/options/detector.hpp"
#include "traccc/options/input_data.hpp"
#include "traccc/options/magnetic_field.hpp"
#include "traccc/options/performance.hpp"
#include "traccc/options/program_options.hpp"
#include "traccc/options/track_finding.hpp"
#include "traccc/options/track_fitting.hpp"
#include "traccc/options/track_gbts_seeding.hpp"
#include "traccc/options/track_propagation.hpp"
#include "traccc/options/track_seeding.hpp"
#include "traccc/utils/propagation.hpp"

#include <vecmem/memory/host_memory_resource.hpp>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <latch>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifndef RECO_DATA_DIR
#define RECO_DATA_DIR "data"
#endif

namespace reco {

/// @brief Options of this program that are not in traccc
struct extra_options {
    unsigned int n_threads = 1;      ///< Number of events processed at the same time.
    bool write_spacepoints = false;  ///< Also write the spacepoints of every event.
    unsigned int n_gpus = 1;         ///< Number of GPUs; thread t runs on device t % n_gpus.
    std::string output_dir;  ///< Empty: Backend::output_dir. Folder where the output files are written (created if missing).
};

/**
 * @brief Removes the options of this program (--threads=N or --threads N, --gpus=M or --gpus M, --write-spacepoints, --output=DIR or --output DIR) from the command line, because the traccc option parser would refuse them, and returns their values.
 */
inline extra_options extract_extra_options(int& argc, char* argv[]) {
    extra_options extra;

    const auto parse = [](std::string_view value, std::string_view name) {

        const unsigned long n = std::stoul(std::string(value));
        if (n == 0) {throw std::invalid_argument(std::string(name) + " must be at least 1");}

        return static_cast<unsigned int>(n);
    };

    int out = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);

        if (arg.rfind("--threads=", 0) == 0) {extra.n_threads = parse(arg.substr(std::string_view("--threads=").size()), "--threads");}
        else if (arg == "--threads" && i + 1 < argc) {extra.n_threads = parse(argv[++i], "--threads");}
        else if (arg.rfind("--gpus=", 0) == 0) {extra.n_gpus = parse(arg.substr(std::string_view("--gpus=").size()), "--gpus");}
        else if (arg == "--gpus" && i + 1 < argc) {extra.n_gpus = parse(argv[++i], "--gpus");}
        else if (arg.rfind("--output=", 0) == 0) {extra.output_dir = arg.substr(std::string_view("--output=").size());}
        else if (arg == "--output" && i + 1 < argc) {extra.output_dir = argv[++i];}
        else if (arg == "--write-spacepoints") {extra.write_spacepoints = true;} 
        else {argv[out++] = argv[i];}
    }
    argc = out;
    argv[argc] = nullptr;
    return extra;
}

/// @brief All the options of the program: the ones of traccc and the extra ones
struct options {
    traccc::opts::detector detector;                   ///< parameters defining detector geometry
    traccc::opts::magnetic_field bfield;               ///< parameters for the magnetic field
    traccc::opts::input_data input;                    ///< input options, like number of events
    traccc::opts::clusterization clusterization;       ///< options for the clusterization algorithm
    traccc::opts::track_seeding seeding;               ///< options for the standard traccc seeding algorithm
    traccc::opts::track_gbts_seeding seeding_gbts;     ///< options for the GBTS seeding algorithm (useGBTS enables it)
    traccc::opts::track_finding finding;               ///< options for the finding algorithm (CKF)
    traccc::opts::track_propagation propagation;       ///< options for the propagation algorithm (CKF)
    traccc::opts::track_fitting fitting;               ///< options for the track fitting algorithm (Kalman filter)
    traccc::opts::performance performance;             ///< options for performance
    traccc::opts::accelerator accelerator;             ///< options for the accelerator
    extra_options extra;                               ///< options of this program, not known by traccc
};

/// @brief Results of the event loop
struct loop_result {
    std::vector<event_result> events;  ///< Results of the events, in order
    double loop_ms = 0.;               ///< Duration of the event loop [ms]
};

/**
 * @brief Reconstructs the events with @p n_threads threads, each with its own worker. The time starts when all the workers are ready.
 * @param in : inputs shared by all the threads
 * @param events : numbers of the events to process
 * @param n_threads : number of threads
 * @param n_gpus : number of GPUs; thread t runs on device t % n_gpus
 * @param log : logger given to the workers
 * @return Results of the events and duration of the loop
 */
template <typename Backend>
loop_result process_events(shared_inputs& in, const std::vector<std::size_t>& events, unsigned int n_threads, unsigned int n_gpus, const traccc::Logger& log) {
    loop_result result;
    result.events.resize(events.size());

    utils::event_loop loop(events.size());
    std::latch ready(n_threads);
    std::latch go(1);
    clock_type::time_point loop_start;

    loop.start(n_threads, [&](unsigned int thread_id) {
        std::unique_ptr<worker<Backend>> w;
        const unsigned int device = thread_id % n_gpus;

        loop.protect([&] {
            Backend::select_device(static_cast<int>(device));
            w = std::make_unique<worker<Backend>>(in, log);
        });

        ready.count_down();
        go.wait();
        if (!w) {return;}
        loop.process([&](std::size_t i) {
            result.events[i] = w->process(events[i], loop_start);
            result.events[i].thread = thread_id;
            result.events[i].device = device;
        });
    });

    ready.wait();
    loop_start = clock_type::now();
    go.count_down();
    loop.join();
    result.loop_ms = utils::ms_between(loop_start, clock_type::now());

    loop.rethrow_error();
    return result;
}

/**
 * @brief Runs the full reconstruction chain with the given backend.
 * @tparam Backend Struct providing the algorithm types, the queue/stream, the memory resources and the magnetic field for one platform.
 * @param opts (const options&): options of the program
 * @param ilogger (std::unique_ptr<const traccc::Logger>): used logger
 */
template <typename Backend>
int run(const options& opts, std::unique_ptr<const traccc::Logger> ilogger) {
    TRACCC_LOCAL_LOGGER(std::move(ilogger));

    const std::string output_dir = opts.extra.output_dir.empty() ? std::string(Backend::output_dir) : opts.extra.output_dir;

    vecmem::host_memory_resource host_mr;

    traccc::detector_design_description::host host_det_descr{host_mr};
    traccc::detector_conditions_description::host host_det_cond{host_mr};
    traccc::io::read_detector_description(host_det_descr, host_det_cond, opts.detector.detector_file, opts.detector.digitization_file, opts.detector.conditions_file, traccc::data_format::json);

    traccc::host_detector host_det;
    traccc::io::read_detector(host_det, host_mr, opts.detector.detector_file, opts.detector.material_file, opts.detector.grid_file);

    const traccc::gbts_seedfinder_config gbts_config(opts.seeding_gbts);
    const traccc::seedfinder_config seedfinder_config(opts.seeding);
    const traccc::seedfilter_config seedfilter_config(opts.seeding);
    const traccc::spacepoint_grid_config spacepoint_grid_config(opts.seeding);

    detray::propagation::config propagation_config(opts.propagation);

    traccc::finding_config finding_cfg(opts.finding);
    finding_cfg.propagation = propagation_config;

    traccc::fitting_config fitting_cfg(opts.fitting);
    fitting_cfg.propagation = propagation_config;

    traccc::track_params_estimation_config track_params_estimation_config;

    const host_field_t host_field = traccc::details::make_magnetic_field(opts.bfield);

    traccc::seeding_performance_writer sd_performance_writer(traccc::seeding_performance_writer::config{}, logger().clone("SeedingPerformanceWriter"));
    std::mutex perf_mutex;

    shared_inputs in{opts.input, opts.clusterization, opts.accelerator, opts.seeding_gbts.useGBTS, opts.extra.write_spacepoints, output_dir, host_det_descr, host_det_cond, host_det,
                     host_field, gbts_config, seedfinder_config, seedfilter_config, spacepoint_grid_config, track_params_estimation_config, finding_cfg,
                     fitting_cfg, opts.performance.run ? &sd_performance_writer : nullptr, perf_mutex};

    std::filesystem::create_directories(output_dir);

    std::vector<std::size_t> events;
    for (std::size_t event = opts.input.skip; event < opts.input.events + opts.input.skip; ++event) {events.push_back(event);}

    unsigned int n_threads = opts.extra.n_threads;
    unsigned int n_gpus = opts.extra.n_gpus;
    n_threads = std::max(1u, std::min<unsigned int>(n_threads, static_cast<unsigned int>(std::max<std::size_t>(events.size(), 1u))));
    const int available_gpus = Backend::device_count();
    if (available_gpus < 1) {throw std::runtime_error("No GPU available");}
    if (n_gpus > static_cast<unsigned int>(available_gpus)) {
        TRACCC_WARNING("Requested " << n_gpus << " GPU(s) but only " << available_gpus << " visible: using " << available_gpus);
        n_gpus = static_cast<unsigned int>(available_gpus);
    }
    if (n_gpus > n_threads) {
        TRACCC_WARNING("Fewer threads (" << n_threads << ") than GPUs (" << n_gpus << "): using " << n_threads << " GPU(s)");
        n_gpus = n_threads;
    }
    TRACCC_INFO("Processing " << events.size() << " events with " << n_threads << " thread(s) on " << n_gpus << " GPU(s)");

    const loop_result result = process_events<Backend>(in, events, n_threads, n_gpus, logger());
    if (opts.performance.run) {sd_performance_writer.finalize();}

    write_performance_csv(output_dir, Backend::name, result.events, n_threads, n_gpus);
    print_summary(logger(), Backend::name, result.events, result.loop_ms, n_threads, n_gpus);

    return 0;
}

/**
 * @brief Parses the command line options and runs the chain with @p Backend.
 */
template <typename Backend>
int main(int argc, char* argv[]) {
    std::unique_ptr<const traccc::Logger> logger = traccc::getDefaultLogger(std::string("TracccReco_") + Backend::name, traccc::Logging::Level::INFO);

    options opts;
    opts.extra = extract_extra_options(argc, argv);

    traccc::opts::program_options program_opts{
        std::string("Full Tracking Chain (") + Backend::name + ") [extra options: --threads=N (events in parallel), --gpus=M (threads spread over M GPUs), --write-spacepoints (spacepoints to CSV), --output=DIR (output folder)]",
        {opts.detector, opts.bfield, opts.input, opts.clusterization, opts.seeding, opts.seeding_gbts, opts.finding, opts.propagation, opts.performance, opts.fitting, opts.accelerator},
        argc, argv, logger->cloneWithSuffix("Options")};

    return run<Backend>(opts, logger->clone());
}

}  // namespace reco
