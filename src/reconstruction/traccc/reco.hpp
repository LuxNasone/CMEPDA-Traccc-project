/**
 * @file reco.hpp
 * @brief Reconstruction chain shared by the CPU (Alpaka) and GPU (CUDA)
 *        programs. The backend-specific parts (algorithm types, queue/stream,
 *        memory resources, magnetic field) are provided by a Backend struct.
 *
 * Events can be processed in parallel with --threads=N: every thread owns a
 * complete copy of the backend (its own queue/stream, memory, device detector
 * and algorithms) and takes the next free event from a shared counter. With
 * N=1 the behaviour is the same as the original sequential example.
 *
 * With --write-spacepoints the spacepoints of every event are also written to
 * event<N>-spacepoints.csv, as input of the Hough transform (hough_reco).
 *
 * With --groups=N the events are grouped by complexity: they are sorted by
 * their number of cells (rows of event<N>-cells.csv, counted before the
 * event loop) and split into N groups with the same number of events, from
 * the largest to the smallest. The groups are processed one after the other,
 * and all the threads wait for the end of a group before starting the next
 * one, so the GPU only works on events of similar complexity at a time.
 * With --group-threads=t1,...,tN every group has its own number of events
 * processed at the same time (at most --threads). Without --groups the events
 * are processed in input order, as one single group.
 */
#pragma once

// Project include(s).
#include "../reconstruction/csv_writer.hpp"

// reco.hpp is included before the backend headers, so every traccc type used
// by the template must be declared here (non-dependent names are looked up
// where the template is defined, not where it is instantiated).
#include "traccc/edm/measurement_collection.hpp"
#include "traccc/edm/seed_collection.hpp"
#include "traccc/edm/silicon_cell_collection.hpp"
#include "traccc/edm/spacepoint_collection.hpp"
#include "traccc/edm/track_container.hpp"
#include "traccc/edm/track_parameters.hpp"
#include "traccc/finding/finding_config.hpp"
#include "traccc/fitting/fitting_config.hpp"
#include "traccc/seeding/detail/seeding_config.hpp"
#include "traccc/seeding/detail/track_params_estimation_config.hpp"
#include "traccc/utils/event_data.hpp"
#include "traccc/utils/logging.hpp"
#include "traccc/utils/memory_resource.hpp"
#include "traccc/efficiency/seeding_performance_writer.hpp"
#include "traccc/examples/make_magnetic_field.hpp"
#include "traccc/fitting/kalman_filter/kalman_fitter.hpp"
#include "traccc/gbts_seeding/gbts_seeding_config.hpp"
#include "traccc/geometry/detector.hpp"
#include "traccc/geometry/detector_buffer.hpp"
#include "traccc/geometry/host_detector.hpp"
#include "traccc/io/read_cells.hpp"
#include "traccc/io/read_detector.hpp"
#include "traccc/io/read_detector_description.hpp"
#include "traccc/io/utils.hpp"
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

// VecMem include(s).
#include <vecmem/memory/host_memory_resource.hpp>

// System include(s).
#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <latch>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../reconstruction/utils.hpp"

// Output folder for the CSV files, set by CMake (see CMakeLists.txt).
#ifndef RECO_DATA_DIR
#define RECO_DATA_DIR "data"
#endif

namespace reco {

using clock_type = utils::clock_type;

/// Times of the reconstruction steps of one event, in milliseconds.
struct event_times {
    double read = 0.;            ///< Reading the cells from file
    double h2d = 0.;             ///< Copying the cells to the device
    double clusterization = 0.;  ///< Clusterization + measurement sorting
    double spacepoints = 0.;     ///< Spacepoint formation
    double seeding = 0.;         ///< Seeding (triplet or GBTS)
    double params = 0.;          ///< Track parameter estimation
    double finding = 0.;         ///< Track finding (CKF)
    double fitting = 0.;         ///< Track fitting (Kalman)
    double wall = 0.;            ///< From reading to fitting (all of the above)
    double d2h = 0.;             ///< Copying the results back to the host
};

/// Size, times and scheduling information of one processed event.
struct event_result {
    std::size_t event = 0;           ///< Event number
    unsigned int thread = 0;         ///< Thread (and stream) that processed it
    std::size_t queue_pos = 0;       ///< Position of the event in the queue
    std::size_t group = 0;           ///< Complexity group (0 = largest events)
    std::size_t n_cells = 0;
    std::size_t n_measurements = 0;
    std::size_t n_spacepoints = 0;
    std::size_t n_seeds = 0;
    std::size_t n_found_tracks = 0;
    std::size_t n_fitted_tracks = 0;
    event_times times;
    double t_start = 0.;  ///< Start, in ms since the start of the event loop
    double t_end = 0.;    ///< End (after writing), same reference
};

/// Measures the time spent in a scope and stores it, in ms, in @p out.
class scope_timer {
   public:
    explicit scope_timer(double& out) : m_out(out), m_start(clock_type::now()) {}
    ~scope_timer() { m_out = utils::ms_between(m_start, clock_type::now()); }
    scope_timer(const scope_timer&) = delete;
    scope_timer& operator=(const scope_timer&) = delete;

   private:
    double& m_out;
    clock_type::time_point m_start;
};

/// Type of the host magnetic field.
using host_field_t = decltype(traccc::details::make_magnetic_field(
    std::declval<const traccc::opts::magnetic_field&>()));

/**
 * @brief Everything read or built once and then only read by all the threads:
 *        options, detector description, geometry, configurations, field.
 */
struct shared_inputs {
    const traccc::opts::input_data& input_opts;
    const traccc::opts::clusterization& clusterization_opts;
    const traccc::opts::accelerator& accelerator_opts;
    bool use_gbts;
    bool write_spacepoints;  ///< Also write the spacepoints of every event

    traccc::detector_design_description::host& det_descr;
    traccc::detector_conditions_description::host& det_cond;
    traccc::host_detector& detector;
    const host_field_t& field;

    const traccc::gbts_seedfinder_config& gbts_config;
    const traccc::seedfinder_config& seedfinder_config;
    const traccc::seedfilter_config& seedfilter_config;
    const traccc::spacepoint_grid_config& grid_config;
    const traccc::track_params_estimation_config& params_config;
    const traccc::finding_config& finding_config;
    const traccc::fitting_config& fitting_config;

    /// Seeding performance writer, or nullptr when it is not requested.
    /// It is not thread safe: it is only used while holding perf_mutex.
    traccc::seeding_performance_writer* perf_writer;
    std::mutex& perf_mutex;
};

/// Number of bins of every module design, used to size the device buffer.
inline std::vector<unsigned int> design_sizes(
    traccc::detector_design_description::host& det_descr) {
    std::vector<unsigned int> sizes(det_descr.size());
    for (std::size_t i = 0; i < det_descr.size(); ++i) {
        auto this_design = det_descr.at(i);
        sizes[i] = std::max(
            static_cast<unsigned int>(this_design.bin_edges_x().size()),
            static_cast<unsigned int>(this_design.bin_edges_y().size()));
    }
    return sizes;
}

/**
 * @brief One complete reconstruction chain on its own queue/stream: backend
 *        objects, device copies of the detector, field and algorithms.
 *        Every thread owns one worker, so workers never share mutable state.
 */
template <typename Backend>
class worker {
   public:
    using field_t = decltype(std::declval<Backend&>().make_field(
        std::declval<const host_field_t&>(),
        std::declval<const traccc::opts::accelerator&>()));

    worker(shared_inputs& in, const traccc::Logger& parent_log)
        : m_in(in),
          m_det_descr(design_sizes(in.det_descr), m_be.device_mr(),
                      &m_be.host_mr(), vecmem::data::buffer_type::resizable),
          m_det_cond(static_cast<traccc::detector_conditions_description::
                                     buffer::size_type>(in.det_cond.size()),
                     m_be.device_mr()),
          m_detector(traccc::buffer_from_host_detector(
              in.detector, m_be.device_mr(), m_be.copy())),
          m_field(m_be.make_field(in.field, in.accelerator_opts)),
          m_ca(m_be.mr(), m_be.copy(), m_be.queue(), in.clusterization_opts,
               parent_log.clone("ClusteringAlg")),
          m_ms(m_be.mr(), m_be.copy(), m_be.queue(),
               parent_log.clone("MeasSortingAlg")),
          m_sf(m_be.mr(), m_be.copy(), m_be.queue(),
               parent_log.clone("SpFormationAlg")),
          m_sa(in.seedfinder_config, in.grid_config, in.seedfilter_config,
               m_be.mr(), m_be.copy(), m_be.queue(), parent_log.clone("SeedingAlg")),
          m_gbts_sa(in.gbts_config, m_be.mr(), m_be.copy(), m_be.queue(),
                    parent_log.clone("GbtsSeedingAlg")),
          m_tp(in.params_config, m_be.mr(), m_be.copy(), m_be.queue(),
               parent_log.clone("TrackParEstAlg")),
          m_finding(in.finding_config, m_be.mr(), m_be.copy(), m_be.queue(),
                    parent_log.clone("FindingAlg")),
          m_fitting(in.fitting_config, m_be.mr(), m_be.copy(), m_be.queue(),
                    parent_log.clone("FittingAlg")),
          m_log(parent_log.clone()) {
        auto& copy = m_be.copy();
        copy.setup(m_det_descr)->wait();
        copy(vecmem::get_data(in.det_descr), m_det_descr)->wait();
        copy.setup(m_det_cond)->wait();
        copy(vecmem::get_data(in.det_cond), m_det_cond,
             vecmem::copy::type::host_to_device)
            ->wait();
        m_be.synchronize();
    }

    /// Reconstructs one event, writes its tracks and returns its numbers.
    event_result process(std::size_t event, clock_type::time_point loop_start) {
        auto& host_mr = m_be.host_mr();
        auto& mr = m_be.mr();
        auto& copy = m_be.copy();

        event_result res;
        res.event = event;
        res.t_start = utils::ms_between(loop_start, clock_type::now());
        event_times& times = res.times;

        traccc::edm::measurement_collection::buffer measurements_buffer;
        traccc::edm::spacepoint_collection::buffer spacepoints_buffer;
        traccc::edm::seed_collection::buffer seeds_buffer;
        traccc::bound_track_parameters_collection_types::buffer params_buffer(
            0, *mr.host);
        traccc::edm::track_container<traccc::default_algebra>::buffer
            track_candidates_buffer;
        traccc::edm::track_container<traccc::default_algebra>::buffer
            track_states_buffer;

        {
            scope_timer wall_st(times.wall);

            traccc::edm::silicon_cell_collection::host cells_per_event{host_mr};
            {
                scope_timer st(times.read);
                static constexpr bool DEDUPLICATE = true;
                traccc::io::read_cells(
                    cells_per_event, event, m_in.input_opts.directory,
                    m_log->clone(), &m_in.det_cond, m_in.input_opts.format,
                    DEDUPLICATE, m_in.input_opts.use_acts_geom_source);
            }
            res.n_cells = cells_per_event.size();

            // Copy the cells to the device.
            traccc::edm::silicon_cell_collection::buffer cells_buffer(
                static_cast<unsigned int>(cells_per_event.size()), mr.main);
            {
                scope_timer st(times.h2d);
                copy.setup(cells_buffer)->wait();
                copy(vecmem::get_data(cells_per_event), cells_buffer)->wait();
            }

            // Every step synchronizes only the stream of this worker: the
            // other threads keep running.
            {
                scope_timer st(times.clusterization);
                auto unsorted_measurements =
                    m_ca(cells_buffer, m_det_descr, m_det_cond);
                measurements_buffer = m_ms(unsorted_measurements);
                m_be.synchronize();
            }
            {
                scope_timer st(times.spacepoints);
                spacepoints_buffer = m_sf(m_detector, measurements_buffer);
                m_be.synchronize();
            }
            {
                scope_timer st(times.seeding);
                if (m_in.use_gbts) {
                    seeds_buffer =
                        m_gbts_sa(spacepoints_buffer, measurements_buffer);
                } else {
                    seeds_buffer = m_sa(spacepoints_buffer);
                }
                m_be.synchronize();
            }
            {
                scope_timer st(times.params);
                params_buffer = m_tp(m_field, measurements_buffer,
                                     spacepoints_buffer, seeds_buffer);
                m_be.synchronize();
            }
            {
                scope_timer st(times.finding);
                track_candidates_buffer = m_finding(
                    m_detector, m_field, measurements_buffer, params_buffer);
                m_be.synchronize();
            }
            {
                scope_timer st(times.fitting);
                track_states_buffer =
                    m_fitting(m_detector, m_field, track_candidates_buffer);
                m_be.synchronize();
            }
        }  // Stop measuring wall time

        // Copy the results back to the host.
        traccc::edm::measurement_collection::host measurements_per_event{host_mr};
        traccc::edm::spacepoint_collection::host spacepoints_per_event{host_mr};
        traccc::edm::seed_collection::host seeds{host_mr};
        traccc::edm::track_collection<traccc::default_algebra>::host
            track_candidates{host_mr};
        traccc::edm::track_container<traccc::default_algebra>::host track_states{
            host_mr};
        {
            scope_timer st(times.d2h);
            copy(measurements_buffer, measurements_per_event)->wait();
            copy(spacepoints_buffer, spacepoints_per_event)->wait();
            copy(seeds_buffer, seeds)->wait();
            copy(track_candidates_buffer.tracks, track_candidates)->wait();
            copy(track_states_buffer.tracks, track_states.tracks)->wait();
            copy(track_states_buffer.states, track_states.states)->wait();
            m_be.synchronize();
        }

        // Link the fitted tracks to the measurements of the event, then save
        // them. Every event has its own files, so threads never collide.
        track_states.measurements = vecmem::get_data(measurements_per_event);
        reco::write_tracks_csv(
            Backend::output_dir, event,
            traccc::edm::track_container<traccc::default_algebra>::const_data{
                track_states});
        if (m_in.write_spacepoints) {
            reco::write_spacepoints_csv(Backend::output_dir, event,
                                        spacepoints_per_event, measurements_per_event);
        }

        res.n_measurements = measurements_per_event.size();
        res.n_spacepoints = spacepoints_per_event.size();
        res.n_seeds = seeds.size();
        res.n_found_tracks = track_candidates.size();
        res.n_fitted_tracks = track_states.tracks.size();

        if (m_in.perf_writer != nullptr) {
            traccc::event_data evt_data(
                m_in.input_opts.directory, event, host_mr,
                m_in.input_opts.use_acts_geom_source, &m_in.detector,
                m_in.input_opts.format, false);
            const std::lock_guard<std::mutex> lock(m_in.perf_mutex);
            m_in.perf_writer->write(vecmem::get_data(seeds),
                                    vecmem::get_data(spacepoints_per_event),
                                    vecmem::get_data(measurements_per_event),
                                    evt_data);
        }

        res.t_end = utils::ms_between(loop_start, clock_type::now());
        return res;
    }

   private:
    // Members are constructed top to bottom: the backend must come first.
    shared_inputs& m_in;
    Backend m_be;
    traccc::detector_design_description::buffer m_det_descr;
    traccc::detector_conditions_description::buffer m_det_cond;
    traccc::detector_buffer m_detector;
    field_t m_field;

    typename Backend::clusterization m_ca;
    typename Backend::meas_sorting m_ms;
    typename Backend::sp_formation m_sf;
    typename Backend::triplet_seeding m_sa;
    typename Backend::gbts_seeding m_gbts_sa;
    typename Backend::param_estim m_tp;
    typename Backend::finding m_finding;
    typename Backend::fitting m_fitting;

    std::unique_ptr<const traccc::Logger> m_log;
};

/// Options of this program that the traccc option parser does not know.
struct extra_options {
    unsigned int n_threads = 1;        ///< --threads=N: events in parallel
    bool write_spacepoints = false;    ///< --write-spacepoints
    std::size_t n_groups = 0;          ///< --groups=N: complexity groups (0 = none)
    /// --group-threads=t1,...,tN: events in parallel in every group (empty =
    /// --threads for all the groups)
    std::vector<unsigned int> group_threads;
};

/**
 * @brief Number of cells of an event: rows of event<N>-cells.csv, without
 *        the header. It is known before the reconstruction, so it can be
 *        used to group the events by complexity.
 * @param directory input folder, as given to --input-directory
 * @param event event number
 * @throws std::runtime_error if the file cannot be opened
 * @return the number of cells
 */
inline std::size_t count_cells(std::string_view directory, std::size_t event) {
    const std::filesystem::path path =
        std::filesystem::path(traccc::io::get_absolute_path(directory)) /
        traccc::io::get_event_filename(event, "-cells.csv");
    std::ifstream file{path};
    if (!file) {
        throw std::runtime_error("Cannot open " + path.string());
    }
    const auto lines = std::count(std::istreambuf_iterator<char>(file),
                                  std::istreambuf_iterator<char>(), '\n');
    return lines > 0 ? static_cast<std::size_t>(lines) - 1u : 0u;
}

/**
 * @brief Groups the events by complexity.
 *
 * The events are sorted by decreasing number of cells and split into
 * @p n_groups consecutive groups with the same number of events (the first
 * groups get one event more when the division is not exact). Every group so
 * holds events of similar complexity; group 0 has the largest ones. Events
 * with the same number of cells keep their input order (stable sort), so the
 * result is always the same.
 *
 * @param events event numbers
 * @param cells number of cells of every event (same length as events)
 * @param n_groups number of groups; at least 1, at most the events
 * @throws std::invalid_argument if the sizes do not match or n_groups is 0
 * @return the groups, each with its event numbers by decreasing cells
 */
inline std::vector<std::vector<std::size_t>> group_by_complexity(
    const std::vector<std::size_t>& events, const std::vector<std::size_t>& cells,
    std::size_t n_groups) {
    if (cells.size() != events.size()) {
        throw std::invalid_argument("group_by_complexity: one cell count per event needed");
    }
    if (n_groups == 0) {
        throw std::invalid_argument("group_by_complexity: at least one group needed");
    }
    n_groups = std::min(n_groups, std::max<std::size_t>(events.size(), 1u));

    std::vector<std::size_t> pos(events.size());
    for (std::size_t i = 0; i < pos.size(); ++i) {
        pos[i] = i;
    }
    std::stable_sort(pos.begin(), pos.end(), [&](std::size_t a, std::size_t b) {
        return cells[a] > cells[b];
    });

    std::vector<std::vector<std::size_t>> groups(n_groups);
    const std::size_t base = events.size() / n_groups;
    const std::size_t remainder = events.size() % n_groups;
    std::size_t next = 0;
    for (std::size_t g = 0; g < n_groups; ++g) {
        const std::size_t size = base + (g < remainder ? 1u : 0u);
        for (std::size_t k = 0; k < size; ++k) {
            groups[g].push_back(events[pos[next++]]);
        }
    }
    return groups;
}

/**
 * @brief Runs the full reconstruction chain with the given backend.
 * @tparam Backend Struct providing the algorithm types, the queue/stream,
 *         the memory resources and the magnetic field for one platform.
 * @param extra Options of this program: threads (events processed at the
 *        same time), spacepoint output, groups of complexity.
 */
template <typename Backend>
int run(const traccc::opts::detector& detector_opts,
        const traccc::opts::magnetic_field& bfield_opts,
        const traccc::opts::input_data& input_opts,
        const traccc::opts::clusterization& clusterization_opts,
        const traccc::opts::track_seeding& seeding_opts,
        const traccc::opts::track_gbts_seeding& seeding_gbts_opts,
        const traccc::opts::track_finding& finding_opts,
        const traccc::opts::track_propagation& propagation_opts,
        const traccc::opts::track_fitting& fitting_opts,
        const traccc::opts::performance& performance_opts,
        const traccc::opts::accelerator& accelerator_opts,
        std::unique_ptr<const traccc::Logger> ilogger, bool usingGBTS,
        const extra_options& extra) {
    TRACCC_LOCAL_LOGGER(std::move(ilogger));

    // Host memory for everything read once and shared by the threads.
    vecmem::host_memory_resource host_mr;

    // Detector description (module designs and conditions).
    traccc::detector_design_description::host host_det_descr{host_mr};
    traccc::detector_conditions_description::host host_det_cond{host_mr};
    traccc::io::read_detector_description(
        host_det_descr, host_det_cond, detector_opts.detector_file,
        detector_opts.digitization_file, detector_opts.conditions_file,
        traccc::data_format::json);

    // Detray detector (geometry, material, surface grids).
    traccc::host_detector host_det;
    traccc::io::read_detector(host_det, host_mr, detector_opts.detector_file,
                              detector_opts.material_file,
                              detector_opts.grid_file);

    // Algorithm configuration(s): the same for every thread.
    const traccc::gbts_seedfinder_config gbts_config(seeding_gbts_opts);
    const traccc::seedfinder_config seedfinder_config(seeding_opts);
    const traccc::seedfilter_config seedfilter_config(seeding_opts);
    const traccc::spacepoint_grid_config spacepoint_grid_config(seeding_opts);

    detray::propagation::config propagation_config(propagation_opts);

    traccc::finding_config finding_cfg(finding_opts);
    finding_cfg.propagation = propagation_config;

    traccc::fitting_config fitting_cfg(fitting_opts);
    fitting_cfg.propagation = propagation_config;

    traccc::track_params_estimation_config track_params_estimation_config;

    // Magnetic field on the host; every worker prepares its own copy.
    const host_field_t host_field =
        traccc::details::make_magnetic_field(bfield_opts);

    // Seeding performance writer (optional, shared under a mutex).
    traccc::seeding_performance_writer sd_performance_writer(
        traccc::seeding_performance_writer::config{},
        logger().clone("SeedingPerformanceWriter"));
    std::mutex perf_mutex;

    shared_inputs in{input_opts,
                     clusterization_opts,
                     accelerator_opts,
                     usingGBTS,
                     extra.write_spacepoints,
                     host_det_descr,
                     host_det_cond,
                     host_det,
                     host_field,
                     gbts_config,
                     seedfinder_config,
                     seedfilter_config,
                     spacepoint_grid_config,
                     track_params_estimation_config,
                     finding_cfg,
                     fitting_cfg,
                     performance_opts.run ? &sd_performance_writer : nullptr,
                     perf_mutex};

    // The output folder is created before the threads start, so that they
    // never try to create it at the same time.
    std::filesystem::create_directories(Backend::output_dir);

    // Events to process, in input order.
    std::vector<std::size_t> events;
    for (std::size_t event = input_opts.skip;
         event < input_opts.events + input_opts.skip; ++event) {
        events.push_back(event);
    }

    // No more threads than events (and at least one)
    const unsigned int n_threads = static_cast<unsigned int>(std::clamp<std::size_t>(
        events.size(), 1u, extra.n_threads));

    // Groups of events. Without --groups, one group with all the events in
    // input order. With --groups the cells are counted here, before the event
    // loop, so their reading is not part of the measured times.
    std::vector<std::vector<std::size_t>> groups;
    if (extra.n_groups == 0) {
        groups.push_back(events);
    } else {
        std::vector<std::size_t> cells;
        cells.reserve(events.size());
        for (const std::size_t event : events) {
            cells.push_back(count_cells(input_opts.directory, event));
        }
        groups = group_by_complexity(events, cells, extra.n_groups);
    }

    // Events processed at the same time in every group
    std::vector<unsigned int> group_limit(groups.size(), n_threads);
    if (!extra.group_threads.empty()) {
        if (extra.group_threads.size() != groups.size()) {
            throw std::invalid_argument("--group-threads needs one value per group (" +
                                        std::to_string(groups.size()) + ")");
        }
        for (std::size_t g = 0; g < groups.size(); ++g) {
            group_limit[g] = std::min(extra.group_threads[g], n_threads);
        }
    }

    // The queue: the groups one after the other. group_begin[g] is the
    // position of the first event of group g, group_begin[n_groups] the end.
    std::vector<std::size_t> queue;
    std::vector<std::size_t> group_begin{0};
    for (std::size_t g = 0; g < groups.size(); ++g) {
        queue.insert(queue.end(), groups[g].begin(), groups[g].end());
        group_begin.push_back(queue.size());
        TRACCC_INFO("Group " << g << ": " << groups[g].size() << " events, "
                             << group_limit[g] << " at the same time");
    }

    // One result slot per queue position: every thread writes only the slots
    // of its own events, so no lock is needed.
    std::vector<event_result> results(queue.size());

    TRACCC_INFO("Processing " << queue.size() << " events with " << n_threads
                              << " thread(s) in " << groups.size() << " group(s)");

    // One counter per group: the next free event of that group
    std::vector<std::atomic<std::size_t>> next_in_group(groups.size());
    // All the threads wait here at the end of every group
    std::barrier group_done(static_cast<std::ptrdiff_t>(n_threads));
    std::atomic<bool> failed{false};
    std::exception_ptr first_error;
    std::mutex error_mutex;

    // The clock of the event loop starts when every worker is ready, so the
    // set-up of the workers (device copies of the detector) is not counted.
    std::latch ready(n_threads);
    std::latch go(1);
    clock_type::time_point loop_start;

    const auto record_error = [&]() {
        const std::lock_guard<std::mutex> lock(error_mutex);
        if (!first_error) {
            first_error = std::current_exception();
        }
        failed = true;
    };

    const auto work = [&](unsigned int thread_id) {
        std::unique_ptr<worker<Backend>> w;
        try {
            w = std::make_unique<worker<Backend>>(in, logger());
        } catch (...) {
            record_error();
        }
        ready.count_down();
        go.wait();
        for (std::size_t g = 0; g < groups.size(); ++g) {
            // Only the first group_limit[g] threads work on this group; the
            // others (and a thread whose worker failed) just wait at the end
            if (w && thread_id < group_limit[g]) {
                try {
                    while (!failed) {
                        const std::size_t k = next_in_group[g].fetch_add(1);
                        const std::size_t i = group_begin[g] + k;
                        if (i >= group_begin[g + 1]) {
                            break;
                        }
                        results[i] = w->process(queue[i], loop_start);
                        results[i].thread = thread_id;
                        results[i].queue_pos = i;
                        results[i].group = g;
                    }
                } catch (...) {
                    record_error();
                }
            }
            // Every thread arrives here for every group, even after an
            // error, otherwise the others would wait forever
            group_done.arrive_and_wait();
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (unsigned int t = 0; t < n_threads; ++t) {
        threads.emplace_back(work, t);
    }
    ready.wait();
    loop_start = clock_type::now();
    go.count_down();
    for (auto& t : threads) {
        t.join();
    }
    const double loop_ms = utils::ms_between(loop_start, clock_type::now());

    if (first_error) {
        std::rethrow_exception(first_error);
    }
    if (performance_opts.run) {
        sd_performance_writer.finalize();
    }

    // Per-event performance file: one row per event, in event order whatever
    // the order of the queue.
    std::sort(results.begin(), results.end(),
              [](const event_result& a, const event_result& b) {
                  return a.event < b.event;
              });
    const std::string perf_path =
        std::string(Backend::output_dir) + "/performance.csv";
    std::ofstream perf_file{perf_path};
    if (!perf_file) {
        throw std::runtime_error("Cannot open " + perf_path);
    }
    perf_file << "backend,event,n_cells,n_measurements,n_spacepoints,n_seeds,"
                 "n_found_tracks,n_fitted_tracks,t_read_ms,t_h2d_ms,"
                 "t_clusterization_ms,t_spacepoints_ms,t_seeding_ms,"
                 "t_params_ms,t_finding_ms,t_fitting_ms,t_wall_ms,t_d2h_ms,"
                 "n_threads,thread,t_start_ms,t_end_ms,order,queue_pos,group\n";

    std::uint64_t n_cells = 0, n_measurements = 0, n_spacepoints = 0,
                  n_seeds = 0, n_found_tracks = 0, n_fitted_tracks = 0;
    event_times total;
    for (const event_result& r : results) {
        const event_times& t = r.times;
        perf_file << Backend::name << ',' << r.event << ',' << r.n_cells << ','
                  << r.n_measurements << ',' << r.n_spacepoints << ','
                  << r.n_seeds << ',' << r.n_found_tracks << ','
                  << r.n_fitted_tracks << ',' << t.read << ',' << t.h2d << ','
                  << t.clusterization << ',' << t.spacepoints << ','
                  << t.seeding << ',' << t.params << ',' << t.finding << ','
                  << t.fitting << ',' << t.wall << ',' << t.d2h << ','
                  << n_threads << ',' << r.thread << ',' << r.t_start << ','
                  << r.t_end << ',' << (extra.n_groups > 0 ? "grouped" : "input")
                  << ',' << r.queue_pos << ',' << r.group << '\n';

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

    TRACCC_INFO("==> Statistics (" << Backend::name << ") ... ");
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
    TRACCC_INFO("==> Event loop: " << loop_ms << " ms for " << queue.size()
                                   << " events with " << n_threads
                                   << " thread(s) -> "
                                   << (loop_ms > 0. ? 1000. * static_cast<double>(queue.size()) / loop_ms
                                                    : 0.)
                                   << " events/s");

    return 0;
}

/**
 * @brief Reads a whole number of at least 1, the value of an option.
 * @param value the text of the value
 * @param option name of the option, for the error message
 * @throws std::invalid_argument if it is not a positive integer (std::stoul
 *         alone would accept "-1" and turn it into a huge number)
 * @return the number
 */
inline unsigned int parse_positive(std::string_view value, std::string_view option) {
    if (value.empty() ||
        value.find_first_not_of("0123456789") != std::string_view::npos) {
        throw std::invalid_argument(std::string(option) + " needs a positive integer, not '" +
                                    std::string(value) + "'");
    }
    const unsigned long n = std::stoul(std::string(value));
    if (n == 0) {
        throw std::invalid_argument(std::string(option) + " must be at least 1");
    }
    return static_cast<unsigned int>(n);
}

/**
 * @brief Reads a comma separated list of positive integers, e.g. "8,16,32".
 * @param value the text of the list
 * @param option name of the option, for the error message
 * @throws std::invalid_argument if an item is not a positive integer
 * @return the numbers, in order
 */
inline std::vector<unsigned int> parse_positive_list(std::string_view value,
                                                     std::string_view option) {
    std::vector<unsigned int> numbers;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = value.find(',', start);
        numbers.push_back(parse_positive(value.substr(start, comma - start), option));
        if (comma == std::string_view::npos) {
            return numbers;
        }
        start = comma + 1;
    }
}

/**
 * @brief Removes the options of this program from the command line, because
 *        the traccc option parser would refuse them, and returns their values:
 *        --threads=N, --write-spacepoints, --groups=N, --group-threads=t1,...
 *        (the values can also follow the option after a space).
 * @throws std::invalid_argument for a wrong value or a missing one, or for
 *         --group-threads without --groups or with a different number of values
 */
inline extra_options extract_extra_options(int& argc, char* argv[]) {
    extra_options extra;
    // Value of an option given as --name=value or as --name value
    const auto value_of = [&](std::string_view arg, std::string_view name,
                              int& i) -> std::string_view {
        if (arg.size() > name.size() && arg[name.size()] == '=') {
            return arg.substr(name.size() + 1);
        }
        if (i + 1 >= argc) {
            throw std::invalid_argument(std::string(name) + " needs a value");
        }
        return argv[++i];
    };
    const auto is_option = [](std::string_view arg, std::string_view name) {
        return arg == name ||
               (arg.size() > name.size() && arg.substr(0, name.size()) == name &&
                arg[name.size()] == '=');
    };
    int out = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (is_option(arg, "--threads")) {
            extra.n_threads = parse_positive(value_of(arg, "--threads", i), "--threads");
        } else if (is_option(arg, "--groups")) {
            extra.n_groups = parse_positive(value_of(arg, "--groups", i), "--groups");
        } else if (is_option(arg, "--group-threads")) {
            extra.group_threads = parse_positive_list(
                value_of(arg, "--group-threads", i), "--group-threads");
        } else if (arg == "--write-spacepoints") {
            extra.write_spacepoints = true;
        } else {
            argv[out++] = argv[i];
        }
    }
    argc = out;
    argv[argc] = nullptr;

    if (!extra.group_threads.empty()) {
        if (extra.n_groups == 0) {
            throw std::invalid_argument("--group-threads needs --groups");
        }
        if (extra.group_threads.size() != extra.n_groups) {
            throw std::invalid_argument("--group-threads needs one value per group");
        }
        for (const unsigned int t : extra.group_threads) {
            if (t > extra.n_threads) {
                throw std::invalid_argument(
                    "--group-threads values cannot exceed --threads");
            }
        }
    }
    return extra;
}

/**
 * @brief Parses the command line options and runs the chain with @p Backend.
 */
template <typename Backend>
int main(int argc, char* argv[]) {
    std::unique_ptr<const traccc::Logger> logger = traccc::getDefaultLogger(
        std::string("TracccReco_") + Backend::name, traccc::Logging::Level::INFO);

    const extra_options extra = extract_extra_options(argc, argv);

    traccc::opts::detector detector_opts;
    traccc::opts::magnetic_field bfield_opts;
    traccc::opts::input_data input_opts;
    traccc::opts::clusterization clusterization_opts;
    traccc::opts::track_seeding seeding_opts;
    traccc::opts::track_gbts_seeding seeding_gbts_opts;
    traccc::opts::track_finding finding_opts;
    traccc::opts::track_propagation propagation_opts;
    traccc::opts::track_fitting fitting_opts;
    traccc::opts::performance performance_opts;
    traccc::opts::accelerator accelerator_opts;
    traccc::opts::program_options program_opts{
        std::string("Full Tracking Chain (") + Backend::name +
            ") [extra options: --threads=N (events in parallel), "
            "--write-spacepoints (spacepoints to CSV), "
            "--groups=N (complexity groups), "
            "--group-threads=t1,...,tN (events in parallel per group)]",
        {detector_opts, bfield_opts, input_opts, clusterization_opts,
         seeding_opts, seeding_gbts_opts, finding_opts, propagation_opts,
         performance_opts, fitting_opts, accelerator_opts},
        argc,
        argv,
        logger->cloneWithSuffix("Options")};

    return run<Backend>(detector_opts, bfield_opts, input_opts,
                        clusterization_opts, seeding_opts, seeding_gbts_opts,
                        finding_opts, propagation_opts, fitting_opts,
                        performance_opts, accelerator_opts, logger->clone(),
                        seeding_gbts_opts.useGBTS, extra);
}

}  // namespace reco