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

#include "traccc_csv_writer.hpp"
#include "utils.hpp"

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

#include <vecmem/memory/host_memory_resource.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <latch>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifndef RECO_DATA_DIR
#define RECO_DATA_DIR "data"
#endif

namespace reco {

using clock_type = utils::clock_type;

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

/// @brief Measures the time spent in a scope and writes it, in ms, to a double when the scope ends
class scope_timer {
    public:

    //Constructor : asks for the ending and starting time (now stands for when the object is created)
    explicit scope_timer(double& out) : m_out(out), m_start(clock_type::now()) {}

    // Destrcutor : sets out as the timelapse bewteen start and now at the moment of destruction
    ~scope_timer() { m_out = utils::ms_between(m_start, clock_type::now()); }

    // Rule of three : copy and assignement operator, they block copy and copy assignement
    scope_timer(const scope_timer&) = delete;
    scope_timer& operator=(const scope_timer&) = delete;

    private:

    double& m_out;                    ///< Where the elapsed time is written [ms]
    clock_type::time_point m_start;   ///< Start time, set at construction
};

// Makes a magnetic field out of the options and aliases it as host_field_t
using host_field_t = decltype(traccc::details::make_magnetic_field(std::declval<const traccc::opts::magnetic_field&>()));

/**
 * @brief Everything read or built once and then only read by all the threads: options, detector description, geometry, configurations, field.
 */
struct shared_inputs {
    const traccc::opts::input_data& input_opts;                ///< Options for input reading
    const traccc::opts::clusterization& clusterization_opts;   ///< Clusterization parameters
    const traccc::opts::accelerator& accelerator_opts;         ///< Accelerator options
    bool use_gbts;                                             ///< If true uses GBTS instead of the default traccc seeding
    bool write_spacepoints;                                    ///< If true writes the spacepoints in an output file

    const std::string& output_dir;                             ///< Folder where the output files are written

    traccc::detector_design_description::host& det_descr;      ///< Description of the geometric properties of the detector
    traccc::detector_conditions_description::host& det_cond;   ///< Individual conditions of each module
    traccc::host_detector& detector;                           ///< Complete detector geometry
    const host_field_t& field;                                 ///< Magnetic field

    const traccc::gbts_seedfinder_config& gbts_config;         ///< GBTS parameters, used if use_gbts is true
    const traccc::seedfinder_config& seedfinder_config;        ///< Cut values for the seeding
    const traccc::seedfilter_config& seedfilter_config;        ///< Parameters for the best seed selection
    const traccc::spacepoint_grid_config& grid_config;         ///< z and phi binning of the spacepoint grid
    const traccc::track_params_estimation_config& params_config;  ///< Track parameter estimation configuration
    const traccc::finding_config& finding_config;              ///< CKF configuration
    const traccc::fitting_config& fitting_config;              ///< Kalman fit configuration

    traccc::seeding_performance_writer* perf_writer;           ///< Writer of the performance against the MC truth (may be null)
    std::mutex& perf_mutex;                                    ///< Mutex of perf_writer, shared by the threads
};

/**
 * @brief Starting from the detector module description, it creates a vector with, for every module design, the larger of its numbers of bin edges along x and y.
 * Meant for memory optimization and creation of a proper buffer that can contain all the data
 * @param det_descr (traccc::detector_design_description::host): the input detector description 
 */
inline std::vector<unsigned int> design_sizes(traccc::detector_design_description::host& det_descr) {
    
    // Total number of modules
    std::vector<unsigned int> sizes(det_descr.size());

    // Saves, for every module the largest dimension (x or y), and stores the value in the returned vector
    for (std::size_t i = 0; i < det_descr.size(); ++i) {
        auto this_design = det_descr.at(i);
        sizes[i] = std::max(static_cast<unsigned int>(this_design.bin_edges_x().size()), static_cast<unsigned int>(this_design.bin_edges_y().size()));
    }

    return sizes;
}

/**
 * @brief One complete reconstruction chain on its own queue/stream: backend, objects, device copies of the detector, field and algorithms.
 *        Every thread owns one worker, so workers never share mutable state.
 */
template <typename Backend>
class worker {
    public:

    //Again aliases a magnetic field created by CUDA, starting from the host one
    using field_t = decltype(std::declval<Backend&>().make_field(std::declval<const host_field_t&>(), std::declval<const traccc::opts::accelerator&>()));
    
    /**
     * @brief defines the resources accessible to a single worker
     * @param in : inputs shared by all threads (detector, accelerator_opts, clusterization_opts)
     * @param parent_log : Logger printed on screen during execution
     */
    worker(shared_inputs& in, const traccc::Logger& parent_log)
        // Saves shared inputs
        : m_in(in),

          //Defines modules design buffer and copies it. Resizable buffer (fixed memory, variable size) 
          m_det_descr(design_sizes(in.det_descr), m_be.device_mr(), &m_be.host_mr(), vecmem::data::buffer_type::resizable),

          //Defines module conditions buffer (number of elements and buffer memory) and copies it 
          m_det_cond(static_cast<traccc::detector_conditions_description::buffer::size_type>(in.det_cond.size()), m_be.device_mr()),

          //Defines detector geometry buffer and copies it
          m_detector(traccc::buffer_from_host_detector(in.detector, m_be.device_mr(), m_be.copy())),

          //Creates the magnetic field defined in the shared inputs
          m_field(m_be.make_field(in.field, in.accelerator_opts)),

          //Here every algorithm gets defined. Every line must be readen this way:
          //1) where to allocate memory
          //2) how to copy data
          //3) where to launch kernel
          //4) what are the algorithm settings (set in .conf or command line)
          //5) where (in the log file) to write the messages
          //Clusterization algortihm
          m_ca(m_be.mr(), m_be.copy(), m_be.queue(), in.clusterization_opts, parent_log.clone("ClusteringAlg")),
          //Measurement sorting algorithm
          m_ms(m_be.mr(), m_be.copy(), m_be.queue(), parent_log.clone("MeasSortingAlg")),
          //Spacepoint formation algorithm
          m_sf(m_be.mr(), m_be.copy(), m_be.queue(), parent_log.clone("SpFormationAlg")),
          //Seeding algorithm
          m_sa(in.seedfinder_config, in.grid_config, in.seedfilter_config, m_be.mr(), m_be.copy(), m_be.queue(), parent_log.clone("SeedingAlg")),
          //Defines if GBTS seeding is used
          m_gbts_sa(in.gbts_config, m_be.mr(), m_be.copy(), m_be.queue(), parent_log.clone("GbtsSeedingAlg")),
          //Parameter estimation algorithm
          m_tp(in.params_config, m_be.mr(), m_be.copy(), m_be.queue(), parent_log.clone("TrackParEstAlg")),
          //Track finding algorithm
          m_finding(in.finding_config, m_be.mr(), m_be.copy(), m_be.queue(), parent_log.clone("FindingAlg")),
          //Track finding algorithm
          m_fitting(in.fitting_config, m_be.mr(), m_be.copy(), m_be.queue(), parent_log.clone("FittingAlg")),

          m_log(parent_log.clone()) {
        //Object that executes copies
        auto& copy = m_be.copy();

        //Prepares the buffer (setup...->wait()) then fills it (order in parenthesis is source then destination)
        //BOth for description and condition
        copy.setup(m_det_descr)->wait();
        copy(vecmem::get_data(in.det_descr), m_det_descr)->wait();
        copy.setup(m_det_cond)->wait();
        copy(vecmem::get_data(in.det_cond), m_det_cond, vecmem::copy::type::host_to_device)->wait();

        //Backend syncronization: waits until all waork on the GPU is finished 
        m_be.synchronize();
    }

    /**
     * @brief Reconstructs one event and saves its results in an event_result struct
     * @param event (std::size_t): ID of the analysed event
     * @param loop_start (clock_type::time_point): time in which the event loop starts
     * @return The event_result of the event with the input ID
     */

    event_result process(std::size_t event, clock_type::time_point loop_start) {

        //Defines:
        //1) Host allocator
        //2) Device allocator
        //3) D2H copy object
        auto& host_mr = m_be.host_mr();
        auto& mr = m_be.mr();
        auto& copy = m_be.copy();

        //Output structure, setting event ID and starting time
        event_result res;
        res.event = event;
        res.t_start = utils::ms_between(loop_start, clock_type::now());

        //Creates the timing structure
        event_times& times = res.times;

        //Defines the buffer for all reconsttruction steps
        traccc::edm::measurement_collection::buffer measurements_buffer;
        traccc::edm::spacepoint_collection::buffer spacepoints_buffer;
        traccc::edm::seed_collection::buffer seeds_buffer;
        //This is particular: is empty (zero capacity), just cause the params buffer cannot initialized as empty
        traccc::bound_track_parameters_collection_types::buffer params_buffer(0, *mr.host);
        traccc::edm::track_container<traccc::default_algebra>::buffer track_candidates_buffer;
        traccc::edm::track_container<traccc::default_algebra>::buffer track_states_buffer;

        //This block executes in this way, for every tracking section:
        //1) Creates a timer
        //2) Executes the section
        //3) Synchronize

        {
            scope_timer wall_st(times.wall);

            //Cells reading (measures reading time)

            traccc::edm::silicon_cell_collection::host cells_per_event{host_mr};
            {
                scope_timer st(times.read);
                static constexpr bool DEDUPLICATE = true;
                traccc::io::read_cells(cells_per_event, event, m_in.input_opts.directory, m_log->clone(), &m_in.det_cond, m_in.input_opts.format, DEDUPLICATE, m_in.input_opts.use_acts_geom_source);
            }

            //Sets the total cell number and creates a buffer for then copying them into the device (measures H2D time)

            res.n_cells = cells_per_event.size();

            traccc::edm::silicon_cell_collection::buffer cells_buffer(static_cast<unsigned int>(cells_per_event.size()), mr.main);
            {
                scope_timer st(times.h2d);
                copy.setup(cells_buffer)->wait();
                copy(vecmem::get_data(cells_per_event), cells_buffer)->wait();
            }

            //Clusterization + sorting (measures clusterization time)

            {
                scope_timer st(times.clusterization);
                auto unsorted_measurements = m_ca(cells_buffer, m_det_descr, m_det_cond);
                measurements_buffer = m_ms(unsorted_measurements);
                m_be.synchronize();
            }

            //Spacepoints formation (measures spacepoints time)

            {
                scope_timer st(times.spacepoints);
                spacepoints_buffer = m_sf(m_detector, measurements_buffer);
                m_be.synchronize();
            }

            //Seeding (measures seeding time) 
            //Has option for GBTS, not used by me

            {
                scope_timer st(times.seeding);
                if (m_in.use_gbts) {seeds_buffer = m_gbts_sa(spacepoints_buffer, measurements_buffer);} 
                else { seeds_buffer = m_sa(spacepoints_buffer);}
                m_be.synchronize();
            }

            //Parameters estimate (measures param time)

            {
                scope_timer st(times.params);
                params_buffer = m_tp(m_field, measurements_buffer, spacepoints_buffer, seeds_buffer);
                m_be.synchronize();
            }

            //Finding (measures finding)

            {
                scope_timer st(times.finding);
                track_candidates_buffer = m_finding(m_detector, m_field, measurements_buffer, params_buffer);
                m_be.synchronize();
            }

            //Fitting (measures fitting)

            {
                scope_timer st(times.fitting);
                track_states_buffer = m_fitting(m_detector, m_field, track_candidates_buffer);
                m_be.synchronize();
            }
        }  

        //Empty container (on host) for the collections (measurements, spacepoints, seeds, candidates and fits)
        
        traccc::edm::measurement_collection::host measurements_per_event{host_mr};
        traccc::edm::spacepoint_collection::host spacepoints_per_event{host_mr};
        traccc::edm::seed_collection::host seeds{host_mr};
        traccc::edm::track_collection<traccc::default_algebra>::host track_candidates{host_mr};
        traccc::edm::track_container<traccc::default_algebra>::host track_states{host_mr};
        
        //D2H copy (measures D2H time)
        //Copy are stored in buffers for every collection (ones created on initalization)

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

        //Data writing, data are took from the filled buffer and saved on csv files (if write-spacepoints is enabled also spacepoints)
        track_states.measurements = vecmem::get_data(measurements_per_event);
        reco::write_tracks_csv(m_in.output_dir, event, traccc::edm::track_container<traccc::default_algebra>::const_data{track_states});
        if (m_in.write_spacepoints) {reco::write_spacepoints_csv(m_in.output_dir, event, spacepoints_per_event, measurements_per_event);}

        //Size of each field filled
        res.n_measurements = measurements_per_event.size();
        res.n_spacepoints = spacepoints_per_event.size();
        res.n_seeds = seeds.size();
        res.n_found_tracks = track_candidates.size();
        res.n_fitted_tracks = track_states.tracks.size();

        //Optional control on seeding
        //1) Downloads truth
        //2) Gives mutex to performance writer
        //3) Comparison 
        if (m_in.perf_writer != nullptr) {
            traccc::event_data evt_data(m_in.input_opts.directory, event, host_mr, m_in.input_opts.use_acts_geom_source, &m_in.detector, m_in.input_opts.format, false);
            const std::lock_guard<std::mutex> lock(m_in.perf_mutex);
            m_in.perf_writer->write(vecmem::get_data(seeds), vecmem::get_data(spacepoints_per_event), vecmem::get_data(measurements_per_event), evt_data);
        }

        //Save the ending time in the output
        res.t_end = utils::ms_between(loop_start, clock_type::now());
        return res;
    }

   private:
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

/**
 * @brief Runs the full reconstruction chain with the given backend.
 * @tparam Backend Struct providing the algorithm types, the queue/stream, the memory resources and the magnetic field for one platform.
 * @param detector_opts (const traccc::opts::detector): parameters defining detector geometry
 * @param bfield_opts (const traccc::opts::magnetic_field): parameters for the magnetic field
 * @param input_opts (const traccc::opts::input_data): input options, like number of events 
 * @param clusterization_opts (const traccc::opts::clusterization): options for the clusterization algorithm
 * @param seeding_opts (const traccc::opts::track_seeding): options for the standard traccc seeding algorithm
 * @param seeding_gbts_opts (const traccc::opts::track_gbts_seeding): options for the GBTS seeding algorithm
 * @param finding_opts (const traccc::opts::track_finding): options for the finding algorithm (CKF)
 * @param propagation_opts (const traccc::opts::track_propagation): options for the propagation algorithm (CKF)
 * @param fitting_opts (const traccc::opts::track_fitting): options for the track fitting algorithm (Kalman filter)
 * @param performance_opts (const traccc::opts::performance): options for performance
 * @param accelerator_opts (const traccc::opts::accelerator): options for the accelerator
 * @param ilogger (std::unique_ptr<const traccc::Logger>): used logger
 * @param usingGBTS (bool): enables GBTS seeding
 * @param n_threads (unsigned int): Number of events processed at the same time.
 * @param write_spacepoints (bool): Also write the spacepoints of every event.
 * @param n_gpus (unsigned int): Number of GPUs; thread t runs on device t % n_gpus.
 * @param output_dir (const std::string&): Folder where the output files are written (created if missing).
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
        unsigned int n_threads, bool write_spacepoints, unsigned int n_gpus, const std::string& output_dir) {
    TRACCC_LOCAL_LOGGER(std::move(ilogger));

    vecmem::host_memory_resource host_mr;

    traccc::detector_design_description::host host_det_descr{host_mr};
    traccc::detector_conditions_description::host host_det_cond{host_mr};
    traccc::io::read_detector_description(host_det_descr, host_det_cond, detector_opts.detector_file, detector_opts.digitization_file, detector_opts.conditions_file, traccc::data_format::json);

    traccc::host_detector host_det;
    traccc::io::read_detector(host_det, host_mr, detector_opts.detector_file, detector_opts.material_file, detector_opts.grid_file);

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

    const host_field_t host_field = traccc::details::make_magnetic_field(bfield_opts);

    traccc::seeding_performance_writer sd_performance_writer(traccc::seeding_performance_writer::config{}, logger().clone("SeedingPerformanceWriter"));
    std::mutex perf_mutex;

    shared_inputs in{input_opts,clusterization_opts, accelerator_opts, usingGBTS, write_spacepoints, output_dir, host_det_descr, host_det_cond, host_det,
                     host_field, gbts_config, seedfinder_config, seedfilter_config, spacepoint_grid_config, track_params_estimation_config, finding_cfg,
                     fitting_cfg, performance_opts.run ? &sd_performance_writer : nullptr, perf_mutex};

    std::filesystem::create_directories(output_dir);

    std::vector<std::size_t> events;
    for (std::size_t event = input_opts.skip; event < input_opts.events + input_opts.skip; ++event) {events.push_back(event);}
    std::vector<event_result> results(events.size());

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

    std::atomic<std::size_t> next_event{0};
    std::atomic<bool> failed{false};
    std::exception_ptr first_error;
    std::mutex error_mutex;

    std::latch ready(n_threads);
    std::latch go(1);
    clock_type::time_point loop_start;

    const auto record_error = [&]() {
        const std::lock_guard<std::mutex> lock(error_mutex);
        if (!first_error) {first_error = std::current_exception();}
        failed = true;
    };

    const auto work = [&](unsigned int thread_id) {
        std::unique_ptr<worker<Backend>> w;
        const unsigned int device = thread_id % n_gpus;

        try {
            Backend::select_device(static_cast<int>(device));
            w = std::make_unique<worker<Backend>>(in, logger());
        } catch (...) {record_error();}

        ready.count_down();
        go.wait();
        if (!w) {return;}
        try {
            while (!failed) {
                const std::size_t i = next_event.fetch_add(1);
                if (i >= events.size()) {break;}
                results[i] = w->process(events[i], loop_start);
                results[i].thread = thread_id;
                results[i].device = device;
            }
        } catch (...) {record_error();}
    };

    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (unsigned int t = 0; t < n_threads; ++t) {threads.emplace_back(work, t);}

    ready.wait();
    loop_start = clock_type::now();
    go.count_down();
    for (auto& t : threads) {t.join();}
    const double loop_ms = utils::ms_between(loop_start, clock_type::now());

    if (first_error) {std::rethrow_exception(first_error);}
    if (performance_opts.run) {sd_performance_writer.finalize();}

    const std::string perf_path = output_dir + "/performance.csv";
    std::ofstream perf_file{perf_path};
    if (!perf_file) {throw std::runtime_error("Cannot open " + perf_path);}

    perf_file << "backend,event,n_cells,n_measurements,n_spacepoints,n_seeds,n_found_tracks,n_fitted_tracks,t_read_ms,t_h2d_ms,t_clusterization_ms,t_spacepoints_ms,t_seeding_ms,t_params_ms,t_finding_ms,t_fitting_ms,t_wall_ms,t_d2h_ms,n_threads,thread,t_start_ms,t_end_ms,n_gpus,device\n";

    std::uint64_t n_cells = 0, n_measurements = 0, n_spacepoints = 0, n_seeds = 0, n_found_tracks = 0, n_fitted_tracks = 0;
    event_times total;
    for (const event_result& r : results) {
        const event_times& t = r.times;
        perf_file << Backend::name << ',' << r.event << ',' << r.n_cells << ',' << r.n_measurements << ',' << r.n_spacepoints << ',' << r.n_seeds << ',' << r.n_found_tracks << ','
                  << r.n_fitted_tracks << ',' << t.read << ',' << t.h2d << ',' << t.clusterization << ',' << t.spacepoints << ',' << t.seeding << ',' << t.params << ',' << t.finding << ','
                  << t.fitting << ',' << t.wall << ',' << t.d2h << ','<< n_threads << ',' << r.thread << ',' << r.t_start << ',' << r.t_end << ',' << n_gpus << ',' << r.device << '\n';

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
    TRACCC_INFO("==> Event loop: " << loop_ms << " ms for " << events.size()
                                   << " events with " << n_threads
                                   << " thread(s) on " << n_gpus << " GPU(s) -> "
                                   << (loop_ms > 0. ? 1000. * static_cast<double>(events.size()) / loop_ms
                                                    : 0.)
                                   << " events/s");

    return 0;
}

struct extra_options {
    unsigned int n_threads = 1;
    bool write_spacepoints = false;
    unsigned int n_gpus = 1;
    std::string output_dir;  ///< Empty: Backend::output_dir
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

/**
 * @brief Parses the command line options and runs the chain with @p Backend.
 */
template <typename Backend>
int main(int argc, char* argv[]) {
    std::unique_ptr<const traccc::Logger> logger = traccc::getDefaultLogger(std::string("TracccReco_") + Backend::name, traccc::Logging::Level::INFO);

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
        std::string("Full Tracking Chain (") + Backend::name + ") [extra options: --threads=N (events in parallel), --gpus=M (threads spread over M GPUs), --write-spacepoints (spacepoints to CSV), --output=DIR (output folder)]",
        {detector_opts, bfield_opts, input_opts, clusterization_opts, seeding_opts, seeding_gbts_opts, finding_opts, propagation_opts, performance_opts, fitting_opts, accelerator_opts},
        argc, argv, logger->cloneWithSuffix("Options")};

    return run<Backend>(detector_opts, bfield_opts, input_opts, clusterization_opts, seeding_opts, seeding_gbts_opts, finding_opts, propagation_opts, fitting_opts,
                        performance_opts, accelerator_opts, logger->clone(), seeding_gbts_opts.useGBTS, extra.n_threads, extra.write_spacepoints, extra.n_gpus,
                        extra.output_dir.empty() ? std::string(Backend::output_dir) : extra.output_dir);
}

}  // namespace reco
