/**
 * @file worker.hpp
 * @brief Reconstruction of the events: inputs shared by the threads and worker, the chain owned by each thread (see traccc.hpp).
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
#include "traccc/io/utils.hpp"
#include "traccc/options/accelerator.hpp"
#include "traccc/options/clusterization.hpp"
#include "traccc/options/input_data.hpp"
#include "traccc/options/magnetic_field.hpp"
#include "traccc/utils/propagation.hpp"

#include <vecmem/memory/host_memory_resource.hpp>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace reco {

using clock_type = utils::clock_type;
using utils::scope_timer;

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

}  // namespace reco
