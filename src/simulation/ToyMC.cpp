/**
 * @file Toy simulation program 
 * @brief Simulates a cylindrical collider-like geometry (barrel-endcap) according to parameters set in simulation.conf. 
 *        It's a modification to  acts/Traccc/examples/simulate_toy_detector.cpp
 */
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "traccc/bfield/construct_const_bfield.hpp"
#include "traccc/bfield/magnetic_field_types.hpp"
#include "traccc/definitions/primitives.hpp"
#include "traccc/edm/track_parameters.hpp"
#include "traccc/geometry/detector.hpp"
#include "traccc/io/detector.hpp"
#include "traccc/io/utils.hpp"
#include "traccc/options/generation.hpp"
#include "traccc/options/output_data.hpp"
#include "traccc/options/program_options.hpp"
#include "traccc/options/track_propagation.hpp"
#include "traccc/simulation/event_generators.hpp"
#include "traccc/simulation/measurement_smearer.hpp"
#include "seeded_simulator.hpp"
#include "traccc/simulation/smearing_writer.hpp"

#include <detray/test/common/build_toy_detector.hpp>

#include <vecmem/memory/host_memory_resource.hpp>

#include <boost/filesystem.hpp>

#include "../reconstruction/utils.hpp"

using namespace traccc;

/**
 * @brief Structure that contains detector simulated features, they can be modified in simulation.conf
 * @param barrel : (unsigned int) number of detector barrel layers
 * @param endcap : (unsiegned int) number of detector endcap layers
 * @param bfield_tesla : (double) strength of the z-component of the magnetic field, in Tesla
 * @param smearing_um : (double) resolution of the measurement, to be put to zero in simulation.conf (in um)
 * @param seed : (std::uint64_t) seed of the RNG 
 * @param traccc_args : (std::vector<std::string>) keys passed directly to traccc (ex. : gen-nparticles)
 * @param barrel_radii : (std::vector<float>) radii of the barrel layers in mm, one per
 *        layer (key barrel-radii); empty = the radii of the detray toy detector
 * @param barrel_phi_modules : (std::vector<unsigned int>) modules in phi of every barrel
 *        layer, same length as barrel_radii (key barrel-phi-modules)
 * @param n_particles_min, n_particles_max : (std::size_t) range of the particles per
 *        event, from gen-nparticles = <min>:<max>; both 0 when gen-nparticles is a
 *        single number (fixed, passed to traccc)
 * @param log_uniform_particles : (bool) distribution of the particles per event in the
 *        range: log-uniform (default) or uniform (key gen-nparticles-dist)
 */

struct toy_config {

  unsigned int barrel = 4u;
  unsigned int endcap = 7u;
  double bfield_tesla = 2.;
  double smearing_um = 50.;
  std::uint64_t seed = 0u;
  std::vector<std::string> traccc_args;
  std::vector<float> barrel_radii{};
  std::vector<unsigned int> barrel_phi_modules{};
  std::size_t n_particles_min = 0u;
  std::size_t n_particles_max = 0u;
  bool log_uniform_particles = true;

};

/**
 * @brief Reads a positive integer, refusing signs, decimals and other characters
 *        (std::stoul would turn "-5" into a huge number)
 * @param text : (const std::string) the number
 * @throws std::invalid_argument if text is not a positive integer
 * @return the number
 */
std::size_t parse_positive(const std::string& text) {
  const std::string item = utils::trim(text);
  if (item.empty() ||
      item.find_first_not_of("0123456789") != std::string::npos) {
    throw std::invalid_argument("not a positive integer: " + text);
  }
  const std::size_t value = std::stoull(item);
  if (value == 0u) {
    throw std::invalid_argument("must be at least 1: " + text);
  }
  return value;
}

/**
 * @brief Reads a range of particles per event, e.g. "10:10000"
 * @param text : (const std::string) the range, <min>:<max>
 * @throws std::invalid_argument if it is not two positive integers with min <= max
 * @return the pair (min, max)
 */
std::pair<std::size_t, std::size_t> parse_particle_range(const std::string& text) {
  const auto colon = text.find(':');
  const std::size_t n_min = parse_positive(text.substr(0u, colon));
  const std::size_t n_max = parse_positive(text.substr(colon + 1u));
  if (n_max < n_min) {
    throw std::invalid_argument("min > max in " + text);
  }
  return {n_min, n_max};
}

/**
 * @brief Reads a comma separated list of numbers, e.g. "32, 60, 88"
 * @tparam T type of the numbers
 * @param text : (const std::string) the list
 * @throws std::invalid_argument if an item is not a number
 * @return the numbers, in order; empty items are skipped
 */
template <typename T>
std::vector<T> parse_list(const std::string& text) {
  std::vector<T> values;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    item = utils::trim(item);
    if (!item.empty()) {
      values.push_back(static_cast<T>(std::stod(item)));
    }
  }
  return values;
}

/**
 * @brief Reads the path of the configuration files, where the simulation parameters are set
 * @param path : (const std::string) configuration file (.conf) path
 * @throws Runtime_Error if the path is not found or a non valid row (without "=") or type for the value is found
 * @return a toy_config structure whose attribute are the ones written in the configuration file linked in path
 */

toy_config read_config(const std::string& path) {

  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("Impossibile aprire " + path);
  }

  toy_config cfg;
  std::string line;
  while (std::getline(file, line)) {
    line = utils::trim(line.substr(0u, line.find('#')));
    if (line.empty()) {
      continue;
    }

    const auto separator = line.find('=');
    if (separator == std::string::npos) {
      throw std::runtime_error("Riga non valida: " + line);
    }
    const std::string key = utils::trim(line.substr(0u, separator));
    const std::string value = utils::trim(line.substr(separator + 1u));

    try {
      if (key == "barrel") {
        cfg.barrel = static_cast<unsigned int>(std::stoul(value));
      } else if (key == "endcap") {
        cfg.endcap = static_cast<unsigned int>(std::stoul(value));
      } else if (key == "bfield-tesla") {
        cfg.bfield_tesla = std::stod(value);
      } else if (key == "smearing-um") {
        cfg.smearing_um = std::stod(value);
      } else if (key == "seed") {
        cfg.seed = static_cast<std::uint64_t>(std::stoull(value));
      } else if (key == "barrel-radii") {
        cfg.barrel_radii = parse_list<float>(value);
      } else if (key == "barrel-phi-modules") {
        cfg.barrel_phi_modules = parse_list<unsigned int>(value);
      } else if (key == "gen-nparticles" && value.find(':') != std::string::npos) {
        // Range: drawn per event by the simulator, not passed to traccc (a
        // single number still goes to traccc, as before)
        std::tie(cfg.n_particles_min, cfg.n_particles_max) =
            parse_particle_range(value);
      } else if (key == "gen-nparticles-dist") {
        if (value != "loguniform" && value != "uniform") {
          throw std::invalid_argument("loguniform or uniform expected");
        }
        cfg.log_uniform_particles = (value == "loguniform");
      } else {
        cfg.traccc_args.push_back("--" + key + "=" + value);
      }
    } catch (const std::exception&) {
      throw std::runtime_error("Valore non valido per " + key + ": " + value);
    }
  }
  return cfg;
}

/**
  * @brief Builds the detector simulation, simulating a collider-like cylindrical geometry
  * @param cfg : (const toy_config) configuration object containing the configuration parameters
  * @param generation_opts : (const traccc::opts::generation) traccc object that stores the generator properties
  * @param output_opts : (const traccc::opts::output_data) traccc object that stores output directory path
  * @param propagation_opts : (const traccc::opts::track_propagation) traccc object that stores propagation properties
  * @return 0 if no error is found
  */

int simulate(const toy_config& cfg,
             const traccc::opts::generation& generation_opts,
             const traccc::opts::output_data& output_opts,
             const traccc::opts::track_propagation& propagation_opts) {

  using uniform_gen_t =
      detray::detail::random_numbers<scalar,
                                     std::uniform_real_distribution<scalar>>;

  vecmem::host_memory_resource host_mr;

  using detector_type = detray::detector_host_t<traccc::toy_detector>;

  using b_field_t = covfie::field<traccc::const_bfield_backend_t<scalar>>;
  const vector3 B{0.f, 0.f, static_cast<scalar>(cfg.bfield_tesla) * traccc::unit<scalar>::T};
  b_field_t field = traccc::construct_const_bfield(B)
                        .as_field<traccc::const_bfield_backend_t<scalar>>();

  detray::toy_det_config<scalar> toy_cfg{};
  toy_cfg.n_brl_layers(cfg.barrel).n_edc_layers(cfg.endcap);

  // Custom barrel layers: radii and modules in phi from the configuration file.
  // The lists of the toy detector start with the beampipe (radius 19 mm, no
  // modules); the modules along z (14) are the ones of the toy detector
  if (!cfg.barrel_radii.empty() || !cfg.barrel_phi_modules.empty()) {
    if (cfg.barrel_radii.size() != cfg.barrel ||
        cfg.barrel_phi_modules.size() != cfg.barrel) {
      throw std::invalid_argument(
          "barrel-radii and barrel-phi-modules need one value per barrel layer "
          "(barrel = " + std::to_string(cfg.barrel) + ")");
    }
    const scalar mm = traccc::unit<scalar>::mm;
    toy_cfg.m_barrel_layer_radii = {19.f * mm};
    toy_cfg.m_barrel_binning = {{0u, 0u}};
    for (std::size_t i = 0u; i < cfg.barrel_radii.size(); ++i) {
      toy_cfg.m_barrel_layer_radii.push_back(cfg.barrel_radii[i] * mm);
      toy_cfg.m_barrel_binning.push_back({cfg.barrel_phi_modules[i], 14u});
    }
  }
  toy_cfg.module_mat_thickness(0.11f * traccc::unit<scalar>::mm);
  const auto [det, name_map] =
      detray::build_toy_detector<traccc::default_algebra>(host_mr, toy_cfg);

  using generator_type =
      detray::random_track_generator<traccc::free_track_parameters<>,
                                     uniform_gen_t>;
  generator_type::configuration gen_cfg{};
  gen_cfg.n_tracks(generation_opts.gen_nparticles);
  gen_cfg.origin(traccc::point3{generation_opts.vertex[0],
                                generation_opts.vertex[1],
                                generation_opts.vertex[2]});
  gen_cfg.origin_stddev(traccc::point3{generation_opts.vertex_stddev[0],
                                       generation_opts.vertex_stddev[1],
                                       generation_opts.vertex_stddev[2]});
  gen_cfg.phi_range(generation_opts.phi_range);
  gen_cfg.theta_range(generation_opts.theta_range);
  gen_cfg.mom_range(generation_opts.mom_range);

  if (cfg.seed != 0u) {
    gen_cfg.seed(cfg.seed);
  }

  generator_type generator(gen_cfg);

  const scalar smearing = static_cast<scalar>(cfg.smearing_um) * traccc::unit<scalar>::um;
  traccc::measurement_smearer<traccc::default_algebra> meas_smearer(smearing, smearing);

  using writer_type = traccc::smearing_writer<
      traccc::measurement_smearer<traccc::default_algebra>>;

  typename writer_type::config smearer_writer_cfg{meas_smearer};

  const std::string full_path = io::data_directory() + output_opts.directory;

  boost::filesystem::create_directories(full_path);

  auto sim =
      traccc::seeded_simulator<detector_type, b_field_t, generator_type, writer_type>(
          generation_opts.ptc_type, generation_opts.events, det, field,
          std::move(generator), std::move(smearer_writer_cfg), full_path);
  sim.get_config().propagation = propagation_opts;

  sim.get_config().seed_offset = cfg.seed * 1'000'000u;

  // Mixed run: particles per event drawn in a range (0 = fixed number)
  sim.get_config().n_particles_min = cfg.n_particles_min;
  sim.get_config().n_particles_max = cfg.n_particles_max;
  sim.get_config().log_uniform_particles = cfg.log_uniform_particles;

  sim.run();

  auto writer_cfg = detray::io::detector_writer_config{}
                        .format(detray::io::format::json)
                        .replace_files(true);
  detray::io::write_detector(det, name_map, writer_cfg);

  return 0;
}

/**
 * @brief Main routine of the toy MC simulation.
 * @param argc Number of command line arguments: must be 2.
 * @param argv Command line arguments: the program name and the configuration file.
 * @return 0 on success; 1 on a wrong command line, an invalid configuration
 *         or an error during the simulation.
 */

int main(int argc, char* argv[]) {

  if (argc != 2) {
    std::cerr << "Uso: " << argv[0] << " <file di configurazione>\n";
    return 1;
  }

  std::unique_ptr<const traccc::Logger> logger = traccc::getDefaultLogger(
      "TracccExampleSimulateToyDetector", traccc::Logging::Level::INFO);

  try {
    const toy_config cfg = read_config(argv[1]);

    std::vector<std::string> args{argv[0]};
    args.insert(args.end(), cfg.traccc_args.begin(), cfg.traccc_args.end());

    std::vector<char*> c_args;
    for (std::string& arg : args) {
      c_args.push_back(arg.data());
    }

    traccc::opts::generation generation_opts;
    traccc::opts::output_data output_opts;
    traccc::opts::track_propagation propagation_opts;
    traccc::opts::program_options program_opts{
        "Toy-Detector Simulation",
        {generation_opts, output_opts, propagation_opts},
        static_cast<int>(c_args.size()),
        c_args.data(),
        logger->cloneWithSuffix("Options")};

    return simulate(cfg, generation_opts, output_opts, propagation_opts);
  } catch (const std::exception& error) {
    std::cerr << "Errore: " << error.what() << '\n';
    return 1;
  }
}