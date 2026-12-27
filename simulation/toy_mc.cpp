/**
 * @file toy_mc.cpp
 * @brief Toy simulation program: simulates a cylindrical collider-like geometry (barrel-endcap) according to parameters set in simulation.conf. 
 *        It's a modification to  acts/Traccc/examples/simulate_toy_detector.cpp.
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
#include "traccc/simulation/simulator.hpp"
#include "traccc/simulation/smearing_writer.hpp"

#include <detray/test/common/build_toy_detector.hpp>

#include <vecmem/memory/host_memory_resource.hpp>

#include <boost/filesystem.hpp>

#include "utils.hpp"

using namespace traccc;

/// @brief Features of the simulated detector; they can be modified in simulation.conf
struct toy_config {

  unsigned int barrel = 4u;                        ///< Number of barrel layers
  unsigned int endcap = 7u;                        ///< Number of endcap layers
  double bfield_tesla = 2.;                        ///< Strength of the z component of the magnetic field [T]
  double smearing_um = 50.;                        ///< Resolution of the measurement [um] (set to zero in simulation.conf)
  std::uint64_t seed = 0u;                         ///< Seed of the RNG
  std::vector<std::string> traccc_args;            ///< Keys passed directly to traccc (e.g. gen-nparticles)
  std::vector<float> barrel_radii{};               ///< Radii of the barrel layers [mm], one per layer (key barrel-radii); empty = the radii of the detray toy detector
  std::vector<unsigned int> barrel_phi_modules{};  ///< Modules in phi of every barrel layer, same length as barrel_radii (key barrel-phi-modules)
  unsigned int barrel_z_modules = 14u;             ///< Modules along z of every barrel layer (key barrel-z-modules)
  double beampipe_radius_mm = 19.;                 ///< Radius of the beam pipe [mm] (key beampipe-radius-mm)
  double thickness_um = 110.;                      ///< Thickness of the modules [um], the same used by the digitization (key thickness-um)
};

/**
 * @brief Reads a comma separated list of numbers, e.g. "32, 60, 88"
 * @tparam T type of the numbers
 * @param text : (const std::string) the list
 * @throws std::invalid_argument if an item is not a number
 * @return the numbers, in order as an std::vector; empty items are skipped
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
 * @brief Reads the configuration file, where the simulation parameters are set
 * @param path : (const std::string) configuration file (.conf) path
 * @throws std::runtime_error if the path is not found or an invalid row (without "=") or type for the value is found
 * @return a toy_config structure whose attributes are the ones written in the configuration file linked in path
 */

toy_config read_config(const std::string& path) {

  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("Impossible to open " + path);
  }

  toy_config cfg;
  std::string line;
  while (std::getline(file, line)) {
    line = utils::trim(line.substr(0u, line.find('#')));
    if (line.empty()) {continue;}

    const auto separator = line.find('=');
    if (separator == std::string::npos) {throw std::runtime_error("Invalid line: " + line);}
    const std::string key = utils::trim(line.substr(0u, separator));
    const std::string value = utils::trim(line.substr(separator + 1u));

    try {
      if (key == "barrel") {cfg.barrel = static_cast<unsigned int>(std::stoul(value));} 
      else if (key == "endcap") {cfg.endcap = static_cast<unsigned int>(std::stoul(value));}  
      else if (key == "bfield-tesla") {cfg.bfield_tesla = std::stod(value);} 
      else if (key == "smearing-um") {cfg.smearing_um = std::stod(value);} 
      else if (key == "seed") {cfg.seed = static_cast<std::uint64_t>(std::stoull(value));} 
      else if (key == "barrel-radii") {cfg.barrel_radii = parse_list<float>(value);} 
      else if (key == "barrel-phi-modules") {cfg.barrel_phi_modules = parse_list<unsigned int>(value);} 
      else if (key == "barrel-z-modules") {cfg.barrel_z_modules = utils::to_unsigned(key, value);}
      else if (key == "beampipe-radius-mm") {cfg.beampipe_radius_mm = utils::to_double(key, value);}
      else if (key == "thickness-um") {cfg.thickness_um = utils::to_double(key, value);}
      else {cfg.traccc_args.push_back("--" + key + "=" + value);}
    } catch (const std::exception&) {throw std::runtime_error("Invalid value for " + key + ": " + value);}
  }

  // Limits of the detray toy detector: the barrel is 1 m long (14 modules) and the beam pipe is in a volume of radius 25 mm
  if (cfg.barrel_z_modules < 2u || cfg.barrel_z_modules > 14u) {throw std::runtime_error("barrel-z-modules must be between 2 and 14");}
  if (cfg.beampipe_radius_mm <= 0. || cfg.beampipe_radius_mm >= 25.) {throw std::runtime_error("beampipe-radius-mm must be between 0 and 25 (excluded)");}
  if (cfg.thickness_um <= 0.) {throw std::runtime_error("thickness-um must be positive");}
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

  using uniform_gen_t = detray::detail::random_numbers<scalar, std::uniform_real_distribution<scalar>>;

  vecmem::host_memory_resource host_mr;

  using detector_type = detray::detector_host_t<traccc::toy_detector>;

  using b_field_t = covfie::field<traccc::const_bfield_backend_t<scalar>>;
  const vector3 B{0.f, 0.f, static_cast<scalar>(cfg.bfield_tesla) * traccc::unit<scalar>::T};
  b_field_t field = traccc::construct_const_bfield(B).as_field<traccc::const_bfield_backend_t<scalar>>();

  detray::toy_det_config<scalar> toy_cfg{};
  toy_cfg.n_brl_layers(cfg.barrel).n_edc_layers(cfg.endcap);

  const scalar mm = traccc::unit<scalar>::mm;
  if (!cfg.barrel_radii.empty() || !cfg.barrel_phi_modules.empty()) {
    if (cfg.barrel_radii.size() != cfg.barrel || cfg.barrel_phi_modules.size() != cfg.barrel) {
      throw std::invalid_argument("barrel-radii and barrel-phi-modules need one value per barrel layer ""(barrel = " + std::to_string(cfg.barrel) + ")");
    }
    // The first element is the beam pipe, the others are the layers
    toy_cfg.m_barrel_layer_radii.resize(1u);
    toy_cfg.m_barrel_binning.resize(1u);
    for (std::size_t i = 0u; i < cfg.barrel_radii.size(); ++i) {
      toy_cfg.m_barrel_layer_radii.push_back(cfg.barrel_radii[i] * mm);
      toy_cfg.m_barrel_binning.push_back({cfg.barrel_phi_modules[i], cfg.barrel_z_modules});
    }
  } else {
    for (std::size_t i = 1u; i < toy_cfg.m_barrel_binning.size(); ++i) {toy_cfg.m_barrel_binning[i].second = cfg.barrel_z_modules;}
  }
  toy_cfg.m_barrel_layer_radii.front() = static_cast<scalar>(cfg.beampipe_radius_mm) * mm;
  toy_cfg.module_mat_thickness(static_cast<scalar>(cfg.thickness_um / 1000.) * mm);
  const auto [det, name_map] = detray::build_toy_detector<traccc::default_algebra>(host_mr, toy_cfg);

  using generator_type = detray::random_track_generator<traccc::free_track_parameters<>, uniform_gen_t>;
  generator_type::configuration gen_cfg{};
  gen_cfg.n_tracks(generation_opts.gen_nparticles);
  gen_cfg.origin(traccc::point3{generation_opts.vertex[0], generation_opts.vertex[1], generation_opts.vertex[2]});
  gen_cfg.origin_stddev(traccc::point3{generation_opts.vertex_stddev[0], generation_opts.vertex_stddev[1], generation_opts.vertex_stddev[2]});
  gen_cfg.phi_range(generation_opts.phi_range);
  gen_cfg.theta_range(generation_opts.theta_range);
  gen_cfg.mom_range(generation_opts.mom_range);

  if (cfg.seed != 0u) {gen_cfg.seed(cfg.seed);}

  generator_type generator(gen_cfg);

  const scalar smearing = static_cast<scalar>(cfg.smearing_um) * traccc::unit<scalar>::um;
  traccc::measurement_smearer<traccc::default_algebra> meas_smearer(smearing, smearing);

  using writer_type = traccc::smearing_writer<traccc::measurement_smearer<traccc::default_algebra>>;

  typename writer_type::config smearer_writer_cfg{meas_smearer};

  const std::string full_path = io::data_directory() + output_opts.directory;

  boost::filesystem::create_directories(full_path);

  auto sim = traccc::simulator<detector_type, b_field_t, generator_type, writer_type>(
          generation_opts.ptc_type, generation_opts.events, det, field,
          std::move(generator), std::move(smearer_writer_cfg), full_path);
  sim.get_config().propagation = propagation_opts;

  sim.get_config().seed_offset = cfg.seed * 1'000'000u;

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
 * @return 0 on success; 1 on a wrong command line, an invalid configuration or an error during the simulation.
 */

int main(int argc, char* argv[]) {

  if (argc != 2) {
    std::cerr << "Uso: " << argv[0] << " <file di configurazione>\n";
    return 1;
  }

  std::unique_ptr<const traccc::Logger> logger = traccc::getDefaultLogger("TracccExampleSimulateToyDetector", traccc::Logging::Level::INFO);

  try {
    const toy_config cfg = read_config(argv[1]);

    std::vector<std::string> args{argv[0]};
    args.insert(args.end(), cfg.traccc_args.begin(), cfg.traccc_args.end());

    std::vector<char*> c_args;
    for (std::string& arg : args) {c_args.push_back(arg.data());}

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