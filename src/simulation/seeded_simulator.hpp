// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

// Project include(s).
#include "traccc/simulation/smearing_writer.hpp"
#include "traccc/utils/logging.hpp"
#include "traccc/utils/particle.hpp"
#include "traccc/utils/propagation.hpp"

// Detray include(s).
#include <detray/test/utils/random_scatterer.hpp>

// System include(s).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>

namespace traccc {

/**
 * @brief Draws the number of particles of one event in [n_min, n_max].
 *
 * With @p log_uniform every decade has the same probability (as many events
 * with 10-100 particles as with 1000-10000), so that a mixed run contains
 * events of very different complexity; otherwise every value has the same
 * probability. The draw depends only on @p seed, so the same event always
 * gets the same number of particles (with the same standard library).
 *
 * @param n_min smallest number of particles (at least 1)
 * @param n_max largest number of particles (at least n_min)
 * @param log_uniform log-uniform (true) or uniform (false) distribution
 * @param seed seed of this event
 * @throws std::invalid_argument if the range is not valid
 * @return the number of particles of the event
 */
inline std::size_t draw_n_particles(std::size_t n_min, std::size_t n_max,
                                    bool log_uniform, std::uint64_t seed) {
  if (n_min == 0u || n_max < n_min) {
    throw std::invalid_argument("invalid range of particles per event");
  }
  // A constant is mixed into the seed, so that this generator does not start
  // from the same state as the scatterer of the same event
  std::mt19937_64 engine(seed ^ 0x9E3779B97F4A7C15ull);
  if (!log_uniform) {
    return std::uniform_int_distribution<std::size_t>(n_min, n_max)(engine);
  }
  // Uniform in log(n) over [n_min, n_max + 1), then rounded down
  std::uniform_real_distribution<double> log_n(
      std::log(static_cast<double>(n_min)),
      std::log(static_cast<double>(n_max) + 1.));
  const auto n = static_cast<std::size_t>(std::exp(log_n(engine)));
  return std::clamp(n, n_min, n_max);
}

template <detray::concepts::detector detector_t, typename bfield_t,
          typename track_generator_t, typename writer_t>
struct seeded_simulator {
  using algebra_type = typename detector_t::algebra_type;
  using scalar_type = typename detector_t::scalar_type;
  using bfield_type = bfield_t;

  struct config {
    detray::propagation::config propagation;

    /// Particle hypothesis
    traccc::pdg_particle<scalar_type> ptc_type{traccc::muon<scalar_type>()};
    /// Offset added to the event number for the random seeds
    std::uint64_t seed_offset = 0u;

    /// Particles per event drawn at random in [n_particles_min,
    /// n_particles_max] for every event; with n_particles_max = 0 every event
    /// has the fixed number of particles of the track generator
    std::size_t n_particles_min = 0u;
    std::size_t n_particles_max = 0u;
    /// Log-uniform (true) or uniform (false) distribution of the particles
    bool log_uniform_particles = true;

    // Simulation setup
    bool do_energy_loss = true;
    bool do_multiple_scattering = true;
    bool m_is_min_pT = false;
    scalar_type m_min_p = 10.f * traccc::unit<scalar_type>::MeV;

    /// Set the momentum limit to @param p
    inline void min_p(const scalar_type p) {
      m_is_min_pT = false;
      m_min_p = p;
    }

    /// Set the transverse momentum limit to @param p
    inline void min_pT(const scalar_type p) {
      m_is_min_pT = true;
      m_min_p = p;
    }
  };

  using actor_chain_type = detray::actor_chain<
      detray::actor::parameter_updater<
          algebra_type, detray::actor::random_scatterer<algebra_type>,
          writer_t>,
      detray::actor::momentum_aborter<scalar_type>>;

  using navigator_type = detray::caching_navigator<detector_t>;
  using stepper_type = detray::rk_stepper<
      typename bfield_type::view_t, algebra_type,
      detray::constrained_step<detray::dscalar<algebra_type>>>;
  using propagator_type =
      detray::propagator<stepper_type, navigator_type, actor_chain_type>;

  seeded_simulator(const detray::pdg_particle<scalar>& ptc, std::size_t events,
            const detector_t& det, const bfield_type& field,
            track_generator_t&& track_gen,
            typename writer_t::config&& writer_cfg,
            const std::string directory = "")
      : m_events(events),
        m_directory(directory),
        m_detector(det),
        m_field(field),
        m_track_generator(
            std::make_unique<track_generator_t>(std::move(track_gen))),
        m_writer_cfg(writer_cfg) {
    m_cfg.ptc_type = ptc;
    m_track_generator->config().charge(ptc.charge());

    // Turn off tracking features
    m_cfg.propagation.stepping.do_covariance_transport = false;
    m_cfg.propagation.stepping.use_eloss_gradient = false;
    m_cfg.propagation.stepping.use_field_gradient = false;
    m_cfg.propagation.navigation.estimate_scattering_noise = false;

    m_updater_state =
        detray::actor::parameter_updater_state<algebra_type>{m_cfg.propagation};
  }

  config& get_config() { return m_cfg; }

  void run() {
    TRACCC_VERBOSE_HOST("Running fast simulation...");

    // Update the actor config
    if (m_cfg.m_is_min_pT) {
      m_aborter_state.min_pT(m_cfg.m_min_p);
      m_aborter_state.min_p(0.f);
    } else {
      m_aborter_state.min_p(m_cfg.m_min_p);
      m_aborter_state.min_pT(0.f);
    }
    m_scatterer.do_energy_loss = m_cfg.do_energy_loss;
    m_scatterer.do_multiple_scattering = m_cfg.do_multiple_scattering;

    for (std::size_t event_id = 0u; event_id < m_events; event_id++) {
      typename writer_t::state writer_state(event_id, std::move(m_writer_cfg),
                                            m_directory);

      // Set random seed
      m_scatterer.set_seed(m_cfg.seed_offset + event_id);
      writer_state.set_seed(m_cfg.seed_offset + event_id);

      // Mixed run: number of particles of this event. The generator reads
      // it when the loop over its tracks starts
      if (m_cfg.n_particles_max > 0u) {
        m_track_generator->config().n_tracks(draw_n_particles(
            m_cfg.n_particles_min, m_cfg.n_particles_max,
            m_cfg.log_uniform_particles, m_cfg.seed_offset + event_id));
      }

      auto actor_states = detray::tie(m_updater_state, m_scatterer,
                                      m_aborter_state, writer_state);

      for (auto track : *m_track_generator.get()) {
        m_updater_state.init(track);

        writer_state.write_particle(
            track, detail::correct_particle_hypothesis(m_cfg.ptc_type, track));

        typename propagator_type::state propagation(track, m_field, m_detector);
        propagation.set_particle(
            detail::correct_particle_hypothesis(m_cfg.ptc_type, track));

        propagator_type p(m_cfg.propagation);

        // Set overstep tolerance and stepper constraint
        propagation.stepping()
            .template set_constraint<detray::step::constraint::e_accuracy>(
                m_cfg.propagation.stepping.step_constraint);

        p.propagate(propagation, actor_states);

        // Increase the particle id
        writer_state.particle_id++;
      }
    }
  }

 private:
  config m_cfg;
  std::size_t m_events{0u};
  std::string m_directory = "";
  const detector_t& m_detector;
  const typename bfield_type::view_t m_field;
  std::unique_ptr<track_generator_t> m_track_generator;
  typename writer_t::config m_writer_cfg;

  /// Actor states
  typename detray::actor::momentum_aborter<scalar_type>::state
      m_aborter_state{};
  typename detray::actor::parameter_updater<algebra_type>::state
      m_updater_state{};
  typename detray::actor::random_scatterer<algebra_type>::state m_scatterer{};
};

}  // namespace traccc