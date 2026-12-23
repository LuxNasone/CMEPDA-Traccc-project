/**
 * @file traccc.cpp
 * @brief Reconstruction chain run on the GPU through the CUDA algorithms.
 *        The chain itself is in traccc.hpp; this file only defines the backend.
 */

#include "traccc.hpp"
#include "traccc/cuda/clusterization/clusterization_algorithm.hpp"
#include "traccc/cuda/clusterization/measurement_sorting_algorithm.hpp"
#include "traccc/cuda/finding/combinatorial_kalman_filter_algorithm.hpp"
#include "traccc/cuda/fitting/kalman_fitting_algorithm.hpp"
#include "traccc/cuda/gbts_seeding/gbts_seeding_algorithm.hpp"
#include "traccc/cuda/seeding/seed_parameter_estimation_algorithm.hpp"
#include "traccc/cuda/seeding/silicon_pixel_spacepoint_formation_algorithm.hpp"
#include "traccc/cuda/seeding/triplet_seeding_algorithm.hpp"
#include "traccc/cuda/utils/make_magnetic_field.hpp"
#include "traccc/cuda/utils/stream_wrapper.hpp"

#include <vecmem/memory/cuda/device_memory_resource.hpp>
#include <vecmem/memory/cuda/host_memory_resource.hpp>
#include <vecmem/memory/host_memory_resource.hpp>
#include <vecmem/utils/cuda/async_copy.hpp>
#include <vecmem/utils/cuda/stream_wrapper.hpp>
#include <vecmem/memory/binary_page_memory_resource.hpp>

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
/**
 * @brief Backend of the GPU reconstruction (CUDA): algorithm types, stream, memory resources and magnetic field.
 */
struct cuda_backend {
    static constexpr const char* name = "cuda";
    static constexpr const char* output_dir = RECO_DATA_DIR "/reco_gpu";

    using clusterization = traccc::cuda::clusterization_algorithm;
    using meas_sorting = traccc::cuda::measurement_sorting_algorithm;
    using sp_formation = traccc::cuda::silicon_pixel_spacepoint_formation_algorithm;
    using triplet_seeding = traccc::cuda::triplet_seeding_algorithm;
    using gbts_seeding = traccc::cuda::gbts_seeding_algorithm;
    using param_estim = traccc::cuda::seed_parameter_estimation_algorithm;
    using finding = traccc::cuda::combinatorial_kalman_filter_algorithm;
    using fitting = traccc::cuda::kalman_fitting_algorithm;

    vecmem::cuda::stream_wrapper m_vecmem_stream;
    traccc::cuda::stream_wrapper m_stream{m_vecmem_stream.stream()};
    vecmem::cuda::async_copy m_copy{m_stream.cudaStream()};
    vecmem::host_memory_resource m_host_mr;
    vecmem::cuda::host_memory_resource m_pinned_mr; 
    vecmem::cuda::device_memory_resource m_device_mr;
    vecmem::binary_page_memory_resource m_cached_pinned_mr{m_pinned_mr};
    vecmem::binary_page_memory_resource m_cached_device_mr{m_device_mr};
    traccc::memory_resource m_mr{m_cached_device_mr, &m_cached_pinned_mr};

    traccc::cuda::stream_wrapper& queue() { return m_stream; }
    vecmem::copy& copy() { return m_copy; }
    vecmem::memory_resource& host_mr() { return m_host_mr; }
    vecmem::memory_resource& device_mr() { return m_cached_device_mr; }
    traccc::memory_resource& mr() { return m_mr; }
    void synchronize() { m_stream.synchronize(); }

    /// @brief Number of CUDA devices visible to the program (respects CUDA_VISIBLE_DEVICES)
    static int device_count() {
        int n = 0;
        const cudaError_t err = cudaGetDeviceCount(&n);
        if (err != cudaSuccess) {throw std::runtime_error(std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(err));}
        return n;
    }

    /**
     * @brief Makes @p device the current CUDA device of the calling thread.
     *        Must be called before the backend is constructed: the stream and the
     *        device memory resource are created on the current device of the thread.
     */
    static void select_device(int device) {
        const cudaError_t err = cudaSetDevice(device);
        if (err != cudaSuccess) {throw std::runtime_error("cudaSetDevice(" + std::to_string(device) + ") failed: " + cudaGetErrorString(err));}
    }

    template <typename F>
    auto make_field(const F& host_field, const traccc::opts::accelerator& accelerator_opts) {
        return traccc::cuda::make_magnetic_field(
            host_field,
            accelerator_opts.use_gpu_texture_memory
                ? traccc::cuda::magnetic_field_storage::texture_memory
                : traccc::cuda::magnetic_field_storage::global_memory);
    }
};

int main(int argc, char* argv[]) {return reco::main<cuda_backend>(argc, argv);}