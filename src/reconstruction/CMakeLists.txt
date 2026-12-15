# Build of the reconstruction programs of the project, against an installed
# traccc (cmake --install of traccc-build, see build.sh):
#   traccc_reco_gpu    traccc on the GPU (CUDA)
#   traccc_hough_reco  Hough transform on the CPU (plain C++, no traccc)
#
# Usage, from the project folder:
#   cmake -S src/reconstruction -B reco-build \
#         -DCMAKE_PREFIX_PATH="$PWD/traccc-install;$HOME/local"
#   cmake --build reco-build -j 16
# The executables are written to reco-build/bin.
#
# Options:
#   RECO_DATA_DIR   folder where the programs write their output
#                   (default: the results folder of the project)
cmake_minimum_required(VERSION 3.25)
project(cmepda_reconstruction LANGUAGES CXX)

include("${CMAKE_CURRENT_SOURCE_DIR}/../common/cmepda.cmake")

get_filename_component(default_data_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../results"
                       ABSOLUTE)
set(RECO_DATA_DIR "${default_data_dir}" CACHE PATH
    "Folder where the reconstruction programs write their output")

function(reco_setup target)
    cmepda_executable(${target})
    target_compile_definitions(${target} PRIVATE RECO_DATA_DIR="${RECO_DATA_DIR}")
endfunction()

add_executable(traccc_hough_reco hough/hough_reco.cpp)
target_link_libraries(traccc_hough_reco PRIVATE Threads::Threads)
reco_setup(traccc_hough_reco)

add_executable(traccc_reco_gpu traccc/reco_gpu.cpp)
target_link_libraries(traccc_reco_gpu PRIVATE
    vecmem::core
    traccc::core
    traccc::io
    traccc::performance
    traccc::device_common
    traccc::options
    traccc::examples_common
    detray::io
    detray::detectors
    vecmem::cuda
    traccc::cuda
    traccc::cuda_utils)
reco_setup(traccc_reco_gpu)

message(STATUS "Reconstruction output folder (RECO_DATA_DIR): ${RECO_DATA_DIR}")
