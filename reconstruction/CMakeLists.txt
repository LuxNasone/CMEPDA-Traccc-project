# Build of the reconstruction programs of the project, against an installed
# traccc (cmake --install of traccc-build, see build.sh):
#   traccc_reco  traccc on the GPU (CUDA)
#   hough_reco   Hough transform on the CPU (plain C++, no traccc)
#
# Usage, from the project folder:
#   cmake -S reconstruction -B reco-build \
#         -DCMAKE_PREFIX_PATH="$PWD/traccc-install;$HOME/local"
#   cmake --build reco-build -j 16
# The executables are written to reco-build/bin. If traccc is not installed only
# hough_reco is built:
#   cmake -S reconstruction -B reco-build && cmake --build reco-build
#
# Options:
#   RECO_DATA_DIR   folder where the programs write their output without --output
#                   (default: the results folder of the project)
cmake_minimum_required(VERSION 3.25)
project(cmepda_reconstruction LANGUAGES CXX)

find_package(Threads REQUIRED)

if(NOT traccc_FOUND)
    find_package(traccc QUIET)
    if(traccc_FOUND)
        find_package(detray REQUIRED)
        find_package(covfie REQUIRED)
        find_package(Boost REQUIRED COMPONENTS filesystem)
        find_package(CUDAToolkit REQUIRED)
    endif()
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/../common/cmepda.cmake")

get_filename_component(default_data_dir "${CMAKE_CURRENT_SOURCE_DIR}/../results"
                       ABSOLUTE)
set(RECO_DATA_DIR "${default_data_dir}" CACHE PATH
    "Folder where the reconstruction programs write their output")

function(reco_setup target)
    cmepda_executable(${target})
    target_compile_definitions(${target} PRIVATE RECO_DATA_DIR="${RECO_DATA_DIR}")
endfunction()

add_executable(hough_reco hough/hough.cpp)
target_link_libraries(hough_reco PRIVATE Threads::Threads)
reco_setup(hough_reco)

if(traccc_FOUND)
    add_executable(traccc_reco traccc/traccc.cpp)
    target_link_libraries(traccc_reco PRIVATE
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
        traccc::cuda_utils
        CUDA::cudart)  # traccc.cpp calls the CUDA runtime directly
    reco_setup(traccc_reco)
else()
    message(WARNING "traccc not found: traccc_reco is not built, only hough_reco")
endif()

message(STATUS "Reconstruction output folder (RECO_DATA_DIR): ${RECO_DATA_DIR}")
