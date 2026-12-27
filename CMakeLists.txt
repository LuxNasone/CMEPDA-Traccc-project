# Build of all the C++ programs of the project, against an installed traccc
# (see build.sh, which installs it in traccc-install/):
#   simulation/      toy_mc       toy MC simulation
#   reconstruction/  traccc_reco  traccc on the GPU (CUDA)
#                    hough_reco   Hough transform (plain C++)
#
# Usage, from the project folder:
#   cmake -S . -B build -DCMAKE_PREFIX_PATH="$PWD/traccc-install;$HOME/local"
#   cmake --build build -j 16
# All the executables are written to build/bin. The options of the
# reconstruction (RECO_DATA_DIR) can be given here too. Each subfolder can
# also be built on its own (cmake -S <folder>).
cmake_minimum_required(VERSION 3.25)
project(cmepda_exam LANGUAGES CXX)

# Found here once for all the subfolders: finding traccc (and so ACTS) a second
# time fails, because ACTS would create the Eigen3::Eigen target twice.
find_package(traccc REQUIRED)
find_package(detray REQUIRED)
find_package(covfie REQUIRED)
find_package(Boost REQUIRED COMPONENTS filesystem)
find_package(CUDAToolkit REQUIRED)

include("${CMAKE_CURRENT_SOURCE_DIR}/common/cmepda.cmake")

add_subdirectory(simulation)
add_subdirectory(reconstruction)
