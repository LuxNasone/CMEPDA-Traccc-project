# Build of the toy MC simulation of the project, against an installed traccc
# (cmake --install of traccc-build, see build.sh):
#   traccc_toy_mc   toy detector simulation (detray toy geometry, traccc
#                   simulator with the seed offset of seeded_simulator.hpp)
#
# Usage, from the project folder:
#   cmake -S src/simulation -B sim-build \
#         -DCMAKE_PREFIX_PATH="$PWD/traccc-install;$HOME/local"
#   cmake --build sim-build -j 16
# The executable is written to sim-build/bin.
cmake_minimum_required(VERSION 3.25)
project(cmepda_simulation LANGUAGES CXX)

include("${CMAKE_CURRENT_SOURCE_DIR}/../common/cmepda.cmake")

add_executable(traccc_toy_mc ToyMC.cpp)
target_link_libraries(traccc_toy_mc PRIVATE
    vecmem::core
    traccc::io
    traccc::core
    traccc::options
    traccc::simulation
    detray::io
    detray::test_common
    covfie::core
    Boost::filesystem)
cmepda_executable(traccc_toy_mc)
