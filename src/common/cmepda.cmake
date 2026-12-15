# Settings shared by all the C++ programs of the project. Loaded with
# include() by src/CMakeLists.txt and by each subfolder, so that a subfolder
# can also be built on its own (cmake -S src/<folder>).
#
# It runs once per build (include_guard): in the build of the whole project
# src/CMakeLists.txt loads it, and the subfolders inherit everything from
# there. This also finds the external packages only once: finding traccc
# (and so ACTS) a second time fails, because ACTS would create the
# Eigen3::Eigen target twice.
#
# Defines:
#   CMEPDA_COMMON_DIR          this folder (shared headers, e.g. utils.hpp)
#   cmepda_executable(target)  settings of every executable of the project
include_guard(GLOBAL)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(CMEPDA_COMMON_DIR "${CMAKE_CURRENT_LIST_DIR}")

find_package(traccc REQUIRED)
find_package(detray REQUIRED)
find_package(covfie REQUIRED)
find_package(Boost REQUIRED COMPONENTS filesystem)
find_package(Threads REQUIRED)

get_filename_component(_cmepda_traccc_lib_dir "${traccc_DIR}/../.." ABSOLUTE)
list(APPEND CMAKE_BUILD_RPATH "${_cmepda_traccc_lib_dir}")
if(Boost_DIR)
    get_filename_component(_cmepda_boost_lib_dir "${Boost_DIR}/../.." ABSOLUTE)
    list(APPEND CMAKE_BUILD_RPATH "${_cmepda_boost_lib_dir}")
endif()

function(cmepda_executable target)
    target_include_directories(${target} PRIVATE "${CMEPDA_COMMON_DIR}")
    target_link_options(${target} PRIVATE "LINKER:--disable-new-dtags")
endfunction()
