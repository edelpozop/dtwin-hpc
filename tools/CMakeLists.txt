# S4U tools (not MPI): built with the regular C++ compiler,
# NOT with smpicxx (smpicxx redefines main() for SMPI).
cmake_minimum_required(VERSION 3.12)
project(DTwinTools CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(SIMGRID_ROOT "/opt/simgrid-4.1" CACHE PATH "SimGrid installation root")

find_library(SIMGRID_LIBRARY NAMES simgrid PATHS "${SIMGRID_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

add_executable(route_matrix route_matrix.cpp)
target_include_directories(route_matrix PRIVATE "${SIMGRID_ROOT}/include")
target_link_libraries(route_matrix PRIVATE "${SIMGRID_LIBRARY}")
target_compile_options(route_matrix PRIVATE -O2)
set_target_properties(route_matrix PROPERTIES BUILD_RPATH "${SIMGRID_ROOT}/lib")

# Trace replayer with location-dependent network factors (see dtwin_replay.cpp).
# A shared object loaded by smpirun -replay, like SimGrid's smpireplaymain.
add_executable(dtwin_replay dtwin_replay.cpp)
target_include_directories(dtwin_replay PRIVATE "${SIMGRID_ROOT}/include")
target_link_libraries(dtwin_replay PRIVATE "${SIMGRID_LIBRARY}" -fpic -shared)
target_compile_options(dtwin_replay PRIVATE -O2 -fpic)
set_target_properties(dtwin_replay PROPERTIES BUILD_RPATH "${SIMGRID_ROOT}/lib")
