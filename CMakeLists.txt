cmake_minimum_required(VERSION 3.12)

# ---------------------------------------------------------------------------
# SimGrid / SMPI – installed from source in SIMGRID_ROOT
# ---------------------------------------------------------------------------
# IMPORTANT: SMPI requires building with smpicxx so that smpirun can use
# dlopen/privatization. Pass the compiler BEFORE project():
#   cmake -B build -DCMAKE_CXX_COMPILER=/opt/simgrid-4.1/bin/smpicxx .
# ---------------------------------------------------------------------------
set(SIMGRID_ROOT "/opt/simgrid-4.1" CACHE PATH "SimGrid installation directory")

# If CXX_COMPILER was not given on the command line, force smpicxx
if(NOT DEFINED CMAKE_CXX_COMPILER OR CMAKE_CXX_COMPILER MATCHES "^(c\\+\\+|g\\+\\+|clang\\+\\+)$")
    set(CMAKE_CXX_COMPILER "${SIMGRID_ROOT}/bin/smpicxx"
        CACHE FILEPATH "C++ compiler (SMPI smpicxx)" FORCE)
    message(STATUS "Usando smpicxx como compilador: ${CMAKE_CXX_COMPILER}")
endif()
# Same for C (subcomm_test and the PMPI tracer are C)
if(NOT DEFINED CMAKE_C_COMPILER OR CMAKE_C_COMPILER MATCHES "^(cc|gcc|clang)$")
    set(CMAKE_C_COMPILER "${SIMGRID_ROOT}/bin/smpicc" CACHE FILEPATH "C compiler (SMPI smpicc)" FORCE)
endif()

project(dtwin_apps C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

message(STATUS "SIMGRID_ROOT : ${SIMGRID_ROOT}")

# Derived paths
set(SIMGRID_INCLUDE_DIR "${SIMGRID_ROOT}/include")
set(SIMGRID_LIB_DIR     "${SIMGRID_ROOT}/lib")
set(SIMGRID_BIN_DIR     "${SIMGRID_ROOT}/bin")

# Check that the SMPI header exists
if(NOT EXISTS "${SIMGRID_INCLUDE_DIR}/smpi/mpi.h")
    message(FATAL_ERROR
        "SimGrid/SMPI no encontrado en ${SIMGRID_ROOT}\n"
        "Ajusta SIMGRID_ROOT: cmake -B build -DSIMGRID_ROOT=<ruta>")
endif()

find_library(SIMGRID_LIBRARY
    NAMES simgrid
    PATHS "${SIMGRID_LIB_DIR}"
    NO_DEFAULT_PATH
)
if(NOT SIMGRID_LIBRARY)
    message(FATAL_ERROR "libsimgrid no encontrada en ${SIMGRID_LIB_DIR}")
endif()

message(STATUS "SimGrid includes : ${SIMGRID_INCLUDE_DIR}")
message(STATUS "SimGrid library  : ${SIMGRID_LIBRARY}")
message(STATUS "Compilador CXX   : ${CMAKE_CXX_COMPILER}")

# ---------------------------------------------------------------------------
# Applications
# ---------------------------------------------------------------------------
# Digital Twin reference applications (apps/), with different communication
# patterns: neighbourhood (stencil), global (alltoall), collective.
set(APPS
    stencil2d
    fft_transpose
    allreduce_train
)

set(ALL_TARGETS)
foreach(APP ${APPS})
    add_executable(${APP} apps/${APP}.cpp)
    target_compile_options(${APP} PRIVATE -O2)
    list(APPEND ALL_TARGETS ${APP})
endforeach()
add_executable(subcomm_test apps/subcomm_test.c)
target_compile_options(subcomm_test PRIVATE -O2)
list(APPEND ALL_TARGETS subcomm_test)

# "<app>_traced": the same apps linked with the dtwin PMPI tracer
# (tools/pmpi_tracer). -Bsymbolic-functions makes the application's MPI calls
# bind to the tracer's MPI_* definitions instead of libsimgrid's.
add_library(dtwin_trace OBJECT tools/pmpi_tracer/dtwin_trace.c)
target_compile_options(dtwin_trace PRIVATE -O2 -fPIC)
foreach(APP ${APPS} subcomm_test)
    if(APP STREQUAL "subcomm_test")
        add_executable(${APP}_traced apps/${APP}.c $<TARGET_OBJECTS:dtwin_trace>)
    else()
        add_executable(${APP}_traced apps/${APP}.cpp $<TARGET_OBJECTS:dtwin_trace>)
    endif()
    target_compile_options(${APP}_traced PRIVATE -O2)
    target_link_options(${APP}_traced PRIVATE -Wl,-Bsymbolic-functions)
    list(APPEND ALL_TARGETS ${APP}_traced)
endforeach()

foreach(EXAMPLE ${ALL_TARGETS})

    # smpicxx already adds the SMPI includes and flags internally.
    # include/smpi is added explicitly so that IDEs (clangd, etc.)
    # find the headers without having to run smpicxx.
    target_include_directories(${EXAMPLE} PRIVATE
        "${SIMGRID_INCLUDE_DIR}"
        "${SIMGRID_INCLUDE_DIR}/smpi"
    )

    # smpicxx links libsimgrid automatically; adding it here is redundant
    # but harmless, and helps cmake generate a correct compile_commands.json.
    target_link_libraries(${EXAMPLE} PRIVATE "${SIMGRID_LIBRARY}")

    # smpirun needs the RPATH embedded to find libsimgrid.so
    set_target_properties(${EXAMPLE} PROPERTIES
        BUILD_RPATH  "${SIMGRID_LIB_DIR}"
        INSTALL_RPATH "${SIMGRID_LIB_DIR}"
    )
endforeach()

# ---------------------------------------------------------------------------
# Copy the simulation files into the build directory
# so that smpirun can be run directly from build/
# ---------------------------------------------------------------------------
configure_file(${CMAKE_SOURCE_DIR}/platform.xml
               ${CMAKE_BINARY_DIR}/platform.xml COPYONLY)
configure_file(${CMAKE_SOURCE_DIR}/hostfile.txt
               ${CMAKE_BINARY_DIR}/hostfile.txt COPYONLY)

# ---------------------------------------------------------------------------
# Alternative: build with smpicxx as the wrapper compiler
#   cmake -B build -DCMAKE_CXX_COMPILER=${SIMGRID_ROOT}/bin/smpicxx .
# In that case the target_include/target_link lines are not needed.
# ---------------------------------------------------------------------------
message(STATUS "")
message(STATUS "To run the applications:")
message(STATUS "  ./run_examples.sh")
message(STATUS "  o manualmente:")
message(STATUS "  ${SIMGRID_BIN_DIR}/smpirun -np 4 -platform build/platform.xml -hostfile build/hostfile.txt ./build/01_hello_world")
