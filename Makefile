# Build shortcuts for the cluster digital twin.
#   make          -> builds the MPI apps (smpicxx) + the S4U tools
#   make test     -> Python unit tests
SIMGRID_ROOT ?= /opt/simgrid-4.1
JOBS ?= $(shell nproc)

.PHONY: all mpi tools native test clean

all: mpi tools

mpi:
	cmake -B build -S . -DSIMGRID_ROOT=$(SIMGRID_ROOT) \
	      -DCMAKE_CXX_COMPILER=$(SIMGRID_ROOT)/bin/smpicxx -DCMAKE_C_COMPILER=$(SIMGRID_ROOT)/bin/smpicc \
	      -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
	cmake --build build --parallel $(JOBS)

tools:
	cmake -B build-tools -S tools -DSIMGRID_ROOT=$(SIMGRID_ROOT) -DCMAKE_BUILD_TYPE=Release
	cmake --build build-tools --parallel $(JOBS)

# Native builds (system Open MPI) linked with the dtwin PMPI tracer, to trace
# real executions:  DTWIN_TRACE_DIR=out mpirun -np N build-native/<app>_traced ...
NATIVE_APPS := stencil2d fft_transpose allreduce_train
native:
	mkdir -p build-native
	mpicc -O2 -c tools/pmpi_tracer/dtwin_trace.c -o build-native/dtwin_trace.o
	mpicc -O2 apps/subcomm_test.c -o build-native/subcomm_test
	mpicc -O2 apps/subcomm_test.c build-native/dtwin_trace.o -o build-native/subcomm_test_traced
	mpicc -O2 -c tools/pmpi_tracer/dtwin_trace_f.c -o build-native/dtwin_trace_f.o
	mpifort -O2 apps/subcomm_test_f.f90 build-native/dtwin_trace.o build-native/dtwin_trace_f.o \
	        -o build-native/subcomm_test_f_traced
	mpifort -O2 apps/subcomm_test_f.f90 -o build-native/subcomm_test_f
	# Tracer as a shared library, for unmodified binaries (QE, GROMACS):
	#   LD_PRELOAD=build-native/libdtwin_trace.so DTWIN_TRACE_DIR=out mpirun ...
	mpicc -O2 -fPIC -shared tools/pmpi_tracer/dtwin_trace.c tools/pmpi_tracer/dtwin_trace_f.c \
	      -o build-native/libdtwin_trace.so -ldl
	# Init->Finalize timer (native reference for replay validation)
	mpicc -O2 -fPIC -shared tools/pmpi_tracer/mpi_timer.c -o build-native/libmpi_timer.so
	for a in $(NATIVE_APPS); do \
	  mpicxx -O2 apps/$$a.cpp -o build-native/$$a && \
	  mpicxx -O2 apps/$$a.cpp build-native/dtwin_trace.o -o build-native/$${a}_traced || exit 1; \
	done

test:
	python3 -m unittest discover -s tests -v

clean:
	rm -rf build build-tools build-native
