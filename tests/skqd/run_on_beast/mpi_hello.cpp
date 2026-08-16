// Minimal MPI sanity check in C++ -- no Python/mpi4py involved.
//
// Confirms that a program compiled directly against a given MPI
// installation (e.g. the self-built ~/openmpi/ompi-5.0.7-cuda) can
// actually launch across nodes, pass a Barrier(), and broadcast a value.
// Useful for isolating whether a problem is in the MPI install itself
// (compile/link/runtime) versus something specific to mpi4py's build.
//
// Compile:
//     $OMPI_HOME/bin/mpicxx -o mpi_hello mpi_hello.cpp
//
// Run (matching the mpirun invocation already used for the Python
// tests -- no "python" prefix needed, this is a compiled executable):
//     $OMPI_HOME/bin/mpirun -n 2 --hostfile hostfile ./mpi_hello

#include <mpi.h>
#include <cstdio>
#include <unistd.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = -1, size = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    char hostname[256];
    gethostname(hostname, sizeof(hostname));

    printf("[rank %d/%d] alive on %s\n", rank, size, hostname);
    fflush(stdout);

    MPI_Barrier(MPI_COMM_WORLD);
    printf("[rank %d/%d] passed Barrier()\n", rank, size);
    fflush(stdout);

    int value = (rank == 0) ? 42 : -1;
    MPI_Bcast(&value, 1, MPI_INT, 0, MPI_COMM_WORLD);
    printf("[rank %d/%d] received bcast value: %d\n", rank, size, value);
    fflush(stdout);

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        printf("\nAll %d ranks completed Barrier + Bcast successfully -- "
               "MPI is working.\n", size);
    }

    MPI_Finalize();
    return 0;
}