// The runtime's half of a branch: a conditional node's handle takes the
// flag an earlier call of the program wrote. Never part of a model program.

#include <cuda_runtime.h>

extern "C" __global__ void kern_branch_set(cudaGraphConditionalHandle handle, const int* flag) {
    cudaGraphSetConditional(handle, *flag != 0);
}
