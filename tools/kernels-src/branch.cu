// The kernels of the branch gate (crates/kern-runtime/examples/branch.rs).
// Each waits on its predecessor first (`griddepcontrol.wait`), so it may be
// launched with programmatic dependent launch.
//
//   kern_branch_decide(in f32 x[1], out i32 flag[1])
//     flag = x[0] > 0; block [32,1,1], grid [1,1,1].
//   kern_branch_fill(out f32 y[n], i32 n, f32 v)
//     y[0..n) = v; block [256,1,1], grid [1,1,1].
//   kern_branch_double(in f32 y[n], out f32 z[n], i32 n)
//     z = 2 y; block [256,1,1], grid [1,1,1].

extern "C" __global__ void kern_branch_decide(const float* x, int* flag) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (threadIdx.x == 0) *flag = x[0] > 0.0f;
}

extern "C" __global__ void kern_branch_fill(float* y, int n, float v) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = v;
}

extern "C" __global__ void kern_branch_double(const float* y, float* z, int n) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = threadIdx.x; i < n; i += blockDim.x) z[i] = 2.0f * y[i];
}
