// examples/checker/loops/store_predicated.cu -- `branch_around_access` stays quiet: a store under the same per-thread condition,
// written in C++, which the toolkit predicates (`@P0 STG`): no branch and no join.
__global__ void store_predicated(float* out, const float* x, const int* keep, int n) {
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    const float v = x[i * blockDim.x + threadIdx.x];
    if (keep[i * blockDim.x + threadIdx.x]) out[i * blockDim.x + threadIdx.x] = v;
  }
}
