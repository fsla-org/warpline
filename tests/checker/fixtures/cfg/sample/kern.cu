// a K loop whose trip has an optional branch and a retry loop (the fixture of `warpline cfg` and `chain`)
__device__ float tail(float a, float b) { return a * b + 1.0f; }

// @region setup
__global__ void kloop(const float* __restrict__ x, const float* __restrict__ w, float* out, int k, int rows, int* flag) {
  float acc = 0.0f;
  int base = blockIdx.x * rows;
// @region kloop
#pragma unroll 1
  for (int i = 0; i < k; ++i) {
    float a = x[base + i * 4 + threadIdx.x];
    float b = w[i * 32 + (threadIdx.x & 31)];
    if (a > 0.5f) acc += tail(a, b);
    else acc += a * b;
    int spin = 0;
#pragma unroll 1
    while (spin < 8 && *(volatile int*)flag == 0) ++spin;
    acc += (float)spin;
  }
// @region store
  out[blockIdx.x * 32 + threadIdx.x] = acc;
}
