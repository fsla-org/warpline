// examples/checker/loops/window_hoisted.cu -- `shared_window_in_loop` stays quiet: `window_in_loop.cu` with the array's 32-bit
// shared address made once before the loop and held (passed through a warp shuffle, a value the toolkit cannot make again for
// free), each trip's offset the pointer's 32-bit shared address less it: the window is read once, outside the loop.
#define HELD 70
__global__ void window_hoisted(float* const* table, int* out, int n) {
  extern __shared__ float buf[];
  unsigned u[HELD];
#pragma unroll
  for (int j = 0; j < HELD; ++j) u[j] = (blockIdx.x * (2u * j + 3u)) ^ (7919u * j);
  const unsigned base = __shfl_sync(0xffffffffu, (unsigned)__cvta_generic_to_shared(buf), 0);
  int acc = 0;
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    acc += (int)(((unsigned)__cvta_generic_to_shared(table[i]) - base) / 4u);
#pragma unroll
    for (int j = 0; j < HELD; ++j) acc ^= (int)(u[j] * (unsigned)i + u[(j + 1) % HELD]);
  }
  out[threadIdx.x] = acc;
}
