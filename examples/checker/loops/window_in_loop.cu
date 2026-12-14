// examples/checker/loops/window_in_loop.cu -- `shared_window_in_loop` fires: a generic pointer to shared memory, read from a table
// each trip, less the shared array's base (`table[i] - buf`) needs the array's generic address, the CTA's shared window; seventy
// uniform values live across the loop leave the toolkit no register to hold it in, so it reads the window (`SR_CgaCtaId`,
// `SR_SWINHI`) again every trip (docs/guides/writing-a-rule.md#the-loop-rules).
#define HELD 70
__global__ void window_in_loop(float* const* table, int* out, int n) {
  extern __shared__ float buf[];
  unsigned u[HELD];
#pragma unroll
  for (int j = 0; j < HELD; ++j) u[j] = (blockIdx.x * (2u * j + 3u)) ^ (7919u * j);
  int acc = 0;
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    acc += (int)(table[i] - buf);
#pragma unroll
    for (int j = 0; j < HELD; ++j) acc ^= (int)(u[j] * (unsigned)i + u[(j + 1) % HELD]);
  }
  out[threadIdx.x] = acc;
}
