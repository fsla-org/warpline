// examples/checker/loops/param_reload.cu -- `constant_reload_in_loop` finds one: forty floats held across the loop under a
// 48-register limit (`__maxnreg__`) leave the toolkit no register for the parameter `b`, so it loads it from the parameter bank
// (`LDC.64 R22, c[0x0][...]`) in the loop, every trip.
#define HELD 40
__global__ void __maxnreg__(48) param_reload(const float* a, const float* b, const float* c, float* out, int stride, int n) {
  float v[HELD];
#pragma unroll
  for (int j = 0; j < HELD; ++j) v[j] = a[j * stride + threadIdx.x];
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    const float s = b[i * stride + threadIdx.x] * c[i];
#pragma unroll
    for (int j = 0; j < HELD; ++j) v[j] = v[j] * s + v[(j + 1) % HELD];
  }
  float t = 0.f;
#pragma unroll
  for (int j = 0; j < HELD; ++j) t += v[j];
  out[threadIdx.x] = t;
}
