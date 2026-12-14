// examples/checker/loops/param_held.cu -- `constant_reload_in_loop` finds none: `param_reload.cu` with four floats held and no
// register limit: the toolkit loads every parameter once, before the loop, and holds it.
#define HELD 4
__global__ void param_held(const float* a, const float* b, const float* c, float* out, int stride, int n) {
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
