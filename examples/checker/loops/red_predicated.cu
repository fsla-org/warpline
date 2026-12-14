// examples/checker/loops/red_predicated.cu -- `branch_around_access` fires: inline PTX's predicated reduction, `@p
// red.global.add.f32`, the predicate each thread's own. The pinned toolkit (13.5) does not predicate the `REDG`: it branches
// around it in a convergence region, `BSSY`, `@!P0 BRA`, `REDG`, `BSYNC`, on `sm_90a` and on `sm_100a` alike (the same source,
// both architectures: `tests/checker/test_toolkit.py`).
__global__ void red_predicated(float* out, const float* x, const int* keep, int n) {
  float acc = 0.f;
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    const float v = x[i * blockDim.x + threadIdx.x];
    asm volatile("{\n .reg .pred p;\n setp.ne.s32 p, %2, 0;\n @p red.global.add.f32 [%0], %1;\n}"
                 :: "l"(out + threadIdx.x), "f"(v), "r"(keep[i * blockDim.x + threadIdx.x]) : "memory");
    acc += v;
  }
  out[blockDim.x + threadIdx.x] = acc;
}
