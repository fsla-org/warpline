// An example kernel for the checker, never run: every instruction is in a region its source marks. The helper's lines are
// the region `load`, the kernel's the region `store`; `region_marks` finds nothing.
//
//   nvcc -arch=sm_90a --generate-line-info -cubin marked.cu -o marked.cubin
//: @region load
__device__ __forceinline__ float loaded(const float* in, int i) { return in[i] * 2.0f; }

//: @region store
__global__ void marked(const float* in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = loaded(in, i) + 1.0f;
}
