// An example kernel for the checker, never run: the kernel's own lines are in no region (the region `unused` is closed before
// them), and the marker of `unused` is over a helper the kernel never calls, so it holds no instruction. `region_marks`
// finds the kernel's lines, a finding a line, and the empty marker.
//
//   nvcc -arch=sm_90a --generate-line-info -cubin gaps.cu -o gaps.cubin
//: @region load
__device__ __forceinline__ float loaded(const float* in, int i) { return in[i] * 2.0f; }

//: @region unused
__device__ __forceinline__ float never(float x) { return x * x; }
//: @region end

__global__ void gaps(const float* in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = loaded(in, i) + 1.0f;
}
