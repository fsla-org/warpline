// An example for the run's usage on Blackwell (`sm_100a`), never run: a tensor step's shape is its instruction descriptor's
// (`tcgen05.mma`'s `idesc`, SASS `idesc[URx]`), which the run's usage reads off the listing where it is a constant
// (`warpline/checker/tcgen05.py`). Three kernels:
//
//   constant_steps   two constant descriptors: m128n64k16 bf16 into f32 with A a shared tile, and m128n32k32 u8 into s32 with
//                    A in tensor memory, in a loop
//   parameter_steps  the descriptor a kernel parameter: no constant
//   selected_steps   one of two constants chosen at run time (M128 or M64 at N128): no one constant
//
// (the outputs as in stages.cu, laid out in tests/checker/fixtures/descriptors/)
#include <cstdint>

//: kind::f16's descriptor: D f32, A and B bf16, K-major, N >> 3 at bit 17, M >> 4 at bit 24; kind::i8's: D s32, A and B u8
__host__ __device__ constexpr uint32_t idesc_bf16(int m, int n) { return (1u << 4) | (1u << 7) | (1u << 10) | (uint32_t(n >> 3) << 17) | (uint32_t(m >> 4) << 24); }
__host__ __device__ constexpr uint32_t idesc_u8(int m, int n) { return (2u << 4) | (uint32_t(n >> 3) << 17) | (uint32_t(m >> 4) << 24); }

__global__ void constant_steps(uint64_t a_desc, uint64_t b_desc, uint32_t tmem, int steps) {
    if (threadIdx.x == 0) {
#pragma unroll 1
        for (int k = 0; k < steps; ++k) {
            asm volatile("tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, 1;"
                         ::"r"(tmem), "l"(a_desc + 2 * k), "l"(b_desc), "r"(idesc_bf16(128, 64)));
            asm volatile("tcgen05.mma.cta_group::1.kind::i8 [%0], [%1], %2, %3, 1;"
                         ::"r"(tmem + 64), "r"(tmem + 256), "l"(b_desc + 2 * k), "r"(idesc_u8(128, 32)));
        }
    }
}

__global__ void parameter_steps(uint64_t a_desc, uint64_t b_desc, uint32_t tmem, uint32_t i_desc) {
    if (threadIdx.x == 0)
        asm volatile("tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, 1;" ::"r"(tmem), "l"(a_desc), "l"(b_desc), "r"(i_desc));
}

__global__ void selected_steps(uint64_t a_desc, uint64_t b_desc, uint32_t tmem, int wide) {
    const uint32_t i_desc = wide ? idesc_bf16(128, 128) : idesc_bf16(64, 128);
    if (threadIdx.x == 0)
        asm volatile("tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, 1;" ::"r"(tmem), "l"(a_desc), "l"(b_desc), "r"(i_desc));
}
