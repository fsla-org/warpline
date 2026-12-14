// An example for the checker on Blackwell (`sm_100a`), never run: the fifth-generation tensor step (`tcgen05.mma`, SASS
// `UTCHMMA`), issued by one thread with its accumulator in tensor memory and completed by a commit to a barrier (`tcgen05.commit`,
// `UTCBAR`), and tensor memory's stores and loads (`tcgen05.st`, `tcgen05.ld`: `STTM`, `LDTM`). The model reads its steps as
// kind `mbarrier`. Two kernels:
//
//   tc_steps  a CTA's tensor memory allocated, a column block stored (A), a loop of steps with A from shared memory and from
//             tensor memory, one commit, the barrier's wait, the accumulator loaded back and stored to global memory
//   tc_pair   one step of a CTA pair (`cta_group::2`, `.2CTA`) and its commit multicast to both CTAs' barriers
//
// Its regions (`@region`): `mma`, the issuing thread's loop and commit; `drain`, the wait and tensor memory's load.
//
//   nvcc -arch=sm_100a -cubin tcgen05.cu -o tcgen05.cubin
//   (the outputs as in stages.cu, laid out in tests/checker/fixtures/tcgen05/)
#include <cstdint>

__device__ __forceinline__ uint32_t shared_address(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__global__ void tc_steps(uint64_t a_desc, uint64_t b_desc, uint32_t i_desc, int steps, float* out) {
    __shared__ uint32_t base;
    __shared__ __align__(8) uint64_t done;
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;" ::"r"(shared_address(&base)));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(shared_address(&done)));
    }
    __syncthreads();
    const uint32_t tmem = base;
    uint32_t v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = threadIdx.x + i;
    asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                 ::"r"(tmem + 128), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]));
    asm volatile("tcgen05.wait::st.sync.aligned;");
    asm volatile("tcgen05.fence::before_thread_sync;");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;");
    //: @region mma
    if (threadIdx.x == 0) {
#pragma unroll 1
        for (int k = 0; k < steps; ++k) {
            asm volatile("{.reg .pred p; setp.ne.b32 p, %4, 0;\n"
                         "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;}"
                         ::"r"(tmem), "l"(a_desc + 2 * k), "l"(b_desc + 2 * k), "r"(i_desc), "r"(k));
            asm volatile("tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, 1;"
                         ::"r"(tmem), "r"(tmem + 128), "l"(b_desc + 2 * k + 1), "r"(i_desc));
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(shared_address(&done)));
    }
    //: @region drain
    asm volatile("{.reg .pred q; WAIT: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], 0; @!q bra WAIT;}"
                 ::"r"(shared_address(&done)));
    asm volatile("tcgen05.fence::after_thread_sync;");
    uint32_t r[8];
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
                 : "r"(tmem));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += __uint_as_float(r[i]);
    out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" ::"r"(tmem));
    }
}

__global__ void __cluster_dims__(2, 1, 1) tc_pair(uint64_t a_desc, uint64_t b_desc, uint32_t i_desc, uint32_t tmem,
                                                  uint32_t barrier) {
    if (threadIdx.x == 0) {
        asm volatile("tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, 1;" ::"r"(tmem), "l"(a_desc), "l"(b_desc),
                     "r"(i_desc));
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                     ::"r"(barrier), "h"(static_cast<uint16_t>(3)));
    }
}
