// probes/common/cluster.cuh -- A CTA'S STORES INTO ITS CLUSTER PEERS' SHARED MEMORY (docs/specs/probes/diagnostics.md#the-groups-sm_100a),
// sm_90 and later (the cluster launch's): the primitives a cluster exchange is built from, each one PTX instruction and its operands,
// generic (no shape of any kernel in them):
//   `cl_rank`, `cl_size`: the CTA's rank in its cluster and the cluster's size;
//   `cl_map` (`mapa.shared::cluster.u32`): a shared address of this CTA seen at a peer's rank (a shared::cluster address);
//   `cl_rank_of` (`getctarank.shared::cluster.u32`): the rank a shared::cluster address belongs to;
//   `cl_st_b32`, `cl_st_b64`, `cl_st_v2`, `cl_st_v4` (`st.shared::cluster`): a plain store through a mapped address (the form that
//     completes by a fence and a remote arrive: `cl_fence_release`, `cl_arrive_remote`);
//   `cl_st_async_b32`, `_b64`, `_v2`, `_v4` (`st.async.weak.shared::cluster.mbarrier::complete_tx::bytes`): the store whose bytes
//     complete a transaction on the barrier of the RECEIVING CTA (a shared::cluster address of the peer's mbarrier);
//   `cl_bulk_s2c` (`cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes`): a bulk copy of this CTA's shared
//     bytes into a peer's, completing on the receiver's barrier (the barrier operand is the destination's: the sender is told of no
//     completion, so a staging chunk it reuses is its own to protect);
//   `cl_arrive_remote` (`mbarrier.arrive.release.cluster.shared::cluster.b64`), `cl_fence_release` (`fence.release.cluster`, which the
//     assembler lowers to MEMBAR.ALL.GPU), `cl_fence_acq_rel` (`fence.acq_rel.cluster`), `cl_sync` (the cluster barrier).
// Every primitive's exact check is `cx_prim` (`diag_cluster.cuh`): each form's every landed byte at every peer.
#pragma once
#include <cstdint>

namespace probes {

__device__ __forceinline__ uint32_t cl_rank() {
  uint32_t r = 0;
#if defined(__CUDA_ARCH__)
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
#endif
  return r;
}

__device__ __forceinline__ uint32_t cl_size() {
  uint32_t r = 1;
#if defined(__CUDA_ARCH__)
  asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(r));
#endif
  return r;
}

__device__ __forceinline__ uint32_t cl_map(uint32_t addr, uint32_t rank) {
  uint32_t m = 0;
#if defined(__CUDA_ARCH__)
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(m) : "r"(addr), "r"(rank));
#endif
  return m;
}

__device__ __forceinline__ uint32_t cl_rank_of(uint32_t cluster_addr) {
  uint32_t r = 0;
#if defined(__CUDA_ARCH__)
  asm volatile("getctarank.shared::cluster.u32 %0, %1;" : "=r"(r) : "r"(cluster_addr));
#endif
  return r;
}

__device__ __forceinline__ void cl_st_b32(uint32_t a, uint32_t v) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.shared::cluster.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
#endif
}
__device__ __forceinline__ void cl_st_b64(uint32_t a, uint64_t v) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.shared::cluster.b64 [%0], %1;" ::"r"(a), "l"(v) : "memory");
#endif
}
__device__ __forceinline__ void cl_st_v2(uint32_t a, uint32_t x, uint32_t y) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.shared::cluster.v2.b32 [%0], {%1, %2};" ::"r"(a), "r"(x), "r"(y) : "memory");
#endif
}
__device__ __forceinline__ void cl_st_v4(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.shared::cluster.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
#endif
}

__device__ __forceinline__ void cl_st_async_b32(uint32_t a, uint32_t v, uint32_t bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(a), "r"(v), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void cl_st_async_b64(uint32_t a, uint64_t v, uint32_t bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b64 [%0], %1, [%2];" ::"r"(a), "l"(v), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void cl_st_async_v2(uint32_t a, uint32_t x, uint32_t y, uint32_t bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" ::"r"(a), "r"(x), "r"(y),
               "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void cl_st_async_v4(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(a), "r"(x),
               "r"(y), "r"(z), "r"(w), "r"(bar) : "memory");
#endif
}

//: a bulk copy of `bytes` (a multiple of 16) from this CTA's shared memory at `src` (a shared::cta address) to a peer's at `dst`
//: (a shared::cluster address), complete on the peer's barrier `bar` (a shared::cluster address)
__device__ __forceinline__ void cl_bulk_s2c(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "r"(src),
               "r"(bytes), "r"(bar) : "memory");
#endif
}

//: an arrive on a peer's barrier (a shared::cluster address), with release at cluster scope
__device__ __forceinline__ void cl_arrive_remote(uint32_t bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(bar) : "memory");
#endif
}

__device__ __forceinline__ void cl_fence_release() {
#if defined(__CUDA_ARCH__)
  asm volatile("fence.release.cluster;" ::: "memory");
#endif
}
__device__ __forceinline__ void cl_fence_acq_rel() {
#if defined(__CUDA_ARCH__)
  asm volatile("fence.acq_rel.cluster;" ::: "memory");
#endif
}

//: every thread of every CTA of the cluster meets (release and acquire at cluster scope), aligned
__device__ __forceinline__ void cl_sync() {
#if defined(__CUDA_ARCH__)
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}

}  // namespace probes
