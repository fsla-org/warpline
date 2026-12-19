// probes/common/diag_mcast.cuh -- GROUP 9, THE PRODUCER'S MULTICAST WITHOUT THE PAIRED STEP (docs/specs/probes/diagnostics.md#the-groups-sm_100a),
// sm_100a's alone. `pd_clu<CX, CY, DEPTH>`: a cluster of CX x CY CTAs (cluster rank r: token block rx = r % CX, head ry = r / CX),
// every CTA its own `tcgen05.mma.cta_group::1` M128 N256 K16 bf16 SS chain in K-64 stages (A 128 rows x 128 bytes, B 256 rows x 128
// bytes, the 128B swizzle), K 4,096 a tile, 8 tiles, A from the 512 MiB table, B from the 16 MiB table or the 512 MiB one.
//   CY 1 (a cluster of CX on token blocks of ONE head): B is shared by all CX CTAs, each loading N / CX rows of every stage multicast
//   to the cluster (`.multicast::cluster`), A each CTA's own.
//   CX x CY (2 x 2: two token blocks x two heads): B is multicast to the CX CTAs of a head (the cluster ranks with the same ry), A to
//   the CY CTAs of a token block (the ranks with the same rx), each CTA loading its 1 / CX of the stage's B rows and its 1 / CY of the
//   stage's A rows. A CTA's full barrier takes all of the stage's bytes (A and B, 48 KiB); a stage is freed when every CTA that takes
//   a load from this one has committed it: the commit is multicast to the CTAs of the CTA's row and column (CX + CY - 1 arrivals).
#pragma once
#include "diag_pair.cuh"

namespace probes {

__host__ __device__ constexpr uint32_t clu_mask_b(int cx, int ry) { return ((1u << cx) - 1u) << (ry * cx); }
__host__ __device__ constexpr uint32_t clu_mask_a(int cx, int cy, int rx) {
  uint32_t m = 0;
  for (int j = 0; j < cy; ++j) m |= 1u << (rx + cx * j);
  return m;
}

template <int CX, int CY, int DEPTH>
__global__ void __launch_bounds__(128, 1) pd_clu(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, PdFed2Args q,
                                                 uint32_t* dump, unsigned long long* st, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t full[DEPTH], empty[DEPTH], done;
  constexpr int a_stage = 16384, b_stage = 32768, slot = a_stage + b_stage, KS = 64, cluster = CX * CY;
  uint32_t rank = 0;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int rx = rank % CX, ry = rank / CX;
  const uint32_t mask_b = clu_mask_b(CX, ry), mask_a = clu_mask_a(CX, CY, rx);
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < DEPTH; ++i) {
      bar_init(smem_of(&full[i]), 1);
      bar_init(smem_of(&empty[i]), CX + CY - 1);
    }
    bar_init(smem_of(&done), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  const uint32_t base = base_s;
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int stages = q.tiles * KS;
  const uint32_t slots = smem_of(dyn);
  const PdFedArgs pq{q.tiles, q.b_mask, q.b_spread, q.a_mask};
  const uint32_t cl = blockIdx.x / cluster, head = cl * CY + ry, block = cl * CX + rx;
  if (threadIdx.x == 32) {
#pragma unroll 1
    for (int g = 0; g < stages; ++g) {
      const int sl = g % DEPTH, n = g / DEPTH, t = g / KS, kq = g % KS;
      if (n > 0) dwait(smem_of(&empty[sl]), (n - 1) & 1, err);
      const uint32_t bar = smem_of(&full[sl]), at = slots + sl * slot;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(slot) : "memory");
      const uint32_t brow = pd_fed_brow(pq, 256, head, t, gridDim.x / CX), arow = pd_fed_arow(pq, block, t, gridDim.x / CY);
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
                   ::"r"(at + a_stage + rx * (256 / CX) * 128), "l"(&bmap), "r"(64 * kq), "r"(brow + rx * (256 / CX)), "r"(bar),
                     "h"(static_cast<uint16_t>(mask_b)) : "memory");
      if constexpr (CY == 1)
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     ::"r"(at), "l"(&amap), "r"(64 * kq), "r"(arow), "r"(bar) : "memory");
      else
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
                     ::"r"(at + ry * (128 / CY) * 128), "l"(&amap), "r"(64 * kq), "r"(arow + ry * (128 / CY)), "r"(bar),
                       "h"(static_cast<uint16_t>(mask_a)) : "memory");
    }
    stamp_ns(st, 0, s);
  } else if (threadIdx.x / 32 == 0) {
    const uint32_t d = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    constexpr uint32_t id = idesc_f16(128, 256);
#pragma unroll 1
    for (int g = 0; g < stages; ++g) {
      const int sl = g % DEPTH, n = g / DEPTH, kq = g % KS;
      dwait(smem_of(&full[sl]), n & 1, err);
      asm volatile("tcgen05.fence::after_thread_sync;");
      const uint32_t at = slots + sl * slot;
#pragma unroll
      for (int j = 0; j < 4; ++j) dmma_warp_ss(d, pd_sw128(at) + 2 * j, pd_sw128(at + a_stage) + 2 * j, id, (kq > 0 || j > 0) ? 1u : 0u, one);
      asm volatile("{.reg .pred e; setp.ne.b32 e, %2, 0;\n"
                   "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;}"
                   ::"r"(smem_of(&empty[sl])), "h"(static_cast<uint16_t>(mask_a | mask_b)), "r"(one) : "memory");
    }
    tc_commit_warp(smem_of(&done), one);
    dwait(smem_of(&done), 0, err);
    if ((threadIdx.x & 31) == 0) stamp_ns(st, 1, s);
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 256, dump);
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  tm_free(base);
#endif
}

using PdCluKernel = void (*)(const CUtensorMap, const CUtensorMap, PdFed2Args, uint32_t*, unsigned long long*, uint32_t*, Span*);

inline PdCluKernel pd_clu_of(int cx, int cy) { return cy == 2 ? pd_clu<2, 2, 4> : pd_clu<4, 1, 4>; }

//: A CLUSTER CASE: p = {CX, CY, B from the 512 MiB table}. Every CTA's last tile's accumulator held word for word
inline void pd_clu_case(Diag& x, const DiagCase& c) {
  const int cx = static_cast<int>(c.p[0]), cy = static_cast<int>(c.p[1]), big = static_cast<int>(c.p[2]), size = cx * cy, depth = 4;
  PdTables& tb = pd_tables();
  PdFed2Args q{};
  q.tiles = x.quick ? 1 : 8;
  q.b_mask = static_cast<uint32_t>((big ? 65536 : 2048) / 256 - 1);
  q.b_spread = static_cast<uint32_t>(big);
  q.a_mask = 511;
  const CUtensorMap amap = pd_map(tb.a_big, 4096, 65536, 64, static_cast<uint32_t>(128 / cy), true);
  const CUtensorMap bmap = pd_map(big ? tb.b_big : tb.b_l2, 4096, big ? 65536 : 2048, 64, static_cast<uint32_t>(256 / cx), true);
  PdCluKernel k = pd_clu_of(cx, cy);
  const int dynamic = std::max(kDiagOccupy, depth * 49152);
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
  cudaLaunchConfig_t config{};
  config.blockDim = dim3(128);
  config.dynamicSmemBytes = dynamic;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = size;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  config.gridDim = dim3(x.d.sms / size * size);
  int clusters = 0;
  CK(cudaOccupancyMaxActiveClusters(&clusters, k, &config));
  const int S = size * std::min(x.d.sms / size, clusters);
  config.gridDim = dim3(S);
  Result r;
  r.c = &c;
  std::vector<Sample> t = timed(x, S, [&] { CK(cudaLaunchKernelEx(&config, k, amap, bmap, q, x.scratch, x.stamps, x.err, x.d.spans)); },
                                kDiagRepeats, true);
  long long uv = 0;
  for (int kk = 0; kk < 4096; ++kk) uv += static_cast<long long>(pd_u(kk)) * pd_v(kk);
  std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * 256);
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  const PdFedArgs pq{q.tiles, q.b_mask, q.b_spread, q.a_mask};
  for (int cta = 0; cta < S; ++cta) {
    const int rank = cta % size, cl = cta / size, rx = rank % cx, ry = rank / cx;
    const uint32_t arow = pd_fed_arow(pq, cl * cx + rx, q.tiles - 1, S / cy), brow = pd_fed_brow(pq, 256, cl * cy + ry, q.tiles - 1, S / cx);
    for (int l = 0; l < 128; ++l)
      for (int col = 0; col < 256; ++col, ++checked) {
        const long long want = static_cast<long long>(pd_a_row(arow + l)) * pd_b_row(brow + col) * uv;
        wrong += d[(static_cast<size_t>(cta) * 128 + l) * 256 + col] != pd_bits(static_cast<float>(want));
      }
  }
  r.check(counted(wrong, checked, "the last tile's accumulator words of every CTA (a(row) b(row) x the sum of u v over K)"));
  r.check(waits_check(x, S));
  const double ghz = card_ghz(x), steps = static_cast<double>(q.tiles) * 64 * 4;
  std::vector<double> spc, cps, l2, hbm;
  const double a_bytes = static_cast<double>(S / cy) * q.tiles * 64 * 16384, b_bytes = static_cast<double>(S / cx) * q.tiles * 64 * 32768;
  for (const Sample& a : t) {
    spc.push_back(steps / (a.stamps[1] * ghz));
    cps.push_back(a.stamps[1] * ghz / steps);
    l2.push_back((a_bytes + b_bytes) / a.span_ns);
    hbm.push_back((a_bytes + (big ? b_bytes : 0)) / a.span_ns);
  }
  r.add("steps_per_cycle", "M128 N256 K16 steps a cycle an SM, to the issuer's end (the static row: 0.00778)", spc);
  r.add("cycles_per_step", "cycles a step an SM", cps);
  r.add("l2_bytes_per_ns", "the operands' bytes a nanosecond through the L2, every SM at once (each multicast stage counted once)", l2);
  r.add("hbm_bytes_per_ns", "the operands' bytes a nanosecond read from HBM (A's 512 MiB table, and B's where it is the 512 MiB one)", hbm);
  r.member("ctas", std::to_string(S));
  write_result(x, r);
}

}  // namespace probes
