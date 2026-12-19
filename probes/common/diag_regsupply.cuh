// probes/common/diag_regsupply.cuh -- GROUP 9, THE TS FED STEP AND THE SUPPLY BY PER-THREAD COPIES (docs/specs/probes/diagnostics.md#the-groups-sm_100a),
// sm_100a's alone. Same operands and values as `pd_fed` (A(r, k) = a(r) u(k), B(r, k) = b(r) v(k)): every accumulator word of the
// last tile exact.
// `pd_ts<DEPTH>`: THE TS FED STEP, M128 N256 K16 bf16, A from TENSOR MEMORY. Warp 0 issues (one lane elected once), warp 5's first
// lane loads A and B by tile-mode loads (K-64 stages: A 128 rows and B 256 rows of 128 bytes, the 128B swizzle, A from a warmed 32
// MiB table, B from the 16 MiB one), DEPTH stages in flight; the issuer moves a stage's A by 4 `tcgen05.cp.cta_group::1.128x256b`
// (one a K16 step, the step's own A descriptor) into a ring of A stages in tensor memory (32 columns a stage, at column 256), each
// K16 step TS behind its copy.
// `pd_cpa<DEPTH, WARPS, RESIDENT>`: THE SS FED STEP supplied by `cp.async.cg` (16 bytes a thread an instruction): A and B both
// streamed in K-64 stages (A 128 rows, B 256 rows, 128 bytes each) into the 128B swizzled layout (a 16-byte chunk c of row r at
// r x 128 + ((c xor r % 8) x 16)), 4 supply warps (1 to 4), DEPTH stages in flight; each thread commits its stage's copies as
// a `cp.async` group, waits the group DEPTH - 1 stages old, executes `fence.proxy.async.shared::cta` and arrives (one mbarrier a
// stage, a count of every supply thread): the stage is signalled only once its bytes are visible to the tensor pipe. RESIDENT:
// A hidden 256 (64 KiB, loaded by a tile-mode load before the span), only B by `cp.async.cg` from the 2 MiB table.
#pragma once
#include "diag_pair.cuh"

namespace probes {

//: tensor memory's A ring for TS
constexpr int kTsRing = 256;

template <int DEPTH>
__global__ void __launch_bounds__(192, 1) pd_ts(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, const uint8_t* atab,
                                                PdFed2Args q, uint32_t* dump, unsigned long long* st, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t full[DEPTH], empty[DEPTH], done;
  constexpr int a_stage = 16384, b_stage = 32768, slot = a_stage + b_stage, KS = 64;
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < DEPTH; ++i) {
      bar_init(smem_of(&full[i]), 1);
      bar_init(smem_of(&empty[i]), 1);
    }
    bar_init(smem_of(&done), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int stages = q.tiles * KS;
  const uint32_t slots = smem_of(dyn);
  const PdFedArgs pq{q.tiles, q.b_mask, q.b_spread, q.a_mask};
  if (threadIdx.x == 160) {
#pragma unroll 1
    for (int g = 0; g < stages; ++g) {
      const int sl = g % DEPTH, n = g / DEPTH, t = g / KS, kq = g % KS;
      if (n > 0) dwait(smem_of(&empty[sl]), (n - 1) & 1, err);
      const uint32_t bar = smem_of(&full[sl]), at = slots + sl * slot;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(slot) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(at + a_stage), "l"(&bmap), "r"(64 * kq), "r"(pd_fed_brow(pq, 256, blockIdx.x, t, gridDim.x)), "r"(bar) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(at), "l"(&amap), "r"(64 * kq), "r"(pd_fed_arow(pq, blockIdx.x, t, gridDim.x)), "r"(bar) : "memory");
    }
    stamp_ns(st, 0, s);
  } else if (w == 0) {
    const uint32_t d = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    constexpr uint32_t id = idesc_f16(128, 256);
#pragma unroll 1
    for (int g = 0; g < stages; ++g) {
      const int sl = g % DEPTH, n = g / DEPTH, kq = g % KS;
      dwait(smem_of(&full[sl]), n & 1, err);
      asm volatile("tcgen05.fence::after_thread_sync;");
      const uint32_t at = slots + sl * slot;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        asm volatile("{.reg .pred e; setp.ne.b32 e, %2, 0;\n@e tcgen05.cp.cta_group::1.128x256b [%0], %1;}"
                     ::"r"(d + kTsRing + 32 * sl + 8 * j), "l"(pd_sw128(at) + 2 * j), "r"(one) : "memory");
#pragma unroll
      for (int j = 0; j < 4; ++j)
        dmma_warp(d, d + kTsRing + 32 * sl + 8 * j, pd_sw128(at + a_stage) + 2 * j, id, (kq > 0 || j > 0) ? 1u : 0u, one);
      tc_commit_warp(smem_of(&empty[sl]), one);
    }
    tc_commit_warp(smem_of(&done), one);
    dwait(smem_of(&done), 0, err);
    if (lane == 0) stamp_ns(st, 1, s);
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 256, dump);
  tm_free(base);
#endif
}

using PdTsKernel = void (*)(const CUtensorMap, const CUtensorMap, const uint8_t*, PdFed2Args, uint32_t*, unsigned long long*, uint32_t*, Span*);

inline PdTsKernel pd_ts_of(int depth) { return depth == 2 ? pd_ts<2> : pd_ts<4>; }

//: A TS CASE: p = {depth, A from the 512 MiB table (1) or the warmed 32 MiB one (0)}
inline void pd_ts_case(Diag& x, const DiagCase& c) {
  const int depth = static_cast<int>(c.p[0]);
  const bool big = c.p[1] != 0;
  PdTables& tb = pd_tables();
  PdFed2Args q{};
  q.tiles = x.quick ? 2 : 8;
  q.b_mask = 2048 / 256 - 1;
  q.b_spread = 0;
  q.a_mask = big ? 511 : 31;
  uint16_t* atab = big ? tb.a_big : pd_a32();
  const CUtensorMap amap = pd_map(atab, 4096, big ? 65536 : 4096, 64, 128, true);
  const CUtensorMap bmap = pd_map(tb.b_l2, 4096, 2048, 64, 256, true);
  PdTsKernel k = pd_ts_of(depth);
  const int dynamic = std::max(kDiagOccupy, depth * 49152);
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
  const int S = x.d.sms;
  Result r;
  r.c = &c;
  std::vector<Sample> t = timed(x, S, [&] {
    k<<<S, 192, dynamic>>>(amap, bmap, reinterpret_cast<const uint8_t*>(atab), q, x.scratch, x.stamps, x.err, x.d.spans);
  }, kDiagRepeats, true);
  long long uv = 0;
  for (int kk = 0; kk < 4096; ++kk) uv += static_cast<long long>(pd_u(kk)) * pd_v(kk);
  std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * 256);
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  const PdFedArgs pq{q.tiles, q.b_mask, q.b_spread, q.a_mask};
  for (int cta = 0; cta < S; ++cta) {
    const uint32_t arow = pd_fed_arow(pq, cta, q.tiles - 1, S), brow = pd_fed_brow(pq, 256, cta, q.tiles - 1, S);
    for (int l = 0; l < 128; ++l)
      for (int col = 0; col < 256; ++col, ++checked) {
        const long long want = static_cast<long long>(pd_a_row(arow + l)) * pd_b_row(brow + col) * uv;
        wrong += d[(static_cast<size_t>(cta) * 128 + l) * 256 + col] != pd_bits(static_cast<float>(want));
      }
  }
  r.check(counted(wrong, checked, "the last tile's accumulator words (a(row) b(row) x the sum of u v over K)"));
  r.check(waits_check(x, S));
  const double ghz = card_ghz(x), steps = static_cast<double>(q.tiles) * 64 * 4;
  std::vector<double> spc, cps, bw;
  const double bytes = static_cast<double>(S) * q.tiles * 64 * (16384 + 32768);
  for (const Sample& a : t) {
    spc.push_back(steps / (a.stamps[1] * ghz));
    cps.push_back(a.stamps[1] * ghz / steps);
    bw.push_back(bytes / a.span_ns);
  }
  r.add("steps_per_cycle", "M128 N256 K16 TS steps a cycle an SM, to the issuer's end (the static row: 0.00778)", spc);
  r.add("cycles_per_step", "cycles a step an SM", cps);
  r.add("bytes_per_ns", "the operands' bytes a nanosecond, every SM at once", bw);
  r.member("supply_warp_instructions_a_step", "\"0 supply warps (A by tile-mode load; the issuer adds one tcgen05.cp a step)\"");
  write_result(x, r);
}

// ---- THE TWO-ACCUMULATOR TS STEP (the producer's third request, A2): `pd_ts2<BDEPTH>`
//: M128 N224 K16 bf16, two accumulators alternating by token tile (columns 0 to 223 and 224 to 447, tile t into accumulator t & 1), A by tile-mode load into a staging of TWO
//: 16 KiB K-64 stages in shared memory and by `tcgen05.cp` (a K16 step each) into a ring of two stages in tensor memory (64 columns at 448), B (224 rows x 128 bytes, 28 KiB
//: a stage) in a shared ring of BDEPTH stages. One barrier a stage index (`full[g % BDEPTH]`, both loads' bytes) and one (`empty[g % BDEPTH]`, the stage's last step's commit):
//: stage g's loads wait stage g - BDEPTH's commit for B and stage g - 2's for A's staging and ring slot. Warp 0 issues, warp 5's lane 0 loads
template <int BDEPTH>
__global__ void __maxnreg__(224)
    pd_ts2(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, PdFed2Args q, uint32_t* dump, unsigned long long* st, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t full[BDEPTH], empty[BDEPTH], done;
  constexpr int a_stage = 16384, b_stage = 28672, KS = 64, ring = 448;
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < BDEPTH; ++i) {
      bar_init(smem_of(&full[i]), 1);
      bar_init(smem_of(&empty[i]), 1);
    }
    bar_init(smem_of(&done), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int stages = q.tiles * KS;
  const uint32_t a_slots = smem_of(dyn), b_slots = a_slots + 2 * a_stage;
  const PdFedArgs pq{q.tiles, q.b_mask, q.b_spread, q.a_mask};
  if (threadIdx.x == 160) {
#pragma unroll 1
    for (int g = 0; g < stages; ++g) {
      const int sl = g % BDEPTH, t = g / KS, kq = g % KS;
      if (g >= BDEPTH) dwait(smem_of(&empty[sl]), (g / BDEPTH - 1) & 1, err);
      if (g >= 2) dwait(smem_of(&empty[(g - 2) % BDEPTH]), ((g - 2) / BDEPTH) & 1, err);
      const uint32_t bar = smem_of(&full[sl]);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(a_stage + b_stage) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(b_slots + sl * b_stage), "l"(&bmap), "r"(64 * kq), "r"(pd_fed_brow(pq, 224, blockIdx.x, t, gridDim.x)), "r"(bar) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(a_slots + (g & 1) * a_stage), "l"(&amap), "r"(64 * kq), "r"(pd_fed_arow(pq, blockIdx.x, t, gridDim.x)), "r"(bar) : "memory");
    }
    stamp_ns(st, 0, s);
  } else if (w == 0) {
    const uint32_t d = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    constexpr uint32_t id = idesc_f16(128, 224);
#pragma unroll 1
    for (int g = 0; g < stages; ++g) {
      const int sl = g % BDEPTH, kq = g % KS, t = g / KS;
      dwait(smem_of(&full[sl]), (g / BDEPTH) & 1, err);
      asm volatile("tcgen05.fence::after_thread_sync;");
      const uint32_t at = a_slots + (g & 1) * a_stage, bt = b_slots + sl * b_stage;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        asm volatile("{.reg .pred e; setp.ne.b32 e, %2, 0;\n@e tcgen05.cp.cta_group::1.128x256b [%0], %1;}"
                     ::"r"(d + ring + 32 * (g & 1) + 8 * j), "l"(pd_sw128(at) + 2 * j), "r"(one) : "memory");
#pragma unroll
      for (int j = 0; j < 4; ++j)
        dmma_warp(d + 224 * (t & 1), d + ring + 32 * (g & 1) + 8 * j, pd_sw128(bt) + 2 * j, id, (kq > 0 || j > 0) ? 1u : 0u, one);
      tc_commit_warp(smem_of(&empty[sl]), one);
    }
    tc_commit_warp(smem_of(&done), one);
    dwait(smem_of(&done), 0, err);
    if (lane == 0) stamp_ns(st, 1, s);
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 448, dump);
  tm_free(base);
#endif
}

using PdTs2Kernel = void (*)(const CUtensorMap, const CUtensorMap, PdFed2Args, uint32_t*, unsigned long long*, uint32_t*, Span*);

inline PdTs2Kernel pd_ts2_of(int depth) { return depth == 4 ? pd_ts2<4> : pd_ts2<6>; }

//: the wrong words of one CTA's accumulators `d` (128 lanes x 448 columns): accumulator a holds the last tile t with t & 1 == a (the tiles even: tiles - 2 + a), a(row) b(row) x the sum of u v
inline long long pd_ts2_wrong(const uint32_t* d, const PdFedArgs& pq, int cta, int ctas, long long uv, long long& checked) {
  long long wrong = 0;
  for (int acc = 0; acc < 2; ++acc) {
    const int tile = pq.tiles - 2 + acc;
    const uint32_t arow = pd_fed_arow(pq, cta, tile, ctas), brow = pd_fed_brow(pq, 224, cta, tile, ctas);
    for (int l = 0; l < 128; ++l)
      for (int col = 0; col < 224; ++col, ++checked) {
        const long long want = static_cast<long long>(pd_a_row(arow + l)) * pd_b_row(brow + col) * uv;
        wrong += d[static_cast<size_t>(l) * 448 + 224 * acc + col] != pd_bits(static_cast<float>(want));
      }
  }
  return wrong;
}

//: A TWO-ACCUMULATOR TS CASE: p = {B ring depth}
inline void pd_ts2_case(Diag& x, const DiagCase& c) {
  const int depth = static_cast<int>(c.p[0]);
  PdTables& tb = pd_tables();
  PdFed2Args q{};
  q.tiles = x.quick ? 2 : 8;
  q.b_mask = 2048 / 256 - 1;
  q.b_spread = 0;
  q.a_mask = 31;
  uint16_t* atab = pd_a32();
  const CUtensorMap amap = pd_map(atab, 4096, 4096, 64, 128, true);
  const CUtensorMap bmap = pd_map(tb.b_l2, 4096, 2048, 64, 224, true);
  PdTs2Kernel k = pd_ts2_of(depth);
  const int dynamic = 2 * 16384 + depth * 28672;
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
  const int S = x.d.sms;
  Result r;
  r.c = &c;
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, 192, dynamic>>>(amap, bmap, q, x.scratch, x.stamps, x.err, x.d.spans); }, kDiagRepeats, true);
  long long uv = 0;
  for (int kk = 0; kk < 4096; ++kk) uv += static_cast<long long>(pd_u(kk)) * pd_v(kk);
  std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * 448);
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  const PdFedArgs pq{q.tiles, q.b_mask, q.b_spread, q.a_mask};
  for (int cta = 0; cta < S; ++cta) wrong += pd_ts2_wrong(&d[static_cast<size_t>(cta) * 128 * 448], pq, cta, S, uv, checked);
  r.check(counted(wrong, checked, "both accumulators' words (each its last tile: a(row) b(row) x the sum of u v over K)"));
  r.check(waits_check(x, S));
  const double ghz = card_ghz(x), steps = static_cast<double>(q.tiles) * 64 * 4;
  std::vector<double> spc, cps, bw;
  const double bytes = static_cast<double>(S) * q.tiles * 64 * (16384 + 28672);
  for (const Sample& a : t) {
    spc.push_back(steps / (a.stamps[1] * ghz));
    cps.push_back(a.stamps[1] * ghz / steps);
    bw.push_back(bytes / a.span_ns);
  }
  r.add("steps_per_cycle", "M128 N224 K16 TS steps a cycle an SM, to the issuer's end (against the N224 static rate)", spc);
  r.add("cycles_per_step", "cycles a step an SM", cps);
  r.add("bytes_per_ns", "the operands' bytes a nanosecond, every SM at once", bw);
  r.member("supply_warp_instructions_a_step", "\"0 supply warps (A and B by tile-mode load; the issuer adds one tcgen05.cp a step)\"");
  write_result(x, r);
}

// ---- the supply by per-thread copies

template <int DEPTH, int WARPS, bool RESIDENT>
__global__ void __launch_bounds__(32 * (WARPS + 1), 1)
    pd_cpa(const __grid_constant__ CUtensorMap amap, const uint8_t* atab, const uint8_t* btab, PdFed2Args q, uint32_t* dump, unsigned long long* st,
           uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t full[DEPTH], empty[DEPTH], a_bar, done;
  constexpr int NT = 32 * WARPS, a_stage = RESIDENT ? 0 : 16384, slot = a_stage + 32768, resident = RESIDENT ? 65536 : 0, KS = RESIDENT ? 4 : 64;
  constexpr uint32_t brow_bytes = RESIDENT ? 512 : 8192;
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < DEPTH; ++i) {
      bar_init(smem_of(&full[i]), NT);
      bar_init(smem_of(&empty[i]), 1);
    }
    bar_init(smem_of(&a_bar), 1);
    bar_init(smem_of(&done), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (RESIDENT && threadIdx.x == 32) {
    const uint32_t bar = smem_of(&a_bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(resident) : "memory");
#pragma unroll 1
    for (int c = 0; c < 4; ++c)
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(smem_of(dyn + c * 16384)), "l"(&amap), "r"(c * 64), "r"(0), "r"(bar) : "memory");
  }
  if (RESIDENT) dwait(smem_of(&a_bar), 0, err);
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int stages = q.tiles * KS;
  const uint32_t slots = smem_of(dyn + resident);
  const PdFedArgs pq{q.tiles, q.b_mask, q.b_spread, q.a_mask};
  if (w >= 1) {
    const int ti = threadIdx.x - 32;
#pragma unroll 1
    for (int g = 0; g < stages + DEPTH - 1; ++g) {
      if (g < stages) {
        const int sl = g % DEPTH, n = g / DEPTH, t = g / KS, kq = g % KS;
        if (n > 0) dwait(smem_of(&empty[sl]), (n - 1) & 1, err);
        const uint32_t at = slots + sl * slot;
        if constexpr (!RESIDENT) {
          const uint8_t* src = atab + static_cast<size_t>(pd_fed_arow(pq, blockIdx.x, t, gridDim.x)) * 8192 + kq * 128;
#pragma unroll
          for (int i = ti; i < 1024; i += NT) {
            const int row = i / 8, c = i % 8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(at + row * 128 + ((c ^ (row % 8)) * 16)),
                         "l"(src + static_cast<size_t>(row) * 8192 + c * 16) : "memory");
          }
        }
        const uint8_t* bsrc = btab + static_cast<size_t>(pd_fed_brow(pq, 256, blockIdx.x, t, gridDim.x)) * brow_bytes + kq * 128;
#pragma unroll
        for (int i = ti; i < 2048; i += NT) {
          const int row = i / 8, c = i % 8;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(at + a_stage + row * 128 + ((c ^ (row % 8)) * 16)),
                       "l"(bsrc + static_cast<size_t>(row) * brow_bytes + c * 16) : "memory");
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group %0;" ::"n"(DEPTH - 1) : "memory");
      const int ready = g - (DEPTH - 1);
      if (ready >= 0) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        bar_arrive(smem_of(&full[ready % DEPTH]));
      }
    }
  } else {
    const uint32_t d = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    constexpr uint32_t id = idesc_f16(128, 256);
#pragma unroll 1
    for (int g = 0; g < stages; ++g) {
      const int sl = g % DEPTH, n = g / DEPTH, kq = g % KS;
      dwait(smem_of(&full[sl]), n & 1, err);
      asm volatile("tcgen05.fence::after_thread_sync;");
      const uint32_t at = slots + sl * slot;
      const uint64_t ad = RESIDENT ? pd_sw128(smem_of(dyn + kq * 16384)) : pd_sw128(at), bd = pd_sw128(at + a_stage);
#pragma unroll
      for (int j = 0; j < 4; ++j) dmma_warp_ss(d, ad + 2 * j, bd + 2 * j, id, (kq > 0 || j > 0) ? 1u : 0u, one);
      tc_commit_warp(smem_of(&empty[sl]), one);
    }
    tc_commit_warp(smem_of(&done), one);
    dwait(smem_of(&done), 0, err);
    if (lane == 0) stamp_ns(st, 1, s);
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 256, dump);
  tm_free(base);
#endif
}

using PdCpaKernel = void (*)(const CUtensorMap, const uint8_t*, const uint8_t*, PdFed2Args, uint32_t*, unsigned long long*, uint32_t*, Span*);

inline PdCpaKernel pd_cpa_of(bool resident, int depth) {
  if (resident) return depth == 2 ? pd_cpa<2, 4, true> : pd_cpa<3, 4, true>;
  return depth == 2 ? pd_cpa<2, 4, false> : depth == 3 ? pd_cpa<3, 4, false> : pd_cpa<4, 4, false>;
}

//: A CP.ASYNC CASE: p = {resident, warps, depth}
inline void pd_cpa_case(Diag& x, const DiagCase& c) {
  const bool resident = c.p[0] != 0;
  const int warps = resident ? 4 : static_cast<int>(c.p[1]), depth = static_cast<int>(c.p[2]);
  PdTables& tb = pd_tables();
  const int K = resident ? 256 : 4096;
  PdFed2Args q{};
  q.tiles = x.quick ? 2 : resident ? 1024 : 8;
  q.b_mask = static_cast<uint32_t>((resident ? 4096 : 2048) / 256 - 1);
  q.b_spread = 0;
  q.a_mask = resident ? 0 : 31;
  const CUtensorMap amap = pd_map(resident ? tb.a_res : pd_a32(), resident ? 256 : 4096, resident ? 128 : 4096, 64, 128, true);
  const uint8_t* atab = reinterpret_cast<const uint8_t*>(pd_a32());
  const uint8_t* btab = reinterpret_cast<const uint8_t*>(resident ? tb.b_res : tb.b_l2);
  PdCpaKernel k = pd_cpa_of(resident, depth);
  const int dynamic = std::max(kDiagOccupy, (resident ? 65536 : 0) + depth * ((resident ? 0 : 16384) + 32768));
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
  const int S = x.d.sms;
  Result r;
  r.c = &c;
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, 32 * (warps + 1), dynamic>>>(amap, atab, btab, q, x.scratch, x.stamps, x.err, x.d.spans); },
                                kDiagRepeats, true);
  long long uv = 0;
  for (int kk = 0; kk < K; ++kk) uv += static_cast<long long>(pd_u(kk)) * pd_v(kk);
  std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * 256);
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  const PdFedArgs pq{q.tiles, q.b_mask, q.b_spread, q.a_mask};
  for (int cta = 0; cta < S; ++cta) {
    const uint32_t arow = resident ? 0 : pd_fed_arow(pq, cta, q.tiles - 1, S), brow = pd_fed_brow(pq, 256, cta, q.tiles - 1, S);
    for (int l = 0; l < 128; ++l)
      for (int col = 0; col < 256; ++col, ++checked) {
        const long long want = static_cast<long long>(pd_a_row(arow + l)) * pd_b_row(brow + col) * uv;
        wrong += d[(static_cast<size_t>(cta) * 128 + l) * 256 + col] != pd_bits(static_cast<float>(want));
      }
  }
  r.check(counted(wrong, checked, "the last tile's accumulator words (a(row) b(row) x the sum of u v over K)"));
  r.check(waits_check(x, S));
  const double ghz = card_ghz(x), steps = static_cast<double>(q.tiles) * (K / 64) * 4;
  std::vector<double> spc, cps, bw;
  const double bytes = static_cast<double>(S) * q.tiles * (K / 64) * ((resident ? 0 : 16384) + 32768);
  for (const Sample& a : t) {
    spc.push_back(steps / (a.stamps[1] * ghz));
    cps.push_back(a.stamps[1] * ghz / steps);
    bw.push_back(bytes / a.span_ns);
  }
  r.add("steps_per_cycle", "M128 N256 K16 steps a cycle an SM, to the issuer's end (the static row: 0.00778)", spc);
  r.add("cycles_per_step", "cycles a step an SM", cps);
  r.add("bytes_per_ns", "the operands' bytes a nanosecond, every SM at once", bw);
  r.member("supply_warp_instructions_a_step",
           std::string("\"") + std::to_string(resident ? 12 : 24) + " cp.async (a stage's " + (resident ? "2,048" : "3,072") +
               " chunks of 16 bytes over 32 lanes, 4 steps) + " + std::to_string(warps) + " warps x 4 (commit, wait, fence, arrival) over 4 steps, beside the addressing (the listing's)\"");
  write_result(x, r);
}

}  // namespace probes
