// probes/common/diag_rows16.cuh -- GROUP 9, A 16-WIDE ROW HELD IN REGISTERS (docs/specs/probes/diagnostics.md#the-groups-sm_100a), sm_100a's alone.
// `pd_rows16<EX2, CHAIN>`: 8 warps over a 128 x 256 f32 tile of tensor memory (the logits `pd_logit`), a thread its lane's row of
// SIXTEEN 16-COLUMN ROWS (warp w: lane quarter w % 4, the 8 rows of columns 128 (w / 4) to 128 (w / 4) + 127), a row ONE
// `tcgen05.ld.32x32b.x16` (the next row's load issued before this row is consumed, one wait a row), then the row's fixed work: the
// max of its 16 words (a dependent `max.f32` chain, which the assembler fuses into FMNMX3), an `fma` by 0 and 4 that makes the
// row's reduction value 4 (so the two special-function results are exact whatever the data: m x 0 + 4), one `rsqrt.approx.f32` (0.5)
// and one `rcp.approx.f32` (0.25), then 16 FFMA (v x 0.5 + 0.25: the row's quantized value) or, EX2, 16 `ex2.approx.f32` of the
// words (the softmax row: 2^v), each rounded to an integer (`cvt.rni.sat.s32.f32`) and its low byte packed, and ONE 16-byte
// `st.global.v4.u32` of the row's 16 bytes. CHAIN: warp 8 issues the M128 N256 K16 SS chain into the other 256 columns (as
// `pd_sweep`'s) until the 8 warps end. The 256 rows of every tile (128 lanes x 16 rows) are written to the same place each sweep, so
// the last sweep's bytes are held; the chain's accumulator held to 16 x its steps x A's lane value.
#pragma once
#include "diag_regsupply.cuh"

namespace probes {

//: WARPS 8 (two a lane quarter, 8 rows of 16 columns a warp) or 4 (one a lane quarter, all 16 rows)
template <bool EX2, bool CHAIN, int WARPS>
__global__ void __launch_bounds__(CHAIN ? 32 * WARPS + 32 : 32 * WARPS, 1)
    pd_rows16(int tiles, int groups, uint4* out, uint32_t* steps_out, uint32_t* dump, unsigned long long* st, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint8_t a_tile[4096];
  __shared__ __align__(1024) uint8_t b_tile[8192];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bars[2];
  __shared__ int solved;
  if (CHAIN) pd_ab_tiles(a_tile, b_tile);
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bars[0]), 1);
    bar_init(smem_of(&bars[1]), 1);
    solved = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 512, [](uint32_t lane, int col) { return pd_logit_bits(static_cast<int>(lane), col); });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  constexpr int R = 64 / WARPS;
  if (w < WARPS) {
    const int qd = w % 4, half = w / 4, row = 32 * qd + lane;
    const uint32_t at = base + ((32u * qd) << 16) + 128u * half;
    uint32_t buf[2][16];
    pd_ld<kPd32x32b, 16>(at, buf[0]);
    uint4* o = out + (static_cast<size_t>(blockIdx.x) * 128 + row) * 16 + R * half;
#pragma unroll 1
    for (int t = 0; t < tiles; ++t) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        wait_ld();
        pd_ld<kPd32x32b, 16>(at + static_cast<uint32_t>(((r + 1) % R) * 16), buf[(r + 1) & 1]);
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = __uint_as_float(buf[r & 1][j]);
        float m = v[0];
#pragma unroll
        for (int j = 1; j < 16; ++j) asm volatile("max.f32 %0, %0, %1;" : "+f"(m) : "f"(v[j]));
        float four, rs, rc;
        asm volatile("fma.rn.f32 %0, %1, 0f00000000, 0f40800000;" : "=f"(four) : "f"(m));
        asm volatile("rsqrt.approx.f32 %0, %1;" : "=f"(rs) : "f"(four));
        asm volatile("rcp.approx.f32 %0, %1;" : "=f"(rc) : "f"(four));
        uint32_t b[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          float q;
          if constexpr (EX2) asm volatile("ex2.approx.f32 %0, %1;" : "=f"(q) : "f"(v[j]));
          else asm volatile("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q) : "f"(v[j]), "f"(rs), "f"(rc));
          int qi;
          asm volatile("cvt.rni.sat.s32.f32 %0, %1;" : "=r"(qi) : "f"(q));
          b[j] = static_cast<uint32_t>(qi) & 0xFFu;
        }
        uint4 packed;
        packed.x = b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24;
        packed.y = b[4] | b[5] << 8 | b[6] << 16 | b[7] << 24;
        packed.z = b[8] | b[9] << 8 | b[10] << 16 | b[11] << 24;
        packed.w = b[12] | b[13] << 8 | b[14] << 16 | b[15] << 24;
        asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(o + r), "r"(packed.x), "r"(packed.y), "r"(packed.z), "r"(packed.w)
                     : "memory");
      }
    }
    wait_ld();
    __syncwarp();
    if (lane == 0 && atomicAdd(&solved, 1) == WARPS - 1) stamp_ns(st, 0, s);
  } else if (CHAIN && w == WARPS) {
    const uint32_t d = __shfl_sync(0xFFFFFFFFu, base, 0) + 256u, one = elect_one();
    const uint64_t ad = tc_desc(smem_of(a_tile)), bd = tc_desc(smem_of(b_tile));
    constexpr uint32_t id = idesc_f16(128, 256);
    int g = 0;
#pragma unroll 1
    while (g < groups) {
#pragma unroll
      for (int k = 0; k < 8; ++k) dmma_warp_ss(d, ad, bd, id, (g > 0 || k > 0) ? 1u : 0u, one);
      tc_commit_warp(smem_of(&bars[g & 1]), one);
      if (g >= 1) dwait(smem_of(&bars[(g - 1) & 1]), ((g - 1) >> 1) & 1, err);
      ++g;
      if (*reinterpret_cast<volatile int*>(&solved) == WARPS) break;
    }
    dwait(smem_of(&bars[(g - 1) & 1]), ((g - 1) >> 1) & 1, err);
    if (lane == 0) {
      steps_out[blockIdx.x] = 8u * static_cast<uint32_t>(g);
      stamp_ns(st, 1, s);
    }
  }
  span_end(s);
  tm_sync();
  if (CHAIN) tm_dump(base, 256, 256, dump);
  tm_free(base);
#endif
}

using PdRowsKernel = void (*)(int, int, uint4*, uint32_t*, uint32_t*, unsigned long long*, uint32_t*, Span*);

inline PdRowsKernel pd_rows_of(bool ex2, bool chain, int warps) {
  if (warps == 4) {
    if (ex2) return chain ? pd_rows16<true, true, 4> : pd_rows16<true, false, 4>;
    return chain ? pd_rows16<false, true, 4> : pd_rows16<false, false, 4>;
  }
  if (ex2) return chain ? pd_rows16<true, true, 8> : pd_rows16<true, false, 8>;
  return chain ? pd_rows16<false, true, 8> : pd_rows16<false, false, 8>;
}

//: A ROWS CASE: p = {ex2, chain beside, warps (8 or 4)}
inline void pd_rows_case(Diag& x, const DiagCase& c) {
  const bool ex2 = c.p[0] != 0, chain = c.p[1] != 0;
  const int warps = static_cast<int>(c.p[2]);
  const int S = x.d.sms, tiles = x.quick ? 4 : 4096, groups = kPdChainCap;
  Result r;
  r.c = &c;
  PdRowsKernel k = pd_rows_of(ex2, chain, warps);
  occupy(k);
  uint32_t* steps = x.scratch + (size_t{1} << 23);
  //: the packed bytes' room (S x 128 x 256 bytes) lies inside the scratch (its 2^24 words end where the old place began)
  uint4* out = reinterpret_cast<uint4*>(x.scratch + (size_t{1} << 23) + (size_t{1} << 20));
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, chain ? 32 * warps + 32 : 32 * warps, kDiagOccupy>>>(tiles, groups, out, steps, x.scratch, x.stamps, x.err, x.d.spans); },
                                kDiagRepeats, true);
  std::vector<uint8_t> got(static_cast<size_t>(S) * 128 * 256);
  CK(cudaMemcpy(got.data(), out, got.size(), cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int row = 0; row < 128; ++row)
      for (int col = 0; col < 256; ++col, ++checked) {
        const int v = pd_logit(row, col);
        int want;
        if (ex2) want = v >= 0 ? (v < 8 ? 1 << v : 0) : 0;
        else want = static_cast<int>(std::lrint(0.5 * v + 0.25)) & 0xFF;
        const int have = got[(static_cast<size_t>(cta) * 128 + row) * 256 + col];
        const int diff = std::abs(have - (want & 0xFF));
        wrong += ex2 ? (diff > 1 && diff < 255) : diff != 0;
      }
  r.check(counted(wrong, checked, ex2 ? "packed bytes (low byte of rni(2^v), within 1)" : "packed bytes (the low byte of rni(v / 2 + 1 / 4)), each thread's last tile"));
  if (chain) {
    std::vector<uint32_t> took(S);
    CK(cudaMemcpy(took.data(), steps, S * 4, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * 256);
    CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
    long long bad = 0;
    for (int cta = 0; cta < S; ++cta)
      for (int l = 0; l < 128; ++l) {
        const uint32_t want = pd_bits(16.0f * static_cast<float>(took[cta]) * static_cast<float>(a_value(0, l)));
        for (int col = 0; col < 256; ++col) bad += d[(static_cast<size_t>(cta) * 128 + l) * 256 + col] != want;
      }
    r.check(counted(bad, static_cast<long long>(d.size()), "the chain's accumulator words (16 x its steps x A's lane value)"));
    double steps_mean = 0;
    for (uint32_t v : took) steps_mean += static_cast<double>(v) / S;
    std::vector<double> spc;
    for (const Sample& a : t) spc.push_back(steps_mean / (a.stamps[1] * card_ghz(x)));
    r.add("chain_steps_per_cycle", "the chain's M128 N256 K16 steps a cycle an SM, to its end", spc);
  }
  r.check(waits_check(x, S));
  const double ghz = card_ghz(x), rows = 128.0 * 16 * tiles;
  std::vector<double> rpc, cpt;
  for (const Sample& a : t) {
    rpc.push_back(rows / (a.stamps[0] * ghz));
    cpt.push_back(a.stamps[0] * ghz / tiles);
  }
  r.add("rows_per_cycle", "16-column rows a cycle an SM (128 lanes x 16 rows a tile, to the solver warps' last end)", rpc);
  r.add("cycles_per_tile", "cycles a 128 x 256 tile (the solver warps' sweep of it)", cpt);
  write_result(x, r);
}

}  // namespace probes
