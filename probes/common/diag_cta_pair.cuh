// probes/common/diag_cta_pair.cuh -- GROUP 7, THE TILE PAIR'S PIPELINE AS A CTA PAIR (docs/specs/probes/diagnostics.md#the-groups-sm_100a),
// sm_100a's alone. `intra_cpair<TS, STAGED>`: `intra_pipe`'s tile pair with the two CTAs of a cluster of 2 stepping together
// (`cta_group::2`, the even CTA's warp 0 issuing every step): each CTA holds ITS OWN read block (two different read blocks against
// the same write tile: shared memory, `ss`, or its own tensor memory, `ts`) and stages HALF of the shared write tile.
//   GRAM GROUP: 16 `kind::i8` steps M256 N64 K32, 8 into each of two score tiles a CTA (its 128 rows), B each CTA's 32 write tokens
//   (32 rows x 32 bytes a step, 1 KiB: a stage's two levels are two bulk copies of 8 KiB a CTA, bytes 1).
//   VALUE GROUP: 4 bf16 steps M256 N80 K16 (the pair's N: 64 channels and 16 mass columns, a multiple of 16: N72 is not asked of the
//   hardware here), A each CTA's weight set in its own tensor memory, B each CTA's 40 rows: 32 channel rows of the values (a 32-row x
//   128-byte tile-mode box, swizzle 128B) and 8 rows of ones; D's columns 0 to 39 are CTA 0's rows (channels 0 to 31, then ones),
//   40 to 79 CTA 1's (channels 32 to 63, then ones).
// Each CTA's copier (warp 1's first lane) fills its own stage barriers from a warmed table of every pair's regions (STAGED, 2
// stages in flight); the odd CTA's relay (warp 2's first lane) waits its stage barriers and arrives on the even CTA's peer barriers
// (`mapa`); the issuer waits both CTAs' barriers before a group and times the waits on the peer's apart; each value group's commit
// is multicast to both CTAs' empty barriers. RESIDENT (the control): no copy, one stage written once, no peer wait.
#pragma once
#include "diag_pair.cuh"
#include "diag_pipe.cuh"
#include "tcgen05_pair.cuh"

namespace probes {

constexpr int kCpStage = 22528, kCpCoef = 16384, kCpVal = 4096, kCpOnes = 1024, kCpW0 = 128, kCpAcc = 160, kCpCols = 80;

template <bool TS, bool STAGED>
__global__ void __launch_bounds__(128, 1) intra_cpair(const __grid_constant__ CUtensorMap vmap, PipeArgs q, uint32_t* dump, unsigned long long* own,
                                                      unsigned long long* st, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t cfull[2], vfull[2], pc[2], pv[2], empty[2], vbar[2], done;
  uint32_t rank = 0;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  uint8_t* rbm = dyn;
  uint8_t* stages = dyn + 65536;
  for (int i = threadIdx.x; i < 65536 / 16; i += blockDim.x) {
    const int o = i * 16, in = o % 4096, h = (in % 2048) / 1024, line = (in % 1024) / 16, level = o / 32768, block = (o % 32768) / 2048;
    reinterpret_cast<uint4*>(rbm)[i] = *reinterpret_cast<const uint4*>(q.table + pipe_offset(blockIdx.x, level, 64 * h + line, block, 0));
  }
  for (int sl = 0; sl < 2; ++sl) {
    uint8_t* sg = stages + sl * kCpStage;
    for (int i = threadIdx.x; i < kCpOnes / 4; i += blockDim.x) reinterpret_cast<uint32_t*>(sg + kCpCoef + kCpVal)[i] = 0x3F803F80u;
    if (!STAGED) {
      for (int i = threadIdx.x; i < kCpCoef / 4; i += blockDim.x) reinterpret_cast<uint32_t*>(sg)[i] = 0x01010101u;
      for (int i = threadIdx.x; i < kCpVal / 4; i += blockDim.x)
        reinterpret_cast<uint32_t*>(sg + kCpCoef)[i] = bf16_pair(static_cast<float>(pipe_value(32 * static_cast<int>(rank) + (i * 4) / 128)));
    }
  }
  tc_tiles_done();
  tm_alloc2(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < 2; ++i) {
      bar_init(smem_of(&cfull[i]), 1);
      bar_init(smem_of(&vfull[i]), 1);
      bar_init(smem_of(&pc[i]), 1);
      bar_init(smem_of(&pv[i]), 1);
      bar_init(smem_of(&empty[i]), 1);
      bar_init(smem_of(&vbar[i]), 1);
    }
    bar_init(smem_of(&done), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
  const uint32_t base = base_s;
  tm_fill(base, 0, kPipeA, [&](uint32_t l, int c) -> uint32_t { return c >= kCpW0 && c < kCpW0 + 32 ? a_word(kF16, 0, l) : 0u; });
  tm_fill(base, kPipeA, 512 - kPipeA, [&](uint32_t l, int c) -> uint32_t {
    return TS ? pipe_a_word(q.table, blockIdx.x, true, static_cast<int>(l), c - kPipeA) : 0u;
  });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const uint32_t rba = smem_of(rbm), sga = smem_of(stages);
  const uint32_t region = q.source == 1 ? blockIdx.x / 2 : 0u;
  if (w == 1 && STAGED) {
    if (lane == 0) {
#pragma unroll 1
      for (int p = 0; p < q.pairs; ++p) {
        const int sl = p % 2, n = p / 2;
        if (n > 0) dwait(smem_of(&empty[sl]), (n - 1) & 1, err);
        const uint32_t sg = sga + sl * kCpStage, cbar = smem_of(&cfull[sl]), vb = smem_of(&vfull[sl]);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(cbar), "r"(kCpCoef) : "memory");
#pragma unroll
        for (int l = 0; l < 2; ++l)
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       ::"r"(sg + l * 8192), "l"(q.coef + region * 524288ull + ((2 * p + l) % 32) * 16384ull + 8192ull * rank), "n"(8192), "r"(cbar)
                       : "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(vb), "r"(kCpVal) : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     ::"r"(sg + kCpCoef), "l"(&vmap), "r"(32 * (p % 4)), "r"(region * 256 + 64 * (p % 4) + 32 * rank), "r"(vb) : "memory");
      }
      stamp_ns(st, 0, s);
    }
  } else if (w == 2 && STAGED && rank == 1) {
    if (lane == 0) {
#pragma unroll 1
      for (int p = 0; p < q.pairs; ++p) {
        const int sl = p % 2, n = p / 2;
        dwait(smem_of(&cfull[sl]), n & 1, err);
        arrive_remote(smem_of(&pc[sl]), 0);
        dwait(smem_of(&vfull[sl]), n & 1, err);
        arrive_remote(smem_of(&pv[sl]), 0);
      }
    }
  } else if (w == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    unsigned long long mine = 0, waited = 0;
    if (rank == 0) {
#pragma unroll 1
      for (int p = 0; p <= q.pairs; ++p) {
        if (p < q.pairs) {
          const int sl = STAGED ? p % 2 : 0;
          if (STAGED) {
            dwait(smem_of(&cfull[sl]), (p / 2) & 1, err);
            const unsigned long long w0 = clock64();
            dwait(smem_of(&pc[sl]), (p / 2) & 1, err);
            waited += clock64() - w0;
          }
          asm volatile("tcgen05.fence::after_thread_sync;");
          const unsigned long long c0 = clock64();
          const uint32_t sg = sga + sl * kCpStage;
#pragma unroll
          for (int k = 0; k < 16; ++k) {
            const uint32_t d = t + 64 * (k / 8), accumulate = (k % 8) != 0;
            if constexpr (TS) pair_step<kI8, true>(d, t + kPipeA + 8 * k, 0, tc_desc(sg + k * 1024), idesc_u8(256, 64), accumulate, one);
            else pair_step<kI8, false>(d, 0, pipe_a_desc(rba, true, k), tc_desc(sg + k * 1024), idesc_u8(256, 64), accumulate, one);
          }
          mine += clock64() - c0;
        }
        if (p >= 1) {
          const int pvv = p - 1, sl = STAGED ? pvv % 2 : 0;
          if (STAGED) {
            dwait(smem_of(&vfull[sl]), (pvv / 2) & 1, err);
            const unsigned long long w0 = clock64();
            dwait(smem_of(&pv[sl]), (pvv / 2) & 1, err);
            waited += clock64() - w0;
          }
          asm volatile("tcgen05.fence::after_thread_sync;");
          const unsigned long long c0 = clock64();
          const uint64_t bd = pd_sw128(sga + sl * kCpStage + kCpCoef);
#pragma unroll
          for (int j = 0; j < 4; ++j) pair_step<kF16, true>(t + kCpAcc, t + kCpW0 + 8 * j, 0, bd + 2 * j, idesc_f16(256, 80), 1, one);
          pair_commit_both(STAGED ? smem_of(&empty[sl]) : smem_of(&vbar[pvv & 1]), one);
          mine += clock64() - c0;
          if (!STAGED && pvv >= 1) dwait(smem_of(&vbar[(pvv - 1) & 1]), ((pvv - 1) >> 1) & 1, err);
        }
      }
      if (q.pairs > 0) pair_commit_both(smem_of(&done), one);
    }
    if (q.pairs > 0) dwait(smem_of(&done), 0, err);
    if (lane == 0) {
      own[blockIdx.x] = mine;
      own[gridDim.x + blockIdx.x * 32] = waited;
      stamp_ns(st, 1, s);
    }
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 512, dump);
  uint32_t* landed = dump + static_cast<size_t>(gridDim.x) * 128 * 512 + static_cast<size_t>(blockIdx.x) * ((65536 + kCpStage) / 4);
  const int last = STAGED && q.pairs > 0 ? (q.pairs - 1) % 2 : 0;
  for (int i = threadIdx.x; i < 65536 / 4; i += blockDim.x) landed[i] = reinterpret_cast<const uint32_t*>(rbm)[i];
  for (int i = threadIdx.x; i < kCpStage / 4; i += blockDim.x) landed[65536 / 4 + i] = reinterpret_cast<const uint32_t*>(stages + last * kCpStage)[i];
  tm_free2(base);
#endif
}

using CpairKernel = void (*)(const CUtensorMap, PipeArgs, uint32_t*, unsigned long long*, unsigned long long*, uint32_t*, Span*);

//: A CTA-PAIR PIPELINE CASE: p = {ts, staged}
inline void intra_cpair_case(Diag& x, const DiagCase& c) {
  const bool ts = c.p[0] != 0, staged = c.p[1] != 0;
  PipeArgs q{};
  q.pairs = x.quick ? 4 : 1024;
  q.source = 1;
  uint8_t *coef = nullptr, *values = nullptr;
  pipe_own_tables(x.d.sms, coef, values);
  q.coef = coef;
  q.table = reinterpret_cast<const uint8_t*>(x.d.src);
  const CUtensorMap vmap = head_map(values, static_cast<uint64_t>(x.d.sms) * 256, 32);
  CpairKernel k = ts ? (staged ? intra_cpair<true, true> : intra_cpair<true, false>) : (staged ? intra_cpair<false, true> : intra_cpair<false, false>);
  const int dynamic = std::max(kDiagOccupy, 65536 + 2 * kCpStage + 1024);
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
  cudaLaunchConfig_t config{};
  config.blockDim = dim3(128);
  config.dynamicSmemBytes = dynamic;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = 2;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  config.gridDim = dim3(x.d.sms / 2 * 2);
  int clusters = 0;
  CK(cudaOccupancyMaxActiveClusters(&clusters, k, &config));
  const int S = 2 * std::min(x.d.sms / 2, clusters);
  config.gridDim = dim3(S);
  unsigned long long* own = reinterpret_cast<unsigned long long*>(x.scratch + (size_t{14} << 20));
  Result r;
  r.c = &c;
  std::vector<Sample> t = timed(x, S, [&] { CK(cudaLaunchKernelEx(&config, k, vmap, q, x.scratch, own, x.stamps, x.err, x.d.spans)); }, kDiagRepeats, true);
  std::vector<uint8_t> tab(kCopyTable);
  CK(cudaMemcpy(tab.data(), x.d.src, kCopyTable, cudaMemcpyDeviceToHost));
  std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * 512);
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int l = 0; l < 128; ++l) {
      const uint32_t* row = &d[(static_cast<size_t>(cta) * 128 + l) * 512];
      for (int tl = 0; tl < 2; ++tl) {
        long long sum = 0;
        for (int b = 0; b < 16; ++b)
          for (int j = 0; j < 16; ++j) sum += tab[pipe_offset(cta, tl, l, b, j)];
        for (int col = 0; col < 64; ++col, ++checked) wrong += row[64 * tl + col] != static_cast<uint32_t>(sum);
      }
      for (int col = 0; col < kCpCols; ++col, ++checked) {
        const int b = col < 32 ? pipe_value(col) : col < 40 ? 1 : col < 72 ? pipe_value(col - 8) : 1;
        wrong += row[kCpAcc + col] != host_bits_of(static_cast<float>(q.pairs) * 64.0f * a_value(0, l) * b);
      }
      for (int col = 0; col < 32; ++col, ++checked) wrong += row[kCpW0 + col] != a_word(kF16, 0, l);
    }
  r.check(counted(wrong, checked, "words of both CTAs' score tiles (a level's digits of its own read block by B 1), accumulators (N80: 32 channels, 8 ones, 32 channels, 8 ones) and weights"));
  {
    const size_t per = static_cast<size_t>(65536 + kCpStage) / 4;
    std::vector<uint32_t> landed(static_cast<size_t>(S) * per);
    CK(cudaMemcpy(landed.data(), x.scratch + static_cast<size_t>(S) * 128 * 512, landed.size() * 4, cudaMemcpyDeviceToHost));
    long long bad = 0, seen = 0;
    for (int cta = 0; cta < S; ++cta) {
      const uint8_t* got = reinterpret_cast<const uint8_t*>(&landed[cta * per]);
      for (int o = 0; o < 65536; ++o, ++seen) {
        const int in = o % 4096, h = (in % 2048) / 1024, line = (in % 1024) / 16, j = o % 16;
        bad += got[o] != tab[pipe_offset(cta, o / 32768, 64 * h + line, (o % 32768) / 2048, j)];
      }
      for (int o = 0; o < kCpCoef; ++o, ++seen) bad += got[65536 + o] != 1;
      for (int o = 0; o < kCpVal; o += 2, ++seen) {
        const uint16_t v = static_cast<uint16_t>(got[65536 + kCpCoef + o] | got[65536 + kCpCoef + o + 1] << 8);
        bad += v != static_cast<uint16_t>(bf16_of(static_cast<float>(pipe_value(32 * (cta % 2) + o / 128))));
      }
    }
    r.check(counted(bad, seen, "landed bytes of each CTA's own read block and of its half of the last stage's copies"));
  }
  r.check(waits_check(x, S));
  std::vector<unsigned long long> o(static_cast<size_t>(S) * 33);
  CK(cudaMemcpy(o.data(), own, o.size() * 8, cudaMemcpyDeviceToHost));
  double issuer = 0, waited = 0;
  for (int cta = 0; cta < S; cta += 2) {
    issuer += static_cast<double>(o[cta]) / (S / 2);
    waited += static_cast<double>(o[S + cta * 32]) / (S / 2);
  }
  const double ghz = card_ghz(x);
  r.add("cycles_per_tile_pair", "cycles a tile pair of the CTA pair (two read blocks x one write tile; each SM one of them): the span over the tile pairs, the card's clock",
        span_cycles(x, t, q.pairs));
  std::vector<double> rate;
  for (double v : span_cycles(x, t, q.pairs)) rate.push_back(2.0 / v);
  r.add("sm_tile_pairs_per_cycle", "read-block x write-tile units a cycle the pair completes (2 over the cycles a tile pair), against `g7.pipe.*`'s one over its cycles", rate);
  r.member("issuer_cycles_per_tile_pair",
           "{\"mean\": " + json_number(issuer / q.pairs) + ", \"unit\": \"the even CTA's issuer counter cycles issuing a tile pair's steps (last launch)\"}");
  r.member("peer_wait_cycles_per_tile_pair",
           "{\"mean\": " + json_number(waited / q.pairs) + ", \"unit\": \"the issuer's cycles waiting on the odd CTA's stage barriers (the relay's arrivals), of the same\"}");
  if (staged)
    r.add("copy_cycles_per_tile_pair", "a copier's cycles a tile pair (its last copy issued over the tile pairs; the highest CTA's stamp)",
          cycles(x, t, q.pairs, [](const Sample& a) { return a.stamps[0]; }));
  (void)ghz;
  r.member("tile_pairs", std::to_string(q.pairs));
  write_result(x, r);
}

}  // namespace probes
