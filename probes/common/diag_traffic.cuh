// probes/common/diag_traffic.cuh -- GROUP 9, THE WHOLE KERNEL'S TRAFFIC AT ONCE (the producer's third request, item B; docs/specs/probes/diagnostics.md#the-groups-sm_100a), sm_100a's alone.
// `pd_traffic<BD, SW, FORM>`: THE ONE-BLOCK FORM of `pd_ts2` (A2: M128 N224 TS steps, A by tile-mode load and `tcgen05.cp` into a ring of two stages, B in a shared ring of BD stages; here every tile
// into the first accumulator, columns 0 to 223) beside SW SOLVER WARPS (warps 1 to SW, a lane quarter a warp `w % 4`; on 8 warps two a quarter, each its quarter's rows whole) running
// `g9.sweep.three.n32` (x32 loads, max, add and fma a logit) over the OTHER accumulator's columns (224 to 447, a static tile of `pd_logit`s) and issuing `g9.store.direct` stores (a unit: 16
// `st.global.v4.u32` a warp, 512 contiguous bytes each 1 KiB apart, 8 KiB, words index xor the launch's salt) at a RATE (`unit_ns` the nanoseconds between units of an SM: each warp's unit k due at
// the span's start + (k SW + w - 1) unit_ns), until the form ends (FORM) or `window_ns` pass (no form). FORM 0 SW 0 is nothing; the cases run the form alone (SW 0), the solvers and stores alone
// and all together, each its own group of launches, so each rate is read against its value alone.
// THE CHECKS: the accumulator the form fills (columns 0 to 223, its last tile), every solver thread's checksum of its row's max, sum and scaled sum x its sweeps, every stored word of the
// units each warp wrote (`pd_traffic_stores_wrong`).
#pragma once
#include "diag_regsupply.cuh"

namespace probes {

constexpr int kTrafficThreads = 320, kTrafficLoader = 288;

template <int BD, int SW, int FORM>
__global__ void __maxnreg__(200) pd_traffic(const __grid_constant__ CUtensorMap amap, const __grid_constant__ CUtensorMap bmap, PdFed2Args q, uint32_t* dst, int units_cap, uint32_t salt,
                                            float unit_ns, unsigned long long window_ns, uint32_t* chk, uint32_t* counts, uint32_t* dump, unsigned long long* st, uint32_t* err,
                                            Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t full[BD], empty[BD], done;
  __shared__ volatile int flag;
  __shared__ int solved;
  constexpr int a_stage = 16384, b_stage = 28672, KS = 64, ring = 448;
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < BD; ++i) {
      bar_init(smem_of(&full[i]), 1);
      bar_init(smem_of(&empty[i]), 1);
    }
    bar_init(smem_of(&done), 1);
    flag = 0;
    solved = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 224, 224, [](uint32_t lane, int col) { return pd_logit_bits(static_cast<int>(lane), col); });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int stages = q.tiles * KS;
  const uint32_t a_slots = smem_of(dyn), b_slots = a_slots + 2 * a_stage;
  const PdFedArgs pq{q.tiles, q.b_mask, q.b_spread, q.a_mask};
  if (FORM && threadIdx.x == kTrafficLoader) {
#pragma unroll 1
    for (int g = 0; g < stages; ++g) {
      const int sl = g % BD, t = g / KS, kq = g % KS;
      if (g >= BD) dwait(smem_of(&empty[sl]), (g / BD - 1) & 1, err);
      if (g >= 2) dwait(smem_of(&empty[(g - 2) % BD]), ((g - 2) / BD) & 1, err);
      const uint32_t bar = smem_of(&full[sl]);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(a_stage + b_stage) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(b_slots + sl * b_stage), "l"(&bmap), "r"(64 * kq), "r"(pd_fed_brow(pq, 224, blockIdx.x, t, gridDim.x)), "r"(bar) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(a_slots + (g & 1) * a_stage), "l"(&amap), "r"(64 * kq), "r"(pd_fed_arow(pq, blockIdx.x, t, gridDim.x)), "r"(bar) : "memory");
    }
    stamp_ns(st, 0, s);
  } else if (FORM && w == 0) {
    const uint32_t d = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    constexpr uint32_t id = idesc_f16(128, 224);
#pragma unroll 1
    for (int g = 0; g < stages; ++g) {
      const int sl = g % BD, kq = g % KS;
      dwait(smem_of(&full[sl]), (g / BD) & 1, err);
      asm volatile("tcgen05.fence::after_thread_sync;");
      const uint32_t at = a_slots + (g & 1) * a_stage, bt = b_slots + sl * b_stage;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        asm volatile("{.reg .pred e; setp.ne.b32 e, %2, 0;\n@e tcgen05.cp.cta_group::1.128x256b [%0], %1;}"
                     ::"r"(d + ring + 32 * (g & 1) + 8 * j), "l"(pd_sw128(at) + 2 * j), "r"(one) : "memory");
#pragma unroll
      for (int j = 0; j < 4; ++j) dmma_warp(d, d + ring + 32 * (g & 1) + 8 * j, pd_sw128(bt) + 2 * j, id, (kq > 0 || j > 0) ? 1u : 0u, one);
      tc_commit_warp(smem_of(&empty[sl]), one);
    }
    tc_commit_warp(smem_of(&done), one);
    dwait(smem_of(&done), 0, err);
    if (lane == 0) {
      stamp_ns(st, 1, s);
      flag = 1;
    }
  } else if (SW > 0 && w >= 1 && w <= SW) {
    const int qd = w % 4;
    const uint32_t at = base + ((32u * qd) << 16) + 224;
    constexpr int N = 32, chunks = 224 / N;
    const unsigned long long t0 = timer();
    uint32_t check = 0, sweeps = 0, unit_count = 0;
    uint32_t buf[2][N];
    pd_ld<kPd32x32b, N>(at, buf[0]);
    const uint64_t cw = static_cast<uint64_t>(blockIdx.x) * units_cap * 2048;
#pragma unroll 1
    while (FORM ? !flag : timer() - t0 < window_ns) {
      float m = __uint_as_float(0xFF800000u), sum = 0.0f, scaled = 0.0f;
#pragma unroll
      for (int c = 0; c < chunks; ++c) {
        wait_ld();
        pd_ld<kPd32x32b, N>(at + static_cast<uint32_t>(((c + 1) % chunks) * N), buf[(c + 1) & 1]);
#pragma unroll
        for (int j = 0; j < N; ++j) {
          const float v = __uint_as_float(buf[c & 1][j]);
          asm volatile("max.f32 %0, %0, %1;" : "+f"(m) : "f"(v));
          asm volatile("add.f32 %0, %0, %1;" : "+f"(sum) : "f"(v));
          asm volatile("fma.rn.f32 %0, %1, 0f3F000000, %0;" : "+f"(scaled) : "f"(v));
        }
      }
      check += __float_as_uint(m) + 3u * __float_as_uint(sum) + 5u * __float_as_uint(scaled);
      ++sweeps;
      //: the paced direct stores: this warp's unit k (global unit k SW + w - 1) once its time has come
      if (unit_ns > 0.0f) {
        const uint32_t u = unit_count * SW + (w - 1);
        const unsigned long long due = t0 + static_cast<unsigned long long>(static_cast<float>(u) * unit_ns);
        if (u < static_cast<uint32_t>(units_cap) && timer() >= due) {
          const uint64_t at_w = cw + static_cast<uint64_t>(u / 2) * 4096 + (u % 2) * 128 + lane * 4;
#pragma unroll
          for (int i = 0; i < 16; ++i) pd_st4(dst, at_w + i * 256, salt);
          ++unit_count;
        }
      }
    }
    wait_ld();
    chk[blockIdx.x * kTrafficThreads + threadIdx.x] = check;
    if (lane == 0) {
      counts[blockIdx.x * 16 + (w - 1)] = unit_count;
      counts[blockIdx.x * 16 + 8 + (w - 1)] = sweeps;
    }
    __syncwarp();
    if (lane == 0 && atomicAdd(&solved, 1) == SW - 1) stamp_ns(st, 2, s);
  }
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 448, dump);
  tm_free(base);
#endif
}

using PdTrafficKernel = void (*)(const CUtensorMap, const CUtensorMap, PdFed2Args, uint32_t*, int, uint32_t, float, unsigned long long, uint32_t*, uint32_t*, uint32_t*,
                                 unsigned long long*, uint32_t*, Span*);

inline PdTrafficKernel pd_traffic_of(int depth, int sw, int form) {
#define PD_TRAFFIC(D, W, F) if (depth == D && sw == W && form == F) return pd_traffic<D, W, F>;
  PD_TRAFFIC(4, 0, 1) PD_TRAFFIC(4, 4, 0) PD_TRAFFIC(4, 8, 0) PD_TRAFFIC(4, 4, 1) PD_TRAFFIC(4, 8, 1)
  PD_TRAFFIC(6, 0, 1) PD_TRAFFIC(6, 4, 0) PD_TRAFFIC(6, 8, 0) PD_TRAFFIC(6, 4, 1) PD_TRAFFIC(6, 8, 1)
#undef PD_TRAFFIC
  return nullptr;
}

//: the stored words' wrong count of a CTA's range (host code; `first_word` the range's index in the destination): warp w - 1 of `sw` wrote units k sw + w - 1 for k below `units[w - 1]`, each unit u the words index xor `salt` at its place
inline long long pd_traffic_stores_wrong(const uint32_t* region, uint64_t first_word, const uint32_t* units, int sw, uint32_t salt, int cap, long long& seen) {
  long long wrong = 0;
  for (int wi = 0; wi < sw; ++wi)
    for (uint32_t k = 0; k < units[wi]; ++k) {
      const uint32_t u = k * sw + wi;
      for (int i = 0; i < 16; ++i)
        for (int lane = 0; lane < 32; ++lane)
          for (int j = 0; j < 4; ++j, ++seen) {
            const uint64_t at = static_cast<uint64_t>(u / 2) * 4096 + (u % 2) * 128 + lane * 4 + i * 256 + j;
            wrong += region[at] != pd_word(first_word + at, salt);
          }
    }
  (void)cap;
  return wrong;
}

//: the solver thread's checksum of its row over `sweeps` sweeps of the columns 224 to 447 (host code): the row's max, sum and half sum, each one sweep's x its count
inline uint32_t pd_traffic_check_of(int row, uint32_t sweeps) {
  int m = -1000, sum = 0;
  for (int col = 224; col < 448; ++col) {
    const int v = pd_logit(row, col);
    m = std::max(m, v);
    sum += v;
  }
  uint32_t fb[3];
  const float fv[3] = {static_cast<float>(m), static_cast<float>(sum), 0.5f * static_cast<float>(sum)};
  for (int i = 0; i < 3; ++i) std::memcpy(&fb[i], &fv[i], 4);
  return sweeps * (fb[0] + 3u * fb[1] + 5u * fb[2]);
}

//: A TRAFFIC CASE: p = {B ring depth, solver warps, the stores' rate in bytes a nanosecond over the card}. Three groups of launches: the form alone, the solvers and stores alone, all three
inline void pd_traffic_case(Diag& x, const DiagCase& c) {
  const int depth = static_cast<int>(c.p[0]), sw = static_cast<int>(c.p[1]);
  const double rate = static_cast<double>(c.p[2]);
  PdTables& tb = pd_tables();
  const int S = x.d.sms;
  PdFed2Args q{};
  q.tiles = x.quick ? 2 : 16;
  q.b_mask = 2048 / 256 - 1;
  q.b_spread = 0;
  q.a_mask = 31;
  const CUtensorMap amap = pd_map(pd_a32(), 4096, 4096, 64, 128, true);
  const CUtensorMap bmap = pd_map(tb.b_l2, 4096, 2048, 64, 224, true);
  const int dynamic = 2 * 16384 + depth * 28672;
  const int units_cap = static_cast<int>(std::min<uint64_t>(1024, (kUnits * 16 / static_cast<uint64_t>(S)) / 8192)) & ~1;
  const float unit_ns = rate > 0 ? static_cast<float>(8192.0 * S / rate) : 0.0f;
  const unsigned long long window_ns = x.quick ? 20000 : 150000;
  uint32_t* chk = x.scratch + (size_t{1} << 23);
  uint32_t* counts = x.scratch + (size_t{1} << 23) + 65536;
  Result r;
  r.c = &c;
  long long wrong = 0, seen = 0, sweeps_wrong = 0, sweeps_seen = 0;
  uint32_t salt = 0x7F4A7C15u;
  const struct { const char* name; int sw, form; } groups[] = {{"form_alone.", 0, 1}, {"solvers_alone.", sw, 0}, {"together.", sw, 1}};
  const double ghz = card_ghz(x);
  for (const auto& g : groups) {
    PdTrafficKernel k = pd_traffic_of(depth, g.sw, g.form);
    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
    const float un = g.sw ? unit_ns : 0.0f;
    std::vector<Sample> t = timed(x, S, [&] {
      ++salt;
      k<<<S, kTrafficThreads, dynamic>>>(amap, bmap, q, reinterpret_cast<uint32_t*>(x.d.dst), units_cap, salt, un, window_ns, chk, counts, x.scratch, x.stamps, x.err, x.d.spans);
    }, kDiagRepeats, true);
    r.check(waits_check(x, S));
    const std::string pre = g.name;
    std::vector<uint32_t> cn(static_cast<size_t>(S) * 16);
    CK(cudaMemcpy(cn.data(), counts, cn.size() * 4, cudaMemcpyDeviceToHost));
    if (g.form) {
      long long uv = 0;
      for (int kk = 0; kk < 4096; ++kk) uv += static_cast<long long>(pd_u(kk)) * pd_v(kk);
      std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * 448);
      CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
      const PdFedArgs pq{q.tiles, q.b_mask, q.b_spread, q.a_mask};
      long long bad = 0, checked = 0;
      for (int cta = 0; cta < S; ++cta) {
        const uint32_t arow = pd_fed_arow(pq, cta, q.tiles - 1, S), brow = pd_fed_brow(pq, 224, cta, q.tiles - 1, S);
        for (int l = 0; l < 128; ++l)
          for (int col = 0; col < 224; ++col, ++checked) {
            const long long want = static_cast<long long>(pd_a_row(arow + l)) * pd_b_row(brow + col) * uv;
            bad += d[(static_cast<size_t>(cta) * 128 + l) * 448 + col] != pd_bits(static_cast<float>(want));
          }
      }
      wrong += bad;
      seen += checked;
      const double steps = static_cast<double>(q.tiles) * 64 * 4;
      std::vector<double> spc;
      for (const Sample& a : t) spc.push_back(steps / (a.stamps[1] * ghz));
      r.add(pre + "steps_per_cycle", "M128 N224 TS steps a cycle an SM, to the issuer's end", spc);
    }
    if (g.sw) {
      std::vector<uint32_t> sums(static_cast<size_t>(S) * kTrafficThreads);
      CK(cudaMemcpy(sums.data(), chk, sums.size() * 4, cudaMemcpyDeviceToHost));
      double sweeps_all = 0, units_all = 0;
      for (int cta = 0; cta < S; ++cta) {
        for (int wi = 0; wi < g.sw; ++wi) {
          const uint32_t sw_n = cn[static_cast<size_t>(cta) * 16 + 8 + wi];
          sweeps_all += sw_n;
          units_all += cn[static_cast<size_t>(cta) * 16 + wi];
          for (int lane = 0; lane < 32; ++lane, ++sweeps_seen) {
            const int th = 32 * (wi + 1) + lane, row = 32 * ((wi + 1) % 4) + lane;
            sweeps_wrong += sums[static_cast<size_t>(cta) * kTrafficThreads + th] != pd_traffic_check_of(row, sw_n) || sw_n == 0;
          }
        }
      }
      if (un > 0) {
        for (int cta = 0; cta < S; ++cta) {
          uint32_t most = 0;
          for (int wi = 0; wi < g.sw; ++wi) most = std::max(most, cn[static_cast<size_t>(cta) * 16 + wi]);
          const size_t words = std::min<size_t>(static_cast<size_t>(units_cap) * 2048, (static_cast<size_t>(most) * g.sw / 2 + 2) * 4096);
          std::vector<uint32_t> region(words);
          const uint64_t first = static_cast<uint64_t>(cta) * units_cap * 2048;
          CK(cudaMemcpy(region.data(), reinterpret_cast<uint32_t*>(x.d.dst) + first, words * 4, cudaMemcpyDeviceToHost));
          wrong += pd_traffic_stores_wrong(region.data(), first, &cn[static_cast<size_t>(cta) * 16], g.sw, salt, units_cap, seen);
        }
      }
      std::vector<double> lpc, bpn;
      for (const Sample& a : t) {
        const double ns = g.form ? a.stamps[1] : a.stamps[2];
        lpc.push_back(sweeps_all / S * 32.0 * 224 / (ns * ghz));
        bpn.push_back(units_all * 8192.0 / (ns));
      }
      r.add(pre + "sweep_logits_per_cycle_per_lane", "logits (a 224-column row of a lane) a cycle an SM swept by the solver warps (the last launch's sweeps over each launch's span to the form's end, or to the window's)", lpc);
      if (un > 0) r.add(pre + "store_bytes_per_ns_card", "direct-store bytes a nanosecond over the card (the last launch's units, every SM's, over each launch's span)", bpn);
    }
  }
  r.check(counted(wrong, seen, "the form's last tile's words (both groups that run it) and the stored words of every unit a warp wrote (index xor the launch's salt)"));
  r.check(counted(sweeps_wrong, sweeps_seen, "solver threads' checksums of their row's max, sum and half sum over the columns 224 to 447, x their sweeps (and every warp swept)"));
  r.member("form", "{\"n\": 224, \"b_depth\": " + std::to_string(depth) + ", \"a_ring_stages\": 2, \"accumulator_filled\": \"columns 0 to 223 (every tile)\", \"accumulator_swept\": \"columns 224 to 447\"}");
  r.member("solver_warps", std::to_string(sw));
  r.member("store_rate_bytes_per_ns_card", json_number(rate));
  r.member("unit_ns", json_number(unit_ns));
  write_result(x, r);
}

}  // namespace probes
