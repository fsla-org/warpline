// probes/common/diag_cluster_mix.cuh -- GROUP 10's MIX, LAYOUT, GLOBAL-MEMORY AND GRID CASES (docs/specs/probes/diagnostics.md#the-groups-sm_100a):
// TENSOR STEPS AND REDUCTIONS AT PARTIAL RATES (`cx_case_mix`, the push kernel's `kCxMix` role: warp 0's steps M64 N72 K16 with A in tensor
// memory in groups of 32 every `step_period` cycles, warps 4-7's reductions of 256-byte rows from tensor memory a `red_period`, alone, together
// and with the push of case 1), THE IMAGE'S LAYOUT AS THE STEP TAKES IT (`cx_case_layout`: one M64 N72 K16 step with B MN-major, A one-hot, every
// B element tagged: the layout it reads, against the design's), THE ROUTE THROUGH GLOBAL MEMORY (`cx_glob`, no cluster, every SM) and THE GRID
// (`cx_case_grid`: whether clusters of 8 and of 16 launch, are resident at once, and on which SMs).
#pragma once
#include "diag_cluster_obs.cuh"
#include <algorithm>
#include <iterator>
#include "tcgen05_mn.cuh"

namespace probes {

inline float* cx_rows() {
  static float* p = nullptr;
  if (!p) CK(cudaMalloc(&p, 65536ull * 64 * 4));
  return p;
}
inline float* cx_mass() {
  static float* p = nullptr;
  if (!p) CK(cudaMalloc(&p, 65536ull * 4));
  return p;
}

//: a mix launch group's results held and returned: steps' cycles a step, reductions' cycles to issue and to perform a 128 bytes
struct CxMixOut {
  double step_cycles = std::nan(""), issue = std::nan(""), perform = std::nan(""), group_cycles = std::nan(""), rows_per_cycle = std::nan("");
};

inline CxMixOut cx_mix_group(Diag& x, Result& r, const std::string& pre, const CxShape& sh, const CxPlan& plan, CxArgs a, int ctas_limit_unused) {
  (void)ctas_limit_unused;
  CxRun run;
  a.obs_mask = (1u << sh.cluster) - 1;
  a.observe = 1;
  a.rows = a.red_rows ? cx_rows() : nullptr;
  a.mass = a.red_rows ? cx_mass() : nullptr;
  if (!cx_exec(x, r, sh, plan, a, kCxMix, sh.cluster > 8, run)) return {};
  r.check(waits_check(x, run.S));
  const size_t tm0 = static_cast<size_t>(run.S) * 2 * kCxImage / 4;
  long long wrong = 0, checked = 0;
  std::vector<uint32_t> slab(576);
  for (int i = 0; i < 576; ++i) slab[i] = 0x3F803F80u + ((i & 3) << 7) + (((i >> 2) & 3) << 23);
  double groups = 0, gcyc = 0, issue = 0, perform = 0, rows = 0;
  long long rows_total = 0;
  for (int cta = 0; cta < run.S; ++cta) {
    const uint32_t* o = run.out.data() + static_cast<size_t>(cta) * 16;
    groups += o[0];
    gcyc += o[1];
    for (int k = 0; k < 4; ++k) {
      rows += o[2 + k];
      rows_total += o[2 + k];
      issue += o[6 + k];
      perform += o[10 + k];
    }
    if (a.step_period < 0) continue;
    for (int n = 0; n < 72; ++n) {
      float sum = 0;
      for (int k = 0; k < 16; ++k) {
        const int byte = (n / 8) * 256 + (k / 8) * 128 + (n % 8) * 16 + (k % 8) * 2;
        const uint32_t word = slab[byte / 4];
        sum += cx_bf16_of(byte % 4 ? word >> 16 : word & 0xFFFF);
      }
      const float want = sum * 32 * o[0];
      for (int m = 0; m < 64; ++m, ++checked) {
        float got;
        const uint32_t g = run.land[tm0 + (static_cast<size_t>(cta) * 128 + lane_of_row(m, 64)) * 256 + n];   // an M64 row m is at lane (m / 16) 32 + m % 16
        std::memcpy(&got, &g, 4);
        wrong += got != want;
      }
    }
  }
  if (checked) r.check(counted(wrong, checked, "words of the steps' accumulator (32 steps a group, every group the CTA ran, the slab's sums)"));
  if (a.red_rows) {
    std::vector<float> got(65536ull * 64), mass(65536);
    CK(cudaMemcpy(got.data(), a.rows, got.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(mass.data(), a.mass, mass.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<double> chan(64, 0);
    double msum = 0;
    for (size_t i = 0; i < got.size(); ++i) chan[i % 64] += got[i];
    for (float m : mass) msum += m;
    long long bad = 0;
    for (int c = 0; c < 64; ++c) bad += chan[c] != static_cast<double>(c + 1) * static_cast<double>(rows_total);
    r.check(counted(bad, 64, "channels whose sum over every row is (c + 1) x the rows the drain warps reduced (the exact count)"));
    r.check(counted(msum != static_cast<double>(rows_total), 1, "mass sum over every row: the rows reduced"));
  }
  const double n = static_cast<double>(run.S);
  CxMixOut out;
  if (a.step_period >= 0 && groups > 0) {
    out.group_cycles = gcyc / groups;
    out.step_cycles = out.group_cycles / 32;
    r.add(pre + "step_cycles", "cycles a step: a group's issue to its commit's wait over its 32 steps, the mean over groups", std::vector<double>(run.t.size(), out.step_cycles));
    r.add(pre + "groups_per_cta", "commit groups of 32 steps a CTA ran in the window", std::vector<double>(run.t.size(), groups / n));
  }
  if (a.red_rows && rows > 0) {
    out.issue = issue / (rows * 2);
    out.perform = perform / (rows * 2);
    r.add(pre + "issue_cycles_per_128b", "cycles to issue a 128 useful bytes (a drain warp's work from a period's first load to its last reduction, over its rows)", std::vector<double>(run.t.size(), out.issue));
    r.add(pre + "perform_cycles_per_128b", "cycles to perform a 128 useful bytes (the same to the fence.acq_rel.gpu's return)", std::vector<double>(run.t.size(), out.perform));
    r.add(pre + "rows_per_cta", "rows (of 256 bytes) the drain warps reduced a CTA in the window", std::vector<double>(run.t.size(), rows / n));
  }
  return out;
}

//: p = {step percent (30, 50, 100), rows a period (32, 64, 128, 256, -1 flat), share (CTAs adding a row: 4, 32)}
inline void cx_case_mix(Diag& x, const DiagCase& c) {
  const int pct = static_cast<int>(c.p[0]), rows = static_cast<int>(c.p[1]), share = static_cast<int>(c.p[2]);
  Result r;
  r.c = &c;
  const int period = 12000, periods = x.quick ? 2 : 8;
  CxShape solo;
  solo.cluster = 1;
  solo.send_mask = 0;
  solo.recv_mask = 1;
  CxPlan p0;
  std::string why;
  cx_plan(solo, p0, why);
  CxArgs a = cx_args(solo, p0, 2, 0, 8);
  a.mix_cycles = period * periods;
  a.red_period = period;
  a.red_share = share;
  // the step's own rate: flat out
  a.step_period = 0;
  a.red_rows = 0;
  const CxMixOut flat = cx_mix_group(x, r, "steps_flat.", solo, p0, a, 0);
  const int gp = static_cast<int>(flat.group_cycles * 100 / pct);
  r.member("step_group_cycles_alone", json_number(flat.group_cycles));
  r.member("step_period_cycles", std::to_string(pct == 100 ? 0 : gp));
  a.step_period = pct == 100 ? 0 : gp;
  a.red_rows = 0;
  cx_mix_group(x, r, "steps_alone.", solo, p0, a, 0);
  a.step_period = -1;
  a.red_rows = rows;
  cx_mix_group(x, r, "reductions_alone.", solo, p0, a, 0);
  a.step_period = pct == 100 ? 0 : gp;
  cx_mix_group(x, r, "both.", solo, p0, a, 0);
  // with the push of case 1 (r64, ordered, 4 warps on warps 8-11): clusters 8 and 16, each store form
  for (int C : {8, 16})
    for (int form : {kCxPlain, kCxAsync}) {
      CxShape sh = cx_all_to_all(C, 64, 1, form, 0);
      CxPlan pl;
      if (!cx_plan(sh, pl, why)) {
        r.check(counted(1, 1, "the push tiles: " + why));
        continue;
      }
      CxArgs b = cx_args(sh, pl, x.quick ? 4 : 64, 4, 8);
      b.mix_cycles = a.mix_cycles;
      b.red_period = period;
      b.red_share = share;
      b.step_period = a.step_period;
      b.red_rows = rows;
      cx_mix_group(x, r, std::string("both_with_push.c") + std::to_string(C) + (form == kCxAsync ? ".async." : ".plain."), sh, pl, b, 0);
    }
  r.member("window_cycles", std::to_string(a.mix_cycles));
  write_result(x, r);
}

//: THE IMAGE'S LAYOUT as the step reads B MN-major: one M64 N72 K16 step, A one-hot (row m takes K = m % 16), B 2,304 bytes of tagged bf16 elements; out the
//: accumulator's columns [0, 72) of every lane
__global__ void __launch_bounds__(kThreads, 1) cx_layout(int tag_hi, uint32_t* out, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ __align__(1024) uint16_t slab[1152];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bar;
  for (int i = threadIdx.x; i < 1152; i += kThreads) slab[i] = static_cast<uint16_t>(bf16_of(1.0f + static_cast<float>(tag_hi ? i / 128 : i % 128)));
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 72, [](uint32_t, int) { return 0u; });
  tm_fill(base, kTcA, 8, [](uint32_t lane, int col) { const int k = static_cast<int>(lane) % 16, j = col - kTcA; return j == k / 2 ? (k & 1 ? 0x3F800000u : 0x3F80u) : 0u; });
  tm_sync();
  span_begin(s);
  if (threadIdx.x / 32 == 0) {
    const uint32_t one = elect_one();
    dmma_warp(base, base + kTcA, tc_desc(smem_of(slab)), tc_mn_idesc(64, 72), 0u, one);
    tc_commit_warp(smem_of(&bar), one);
  }
  if (threadIdx.x == 0) dwait(smem_of(&bar), 0, err);
  span_end(s);
  tm_sync();
  tm_dump(base, 0, 72, out);
  tm_free(base);
#endif
}

//: the layout the step reads B with (one CTA): each element's tag read back through A's one-hot rows, against the design's (a chunk of 8
//: channels is 16 leaves x 16 bytes: element (leaf k, channel n) at byte 256 (n / 8) + 16 k + 2 (n % 8))
inline void cx_case_layout(Diag& x, const DiagCase& c) {
  Result r;
  r.c = &c;
  uint32_t got[2][128 * 72];
  for (int hi : {0, 1}) {
    timed(x, 1, [&] { cx_layout<<<1, kThreads, 0>>>(hi, x.scratch, x.err, x.d.spans); }, 1, true);
    CK(cudaMemcpy(got[hi], x.scratch, sizeof got[hi], cudaMemcpyDeviceToHost));
  }
  long long wrong = 0, checked = 0;
  std::string learned;
  for (int k = 0; k < 16; ++k)
    for (int n = 0; n < 72; ++n, ++checked) {
      float lo, hi;
      std::memcpy(&lo, &got[0][k * 72 + n], 4);
      std::memcpy(&hi, &got[1][k * 72 + n], 4);
      const int e = static_cast<int>(lo - 1.0f) + 128 * static_cast<int>(hi - 1.0f), design = (n / 8) * 128 + k * 8 + n % 8;
      wrong += e != design;
      if (e != design && learned.size() < 600) learned += "{\"k\": " + std::to_string(k) + ", \"n\": " + std::to_string(n) + ", \"byte\": " + std::to_string(2 * e) + "}, ";
    }
  Result& rr = r;
  rr.check(counted(wrong, checked, "(leaf, channel) elements the step read from the design's byte (256 (n / 8) + 16 k + 2 (n % 8))"));
  rr.check(waits_check(x, 1));
  rr.member("elements_not_at_the_design_byte", "[" + (learned.empty() ? learned : learned.substr(0, learned.size() - 2)) + "]");
  write_result(x, rr);
}

//: THE ROUTE THROUGH GLOBAL MEMORY: no cluster; each CTA (an SM) stores its 73,728-byte image as 16 pieces of 4,608 bytes into its slice of the region
//: (FORM 0: `cp.async.bulk.global.shared::cta` from the staged image; 1: `st.global.v4.b32` from registers) every trip, publishes it (a release
//: add on its counter) and loads the 8 pieces of 9,216 bytes the 8 next CTAs hold for it (`cp.async.bulk.shared::cta.global`); out: its store
//: phases' and load phases' cycles
template <int FORM>
__global__ void __launch_bounds__(kThreads, 1) cx_glob(int trips, uint8_t* region, uint32_t* ready, uint32_t* out, uint32_t* land, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ __align__(8) uint64_t bar;
  const uint32_t me = blockIdx.x, n = gridDim.x;
  uint8_t* stage = dyn;
  uint8_t* load = dyn + kCxImage;
  for (uint32_t i = threadIdx.x; i < kCxImage / 16; i += kThreads)
    for (int j = 0; j < 4; ++j) reinterpret_cast<uint32_t*>(stage)[4 * i + j] = cx_word(me, (i % kThreads) % 32, j);
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  span_begin(s);
  unsigned long long store_cycles = 0, load_cycles = 0;
  uint8_t* mine = region + static_cast<size_t>(me) * kCxImage;
  const uint32_t v0 = cx_word(me, threadIdx.x % 32, 0), v1 = cx_word(me, threadIdx.x % 32, 1), v2 = cx_word(me, threadIdx.x % 32, 2), v3 = cx_word(me, threadIdx.x % 32, 3);
#pragma unroll 1
  for (int t = 0; t < trips; ++t) {
    const unsigned long long a0 = clock64();
    if (FORM == 0) {
      if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < 16; ++i)
          asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 4608;" ::"l"(mine + i * 4608), "r"(smem_of(stage + i * 4608)) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      }
    } else {
#pragma unroll 3
      for (uint32_t i = threadIdx.x; i < kCxImage / 16; i += kThreads)
        asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(mine + 16 * i), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(ready + me) : "memory");
    }
    const unsigned long long a1 = clock64();
    store_cycles += a1 - a0;
    if (threadIdx.x == 0) {
      // the 8 next CTAs' counters reach this trip, bounded
      const unsigned long long w0 = timer();
      for (uint32_t j = 1; j <= 8; ++j) {
        uint32_t v = 0;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + (me + j) % n) : "memory");
        } while (v < static_cast<uint32_t>(t + 1) && timer() - w0 < 50ull * 1000 * 1000);
        if (v < static_cast<uint32_t>(t + 1)) atomicOr(err + blockIdx.x, 1u);
      }
      asm volatile("fence.proxy.async;" ::: "memory");
    }
    __syncthreads();
    const unsigned long long b0 = clock64();
    if (threadIdx.x == 0) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_of(&bar)), "r"(kCxImage) : "memory");
#pragma unroll
      for (uint32_t j = 1; j <= 8; ++j) {
        const uint8_t* src = region + static_cast<size_t>((me + j) % n) * kCxImage + (me % 8) * 9216;
#pragma unroll
        for (int h = 0; h < 2; ++h)
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 4608, [%2];"
                       ::"r"(smem_of(load + (j - 1) * 9216 + h * 4608)), "l"(src + h * 4608), "r"(smem_of(&bar)) : "memory");
      }
      dwait(smem_of(&bar), t & 1, err);
    }
    __syncthreads();
    load_cycles += clock64() - b0;
  }
  span_end(s);
  if (threadIdx.x == 0) {
    out[me * 4] = static_cast<uint32_t>(store_cycles);
    out[me * 4 + 1] = static_cast<uint32_t>(load_cycles);
  }
  for (uint32_t i = threadIdx.x; i < kCxImage / 4; i += kThreads) land[static_cast<size_t>(me) * kCxImage / 4 + i] = reinterpret_cast<uint32_t*>(load)[i];
#endif
}

//: p = {form}: every SM, the region of every SM's slice (an image each), trips of store, publish, load
inline void cx_case_glob(Diag& x, const DiagCase& c) {
  const int form = static_cast<int>(c.p[0]);
  Result r;
  r.c = &c;
  const int S = x.d.sms, trips = x.quick ? 4 : 32;
  const int dyn = 2 * kCxImage + 1024;
  auto k = form ? cx_glob<1> : cx_glob<0>;
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
  uint8_t* region = nullptr;
  uint32_t* ready = nullptr;
  CK(cudaMalloc(&region, static_cast<size_t>(S) * kCxImage));
  CK(cudaMalloc(&ready, S * 4));
  uint32_t* out = x.scratch;
  uint32_t* land = x.scratch + 4096;
  std::vector<Sample> t = timed(x, S, [&] {
    CK(cudaMemset(ready, 0, S * 4));
    k<<<S, kThreads, dyn>>>(trips, region, ready, out, land, x.err, x.d.spans);
  }, kDiagRepeats, true);
  std::vector<uint32_t> got(static_cast<size_t>(S) * kCxImage / 4), cyc(S * 4);
  CK(cudaMemcpy(got.data(), land, got.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(cyc.data(), out, cyc.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int j = 1; j <= 8; ++j)
      for (int i = 0; i < 2304; ++i, ++checked) {
        const int src = (cta + j) % S;
        const size_t byte = static_cast<size_t>(cta % 8) * 9216 + 4ull * i;
        const uint32_t want = cx_word(src, ((byte / 16) % kThreads) % 32, (byte / 4) % 4);
        wrong += got[static_cast<size_t>(cta) * kCxImage / 4 + (j - 1) * 2304 + i] != want;
      }
  r.check(counted(wrong, checked, "words of the last trip's 8 loaded pieces of every CTA against the sources' images"));
  r.check(waits_check(x, S));
  const double ghz = card_ghz(x);
  double sc = 0, lc = 0;
  for (int cta = 0; cta < S; ++cta) {
    sc += cyc[cta * 4] / static_cast<double>(S);
    lc += cyc[cta * 4 + 1] / static_cast<double>(S);
  }
  r.add("store_bytes_per_cycle", "bytes a cycle an SM stored (the image's 73,728 bytes a trip over the store phase, to its publish)", std::vector<double>(t.size(), kCxImage * static_cast<double>(trips) / sc));
  r.add("load_bytes_per_cycle", "bytes a cycle an SM loaded (73,728 bytes a trip over the load phase, issue to the barrier)", std::vector<double>(t.size(), kCxImage * static_cast<double>(trips) / lc));
  std::vector<double> dev;
  for (const Sample& a : t) dev.push_back(2.0 * S * kCxImage * trips / a.span_ns);
  (void)ghz;
  r.add("device_bytes_per_ns", "stores' and loads' bytes of every SM over the launch's span", dev);
  r.member("region_bytes", std::to_string(static_cast<long long>(S) * kCxImage));
  r.member("l2_residency", "\"not read here: the profiled pass is the tool that shows whether the region's lines leave L2\"");
  CK(cudaFree(region));
  CK(cudaFree(ready));
  write_result(x, r);
}

//: THE GRID: a kernel of 16 warps and 160 KiB of shared memory records the SM each CTA ran on and counts itself into a global word, then waits
//: (bounded) for every CTA: the count reaching the grid's size is that they were resident at once
__global__ void __launch_bounds__(kThreads, 1) cx_grid(uint32_t* count, uint32_t* sm, uint32_t* resident) {
#if defined(__CUDA_ARCH__)
  extern __shared__ __align__(1024) uint8_t dyn[];
  const uint32_t total = gridDim.x * gridDim.y * gridDim.z;
  const uint32_t id = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  if (threadIdx.x == 0) {
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    sm[id] = smid;
    dyn[0] = 1;
    atomicAdd(count, 1u);
    const unsigned long long t0 = timer();
    while (atomicAdd(count, 0u) < total && timer() - t0 < 300ull * 1000 * 1000) {}
    resident[id] = atomicAdd(count, 0u) >= total;
  }
#endif
}

//: p = {cx, cy, clusters, nonportable}: the occupancy API's answers without and with the opt-in, the launch and its refusal, the CTAs resident at once, the SMs
inline void cx_case_grid(Diag& x, const DiagCase& c) {
  const int cx = static_cast<int>(c.p[0]), cy = static_cast<int>(c.p[1]), n = static_cast<int>(c.p[2]), opt = static_cast<int>(c.p[3]);
  Result r;
  r.c = &c;
  const int dyn = 160 * 1024, size = cx * cy;
  CK(cudaFuncSetAttribute(cx_grid, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
  cudaLaunchConfig_t cfg{};
  cudaLaunchAttribute attr[1]{};
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = cx;
  attr[0].val.clusterDim.y = cy;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = dyn;
  cfg.gridDim = dim3(cx * n, cy, 1);
  int potential_without = -1, potential_with = -1, active = -1;
  std::string note;
  cudaError_t e = cudaOccupancyMaxPotentialClusterSize(&potential_without, cx_grid, &cfg);
  if (e != cudaSuccess) note += std::string("without the opt-in: ") + cudaGetErrorString(e) + "; ";
  cudaGetLastError();
  if (opt) {
    e = cudaFuncSetAttribute(cx_grid, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) note += std::string("the opt-in: ") + cudaGetErrorString(e) + "; ";
    cudaGetLastError();
    e = cudaOccupancyMaxPotentialClusterSize(&potential_with, cx_grid, &cfg);
    if (e != cudaSuccess) note += std::string("with the opt-in: ") + cudaGetErrorString(e) + "; ";
    cudaGetLastError();
  }
  e = cudaOccupancyMaxActiveClusters(&active, cx_grid, &cfg);
  if (e != cudaSuccess) note += std::string("max active clusters: ") + cudaGetErrorString(e) + "; ";
  cudaGetLastError();
  const int total = size * n;
  uint32_t *count = nullptr, *sm = nullptr, *res = nullptr;
  CK(cudaMalloc(&count, 4));
  CK(cudaMalloc(&sm, total * 4));
  CK(cudaMalloc(&res, total * 4));
  CK(cudaMemset(count, 0, 4));
  CK(cudaMemset(sm, 0xFF, total * 4));
  CK(cudaMemset(res, 0, total * 4));
  e = cudaLaunchKernelEx(&cfg, cx_grid, count, sm, res);
  std::string launched = "launched";
  if (e != cudaSuccess) launched = std::string(cudaGetErrorName(e)) + ": " + cudaGetErrorString(e);
  cudaGetLastError();
  if (e == cudaSuccess) {
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) launched = std::string("after launch ") + cudaGetErrorName(e) + ": " + cudaGetErrorString(e);
    cudaGetLastError();
  }
  std::vector<uint32_t> hs(total, 0xFFFFFFFFu), hr(total, 0);
  if (e == cudaSuccess) {
    CK(cudaMemcpy(hs.data(), sm, total * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hr.data(), res, total * 4, cudaMemcpyDeviceToHost));
  }
  long long ran = 0, resident = 0;
  std::vector<uint32_t> seen;
  for (int i = 0; i < total; ++i) {
    ran += hs[i] != 0xFFFFFFFFu;
    resident += hr[i];
    if (hs[i] != 0xFFFFFFFFu) seen.push_back(hs[i]);
  }
  std::sort(seen.begin(), seen.end());
  const long long distinct = std::unique(seen.begin(), seen.end()) - seen.begin();
  r.check(counted(e == cudaSuccess ? total - ran : 0, e == cudaSuccess ? total : 1, e == cudaSuccess ? "CTAs of the grid that ran" : "launch refused: its message is the result"));
  r.member("launch", json_text(launched));
  r.member("ctas", std::to_string(total));
  r.member("ctas_ran", std::to_string(ran));
  r.member("resident_at_once", resident == total && total > 0 ? "true" : "false");
  r.member("distinct_sms", std::to_string(distinct));
  r.member("occupancy_max_potential_cluster_size_without_opt_in", std::to_string(potential_without));
  r.member("occupancy_max_potential_cluster_size_with_opt_in", opt ? std::to_string(potential_with) : "null");
  r.member("occupancy_max_active_clusters", std::to_string(active));
  r.member("occupancy_notes", json_text(note));
  std::string sms = "[";
  for (int i = 0; i < std::min(total, size * 2); ++i) sms += (i ? ", " : "") + std::to_string(static_cast<int>(hs[i]));
  r.member("sm_of_first_ctas", sms + "]");
  CK(cudaFree(count));
  CK(cudaFree(sm));
  CK(cudaFree(res));
  write_result(x, r);
}

//: HOW MANY CLUSTERS FIT: the carry's CTA (16 warps, 160 KiB of shared memory, all 512 columns of tensor memory allocated) spins 100 ms of the global timer and records the
//: count of CTAs that had started by the time it ended: the earliest finisher saw the CTAs resident at once (a later wave starts only where an SM is freed)
__global__ void __launch_bounds__(kThreads, 1) cx_resident(uint32_t* count, uint32_t* seen, uint32_t* smid_out) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  tm_alloc(&base_s);
  tm_sync();
  const uint32_t id = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  if (threadIdx.x == 0) {
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    smid_out[id] = smid;
    dyn[0] = 1;
    atomicAdd(count, 1u);
    const unsigned long long t0 = timer();
    while (timer() - t0 < 100ull * 1000 * 1000) {}
    seen[id] = atomicAdd(count, 0u);
  }
  tm_free(base_s);
#endif
}

//: p = {cluster size}: `cudaOccupancyMaxActiveClusters` for that CTA at that size and the measured count of CTAs resident at once in a grid of that many clusters plus one
inline void cx_case_occupancy(Diag& x, const DiagCase& c) {
  const int C = static_cast<int>(c.p[0]);
  Result r;
  r.c = &c;
  const int dyn = 160 * 1024;
  CK(cudaFuncSetAttribute(cx_resident, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
  if (C > 8) CK(cudaFuncSetAttribute(cx_resident, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  cudaLaunchConfig_t cfg{};
  cudaLaunchAttribute attr[1]{};
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = dyn;
  cfg.gridDim = dim3(C * 8, 1, 1);
  int active = -1;
  std::string note;
  cudaError_t e = cudaOccupancyMaxActiveClusters(&active, cx_resident, &cfg);
  if (e != cudaSuccess) note = std::string("max active clusters: ") + cudaGetErrorString(e);
  cudaGetLastError();
  const int clusters = active > 0 ? active + 1 : 0, total = C * clusters;
  r.check(counted(clusters > 0 ? 0 : 1, 1, "the occupancy API placed at least one cluster"));
  r.member("occupancy_max_active_clusters", std::to_string(active));
  r.member("occupancy_note", json_text(note));
  r.member("cluster", std::to_string(C));
  if (clusters > 0) {
    cfg.gridDim = dim3(total, 1, 1);
    uint32_t *count = nullptr, *seen = nullptr, *smid = nullptr;
    CK(cudaMalloc(&count, 4));
    CK(cudaMalloc(&seen, total * 4));
    CK(cudaMalloc(&smid, total * 4));
    CK(cudaMemset(count, 0, 4));
    CK(cudaMemset(seen, 0xFF, total * 4));
    CK(cudaMemset(smid, 0xFF, total * 4));
    e = cudaLaunchKernelEx(&cfg, cx_resident, count, seen, smid);
    std::string launched = "launched";
    if (e != cudaSuccess) launched = std::string(cudaGetErrorName(e)) + ": " + cudaGetErrorString(e);
    cudaGetLastError();
    if (e == cudaSuccess) {
      e = cudaDeviceSynchronize();
      if (e != cudaSuccess) launched = std::string("after launch ") + cudaGetErrorName(e) + ": " + cudaGetErrorString(e);
      cudaGetLastError();
    }
    std::vector<uint32_t> hs(total, 0xFFFFFFFFu), hm(total, 0xFFFFFFFFu);
    if (e == cudaSuccess) {
      CK(cudaMemcpy(hs.data(), seen, total * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(hm.data(), smid, total * 4, cudaMemcpyDeviceToHost));
    }
    uint32_t first_wave = 0xFFFFFFFFu;
    long long ran = 0;
    std::vector<uint32_t> sms;
    for (int i = 0; i < total; ++i) {
      if (hs[i] != 0xFFFFFFFFu) {
        first_wave = std::min(first_wave, hs[i]);
        ++ran;
        sms.push_back(hm[i]);
      }
    }
    std::sort(sms.begin(), sms.end());
    const long long distinct = std::unique(sms.begin(), sms.end()) - sms.begin();
    r.check(counted(e == cudaSuccess ? total - ran : 0, e == cudaSuccess ? total : 1, e == cudaSuccess ? "CTAs of the grid that ran" : "launch refused: its message is the result"));
    r.member("launch", json_text(launched));
    r.member("grid_clusters", std::to_string(clusters));
    r.member("ctas", std::to_string(total));
    r.member("ctas_ran", std::to_string(ran));
    r.member("ctas_resident_at_once_measured", first_wave == 0xFFFFFFFFu ? "null" : std::to_string(first_wave));
    r.member("clusters_resident_at_once_measured", first_wave == 0xFFFFFFFFu ? "null" : std::to_string(first_wave / C));
    r.member("distinct_sms", std::to_string(distinct));
    CK(cudaFree(count));
    CK(cudaFree(seen));
    CK(cudaFree(smid));
  }
  write_result(x, r);
}


// ---- TWO PENDING GRIDS (the carry's second round, B7): programmatic dependent launch
//: the long grid: clusters of 8, the carry's CTA (16 warps, 160 KiB of shared memory, 512 columns of tensor memory), each CTA spinning `spin_ns` of the global timer; at its entry a CTA lets the
//: dependent grid go (`griddepcontrol.launch_dependents`); every CTA stamps its start, end and SM
__global__ void __launch_bounds__(kThreads, 1) cx_pdl_long(unsigned long long* t0, unsigned long long* t1, uint32_t* smid_out, unsigned long long spin_ns) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  tm_alloc(&base_s);
  tm_sync();
  const uint32_t id = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  if (threadIdx.x == 0) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    smid_out[id] = smid;
    dyn[0] = 1;
    const unsigned long long a = timer();
    t0[id] = a;
    while (timer() - a < spin_ns) {}
    t1[id] = timer();
  }
  tm_sync();
  tm_free(base_s);
#endif
}

//: the dependent grid: short CTAs of `kPdlShortThreads` threads and no shared memory, each spinning `spin_ns`, stamping start, end and SM
constexpr int kPdlShortThreads = 128;
__global__ void __launch_bounds__(kPdlShortThreads) cx_pdl_short(unsigned long long* t0, unsigned long long* t1, uint32_t* smid_out, unsigned long long spin_ns) {
#if defined(__CUDA_ARCH__)
  if (threadIdx.x == 0) {
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    smid_out[blockIdx.x] = smid;
    const unsigned long long a = timer();
    t0[blockIdx.x] = a;
    while (timer() - a < spin_ns) {}
    t1[blockIdx.x] = timer();
  }
#endif
}

//: one launch's stamps judged (host code): the CTAs that did not stamp (a start of 0), and the CTAs whose span was shorter than its spin
inline long long cx_pdl_stamps_wrong(const std::vector<unsigned long long>& a, const std::vector<unsigned long long>& b, unsigned long long spin_ns) {
  long long wrong = 0;
  for (size_t i = 0; i < a.size(); ++i) wrong += a[i] == 0 || b[i] < a[i] || b[i] - a[i] < spin_ns;
  return wrong;
}

//: one launch's account (host code): for each cluster of `C` CTAs of the long grid its start (the earliest CTA's), end (the latest's), the SMs it ran on; the number of distinct SMs the short CTAs
//: held at each cluster's start (a short CTA whose start <= the time < its end); the cluster whose SMs a waiting cluster took (the cluster sharing an SM that ended last before it started) and the
//: time waited past that end (its wave one more than that cluster's); the first wave has no predecessor
struct CxPdlAccount {
  std::vector<double> start, end, held, wait;
  std::vector<int> wave;
  int waves = 0;
};
inline CxPdlAccount cx_pdl_account(const std::vector<unsigned long long>& a0, const std::vector<unsigned long long>& a1, const std::vector<uint32_t>& asm_, int C,
                                   const std::vector<unsigned long long>& b0, const std::vector<unsigned long long>& b1, const std::vector<uint32_t>& bsm) {
  const int n = static_cast<int>(a0.size()) / C;
  CxPdlAccount o;
  o.start.assign(n, 0);
  o.end.assign(n, 0);
  o.held.assign(n, 0);
  o.wait.assign(n, 0);
  o.wave.assign(n, 1);
  std::vector<std::vector<uint32_t>> sms(n);
  unsigned long long first = ~0ull;
  for (int j = 0; j < n; ++j) {
    unsigned long long s = ~0ull, e = 0;
    for (int k = 0; k < C; ++k) {
      s = std::min(s, a0[j * C + k]);
      e = std::max(e, a1[j * C + k]);
      sms[j].push_back(asm_[j * C + k]);
    }
    std::sort(sms[j].begin(), sms[j].end());
    o.start[j] = static_cast<double>(s);
    o.end[j] = static_cast<double>(e);
    first = std::min(first, s);
  }
  for (int j = 0; j < n; ++j) {
    std::vector<uint32_t> held;
    for (size_t i = 0; i < b0.size(); ++i)
      if (b0[i] <= static_cast<unsigned long long>(o.start[j]) && static_cast<unsigned long long>(o.start[j]) < b1[i]) held.push_back(bsm[i]);
    std::sort(held.begin(), held.end());
    o.held[j] = static_cast<double>(std::unique(held.begin(), held.end()) - held.begin());
  }
  //: waves in start order: a cluster's predecessor shares an SM and ended before it started
  std::vector<int> order(n);
  for (int j = 0; j < n; ++j) order[j] = j;
  std::sort(order.begin(), order.end(), [&](int x, int y) { return o.start[x] < o.start[y]; });
  for (int oi = 0; oi < n; ++oi) {
    const int j = order[oi];
    int pred = -1;
    for (int i = 0; i < n; ++i) {
      if (i == j || o.end[i] > o.start[j]) continue;
      std::vector<uint32_t> both;
      std::set_intersection(sms[i].begin(), sms[i].end(), sms[j].begin(), sms[j].end(), std::back_inserter(both));
      if (!both.empty() && (pred < 0 || o.end[i] > o.end[pred])) pred = i;
    }
    if (pred >= 0) {
      o.wave[j] = o.wave[pred] + 1;
      o.wait[j] = o.start[j] - o.end[pred];
    }
    o.waves = std::max(o.waves, o.wave[j]);
  }
  for (int j = 0; j < n; ++j) o.start[j] -= static_cast<double>(first), o.end[j] -= static_cast<double>(first);
  return o;
}

//: B7 (no parameters): a grid of 32 clusters of 8 of the carry's CTA (each CTA a fixed 200 us spin, the first waves full and a partial last) and on the same stream, launched with
//: programmatic stream serialization, a dependent grid of 4,096 short CTAs (each a 20 us spin, no cluster), the second let go by the first's CTAs at their entry. Seven timed launches after one
//: warm-up, each synchronized; every CTA's start and end on the global timer
inline void cx_case_pdl(Diag& x, const DiagCase& c) {
  Result r;
  r.c = &c;
  constexpr int C = 8, clusters = 32, shorts = 4096;
  const unsigned long long long_ns = 200000, short_ns = 20000;
  const int total = C * clusters;
  CK(cudaFuncSetAttribute(cx_pdl_long, cudaFuncAttributeMaxDynamicSharedMemorySize, 160 * 1024));
  cudaLaunchConfig_t cfg{};
  cudaLaunchAttribute attr[1]{};
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = 160 * 1024;
  cfg.gridDim = dim3(total);
  cudaLaunchConfig_t scfg{};
  cudaLaunchAttribute sattr[1]{};
  sattr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  sattr[0].val.programmaticStreamSerializationAllowed = 1;
  scfg.attrs = sattr;
  scfg.numAttrs = 1;
  scfg.blockDim = dim3(kPdlShortThreads);
  scfg.gridDim = dim3(shorts);
  scfg.dynamicSmemBytes = 0;
  unsigned long long *a0, *a1, *b0, *b1;
  uint32_t *asm_d, *bsm_d;
  CK(cudaMalloc(&a0, total * 8));
  CK(cudaMalloc(&a1, total * 8));
  CK(cudaMalloc(&b0, shorts * 8));
  CK(cudaMalloc(&b1, shorts * 8));
  CK(cudaMalloc(&asm_d, total * 4));
  CK(cudaMalloc(&bsm_d, shorts * 4));
  std::vector<double> late, wait_mean, wait_max, held_mean, held_max, waves, late_short;
  std::vector<unsigned long long> h0(total), h1(total), g0(shorts), g1(shorts);
  std::vector<uint32_t> hs(total), gs(shorts);
  long long wrong = 0, seen = 0;
  CxPdlAccount last;
  std::string launched = "launched";
  const int launches = x.quick ? 1 : 1 + kDiagRepeats;
  for (int i = 0; i < launches; ++i) {
    CK(cudaMemset(a0, 0, total * 8));
    CK(cudaMemset(a1, 0, total * 8));
    CK(cudaMemset(b0, 0, shorts * 8));
    CK(cudaMemset(b1, 0, shorts * 8));
    cudaError_t e = cudaLaunchKernelEx(&cfg, cx_pdl_long, a0, a1, asm_d, long_ns);
    if (e == cudaSuccess) e = cudaLaunchKernelEx(&scfg, cx_pdl_short, b0, b1, bsm_d, short_ns);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
      launched = std::string(cudaGetErrorName(e)) + ": " + cudaGetErrorString(e);
      cudaGetLastError();
      break;
    }
    CK(cudaMemcpy(h0.data(), a0, total * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h1.data(), a1, total * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g0.data(), b0, shorts * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g1.data(), b1, shorts * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs.data(), asm_d, total * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gs.data(), bsm_d, shorts * 4, cudaMemcpyDeviceToHost));
    if (i == 0 && !x.quick) continue;
    wrong += cx_pdl_stamps_wrong(h0, h1, long_ns) + cx_pdl_stamps_wrong(g0, g1, short_ns);
    seen += total + shorts;
    last = cx_pdl_account(h0, h1, hs, C, g0, g1, gs);
    double wm = 0, wx = 0, hm = 0, hx = 0;
    int nw = 0;
    for (int j = 0; j < clusters; ++j) {
      hm += last.held[j] / clusters;
      hx = std::max(hx, last.held[j]);
      if (last.wave[j] > 1) {
        wm += last.wait[j];
        wx = std::max(wx, last.wait[j]);
        ++nw;
      }
    }
    wait_mean.push_back(nw ? wm / nw : 0.0);
    wait_max.push_back(wx);
    held_mean.push_back(hm);
    held_max.push_back(hx);
    waves.push_back(last.waves);
    unsigned long long first_short = ~0ull, last_cluster = 0;
    for (unsigned long long v : g0) first_short = std::min(first_short, v);
    unsigned long long first_long = ~0ull;
    for (unsigned long long v : h0) first_long = std::min(first_long, v);
    late_short.push_back(static_cast<double>(first_short) - static_cast<double>(first_long));
    (void)last_cluster;
  }
  r.check(counted(launched == "launched" ? wrong : 1, launched == "launched" ? seen : 1,
                  launched == "launched" ? "CTAs of both grids that stamped a start and ran their whole spin (200 us the long, 20 us the short)" : "launch refused: its message is the result"));
  r.member("launch", json_text(launched));
  if (launched == "launched") {
    r.add("wait_past_predecessor_ns_mean", "the mean over the clusters of waves 2 and on of the nanoseconds from the end of the cluster whose SMs it took to its own start (the global timer)", wait_mean);
    r.add("wait_past_predecessor_ns_max", "the largest such wait", wait_max);
    r.add("short_ctas_sms_held_at_cluster_start_mean", "the mean over the 32 clusters of the SMs the short CTAs held at the cluster's start", held_mean);
    r.add("short_ctas_sms_held_at_cluster_start_max", "the most SMs the short CTAs held at any cluster's start", held_max);
    r.add("waves", "the waves the long grid ran in (a cluster's wave one more than that of the cluster whose SMs it took)", waves);
    r.add("first_short_start_minus_first_long_start_ns", "nanoseconds from the first long CTA's start to the first short CTA's", late_short);
    std::string st = "[", en = "[", hd = "[", wt = "[", wv = "[";
    for (int j = 0; j < clusters; ++j) {
      st += (j ? ", " : "") + json_number(last.start[j]);
      en += (j ? ", " : "") + json_number(last.end[j]);
      hd += (j ? ", " : "") + json_number(last.held[j]);
      wt += (j ? ", " : "") + json_number(last.wait[j]);
      wv += (j ? ", " : "") + std::to_string(last.wave[j]);
    }
    r.member("last_launch_cluster_start_ns", st + "]");
    r.member("last_launch_cluster_end_ns", en + "]");
    r.member("last_launch_short_ctas_sms_held_at_cluster_start", hd + "]");
    r.member("last_launch_wait_past_predecessor_ns", wt + "]");
    r.member("last_launch_cluster_wave", wv + "]");
  }
  r.member("long_grid", "{\"clusters\": 32, \"cluster\": 8, \"spin_ns\": 200000, \"warps\": 16, \"shared_bytes\": 163840, \"tensor_memory_columns\": 512}");
  r.member("short_grid", "{\"ctas\": 4096, \"threads\": 128, \"shared_bytes\": 0, \"spin_ns\": 20000, \"cluster\": false, \"launch\": \"programmatic stream serialization, the long CTAs' griddepcontrol.launch_dependents at entry\"}");
  CK(cudaFree(a0));
  CK(cudaFree(a1));
  CK(cudaFree(b0));
  CK(cudaFree(b1));
  CK(cudaFree(asm_d));
  CK(cudaFree(bsm_d));
  write_result(x, r);
}

}  // namespace probes
