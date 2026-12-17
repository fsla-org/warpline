// probes/common/diagnose.cuh -- THE DIAGNOSTICS (docs/specs/probes/diagnostics.md): measurements of one card that are no rate of its
// card (a schedule's cost, a mixed test, a transfer's layout, a contention): each a CASE, named by an explicit identifier and its
// parameters, run at one stable SM clock with repeated samples, every sample written, its exact check beside it, and written as
// its own result artifact, never into the card's table. An architecture's descriptor lists its cases (`sm100a.cu`'s); the
// program then answers
//
//   <arch>.bin --cases OUT.json                                 # the case manifest: no card is touched
//   <arch>.bin --diagnose OUT.jsonl COMMIT [--quick] CASE...    # the cases, in the order given, one JSON line each
//
// `--quick` is the correctness pass: each case once, its work cut short, its checks whole. A line is written and flushed as
// each case ends, so a case that kills the process loses only itself (the runner, `probes/record/diagnose.py`, runs the rest
// again). TIME: a launch's span is its CTAs' own (globaltimer and the SM cycle counter at its edges), its CYCLES the span's
// nanoseconds times the card's own reported SM clock (NVML's, sampled while the case's launches ran), the cycle counter's own
// count beside it (`counter_cycles`: an SM whose warps idle undercounts, docs/specs/probes/clocks.md#light-load); a role's
// stamps are its cycle counter's, scaled by its CTA's nanoseconds a count (`stamp_ns`'s: the global timer's from the span's start).
#pragma once
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "core.cuh"
#include "nvml.cuh"

namespace probes {

//: the launches a case's timing takes after its warm-up; the per-CTA stamp words; the general device buffer's words
constexpr int kDiagRepeats = 7, kStampWords = 16;
constexpr size_t kScratchWords = size_t{1} << 24;
//: dynamic shared memory every diagnostic launch asks beside its own: more than half an SM's, so one CTA an SM
constexpr int kDiagOccupy = 120 * 1024;

enum class Tier : int { core = 0, sweep = 1, optional = 2 };
inline const char* tier_name(Tier t) { return t == Tier::core ? "core" : t == Tier::sweep ? "sweep" : "optional"; }

struct Diag;
struct DiagCase;
using DiagRun = void (*)(Diag&, const DiagCase&);

//: A CASE: its identifier (unique), its group (1 to 9, the order the session runs them in), its tier (core results first, then
//: the sweeps, then the optional refinements), the function and parameters that run it, its parameters as JSON members (its
//: identity in the result), what it measures, whether it is RUN (`supported`: an item not implemented is listed, never run, the
//: reason in `about`), whether it is ISOLATED (the runner gives it a process of its own, early in the correctness pass: a shape
//: whose acceptance by the hardware is unproven) and its expected seconds at full length (the runner's budget)
struct DiagCase {
  std::string id;
  int group = 0;
  Tier tier = Tier::core;
  DiagRun run = nullptr;
  long long p[8] = {};
  std::string params, about;
  bool supported = true, isolated = false;
  double seconds = 1;
};

//: a case of the manifest: its identifier, group, tier, function, parameters (at most 8), their JSON members, what it measures
//: and its expected seconds; `supported` false lists it unrun (omitted), `about` saying why
inline DiagCase diag_case(std::string id, int group, Tier tier, DiagRun run, std::initializer_list<long long> p, std::string params,
                          std::string about, double seconds, bool supported = true) {
  DiagCase c;
  c.id = std::move(id);
  c.group = group;
  c.tier = tier;
  c.run = run;
  int i = 0;
  for (long long v : p) c.p[i++] = v;
  c.params = std::move(params);
  c.about = std::move(about);
  c.seconds = seconds;
  c.supported = supported;
  return c;
}

//: A STAMP WORD IN NANOSECONDS FROM ITS CTA'S START: a counter stamp `v` (the counter's `c0` at the CTA's start) scaled by the
//: CTA's nanoseconds a count (`ns` over `cyc`), a timer stamp (`stamp_ns`) as it is less its one
inline double stamp_in_ns(unsigned long long v, unsigned long long c0, double ns, double cyc, bool timer_stamps) {
  if (timer_stamps) return static_cast<double>(v) - 1;
  return (static_cast<double>(v) - static_cast<double>(c0)) * (cyc > 0 ? ns / cyc : 0);
}

//: a launch's sample: its CTAs' mean span (ns), their mean cycle counter count over it, the launch's whole span (first start to
//: last end, ns), its event time (ns, the kernel boundary), and each stamp word's mean over the CTAs that wrote it, in ns from
//: the CTA's start (its counter scaled by the CTA's nanoseconds a count; NaN where no CTA wrote it)
struct Sample {
  double ns = 0, counter = 0, span_ns = 0, event_ns = 0;
  double stamps[kStampWords] = {};
};

struct Series {
  std::string name, unit;
  std::vector<double> samples;
};

//: A CASE'S RESULT: its series (each a name, a unit and every sample), its checks' observations (`check`: the ledger's since
//: the last, `counted`'s; words with no comparison behind them, a check that compared nothing), its own JSON members (`extra`)
struct Result {
  const DiagCase* c = nullptr;
  std::vector<Series> series;
  std::vector<Checked> checks;
  std::string extra;
  void check(const std::string& words) {
    std::vector<Checked> made = take_checks();
    if (made.empty()) made.push_back({words, 0, 0});
    for (Checked& m : made) checks.push_back(std::move(m));
  }
  void add(const std::string& name, const std::string& unit, std::vector<double> samples) {
    series.push_back({name, unit, std::move(samples)});
  }
  void member(const std::string& key, const std::string& json) {
    extra += (extra.empty() ? "" : ", ") + json_text(key) + ": " + json;
  }
};

//: THE DIAGNOSTICS' RUN: the card (the program's `Device`, its tables and buffers), the correctness pass or not, the lock the
//: process runs under (`FSLA_GPU_CLOCK_MHZ`, 0: none), the stamp words, the CTAs' wait flags, a general buffer, the output
struct Diag {
  Device d;
  bool quick = false;
  int locked_mhz = 0;
  unsigned long long* stamps = nullptr;
  uint32_t* err = nullptr;
  uint32_t* scratch = nullptr;
  FILE* out = nullptr;
  //: the card's clock (NVML) of the case's last timed launches, and the counter's
  double nvml_mhz = 0;
  std::vector<double> counter_ghz;
  //: whether a case's timed launches stopped at one whose wait gave up (fewer samples than asked)
  bool stopped = false;
  //: THE PROFILED PASS (`--profiled`): a case's warm-up, then ONE launch inside the profiler's region (`cudaProfilerStart` and
  //: `cudaProfilerStop`: `warpline run --profile` captures it and nothing else), its checks whole, its timing the profiler's
  bool profiled = false;
};

// ---- device helpers every diagnostic kernel shares

__device__ __forceinline__ uint32_t smem_of(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

//: a BOUNDED WAIT on an mbarrier's phase (core.cuh's `bounded_wait`: kWaitNs of the global timer, give-up sticky), flagging its
//: CTA in `err` where it gave up
__device__ __forceinline__ void dwait(uint32_t bar, uint32_t parity, uint32_t* err) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  if (!bounded_wait(bar, parity)) atomicOr(err + blockIdx.x, 1u);
#endif
}

__device__ __forceinline__ void bar_init(uint32_t bar, uint32_t count) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
#endif
}

__device__ __forceinline__ void bar_arrive(uint32_t bar) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
#endif
}

//: an arrive by the warp's first lane alone, predicated (no branch around it)
__device__ __forceinline__ void bar_arrive_first(uint32_t bar) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("{.reg .pred p; setp.eq.u32 p, %1, 0; @p mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];}" ::"r"(bar),
               "r"(threadIdx.x % 32) : "memory");
#endif
}

__device__ __forceinline__ void stamp(unsigned long long* st, int word) {
  st[blockIdx.x * kStampWords + word] = clock64();
}

//: a stamp in NANOSECONDS: the global timer's reading from the CTA's span start, plus one (a word of 0 is a word no warp wrote).
//: A counter stamp is scaled by the CTA's own count (`span_begin`'s and `span_end`'s thread 0's, warp 0's), and a warp 0 that
//: runs no role waits at the span's closing barrier, where its counter undercounts: every stamp of the CTA is then scaled by
//: a count far too small. The timer is the span's own clock
__device__ __forceinline__ void stamp_ns(unsigned long long* st, int word, const Span* s) {
  st[blockIdx.x * kStampWords + word] = timer() - s[blockIdx.x].t0 + 1;
}

//: tensor memory: warp 0 allocates all 512 columns of the CTA's SM (one CTA an SM), and frees them
__device__ __forceinline__ void tm_alloc(uint32_t* base) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(smem_of(base)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
#endif
}

__device__ __forceinline__ void tm_free(uint32_t base) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  if (threadIdx.x < 32) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(base));
#endif
}

//: the CTA-wide hand-over of tensor memory's state: every thread's tcgen05 work before it is seen by every thread after
__device__ __forceinline__ void tm_sync() {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.fence::before_thread_sync;");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;");
#endif
}

//: one `tcgen05.ld.32x32b.x8` (a warp's 32 lanes, 8 columns: thread t lane t, register j column j) and its wait
__device__ __forceinline__ void tm_ld8(uint32_t at, uint32_t (&r)[8]) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
               : "r"(at));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ void tm_st8(uint32_t at, const uint32_t (&v)[8]) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"r"(at), "r"(v[0]), "r"(v[1]),
               "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]));
#endif
}

__device__ __forceinline__ void tm_wait_st() {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
#endif
}

//: WARPS 0-3 FILL columns [col0, col0 + cols) of their lane quarters (a warp reaches only its quarter, warp % 4), each word
//: `value(lane, column)`, lane 0 to 127
template <class F>
__device__ __forceinline__ void tm_fill(uint32_t base, int col0, int cols, F value) {
  const int w = threadIdx.x / 32;
  if (w >= 4) return;
  const uint32_t lane = threadIdx.x;
#pragma unroll 1
  for (int c = col0; c < col0 + cols; c += 8) {
    uint32_t v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = value(lane, c + j);
    tm_st8(base + ((32u * w) << 16) + c, v);
  }
  tm_wait_st();
}

//: WARPS 0-3 COPY columns [col0, col0 + cols) of all 128 lanes to `out` (a CTA's 128 x cols words, lane-major)
__device__ __forceinline__ void tm_dump(uint32_t base, int col0, int cols, uint32_t* out) {
  const int w = threadIdx.x / 32;
  if (w >= 4) return;
  const uint32_t lane = threadIdx.x;
  uint32_t* row = out + (static_cast<size_t>(blockIdx.x) * 128 + lane) * cols;
#pragma unroll 1
  for (int c = 0; c < cols; c += 8) {
    uint32_t r[8];
    tm_ld8(base + ((32u * w) << 16) + col0 + c, r);
#pragma unroll
    for (int j = 0; j < 8; ++j) row[c + j] = r[j];
  }
}

//: a float's bf16 bits (its high half: exact for the small integers and halves the cases use), and twice in a word
__host__ __device__ inline uint32_t bf16_of(float f) {
#ifdef __CUDA_ARCH__
  return __float_as_uint(f) >> 16;
#else
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u >> 16;
#endif
}
__host__ __device__ inline uint32_t bf16_pair(float f) { return bf16_of(f) * 0x10001u; }

// ---- host: the timed launch and the result

//: the dynamic shared memory every diagnostic launch asks (kDiagOccupy): opted in once a kernel
template <class K>
void occupy(K kernel, int own_dynamic = 0) {
  CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kDiagOccupy + own_dynamic));
}

//: THE TIMED LAUNCHES of a case: a warm-up, then kDiagRepeats launches (the correctness pass: one, no warm-up; the profiled pass:
//: one, inside the profiler's region), each a sample;
//: the card's clock sampled across them (`x.nvml_mhz`), each launch's counter clock (`x.counter_ghz`). They STOP at the first
//: launch after which a wait had given up (`poll_waits`; `x.stopped`)
template <class Launch>
std::vector<Sample> timed(Diag& x, int ctas, Launch launch, int repeats = kDiagRepeats, bool timer_stamps = false) {
  const int n = x.quick || x.profiled ? 1 : repeats;
  std::vector<Sample> out;
  x.counter_ghz.clear();
  if (!x.quick) {
    launch();
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    if (poll_waits() > 0) {
      x.stopped = true;
      return out;
    }
  }
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  NvmlClock& card = nvml_clock();
  card.start();
  for (int i = 0; i < n; ++i) {
    CK(cudaMemset(x.stamps, 0, static_cast<size_t>(ctas) * kStampWords * 8));
    if (x.profiled) CK(cudaProfilerStart());
    CK(cudaEventRecord(e0));
    launch();
    CK(cudaEventRecord(e1));
    CK(cudaDeviceSynchronize());
    if (x.profiled) CK(cudaProfilerStop());
    CK(cudaGetLastError());
    std::vector<Span> s(ctas);
    std::vector<unsigned long long> st(static_cast<size_t>(ctas) * kStampWords);
    CK(cudaMemcpy(s.data(), x.d.spans, ctas * sizeof(Span), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(st.data(), x.stamps, st.size() * 8, cudaMemcpyDeviceToHost));
    Sample a;
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    a.event_ns = ms * 1e6;
    unsigned long long t0 = ~0ull, t1 = 0;
    double words[kStampWords] = {}, count[kStampWords] = {};
    for (int c = 0; c < ctas; ++c) {
      const double ns = static_cast<double>(s[c].t1 - s[c].t0), cyc = static_cast<double>(s[c].c1 - s[c].c0);
      a.ns += ns / ctas;
      a.counter += cyc / ctas;
      t0 = std::min(t0, s[c].t0);
      t1 = std::max(t1, s[c].t1);
      for (int w = 0; w < kStampWords; ++w) {
        const unsigned long long v = st[static_cast<size_t>(c) * kStampWords + w];
        if (!v) continue;
        words[w] += stamp_in_ns(v, s[c].c0, ns, cyc, timer_stamps);
        count[w] += 1;
      }
    }
    a.span_ns = static_cast<double>(t1 - t0);
    for (int w = 0; w < kStampWords; ++w) a.stamps[w] = count[w] > 0 ? words[w] / count[w] : std::nan("");
    x.counter_ghz.push_back(a.ns > 0 ? a.counter / a.ns : 0);
    out.push_back(a);
    if (poll_waits() > 0) {
      x.stopped = true;
      break;
    }
  }
  x.nvml_mhz = card.stop();
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  return out;
}

//: the card's clock (GHz) a case's cycles are counted at: NVML's while its launches ran, else the counter's
inline double card_ghz(const Diag& x) {
  if (x.nvml_mhz > 0) return x.nvml_mhz / 1000.0;
  double m = 0;
  for (double g : x.counter_ghz) m += g / static_cast<double>(x.counter_ghz.size());
  return m;
}

//: each sample's CYCLES of a stretch of `ns_of(sample)` nanoseconds, at the card's clock, over `per` (a cycle an operation)
template <class F>
std::vector<double> cycles(const Diag& x, const std::vector<Sample>& s, double per, F ns_of) {
  std::vector<double> out;
  const double ghz = card_ghz(x);
  for (const Sample& a : s) out.push_back(ns_of(a) * ghz / per);
  return out;
}

inline std::vector<double> span_cycles(const Diag& x, const std::vector<Sample>& s, double per = 1) {
  return cycles(x, s, per, [](const Sample& a) { return a.ns; });
}

//: each sample's RATE: `work` a cycle an SM over its CTAs' mean span at the card's clock
inline std::vector<double> per_cycle(const Diag& x, const std::vector<Sample>& s, double work) {
  std::vector<double> out;
  const double ghz = card_ghz(x);
  for (const Sample& a : s) out.push_back(work / (a.ns * ghz));
  return out;
}

//: the launches' CTA flags of a bounded wait that gave up (zeroed for the next case): the CTAs whose every wait completed
inline std::string waits_check(Diag& x, int ctas) {
  std::vector<uint32_t> gave_up(ctas);
  CK(cudaMemcpy(gave_up.data(), x.err, ctas * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemset(x.err, 0, ctas * 4));
  long long bad = 0;
  for (uint32_t v : gave_up) bad += v != 0;
  return counted(bad, ctas, "CTAs' waits completed within the bound");
}

//: a number as JSON: null where it is not finite (a ratio over a role that stamped nothing)
inline std::string json_number(double v) {
  if (!std::isfinite(v)) return "null";
  char b[40];
  std::snprintf(b, sizeof b, "%.6g", v);
  return b;
}

inline std::string json_list(const std::vector<double>& v) {
  std::string out = "[";
  char b[40];
  for (size_t i = 0; i < v.size(); ++i) {
    if (!std::isfinite(v[i])) std::snprintf(b, sizeof b, "%snull", i ? ", " : "");
    else std::snprintf(b, sizeof b, "%s%.6g", i ? ", " : "", v[i]);
    out += b;
  }
  return out + "]";
}

//: a case's line: its identity, its checks' observations, the waits that gave up (the card's count since the case began) and
//: whether its launches stopped at one, the clocks its launches ran at (NVML's and each launch's counter's) and the lock, its
//: series (every sample), its own members; no verdict (the reader judges)
inline void write_result(Diag& x, Result& r) {
  r.check("");
  std::string checks, series;
  for (const Checked& c : r.checks)
    if (!(c.what.empty() && c.checked == 0))
      checks += (checks.empty() ? "" : ", ") + std::string("{\"what\": ") + json_text(c.what) + ", \"checked\": " +
                std::to_string(c.checked) + ", \"wrong\": " + std::to_string(c.wrong) + "}";
  for (const Series& s : r.series)
    series += (series.empty() ? "" : ", ") + json_text(s.name) + ": {\"unit\": " + json_text(s.unit) +
              ", \"samples\": " + json_list(s.samples) + "}";
  const DiagCase& c = *r.c;
  std::fprintf(x.out,
               "{\"case\": %s, \"group\": %d, \"tier\": \"%s\", \"device\": %s, \"params\": {%s}, \"quick\": %s,%s \"checks\": [%s], "
               "\"waits_gave_up\": %llu, \"stopped\": %s, \"clock\": {\"card_mhz\": %.1f, \"counter_ghz\": %s, \"locked_mhz\": %d}, "
               "\"series\": {%s}%s%s}\n",
               json_text(c.id).c_str(), c.group, tier_name(c.tier), json_text(x.d.name).c_str(), c.params.c_str(),
               x.quick ? "true" : "false", x.profiled ? " \"profiled\": true," : "", checks.c_str(), take_waits(), x.stopped ? "true" : "false", x.nvml_mhz,
               json_list(x.counter_ghz).c_str(), x.locked_mhz, series.c_str(), r.extra.empty() ? "" : ", ", r.extra.c_str());
  std::fflush(x.out);
}

// ---- the program's diagnostic mode

//: the case manifest: every case's identity, refused (exit 2) where two cases share an identifier or a dispatch (the same
//: function and parameters)
inline int write_cases(const char* path, const std::vector<DiagCase>& cases, const std::string& file) {
  for (size_t i = 0; i < cases.size(); ++i)
    for (size_t j = 0; j < i; ++j) {
      if (cases[i].id == cases[j].id) {
        std::fprintf(stderr, "cases: the identifier %s is listed twice\n", cases[i].id.c_str());
        return 2;
      }
      if (cases[i].supported && cases[i].run == cases[j].run && std::equal(std::begin(cases[i].p), std::end(cases[i].p), std::begin(cases[j].p))) {
        std::fprintf(stderr, "cases: %s and %s dispatch to the same function and parameters\n", cases[j].id.c_str(),
                     cases[i].id.c_str());
        return 2;
      }
      if (cases[i].params == cases[j].params && cases[i].group == cases[j].group) {
        std::fprintf(stderr, "cases: %s and %s state the same parameters\n", cases[j].id.c_str(), cases[i].id.c_str());
        return 2;
      }
    }
  FILE* f = std::fopen(path, "w");
  if (!f) return 2;
  std::fprintf(f, "{\"format\": \"warpline-diagnostic-cases/1\", \"program\": %s, \"repeats\": %d, \"cases\": [",
               json_text(file).c_str(), kDiagRepeats);
  for (size_t i = 0; i < cases.size(); ++i) {
    const DiagCase& c = cases[i];
    std::fprintf(f, "%s\n  {\"case\": %s, \"group\": %d, \"tier\": \"%s\", \"supported\": %s, \"isolated\": %s, \"seconds\": %.3g, \"params\": {%s},\n   \"about\": %s}",
                 i ? "," : "", json_text(c.id).c_str(), c.group, tier_name(c.tier), c.supported ? "true" : "false",
                 c.isolated ? "true" : "false", c.seconds,
                 c.params.c_str(), json_text(c.about).c_str());
  }
  std::fprintf(f, "\n]}\n");
  std::fclose(f);
  return 0;
}

//: `--cases OUT.json` or `--diagnose OUT.jsonl COMMIT [--quick | --profiled] CASE...` (each case's line appended to OUT.jsonl as
//: it ends)
inline int diagnose(int argc, char** argv, const std::vector<DiagCase>& cases, const std::string& file, int major, int minor) {
  const std::string mode = argv[1];
  if (mode == "--cases") {
    if (argc != 3) {
      std::fprintf(stderr, "usage: %s --cases OUT.json\n", argv[0]);
      return 2;
    }
    return write_cases(argv[2], cases, file);
  }
  if (mode != "--diagnose" || argc < 4) {
    std::fprintf(stderr, "usage: %s --diagnose OUT.jsonl COMMIT [--quick | --profiled] CASE...\n", argv[0]);
    return 2;
  }
  Diag x;
  x.d.measured_by = file + " at " + argv[3];
  std::vector<const DiagCase*> todo;
  for (int i = 4; i < argc; ++i) {
    if (std::string(argv[i]) == "--quick") {
      x.quick = true;
      continue;
    }
    if (std::string(argv[i]) == "--profiled") {
      x.profiled = true;
      continue;
    }
    const DiagCase* found = nullptr;
    for (const DiagCase& c : cases)
      if (c.id == argv[i]) found = &c;
    if (!found) {
      std::fprintf(stderr, "diagnose: no case %s\n", argv[i]);
      return 2;
    }
    todo.push_back(found);
  }
  const char* lock = std::getenv("FSLA_GPU_CLOCK_MHZ");
  x.locked_mhz = lock ? std::atoi(lock) : 0;
  CK(cudaGetDeviceProperties(&x.d.prop, 0));
  if (x.d.prop.major != major || (minor >= 0 && x.d.prop.minor != minor)) {
    std::fprintf(stderr, "%s measures cards of compute capability %d.%d; this card is %d.%d\n", file.c_str(), major, minor,
                 x.d.prop.major, x.d.prop.minor);
    return 2;
  }
  CK(cudaDeviceGetAttribute(&x.d.sms, cudaDevAttrMultiProcessorCount, 0));
  CK(cudaDeviceGetAttribute(&x.d.l2, cudaDevAttrL2CacheSize, 0));
  x.d.name = x.d.prop.name;
  const int S = x.d.sms;
  CK(cudaMalloc(&x.d.spans, S * sizeof(Span)));
  CK(cudaMalloc(&x.d.src, kUnits * 16));
  CK(cudaMalloc(&x.d.dst, kUnits * 16));
  CK(cudaMalloc(&x.d.sums, S * kThreads * 4));
  CK(cudaMalloc(&x.stamps, static_cast<size_t>(S) * kStampWords * 8));
  CK(cudaMalloc(&x.err, S * 4));
  CK(cudaMemset(x.err, 0, S * 4));
  CK(cudaMalloc(&x.scratch, kScratchWords * 4));
  fill<<<S * 4, 256>>>(x.d.src, kUnits);
  CK(cudaDeviceSynchronize());
  x.out = std::fopen(argv[2], "a");
  if (!x.out) {
    std::fprintf(stderr, "diagnose: cannot append to %s\n", argv[2]);
    return 2;
  }
  for (const DiagCase* c : todo) {
    std::fprintf(stderr, "case %s\n", c->id.c_str());
    std::fflush(stderr);
    take_checks();
    take_waits();
    CK(cudaMemset(x.err, 0, S * 4));
    x.stopped = false;
    x.nvml_mhz = 0;
    x.counter_ghz.clear();
    if (!c->supported) {
      std::fprintf(x.out, "{\"case\": %s, \"group\": %d, \"tier\": \"%s\", \"device\": %s, \"params\": {%s}, \"quick\": %s, "
                          "\"omitted\": %s, \"checks\": [], \"series\": {}}\n",
                   json_text(c->id).c_str(), c->group, tier_name(c->tier), json_text(x.d.name).c_str(), c->params.c_str(),
                   x.quick ? "true" : "false", json_text(c->about).c_str());
      std::fflush(x.out);
      continue;
    }
    c->run(x, *c);
  }
  std::fclose(x.out);
  return 0;
}

}  // namespace probes
