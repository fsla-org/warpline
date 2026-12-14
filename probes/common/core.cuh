// probes/common/core.cuh -- WHAT EVERY PRIMITIVE SHARES (docs/specs/floor/floor.md#the-probes): the card a program runs on and the
// buffers its primitives share (`Device`), a launch's span on the nanosecond timer and the SM's cycle counter, the TIMED
// LAUNCH (`measure`: kRepeats launches after a warm-up, its check after the last), the bounded waits, the table's words a
// check folds, the checks' observations, and the rows, costs and facts a run writes.
//
// THE PROBE RECORDS OBSERVATIONS; THE CARD'S WRITER JUDGES THEM (probes/record/record_card.py). A result is written with every
// run, the clock each run's cycle counter read and the card's own reported clock (NVML's) while they ran, every count of its
// sweep, its checks' observations (`Checked`: what was compared, how many, how many differed), the waits that gave up, and what
// the probe's own control did (a sweep stopped, measured again, extended); never a verdict (valid, a plateau, a settled clock).
//
// METHOD. A CTA an SM, 512 threads (16 warps). Each launch records, a CTA, the nanosecond timer and the SM's cycle counter at
// its start and end (after a barrier): the launch's SPAN is the last end less the first start on the timer, its CLOCK the
// CTAs' mean cycles over nanoseconds, and a launch's RATE its work over (SMs x span x clock), a cycle an SM; a run is in its
// stream's CANONICAL UNIT (`device_scope`): an SM's own stream's a cycle an SM (at the counter's clock), the device's a
// nanosecond (that rate x the clock x the SMs). THE TIMED LAUNCH (`measure`) is kRepeats launches after a warm-up, every run
// written with its counter's clock. THE SWEEP (`sweep`): a throughput row's primitive is compiled at each of several counts of
// the work a thread or a warp keeps in flight (its loads a trip, its accumulators, its chains: each count a kernel the SASS
// check holds), each count the timed launch, every count written. The probe's own control judges a sweep's PLATEAU in time (an
// SM's own stream's rate a cycle x its counter's clock, the work a nanosecond) to measure a sweep that missed it again or extend
// it one count (`sweep_with`); the writer judges it again from what is written. A COST is in cycles of the SM's own counter,
// kRepeats measurements after a warm-up; a cost of a rate (`global.reduce`) is swept as a row is. Every launch's result is
// compared exactly against the host after the last, and the comparison written.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "nvml.cuh"
#include "warpline/sink.cuh"

namespace probes {

constexpr int kThreads = 512, kRepeats = 5;
//: a warpgroup's threads
constexpr int kWarpgroup = 128;
//: THE FLOATS A THREAD WRITES at most: the tensor loop's 60 accumulators of 4 (`mma_loop<60, 128>`, a warpgroup's CTA)
constexpr int kOutFloats = 240;
//: THE PLATEAU: a sweep's largest count of the work in flight gained no more than this over the count before it (its worst
//: run over the other's best run)
constexpr double kPlateau = 0.01;
//: the counts of a sweep whose clocks are within this of the fastest's ran at one clock but for a throttle (`clocks_agree`)
constexpr double kThrottle = 0.9;
//: the tables: 1 GiB each (2^26 units of 16 bytes)
constexpr uint64_t kUnits = 1ull << 26;

#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t e = (x);                                                                      \
    if (e != cudaSuccess) {                                                                   \
      std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e));                            \
      std::exit(2);                                                                           \
    }                                                                                         \
  } while (0)

struct Span {
  unsigned long long t0, t1, c0, c1;
};

__device__ __forceinline__ unsigned long long timer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void span_begin(Span* s) {
  __syncthreads();
  if (threadIdx.x == 0) {
    s[blockIdx.x].t0 = timer();
    s[blockIdx.x].c0 = clock64();
  }
  __syncthreads();
}

__device__ __forceinline__ void span_end(Span* s) {
  __syncthreads();
  if (threadIdx.x == 0) {
    s[blockIdx.x].c1 = clock64();
    s[blockIdx.x].t1 = timer();
  }
}

//: A BOUNDED WAIT of a kernel on an mbarrier's phase (`bounded`, sm_90 and later; `bounded_test` any): it gives up past kWaitNs
//: nanoseconds of the global timer (far past any wait a measurement makes: the longest, a CTA pair's odd CTA waiting for its
//: whole launch, is milliseconds), counting itself in `g_waits_gave_up`. GIVE-UP IS STICKY: a wait that has waited kStickyNs
//: reads that count and gives up at once where any wait of the card has given up since the host last read it, so a hung
//: kernel's every later wait costs kStickyNs, not kWaitNs, and the launch ends in bounded time. The host reads the count after
//: every launch (`poll_waits`): a timed launch stops at the first that gave up (`measure`), a sweep at that count
//: (`sweep_with`), and the result records it (`waits_gave_up`), its check's observation; the card's writer judges it
//: (probes/record/record_card.py). A wait that gives up lets its kernel run on to its end; what the kernel does then (a load of
//: an accumulator still being written, a free of tensor memory still in use) may fault or hang outside any wait, which the
//: recording bounds by the fact (record_card's `FACT_MIN_S` and the time kept for the facts after it, within `--deadline-s`),
//: the measure it was on lost and the fact run on past it
constexpr unsigned long long kWaitNs = 100ull * 1000 * 1000, kStickyNs = 20ull * 1000;
static __device__ unsigned int g_waits_gave_up;

//: whether `done()` held before the bound (a try first, the timer read only past it: a wait that completes at once costs no
//: more than its try); false where it gave up
template <class Done>
__device__ __forceinline__ bool bounded(Done done) {
  if (done()) return true;
  const unsigned long long t0 = timer();
  //: the card's count of waits that gave up, read once this wait has waited kStickyNs (a load a try, its value read the try
  //: after: no try waits for it)
  unsigned int seen = 0;
#pragma unroll 1
  for (;;) {
    if (done()) return true;
    const unsigned long long waited = timer() - t0;
    if (waited > kWaitNs || seen != 0) break;
    if (waited > kStickyNs) seen = *static_cast<volatile unsigned int*>(&g_waits_gave_up);
  }
  atomicAdd(&g_waits_gave_up, 1u);
  return false;
}

//: a bounded `mbarrier.try_wait.parity` (sm_90 and later: below it a no-op that reports done)
__device__ __forceinline__ bool bounded_wait(uint32_t bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  return bounded([&] {
    uint32_t done;
    asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.b32 %0, 1, 0, p;}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    return done != 0;
  });
#else
  return true;
#endif
}

//: a bounded `mbarrier.test_wait.parity` (sm_80 and later)
__device__ __forceinline__ bool bounded_test(uint32_t bar, uint32_t parity) {
  return bounded([&] {
    uint32_t done;
    asm volatile("{.reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p;}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    return done != 0;
  });
}

//: the waits that gave up, read from the card since the result being measured began (`take_waits` ends it)
inline unsigned long long& waits_seen() {
  static unsigned long long n = 0;
  return n;
}

//: the card's count of waits that gave up added to the result's (and zeroed on the card): the result's count so far
inline unsigned long long poll_waits() {
  unsigned int n = 0;
  CK(cudaMemcpyFromSymbol(&n, g_waits_gave_up, sizeof n));
  if (n) {
    const unsigned int zero = 0;
    CK(cudaMemcpyToSymbol(g_waits_gave_up, &zero, sizeof zero));
    waits_seen() += n;
  }
  return waits_seen();
}

//: the result's count of waits that gave up, taken (the next result's starts at 0)
inline unsigned long long take_waits() {
  const unsigned long long n = poll_waits();
  waits_seen() = 0;
  return n;
}

//: A CHECK'S OBSERVATION: what it compared (`what`), how many it compared (`checked`) and how many differed from the host's
//: expected value (`wrong`); a scalar's expected and observed values in `what`. The probe writes observations; the card's
//: writer and the diagnostics' reader judge them (a check holds where it compared something and nothing differed)
struct Checked {
  std::string what;
  long long checked = 0, wrong = 0;
};

//: the observations the checks have made since the result being measured began (`take_checks` ends it)
inline std::vector<Checked>& check_ledger() {
  static std::vector<Checked> v;
  return v;
}

inline std::vector<Checked> take_checks() {
  std::vector<Checked> v;
  v.swap(check_ledger());
  return v;
}

//: THE PROBE'S OWN CONTROL (never written: the writer judges): whether a result's observations hold, every check comparing
//: something and nothing differing, and no wait giving up; a result that does not is measured no further (no retry, no
//: further count)
inline bool held(const std::vector<Checked>& checks, unsigned long long gave_up, size_t from = 0) {
  if (gave_up || checks.size() <= from) return false;
  for (size_t i = from; i < checks.size(); ++i)
    if (checks[i].checked <= 0 || checks[i].wrong != 0) return false;
  return true;
}

//: the table's 32-bit word at index `w`
__host__ __device__ constexpr uint32_t word_of(uint64_t w) { return static_cast<uint32_t>(w) * 2654435761u + 1u; }

__host__ __device__ inline uint32_t fold(uint64_t e) {
  return word_of(4 * e) + word_of(4 * e + 1) + word_of(4 * e + 2) + word_of(4 * e + 3);
}

__device__ __forceinline__ uint32_t shared_address(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__global__ void fill(uint4* table, uint64_t count) {
  for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < count;
       i += static_cast<uint64_t>(gridDim.x) * blockDim.x)
    table[i] = make_uint4(word_of(4 * i), word_of(4 * i + 1), word_of(4 * i + 2), word_of(4 * i + 3));
}

//: a count of the work in flight a sweep measured at: its runs (each a rate in its canonical unit at the cycle counter's own
//: clock, or a cost's cycles), the clock each run's cycle counter read (`run_clocks`, GHz), the SMs it ran on, and the SM clock
//: NVML reported while its launches ran (`nvml_mhz`, MHz; 0: none). `value` and `clock` are the probe's own control (its best
//: run and that run's clock), never written: the card's writer reads the runs
struct Point {
  int in_flight = 0;
  double value = 0, clock = 0;
  std::vector<double> runs;
  int sms = 0;
  double nvml_mhz = 0;
  std::vector<double> run_clocks;
};

//: whether a stream is the DEVICE's (HBM's and the L2's, the facts' schema's scopes; the copy engine's rows from HBM,
//: `bulk.rows`, a measure in bytes a nanosecond): its rate a nanosecond, every SM at once; else an SM's own, its rate a cycle
//: an SM (the facts' schema's scopes)
inline bool device_scope(const std::string& stream) {
  return stream.rfind("hbm", 0) == 0 || stream.rfind("l2", 0) == 0 || stream.rfind("bulk.", 0) == 0;
}

//: A RESULT'S OBSERVATIONS, a row's and a cost's alike: its checks' observations (`checks`), the waits that gave up in its
//: launches (`waits_gave_up`), and what the probe's own control did: a sweep stopped at a count whose wait gave up
//: (`stopped`), measured again after missing its plateau (`retried`), extended by one more count (`extended`); a sweep to a
//: resource's limit names it (`limit`: its largest count is the most the resource holds); a result of ONE COUNT by design (a
//: chain, an unswept measure: `one_count`). `ok` is the probe's own control (`held`), never written
struct Observed {
  std::vector<Checked> checks;
  //: the sweeps measured before the last (`retried`): each its every count, kept as measured
  std::vector<std::vector<Point>> earlier;
  unsigned long long waits_gave_up = 0;
  bool ok = false, stopped = false, one_count = false;
  int retried = 0, extended = 0;
  std::string limit;
};

//: a row: a stream's rate in its scope's canonical unit (`device_scope`: work a nanosecond, every SM at once; else work a
//: cycle an SM at the cycle counter's clock) (its `extra` the key it is priced by), every run's and the clock each run's counter
//: read, NVML's clock while they ran; a swept row's every count (`sweep`). `rate`, `clock`, `in_flight` and `plateau` are the
//: probe's own control (the best run and count, judged in time: the rate a cycle x the counter's clock is the work a
//: nanosecond, whichever clock a reader settles on), never written: the card's writer judges from the runs
struct Row : Observed {
  std::string stream, extra, probe;
  int sms = 0;
  double rate = 0, clock = 0;
  double nvml_mhz = 0;
  std::vector<double> runs, run_clocks;
  int in_flight = 0;
  bool plateau = false;
  std::vector<Point> sweep;
  Row() = default;
  Row(std::string s, std::string e, std::string p, std::string = "") : stream(std::move(s)), extra(std::move(e)), probe(std::move(p)) {}
  const std::string& label() const { return stream; }
  double clock_of() const { return clock; }
};

//: a cost: one operation's cycles (the probe's control: the least run), every run's and the clock each run's counter read
//: (none where its cycles are no launch's counter's: 0), NVML's clock while they ran; a swept cost's every count
struct Cost : Observed {
  std::string name, extra, probe;
  double cycles = 0;
  double nvml_mhz = 0;
  std::vector<double> runs, run_clocks;
  int in_flight = 0;
  bool plateau = false;
  std::vector<Point> sweep;
  int sms = 0;
  Cost() = default;
  Cost(std::string n, std::string e, std::string p, std::string = "") : name(std::move(n)), extra(std::move(e)), probe(std::move(p)) {}
  const std::string& label() const { return name; }
  //: a cost's runs are compared as they are (cycles: fewer is better), whatever clock they ran at
  double clock_of() const { return 0; }
};

//: a fact the card states of itself (a runtime attribute): its value and what read it
struct Fact {
  std::string name, measured_by;
  long long value = 0;
};

//: THE CARD a program runs on, the buffers its primitives share (the 1 GiB source table, filled with `word_of`'s words, and a
//: destination as large; a word a thread of every CTA; `kOutFloats` floats and 16 words a thread), and what the run writes
struct Device {
  int sms = 0, l2 = 0;
  std::string name, measured_by;
  cudaDeviceProp prop{};
  Span* spans = nullptr;
  uint4 *src = nullptr, *dst = nullptr;
  uint32_t* sums = nullptr;
  float* outf = nullptr;
  uint32_t* outi = nullptr;
  std::vector<Row> rows;
  std::vector<Cost> costs;
  //: the MEASURES (the schema's `measures`: facts no floor prices yet), each a row of its own: a stream's rate in a placement, keyed
  std::vector<Row> measures;
  std::vector<Fact> facts;
};

//: ONE CTA AN SM by its shared memory: the dynamic shared memory a launch asks beside its own static, more than half an SM's
//: (228 KiB on sm_90 and sm_100), so no SM holds two of its CTAs whatever their registers allow (a tensor-memory kernel's two
//: CTAs on one SM would serialize on its 512-column allocation, and two CTA pairs on one TPC share its tensor pipes)
constexpr int kOneCtaSmem = 120 * 1024;

//: a kernel opted in to kOneCtaSmem and the CTAs an SM holds of it at kThreads threads, read back by the occupancy calculator
//: (the check's observation: `compared` with 1)
template <class K>
int one_cta(K kernel) {
  CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kOneCtaSmem));
  int n = 0;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, kThreads, kOneCtaSmem));
  return n;
}

//: a launch's rate: `work` over (CTAs x span x clock), and its clock, from the spans of `ctas` CTAs
inline std::pair<double, double> rate_of(const Device& d, int ctas, double work) {
  std::vector<Span> s(ctas);
  CK(cudaMemcpy(s.data(), d.spans, ctas * sizeof(Span), cudaMemcpyDeviceToHost));
  unsigned long long t0 = ~0ull, t1 = 0;
  double clock = 0;
  for (const Span& x : s) {
    t0 = std::min(t0, x.t0);
    t1 = std::max(t1, x.t1);
    clock += static_cast<double>(x.c1 - x.c0) / static_cast<double>(x.t1 - x.t0) / ctas;
  }
  return {work / (ctas * static_cast<double>(t1 - t0) * clock), clock};
}

//: the one sampler of the card's own SM clock a program shares (CUDA's device 0, the one the program measures: NVML's card of
//: its PCI bus id, whatever `CUDA_VISIBLE_DEVICES` pinned)
inline NvmlClock& nvml_clock() {
  static NvmlClock card(0);
  return card;
}

//: a result's check made and its observations taken: `check()`'s (`counted`'s) and the waits that gave up; `ok` the probe's
//: own control. The words of a check that did not hold go to the log
template <class R, class Check>
void observe(R& r, Check check) {
  const std::string words = check();
  r.checks = take_checks();
  r.waits_gave_up = take_waits();
  r.ok = held(r.checks, r.waits_gave_up);
  if (!r.ok)
    std::fprintf(stderr, "%s%s: %s%s\n", r.label().c_str(), r.extra.c_str(), words.c_str(),
                 r.waits_gave_up ? (", " + std::to_string(r.waits_gave_up) + " waits gave up").c_str() : "");
}

//: THE TIMED LAUNCH: kRepeats launches after a warm-up, each run's rate in the stream's canonical unit (a device's stream's
//: work a nanosecond, the launch's CTAs at once: its rate a cycle an SM x its counter's clock x its CTAs; an SM's own its rate
//: a cycle at its counter's clock) and the clock its counter read, NVML's clock while they ran; `check()` after the last. The
//: launches STOP at the first after which a wait had given up (`poll_waits`: a hung kernel is measured once, its runs fewer
//: than kRepeats). The probe's own best (`rate`, `clock`) is the run that did the most work a nanosecond
template <class Launch, class Check>
Row measure(const Device& d, int ctas, double work, Row row, Launch launch, Check check) {
  const bool device = device_scope(row.stream);
  take_checks();
  take_waits();
  launch();
  CK(cudaDeviceSynchronize());
  CK(cudaGetLastError());
  bool hung = poll_waits() > 0;
  NvmlClock& card = nvml_clock();
  card.start();
  for (int i = 0; i < kRepeats && !hung; ++i) {
    launch();
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    auto [rate, clock] = rate_of(d, ctas, work);
    const double value = device ? rate * clock * ctas : rate;
    row.runs.push_back(value);
    row.run_clocks.push_back(clock);
    if (value * (device ? 1.0 : clock) > row.rate * (device ? 1.0 : row.clock)) {
      row.rate = value;
      row.clock = clock;
    }
    hung = poll_waits() > 0;
  }
  row.nvml_mhz = card.stop();
  row.sms = ctas;
  observe(row, check);
  return row;
}

//: THE PLATEAU of a sweep's points (in the order of their counts, rising), the probe's own control (when to measure again or
//: extend; the card's writer judges the plateau itself): the best (`higher`: the largest value, else the least) is below the
//: largest count, or the largest count's worst run is within kPlateau of the best run of any smaller count
inline bool plateau_of(const std::vector<Point>& p, bool higher) {
  if (p.size() < 2 || p.back().runs.empty()) return false;
  size_t best = 0;
  for (size_t i = 1; i < p.size(); ++i)
    if (higher ? p[i].value > p[best].value : p[i].value < p[best].value) best = i;
  if (best + 1 < p.size()) return true;
  const std::vector<double>& last = p.back().runs;
  double before = higher ? 0 : 1e300;
  for (size_t i = 0; i + 1 < p.size(); ++i)
    for (double x : p[i].runs) before = higher ? std::max(before, x) : std::min(before, x);
  if (higher) return *std::min_element(last.begin(), last.end()) <= before * (1 + kPlateau);
  return *std::max_element(last.begin(), last.end()) >= before * (1 - kPlateau);
}

//: whether a sweep's counts ran at clocks within kThrottle of the fastest's: the card's clock moved between them (a power
//: throttle: heavy tensor rows ran 1.71 to 1.80 GHz at one lock), which the work in time follows and the work in flight does not
inline bool clocks_agree(const std::vector<Point>& p) {
  double lo = 1e300, hi = 0;
  for (const Point& x : p) {
    lo = std::min(lo, x.clock);
    hi = std::max(hi, x.clock);
  }
  return hi > 0 && lo >= kThrottle * hi;
}

//: a swept result's every count, the probe's best (judged in time for an SM's own stream: the work a nanosecond) and whether it
//: plateaued (its own control); a count whose observations did not hold fails the result (no retry), its observations the
//: result's, every count's checks kept
template <class R>
void swept(R& out, std::vector<std::optional<R>>& each, double R::*value, bool higher, bool in_time = false) {
  std::vector<Point> points, timed;
  const R* best = nullptr;
  const R* failed = nullptr;
  const auto score = [&](const R& r) { return (r.*value) * (in_time ? r.clock_of() : 1.0); };
  std::vector<Checked> checks;
  unsigned long long gave_up = 0;
  for (const auto& r : each) {
    if (!r) continue;
    points.push_back({r->in_flight, (*r).*value, r->clock_of(), r->runs, r->sms, r->nvml_mhz, r->run_clocks});
    std::vector<double> runs;
    for (size_t i = 0; i < r->runs.size(); ++i)
      runs.push_back(r->runs[i] * (!in_time ? 1.0 : i < r->run_clocks.size() ? r->run_clocks[i] : r->clock_of()));
    timed.push_back({r->in_flight, score(*r), r->clock_of(), runs, r->sms, r->nvml_mhz, r->run_clocks});
    for (Checked c : r->checks) {
      c.what = "at " + std::to_string(r->in_flight) + " in flight: " + c.what;
      checks.push_back(std::move(c));
    }
    gave_up += r->waits_gave_up;
    if (!r->ok && !failed) failed = &*r;
    if (!best || (higher ? score(*r) > score(*best) : score(*r) < score(*best))) best = &*r;
  }
  if (!best) return;
  out = *best;
  out.sweep = points;
  out.checks = checks;
  out.waits_gave_up = gave_up;
  out.plateau = plateau_of(timed, higher) || (in_time && clocks_agree(points) && plateau_of(points, higher));
  out.ok = !failed;
}

//: THE MARGINAL POINT: a sweep that misses its plateau is measured again at once, the whole sweep, up to this many times more
//: (each time the test the same: kPlateau stands). A sweep the noise of its runs failed passes again (the H100's recordings
//: missed about 1 sweep in 1,200 this way, a count 1% low at one lock and at none of the other seven); one the hardware still
//: lifts fails every time. Two retries bound the cost at three times the sweep's own time on the few that miss
constexpr int kRetries = 2;

//: THE SWEEP of a row: `each(std::integral_constant<int, N>{})` the timed launch (`measure`) of the primitive compiled at N
//: of the work in flight, for each N of `Counts` (rising), or no row where N does not fit the card; every N's written
//: (`sweep`). THE PROBE'S OWN CONTROL, judged while the card is still the program's: a sweep still rising at its last count is
//: EXTENDED by one more count where its primitive allows one (`EXTRA`, 0: none; `extended`), a sweep that missed its plateau is
//: measured again, whole, up to kRetries times (`retried`), the last measured kept; a sweep STOPS at a count whose wait gave
//: up (`stopped`: the counts after it are not measured), and a count whose check did not hold is not measured again. A sweep
//: to a resource's LIMIT (`LIMIT`, `sweep_to_limit`) names it (`limit`) and is not measured again for rising there. The card's
//: writer judges the plateau from the counts written
template <const char* LIMIT, int EXTRA, int... Counts, class Each>
std::optional<Row> sweep_with(Each each) {
  bool stop = false;
  const auto count_of = [&](auto n) -> std::optional<Row> {
    if (stop) return std::nullopt;
    std::optional<Row> r = each(n);
    if (r) {
      r->in_flight = decltype(n)::value;
      stop = r->waits_gave_up > 0;
    }
    return r;
  };
  bool extend = false;
  std::vector<std::vector<Point>> earlier;
  const auto measured = [&] {
    std::vector<std::optional<Row>> rows;
    (rows.push_back(count_of(std::integral_constant<int, Counts>{})), ...);
    if constexpr (EXTRA > 0)
      if (extend) rows.push_back(count_of(std::integral_constant<int, EXTRA>{}));
    return rows;
  };
  const auto judged = [&](std::vector<std::optional<Row>>& rows) {
    Row out;
    const bool own = std::any_of(rows.begin(), rows.end(), [](const auto& r) { return r && !device_scope(r->stream); });
    swept(out, rows, &Row::rate, true, own);
    return out;
  };
  std::vector<std::optional<Row>> rows = measured();
  Row out = judged(rows);
  if (out.sweep.empty()) return std::nullopt;
  const auto rising = [&] { return !out.plateau && out.in_flight == out.sweep.back().in_flight; };
  int retried = 0;
  while (!out.plateau && out.ok && !(LIMIT != nullptr && rising())) {
    if (EXTRA > 0 && !extend && rising()) {
      extend = true;
      if constexpr (EXTRA > 0) rows.push_back(count_of(std::integral_constant<int, EXTRA>{}));
    } else if (retried < kRetries) {
      ++retried;
      earlier.push_back(out.sweep);
      rows = measured();
    } else {
      break;
    }
    out = judged(rows);
  }
  out.retried = retried;
  out.earlier = earlier;
  out.extended = extend ? EXTRA : 0;
  out.stopped = stop;
  if (LIMIT != nullptr) out.limit = LIMIT;
  return out;
}

template <int... Counts, class Each>
std::optional<Row> sweep(Each each) {
  return sweep_with<nullptr, 0, Counts...>(each);
}

//: THE SWEEP EXTENDING ONE MORE COUNT, `EXTRA`, where it is still rising at its last (a count the primitive allows within its
//: registers and its memory, measured only where the others did not reach the plateau)
template <int EXTRA, int... Counts, class Each>
std::optional<Row> sweep_extending(Each each) {
  return sweep_with<nullptr, EXTRA, Counts...>(each);
}

//: THE SWEEP TO A RESOURCE'S LIMIT: as `sweep`, the largest count the most the resource holds (a warpgroup's registers: no
//: larger count compiles without spilling), named (`limit`): a row still rising there is the most a kernel that keeps that
//: many in flight does, which a larger count of the work in flight cannot raise (the card's writer judges it so)
inline constexpr char kRegisters[] = "registers";
template <int... Counts, class Each>
std::optional<Row> sweep_to_limit(Each each) {
  return sweep_with<kRegisters, 0, Counts...>(each);
}

//: A RESULT OF ONE COUNT (`count`: a chain's 1, an unswept measure's chains or batch): its one count written as its sweep,
//: `one_count` (nothing to sweep: the writer takes the count as its plateau)
template <class R>
std::optional<R> one_count(std::optional<R> r, int count) {
  if (!r) return r;
  r->in_flight = count;
  r->sweep = {Point{count, r->rate, r->clock, r->runs, r->sms, r->nvml_mhz, r->run_clocks}};
  r->plateau = true;
  r->one_count = true;
  return r;
}

//: A CHAIN'S ROW: `each(std::integral_constant<int, 1>{})` the timed launch of a primitive whose steps form one dependent
//: chain a warp (a warpgroup): one step in flight, nothing to sweep (`one_count`)
template <class Each>
std::optional<Row> chained(Each each) {
  return one_count(each(std::integral_constant<int, 1>{}), 1);
}

//: THE SWEEP of a cost of a rate: as a row's, the least N's cycles the probe's best; a count whose wait gave up stops it
template <int... Counts, class Each>
std::optional<Cost> sweep_cost(Each each) {
  std::vector<std::optional<Cost>> costs;
  bool stop = false;
  (costs.push_back([&]() -> std::optional<Cost> {
     if (stop) return std::nullopt;
     std::optional<Cost> c = each(std::integral_constant<int, Counts>{});
     if (c) {
       c->in_flight = Counts;
       stop = c->waits_gave_up > 0;
     }
     return c;
   }()),
   ...);
  Cost out;
  swept(out, costs, &Cost::cycles, false);
  if (out.sweep.empty()) return std::nullopt;
  out.stopped = stop;
  return out;
}

//: a cost's check made (`words`, its `counted`'s: the observations already in the ledger) and its observations taken
inline Cost finish(Cost c, const std::string& words) {
  observe(c, [&] { return words; });
  return c;
}

//: A CHECK'S OBSERVATION (`Checked`) made: `wrong` of `checked` differed (`what` they are); its words returned, for the log
inline std::string counted(long long wrong, long long checked, const std::string& what) {
  check_ledger().push_back({what, checked, wrong});
  return std::to_string(wrong) + " of " + std::to_string(checked) + " " + what + " differ";
}

//: a scalar check's observation: the value observed against the value expected, both in `what`
inline std::string compared(const std::string& what, long long observed, long long expected) {
  return counted(observed != expected ? 1 : 0, 1,
                 what + ": observed " + std::to_string(observed) + ", expected " + std::to_string(expected));
}

inline std::string json_text(const std::string& s) {
  std::string out = "\"";
  for (char c : s) out += (c == '"' || c == '\\') ? std::string("\\") + c : std::string(1, c);
  return out + "\"";
}

//: each thread's sum of the words it read: `reps` x the words of the units `base + i`, i = tid mod 512, i < `slice`; OWN, a
//: CTA's own slice (base `b * slice`), else every CTA the table's first `slice` units
inline std::string sums_check(const Device& d, uint64_t slice, int own, int reps, int ctas) {
  std::vector<uint32_t> got(ctas * kThreads);
  CK(cudaMemcpy(got.data(), d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0;
  std::vector<uint32_t> shared(kThreads, 0);
  if (!own)
    for (uint64_t i = 0; i < slice; ++i) shared[i % kThreads] += fold(i);
  for (int b = 0; b < ctas; ++b)
    for (int t = 0; t < kThreads; ++t) {
      uint32_t want = shared[t];
      if (own) {
        want = 0;
        for (uint64_t i = t; i < slice; i += kThreads) want += fold(b * slice + i);
      }
      wrong += got[b * kThreads + t] != want * static_cast<uint32_t>(reps);
    }
  return counted(wrong, static_cast<long long>(ctas) * kThreads, "threads' sums of the words read");
}

//: the destination's units against their index's words (a write) or the source's, which are the same (a copy)
inline std::string table_check(const Device& d, uint64_t units) {
  std::vector<uint4> got(units);
  CK(cudaMemcpy(got.data(), d.dst, units * 16, cudaMemcpyDeviceToHost));
  long long wrong = 0;
  for (uint64_t e = 0; e < units; ++e)
    wrong += got[e].x != word_of(4 * e) || got[e].y != word_of(4 * e + 1) || got[e].z != word_of(4 * e + 2) ||
             got[e].w != word_of(4 * e + 3);
  return counted(wrong, static_cast<long long>(units), "units written");
}

}  // namespace probes
