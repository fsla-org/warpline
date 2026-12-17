// probes/common/diag_observer.cuh -- GROUP 8, AN OBSERVER UNDER LOAD (docs/specs/probes/diagnostics.md#the-groups-sm_100a): what a
// warp's dependent SHFL, LDS or S2R costs while its neighbours issue scattered accesses and reductions. One CTA an SM of 16
// warps: OBSERVER warps 0 to 3 (one a sub-core, warp % 4), TRAFFIC warps 4 to 3 + T (T 4, 8 or 12, on all four sub-cores), the
// rest resident and waiting at the span's end. The observers run `trips` trips of their chain and raise the CTA's flag when the
// last ends; the traffic warps run until they read it (one shared load a trip, the traffic's own: no observer trip loads a
// status word), so no generator ends before the observers do; each role's first start and last end are stamped (the overlap).
//
// OBSERVERS (the same loop, instruction for instruction, under every traffic: the SASS check holds each kernel's observer loop
// to its count): BFLY, x = shfl.bfly(x, 1) + 1, a dependent chain; LDS, a conflict-free shared pointer chase (each lane its own
// bank); IDX.G, the pair of SHFL.IDX reading one ready factor v into two independent registers (lanes + 1 and + 5), G 0, 8 or
// 24 independent IMAD (z = z z + 1, a chain of their own) between the pair and its first use, v = (a ^ b) + 1 the next trip's factor
// (S2R, x = (x ^ %tid.x) + 1, is the step's form, but the assembler hoists the read: no case runs it). Every result checked
// against the host's warp.
// TRAFFIC (each warp 8 independent accesses a trip, the same lanes, issue slots, shared landings and commit placement in every
// form): IDLE (the traffic warps wait with the rest: the control), ARITH (8 independent FFMA chains: the scheduler's
// competition alone), and THE MATCHED COPIES first: `cp.async.cg` and `cp.async.ca` of 16 bytes a lane (the policy each emits
// held by the build: LDGSTS.E.BYPASS.128 against LDGSTS.E.128), into the warp's own shared slots indexed by trip and lane, a
// commit group a trip waited the trip after, each ADJACENT or SCATTERED over the same address set (lane l at element 32 t + l,
// or 32 l + t: the strides runtime values, one SASS for both), on two WORKING SETS (`l2`, 512 KiB an SM, beyond its L1 and
// under the L2 across 148 SMs; `l1`, one 16 KiB set a warp, reused; the shared-memory carveout the diagnostics' fixed one);
// then the 4-byte `cp.async.ca`, the 4-byte LDG (a word a lane, summed) and `red.global.add.v2.f32` at both spreads, a
// same-address read (every lane one element) and colliding reductions (every CTA's warp one window) as controls.
#pragma once
#include <string>

#include "diagnose.cuh"

namespace probes {

enum ObsKind : int { kObsBfly = 0, kObsLds = 1, kObsIdx0 = 2, kObsIdx8 = 3, kObsIdx24 = 4, kObsS2r = 5 };
constexpr const char* kObsNames[] = {"shfl.bfly", "lds.chase", "shfl.idx_pair.gap0", "shfl.idx_pair.gap8", "shfl.idx_pair.gap24",
                                     "s2r.tid"};
//: THE TRAFFIC: an op (its SASS held by the build: the policy each emits) of a fixed width a lane, 8 independent a trip a warp
enum TrafficKind : int { kIdle = 0, kArith = 1, kCopyCg16 = 2, kCopyCa16 = 3, kCopyCa4 = 4, kLdg4 = 5, kRedg = 6 };
constexpr const char* kTrafficNames[] = {"idle", "arith", "cp.async.cg.16", "cp.async.ca.16", "cp.async.ca.4", "ldg.4", "redg.f32x2"};
__host__ __device__ constexpr int traffic_bytes(int op) { return op == kCopyCg16 || op == kCopyCa16 ? 16 : op == kRedg ? 8 : 4; }
//: THE ADDRESS SET: a SET of 32 x 32 elements of the op's width; at a warp's k-th access lane l reads element t sa + l sb of set
//: (k / 32) % sets, t = k % 32: ADJACENT (sa 32, sb 1: lanes on consecutive elements) or SCATTERED (sa 1, sb 32: lanes 32
//: elements apart, at least 128 bytes), the same set walked in both orders, the strides runtime values so the SASS is one; SAME
//: (sa = sb = 0) every lane one element; a warp's window `sets` sets (WORKING SETS: `l2`, 512 KiB an SM over its traffic warps,
//: beyond the L1; `l1`, one set a warp, reused), its own, or (COLLIDE) every CTA's warp the same
constexpr int kObsBatch = 8, kObsSteps = 32, kObsElements = 1024;
enum Spread : int { kAdjacent = 0, kScattered = 1, kSame = 2 };
constexpr const char* kSpreadNames[] = {"adjacent", "scattered", "same"};
//: a traffic warp's sets: `l2` 512 KiB an SM over T warps, down to a power of two (of 16 KiB sets: the 16-byte ops' 8, 4 and 2 at
//: T 4, 8, 12), `l1` one
__host__ __device__ constexpr int obs_sets(int op, int traffic, bool l1) {
  int n = l1 ? 1 : (512 * 1024) / traffic / (kObsElements * traffic_bytes(op)), p = 1;
  while (2 * p <= n) p *= 2;   // a power of two: a set's index a mask, no division in the trip
  return p;
}

__host__ __device__ constexpr int obs_gap(int obs) { return obs == kObsIdx8 ? 8 : obs == kObsIdx24 ? 24 : 0; }

//: ONE OBSERVER STEP of OBS on x (`z` the gap's own chain); `chase` the LDS's
template <int OBS>
__device__ __forceinline__ void obs_step(uint32_t& x, uint32_t& z) {
  if constexpr (OBS == kObsBfly) {
    asm volatile("{\n\t.reg .b32 t;\n\tshfl.sync.bfly.b32 t, %0, 1, 0x1f, 0xffffffff;\n\tadd.u32 %0, t, 1;\n\t}" : "+r"(x));
  } else if constexpr (OBS == kObsLds) {
    asm volatile("ld.volatile.shared.u32 %0, [%0];" : "+r"(x)::"memory");
  } else if constexpr (OBS == kObsS2r) {
    asm volatile("{\n\t.reg .b32 t;\n\tmov.u32 t, %%tid.x;\n\txor.b32 %0, %0, t;\n\tadd.u32 %0, %0, 1;\n\t}" : "+r"(x));
  } else {
    uint32_t a, b;
    asm volatile("shfl.sync.idx.b32 %0, %2, %3, 0x1f, 0xffffffff;\n\tshfl.sync.idx.b32 %1, %2, %4, 0x1f, 0xffffffff;"
                 : "=r"(a), "=r"(b) : "r"(x), "r"((threadIdx.x + 1) & 31), "r"((threadIdx.x + 5) & 31));
#pragma unroll
    for (int i = 0; i < obs_gap(OBS); ++i) asm volatile("mad.lo.u32 %0, %0, %0, 1;" : "+r"(z));
    asm volatile("{\n\t.reg .b32 t;\n\txor.b32 t, %1, %2;\n\tadd.u32 %0, t, 1;\n\t}" : "=r"(x) : "r"(a), "r"(b));
  }
}

//: the host's warp of OBS: each lane's x after `steps` steps from x0 (the LDS's chase: its slot after `steps` hops)
inline std::vector<uint32_t> obs_host(int obs, long long steps, const std::vector<uint32_t>& x0, int warp) {
  std::vector<uint32_t> x = x0;
  if (obs == kObsLds) {
    for (int l = 0; l < 32; ++l) x[l] = static_cast<uint32_t>((steps % kObsSteps) * 32 * 4 + 4 * l);
    return x;
  }
  for (long long t = 0; t < steps; ++t) {
    std::vector<uint32_t> y(32);
    for (int l = 0; l < 32; ++l) {
      if (obs == kObsBfly) y[l] = x[l ^ 1] + 1;
      else if (obs == kObsS2r) y[l] = (x[l] ^ static_cast<uint32_t>(32 * warp + l)) + 1;
      else y[l] = (x[(l + 1) & 31] ^ x[(l + 5) & 31]) + 1;
    }
    x = y;
  }
  return x;
}

//: THE KERNEL: observers OBS on warps 0-3, TRAFFIC on warps 4 to 3 + `traffic` (each its window of `sets` sets in `table`, a
//: CTA's own or, `collide`, every CTA's warp the same), the flag raised by the last observer; out: an observer lane's x and its
//: gap chain's z, a traffic lane's sum and its warp's trips. Stamps (ns): 0-3 an observer's start, 4-7 its end, 8 the traffic's
//: first start, 9 its last end
template <int OBS, int TRAFFIC>
__global__ void __launch_bounds__(kThreads, 1) obs_kernel(int trips, int traffic, int sa, int sb, int sets, int collide,
                                                          uint8_t* table, uint32_t* out, unsigned long long* st, Span* s) {
  __shared__ uint32_t chase[kObsSteps * 32];
  __shared__ __align__(16) uint32_t slots[12][2][kObsBatch][32][4];
  __shared__ int ended;
  __shared__ volatile int flag;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int i = threadIdx.x; i < kObsSteps * 32; i += kThreads)
    chase[i] = static_cast<uint32_t>(__cvta_generic_to_shared(chase)) + 4u * ((i / 32 + 1) % kObsSteps * 32 + i % 32);
  if (threadIdx.x == 0) {
    ended = 0;
    flag = 0;
  }
  __syncthreads();
  span_begin(s);
  //: the observers' branch by a vote, so the assembler knows it uniform (a shuffle under a branch it cannot prove uniform is
  //: compiled twice, a converged form and a fallback)
  if (__all_sync(0xffffffffu, w < 4)) {
    uint32_t x = OBS == kObsLds ? static_cast<uint32_t>(__cvta_generic_to_shared(chase)) + 4u * lane : word_of(threadIdx.x);
    uint32_t z = threadIdx.x;
    if (lane == 0) stamp_ns(st, w, s);
#pragma unroll 1
    for (int t = 0; t < trips; ++t) {
#pragma unroll
      for (int k = 0; k < kObsSteps; ++k) obs_step<OBS>(x, z);
    }
    if (lane == 0) stamp_ns(st, 4 + w, s);
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(chase));
    out[(blockIdx.x * kThreads + threadIdx.x) * 2] = OBS == kObsLds ? x - base : x;
    out[(blockIdx.x * kThreads + threadIdx.x) * 2 + 1] = z;
    __syncwarp();
    if (lane == 0 && atomicAdd(&ended, 1) == 3) flag = 1;
  } else if (w < 4 + traffic && TRAFFIC != kIdle) {
    const int tw = w - 4;
    constexpr int width = traffic_bytes(TRAFFIC), set_bytes = kObsElements * width;
    if (lane == 0 && tw == 0) stamp_ns(st, 8, s);
    //: the warp's window, its offset 32-bit (at most 148 x 12 x 512 KiB) and its sets a mask
    uint8_t* mine = table + ((collide ? 0u : blockIdx.x) * 12u + static_cast<uint32_t>(tw)) * static_cast<uint32_t>(sets) * set_bytes;
    const uint32_t set_mask = static_cast<uint32_t>(sets) - 1;
    uint32_t sum = 0, n = 0;
    float f[kObsBatch];
#pragma unroll
    for (int j = 0; j < kObsBatch; ++j) f[j] = static_cast<float>(lane + j);
#pragma unroll 1
    while (!flag) {
#pragma unroll
      for (int j = 0; j < kObsBatch; ++j) {
        const uint32_t k = n * kObsBatch + j, t = k % 32, set = (k / 32) & set_mask;
        uint8_t* at = mine + set * set_bytes + (t * sa + lane * sb) * width;
        if constexpr (TRAFFIC == kArith) {
          asm volatile("fma.rn.f32 %0, %0, 0f3F800000, 0f3F800000;" : "+f"(f[j]));
        } else if constexpr (TRAFFIC == kLdg4) {
          uint32_t v;
          asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(at) : "memory");
          sum += v;
        } else if constexpr (TRAFFIC == kCopyCg16) {
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(&slots[tw][n & 1][j][lane][0]))),
                       "l"(at) : "memory");
        } else if constexpr (TRAFFIC == kCopyCa16) {
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(&slots[tw][n & 1][j][lane][0]))),
                       "l"(at) : "memory");
        } else if constexpr (TRAFFIC == kCopyCa4) {
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(&slots[tw][n & 1][j][lane][0]))),
                       "l"(at) : "memory");
        } else if constexpr (TRAFFIC == kRedg) {
          asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(at), "f"(1.0f), "f"(1.0f) : "memory");
        }
      }
      if constexpr (TRAFFIC == kCopyCg16 || TRAFFIC == kCopyCa16 || TRAFFIC == kCopyCa4) {
        asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 1;" ::: "memory");
      }
      ++n;
    }
    if constexpr (TRAFFIC == kCopyCg16 || TRAFFIC == kCopyCa16 || TRAFFIC == kCopyCa4) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      sum = slots[tw][(n - 1) & 1][kObsBatch - 1][lane][0];
    }
    if constexpr (TRAFFIC == kArith) {
#pragma unroll
      for (int j = 0; j < kObsBatch; ++j) sum += __float_as_uint(f[j]);
    }
    if (lane == 0) stamp_ns(st, 9, s);
    out[(blockIdx.x * kThreads + threadIdx.x) * 2] = sum;
    out[(blockIdx.x * kThreads + threadIdx.x) * 2 + 1] = n;
  }
  span_end(s);
}

using ObsKernel = void (*)(int, int, int, int, int, int, uint8_t*, uint32_t*, unsigned long long*, Span*);

template <int OBS>
ObsKernel obs_of(int traffic) {
  switch (traffic) {
    case kIdle: return obs_kernel<OBS, kIdle>;
    case kArith: return obs_kernel<OBS, kArith>;
    case kCopyCg16: return obs_kernel<OBS, kCopyCg16>;
    case kCopyCa16: return obs_kernel<OBS, kCopyCa16>;
    case kCopyCa4: return obs_kernel<OBS, kCopyCa4>;
    case kLdg4: return obs_kernel<OBS, kLdg4>;
    default: return obs_kernel<OBS, kRedg>;
  }
}

inline ObsKernel obs_kernel_of(int obs, int traffic) {
  switch (obs) {
    case kObsBfly: return obs_of<kObsBfly>(traffic);
    case kObsLds: return obs_of<kObsLds>(traffic);
    case kObsIdx0: return obs_of<kObsIdx0>(traffic);
    case kObsIdx8: return obs_of<kObsIdx8>(traffic);
    default: return obs_of<kObsIdx24>(traffic);
  }
}

//: AN OBSERVER CASE: p = {observer, traffic, traffic warps, spread, the L1 working set (1) or the L2's (0), collide}. The table
//: (the destination's first 64 MiB) holds bytes 1, the reductions' windows zeroed
inline void obs_case(Diag& x, const DiagCase& c) {
  const int obs = static_cast<int>(c.p[0]), traffic = static_cast<int>(c.p[1]), T = static_cast<int>(c.p[2]),
            spread = static_cast<int>(c.p[3]), collide = static_cast<int>(c.p[5]);
  const bool l1 = c.p[4] != 0;
  const int S = x.d.sms, trips = x.quick ? 8 : 2048, sets = obs_sets(traffic, T, l1);
  const int sa = spread == kAdjacent ? 32 : spread == kScattered ? 1 : 0, sb = spread == kAdjacent ? 1 : spread == kScattered ? 32 : 0;
  Result r;
  r.c = &c;
  ObsKernel k = obs_kernel_of(obs, traffic);
  occupy(k);
  const size_t table_bytes = static_cast<size_t>(S) * 12 * sets * kObsElements * traffic_bytes(traffic);
  uint8_t* table = reinterpret_cast<uint8_t*>(x.d.dst);
  CK(cudaMemset(table, traffic == kRedg ? 0 : 1, table_bytes));
  uint32_t* out = x.scratch;
  std::vector<Sample> t = timed(x, S, [&] {
    k<<<S, kThreads, kDiagOccupy>>>(trips, T, sa, sb, sets, collide, table, out, x.stamps, x.d.spans);
  }, kDiagRepeats, true);
  std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads * 2);
  CK(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0, traffic_trips = 0;
  const long long steps = static_cast<long long>(trips) * kObsSteps;
  for (int w = 0; w < 4; ++w) {
    std::vector<uint32_t> x0(32);
    for (int l = 0; l < 32; ++l) x0[l] = word_of(static_cast<uint64_t>(32 * w + l));
    const std::vector<uint32_t> want = obs_host(obs, steps, x0, w);
    for (int cta = 0; cta < S; ++cta)
      for (int l = 0; l < 32; ++l, ++checked) wrong += got[(static_cast<size_t>(cta) * kThreads + 32 * w + l) * 2] != want[l];
  }
  r.check(counted(wrong, checked, "observer lanes' results against the host's warp"));
  wrong = checked = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int tw = 0; tw < T && traffic != kIdle; ++tw)
      for (int l = 0; l < 32; ++l, ++checked) {
        const size_t i = (static_cast<size_t>(cta) * kThreads + 32 * (4 + tw) + l) * 2;
        const uint32_t n = got[i + 1], v = got[i];
        if (l == 0) traffic_trips += n;
        uint32_t want = v;
        if (traffic == kLdg4) want = n * kObsBatch * 0x01010101u;
        else if (traffic == kCopyCg16 || traffic == kCopyCa16 || traffic == kCopyCa4) want = 0x01010101u;
        else if (traffic == kArith) {
          want = 0;
          for (int j = 0; j < kObsBatch; ++j) {
            const float f = static_cast<float>(l + j) + static_cast<float>(n);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            want += u;
          }
        }
        wrong += v != want || n == 0;
      }
  r.check(counted(wrong, checked, "traffic lanes' sums (loads of ones, a landed copy's word, the FFMA chains) and every traffic "
                                  "warp ran a trip"));
  if (traffic == kRedg) {
    //: the last launch's reductions: 2.0 a lane an access, summed over the windows (exact: each word at most 2^24)
    std::vector<float> sums(table_bytes / 4);
    CK(cudaMemcpy(sums.data(), table, table_bytes, cudaMemcpyDeviceToHost));
    double total = 0;
    for (float v : sums) total += v;
    r.member("reduced_total", json_number(total));
  }
  r.check(waits_check(x, S));
  const auto most = [](const Sample& a, int first, int n) {
    double m = 0;
    for (int i = first; i < first + n; ++i)
      if (!std::isnan(a.stamps[i])) m = std::max(m, a.stamps[i]);
    return m;
  };
  r.add("observer_cycles_per_step", "an observer warp's cycles a dependent step (a pair, the IDX forms), its own start to its end",
        cycles(x, t, static_cast<double>(steps), [&](const Sample& a) { return most(a, 4, 4) - most(a, 0, 4); }));
  if (traffic != kIdle) {
    r.add("traffic_end_after_observers_ns", "the traffic's last end less the observers' last end (the overlap: >= 0 where the "
          "traffic ran the whole observation)", cycles(x, t, card_ghz(x), [&](const Sample& a) { return a.stamps[9] - most(a, 4, 4); }));
    std::vector<double> rate;
    for (const Sample& a : t)
      rate.push_back(static_cast<double>(traffic_trips) / S * kObsBatch / (a.ns * card_ghz(x)));
    r.add("traffic_per_cycle", "the traffic's warp instructions a cycle an SM (8 a trip a warp, the last launch's trips over each "
          "launch's span)", rate);
  }
  r.member("trips", std::to_string(trips));
  r.member("window_bytes_a_warp", std::to_string(static_cast<size_t>(sets) * kObsElements * traffic_bytes(traffic)));
  r.member("footprint_bytes_an_sm", std::to_string(static_cast<size_t>(T) * sets * kObsElements * traffic_bytes(traffic)));
  write_result(x, r);
}

}  // namespace probes
