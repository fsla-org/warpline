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
// THE COPY ENGINE'S GATHER (`gather4.16`): the same 16-byte elements the 16-byte cells fetch, in the same order, landed in shared
// memory by `cp.async.bulk.tensor.2d ... tile::gather4` (bulkrows.cuh's tensor map: the table as rows of 16 bytes, an element a
// row), eight four-row gathers an access from the traffic warp's first lane, a trip's 4 KiB on one mbarrier (expect_tx), the
// trip before waited after a trip issues (two in flight, each landing 64 bytes a 128-byte slot: 8 KiB a trip, T 4 alone fits).
// REMOTE (`.remote`): the 16-byte copies from OTHER SMs alone: every fourth CTA (blockIdx % 4 == 0) runs the observers and no
// traffic warp, the other CTAs the traffic warps and no observer, at T warps an SM as the local cells, until the last observer
// CTA has counted itself into a global word (each traffic trip reads it); the L2 shared, nothing on the observer's SM.
// PACED (`.paced`): the traffic warps' trips spaced by a PACE, `pace` cycles from a trip's start to the next's (the SM's clock,
// a `nanosleep` and the clock read between), so cells whose unpaced rates differ (adjacent against scattered) run at the same
// warp instructions a cycle: the pace is the case's (`pace_cycles`), each warp's smallest trip spacing is held to it exactly
// (no trip started early) and its mean spacing is a series (the pace kept: the paced cells' rates match only where every cell
// kept it); the paced arithmetic stream is the pacing's own control.
// THE CHECKS: every observer lane's result and its gap chain against the host's warp (an idle control's checks: its observers'
// own), every traffic lane against its loads of ones, its landed word or its FFMA chains (a case without traffic compares none:
// no check that compares nothing).
#pragma once
#include <string>

#include "bulkrows.cuh"
#include "diagnose.cuh"

namespace probes {

enum ObsKind : int { kObsBfly = 0, kObsLds = 1, kObsIdx0 = 2, kObsIdx8 = 3, kObsIdx24 = 4, kObsS2r = 5 };
constexpr const char* kObsNames[] = {"shfl.bfly", "lds.chase", "shfl.idx_pair.gap0", "shfl.idx_pair.gap8", "shfl.idx_pair.gap24",
                                     "s2r.tid"};
//: THE TRAFFIC: an op (its SASS held by the build: the policy each emits) of a fixed width a lane, 8 independent a trip a warp
enum TrafficKind : int { kIdle = 0, kArith = 1, kCopyCg16 = 2, kCopyCa16 = 3, kCopyCa4 = 4, kLdg4 = 5, kRedg = 6, kGather4 = 7 };
constexpr const char* kTrafficNames[] = {"idle", "arith", "cp.async.cg.16", "cp.async.ca.16", "cp.async.ca.4", "ldg.4", "redg.f32x2",
                                         "gather4.16"};
__host__ __device__ constexpr int traffic_bytes(int op) {
  return op == kCopyCg16 || op == kCopyCa16 || op == kGather4 ? 16 : op == kRedg ? 8 : 4;
}
//: THE TRAFFIC'S PLACE AND PACE (a kernel's MODE, a template argument: the unpaced local cells' traffic compiles as it did):
//: PACED its trips spaced by the case's pace; REMOTE the traffic on other SMs than the observers'
constexpr int kObsPaced = 1, kObsRemote = 2;
//: and the reductions' own pacing (the carry's second request): SPIN, one reduction at most every `pace` cycles a warp, the wait INDEPENDENT REGISTER ARITHMETIC
//: with the clock read between (never a sleep); STAGGER, warp w's first reduction at phase w / T of the period (not all in the same cycle); ROWS8, a warp
//: instruction's 32 lanes eight groups of 4 adjacent lanes (a group 32 contiguous bytes, one aligned sector) on 8 lines 1,024 bytes apart
constexpr int kObsSpin = 4, kObsStagger = 8, kObsRows8 = 16;
//: a remote case's observer CTAs: every kObsEvery-th (blockIdx % kObsEvery == 0), the rest the traffic's
constexpr int kObsEvery = 4;
__host__ __device__ constexpr bool obs_observes(int mode, unsigned cta) { return !(mode & kObsRemote) || cta % kObsEvery == 0; }
__host__ __device__ constexpr bool obs_carries(int mode, unsigned cta) { return !(mode & kObsRemote) || cta % kObsEvery != 0; }
//: the gather's barriers (two a traffic warp, a trip's each) and its traffic warps at most: two trips of 8 KiB a warp fit the
//: slots' 96 KiB for 6
constexpr int kObsGatherWarps = 4;
//: THE ADDRESS SET: a SET of 32 x 32 elements of the op's width; at a warp's k-th access lane l reads element t sa + l sb of set
//: (k / 32) % sets, t = k % 32: ADJACENT (sa 32, sb 1: lanes on consecutive elements) or SCATTERED (sa 1, sb 32: lanes 32
//: elements apart, at least 128 bytes), the same set walked in both orders, the strides runtime values so the SASS is one; SAME
//: (sa = sb = 0) every lane one element; a warp's window `sets` sets (WORKING SETS: `l2`, 512 KiB an SM over its traffic warps,
//: beyond the L1; `l1`, one set a warp, reused), its own, or (COLLIDE) every CTA's warp the same
constexpr int kObsBatch = 8, kObsSteps = 32, kObsElements = 1024;
enum Spread : int { kAdjacent = 0, kScattered = 1, kSame = 2, kRows8 = 3 };
constexpr const char* kSpreadNames[] = {"adjacent", "scattered", "same", "rows8"};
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

//: the host's gap chain of OBS: each lane's z after `steps` steps from its thread index (G IMAD z = z z + 1 a step; none for
//: the forms without a gap: z the thread's index)
inline std::vector<uint32_t> obs_host_gap(int obs, long long steps, int warp) {
  std::vector<uint32_t> z(32);
  for (int l = 0; l < 32; ++l) {
    uint32_t v = static_cast<uint32_t>(32 * warp + l);
    for (long long t = 0; t < steps * obs_gap(obs); ++t) v = v * v + 1;
    z[l] = v;
  }
  return z;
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
//: CTA's own or, `collide`, every CTA's warp the same), MODE its place and pace (kObsPaced: a trip every `pace` cycles at the
//: most; kObsRemote: the observers on every kObsEvery-th CTA alone, the traffic on the others, ended by the global count `done`
//: reaching `observers`, the launch's target: every observer CTA of every launch so far), the flag raised by the last observer; out: an observer lane's x and its gap chain's z, a traffic
//: lane's sum and its warp's trips; `paced`: a paced warp's smallest trip spacing and its spacings' sum. Stamps (ns): 0-3 an
//: observer's start, 4-7 its end, 8 the traffic's first start, 9 its last end. GATHER4's map: the table as rows of 16 bytes
template <int OBS, int TRAFFIC, int MODE>
__global__ void __launch_bounds__(kThreads, 1) obs_kernel(const __grid_constant__ CUtensorMap map, int trips, int traffic, int sa,
                                                          int sb, int sets, int collide, long long pace, long long stagger, int observers,
                                                          uint8_t* table, uint32_t* out, unsigned long long* paced, int* done,
                                                          unsigned long long* st, Span* s) {
  __shared__ uint32_t chase[kObsSteps * 32];
  __shared__ __align__(128) uint32_t slots[12][2][kObsBatch][32][4];
  __shared__ __align__(8) uint64_t gbars[kObsGatherWarps][2];
  __shared__ int ended;
  __shared__ volatile int flag;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  const bool observes = obs_observes(MODE, blockIdx.x), carries = obs_carries(MODE, blockIdx.x);
  for (int i = threadIdx.x; i < kObsSteps * 32; i += kThreads)
    chase[i] = static_cast<uint32_t>(__cvta_generic_to_shared(chase)) + 4u * ((i / 32 + 1) % kObsSteps * 32 + i % 32);
  if (threadIdx.x == 0) {
    ended = 0;
    flag = 0;
    if constexpr (TRAFFIC == kGather4) {
      for (int i = 0; i < kObsGatherWarps; ++i)
        for (int j = 0; j < 2; ++j) bar_init(smem_of(&gbars[i][j]), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  __syncthreads();
  span_begin(s);
  //: the observers' branch by a vote, so the assembler knows it uniform (a shuffle under a branch it cannot prove uniform is
  //: compiled twice, a converged form and a fallback)
  if (__all_sync(0xffffffffu, w < 4 && observes)) {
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
    if (lane == 0 && atomicAdd(&ended, 1) == 3) {
      flag = 1;
      if constexpr ((MODE & kObsRemote) != 0) {
        __threadfence();
        atomicAdd(done, 1);
      }
    }
  } else if (w >= 4 && w < 4 + traffic && TRAFFIC != kIdle && carries) {
    const int tw = w - 4;
    constexpr int width = traffic_bytes(TRAFFIC), set_bytes = kObsElements * width;
    if (lane == 0 && tw == 0) stamp_ns(st, 8, s);
    //: the warp's window, its offset 32-bit (at most 148 x 12 x 512 KiB) and its sets a mask
    const uint32_t window = ((collide ? 0u : blockIdx.x) * 12u + static_cast<uint32_t>(tw)) * static_cast<uint32_t>(sets);
    uint8_t* mine = table + window * set_bytes;
    const uint32_t set_mask = static_cast<uint32_t>(sets) - 1;
    uint32_t sum = 0, n = 0;
    float f[kObsBatch];
#pragma unroll
    for (int j = 0; j < kObsBatch; ++j) f[j] = static_cast<float>(lane + j);
    long long last = 0, least = 0x7fffffffffffffffll, spaced = 0;
    bool first_issue = false;
    //: the gather's two stages: trip n's 8 KiB of slots and barrier the stage n & 1 (64 bytes landed a 128-byte slot)
    const uint32_t gather_base = smem_of(&slots[0][0][0][0][0]) + static_cast<uint32_t>(tw) * 2 * 8192;
#pragma unroll 1
    while ((MODE & kObsRemote) ? *reinterpret_cast<volatile int*>(done) < observers : !flag) {
      if constexpr ((MODE & kObsPaced) != 0 && (MODE & kObsSpin) == 0) {
        //: THE PACE: this trip starts `pace` cycles after the last at the earliest, the warp asleep for most of the wait
        long long now = clock64();
        if (n > 0)
          while (now < last + pace) {
            const long long left = last + pace - now;
            if (left > 64) __nanosleep(static_cast<unsigned>(left / 2));
            now = clock64();
          }
        if (n > 0) {
          least = now - last < least ? now - last : least;
          spaced += now - last;
        }
        last = now;
      }
      if constexpr (TRAFFIC == kGather4) {
        const uint32_t stage = gather_base + (n & 1) * 8192, bar = smem_of(&gbars[tw][n & 1]);
        if (lane == 0) {
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(kObsBatch * 32 * 16) : "memory");
#pragma unroll
          for (int j = 0; j < kObsBatch; ++j) {
            const uint32_t k = n * kObsBatch + j, t = k % 32, row0 = (window + ((k / 32) & set_mask)) * kObsElements + t * sa;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
              const uint32_t l = 4 * g;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
              asm volatile(
                  "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
                  ::"r"(stage + (j * 8 + g) * 128), "l"(&map), "r"(0), "r"(row0 + l * sb), "r"(row0 + (l + 1) * sb),
                    "r"(row0 + (l + 2) * sb), "r"(row0 + (l + 3) * sb), "r"(bar) : "memory");
#endif
            }
          }
        }
        //: the trip before this one (its stage the next trip's): its n-th use of its barrier, parity n & 1
        if (n >= 1) bounded_wait(smem_of(&gbars[tw][(n - 1) & 1]), ((n - 1) >> 1) & 1);
        __syncwarp();
      } else {
#pragma unroll
        for (int j = 0; j < kObsBatch; ++j) {
          const uint32_t k = n * kObsBatch + j, t = k % 32, set = (k / 32) & set_mask;
          //: ROWS8: lane group g (lanes 4 g to 4 g + 3) the sector t of the group's 128 elements, the groups 128 elements (1,024 bytes) apart
          const uint32_t elem = (MODE & kObsRows8) ? static_cast<uint32_t>((lane >> 2) * 128 + t * 4 + (lane & 3)) : t * sa + lane * sb;
          uint8_t* at = mine + set * set_bytes + elem * width;
          if constexpr ((MODE & kObsSpin) != 0 && TRAFFIC == kRedg) {
            //: THE REDUCTIONS' PACE: this reduction no earlier than `pace` cycles after the warp's last (the first at its stagger), the wait independent arithmetic
            long long now = clock64();
            if (n == 0 && j == 0) {
              last = now + ((MODE & kObsStagger) ? static_cast<long long>(static_cast<uint32_t>(tw) * static_cast<uint32_t>(stagger)) : 0) - pace;
              first_issue = true;
            }
            while (now < last + pace) {
#pragma unroll
              for (int q = 0; q < kObsBatch; ++q) f[q] = f[q] * 1.0000001f + 1.0f;
              now = clock64();
            }
            if (!first_issue) {
              least = now - last < least ? now - last : least;
              spaced += now - last;
            }
            first_issue = false;
            last = now;
          }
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
      }
      ++n;
    }
    if constexpr (TRAFFIC == kCopyCg16 || TRAFFIC == kCopyCa16 || TRAFFIC == kCopyCa4) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      sum = slots[tw][(n - 1) & 1][kObsBatch - 1][lane][0];
    }
    if constexpr (TRAFFIC == kGather4) {
      //: the last trip landed (its barrier waited), then each lane's 16-byte element of its last access: slot (7, l / 4), its
      //: (l % 4)-th 16 bytes
      if (n >= 1) bounded_wait(smem_of(&gbars[tw][(n - 1) & 1]), ((n - 1) >> 1) & 1);
      __syncwarp();
      const uint32_t* stage = &slots[0][0][0][0][0] + (static_cast<uint32_t>(tw) * 2 + ((n - 1) & 1)) * 2048;
      sum = stage[((kObsBatch - 1) * 8 + lane / 4) * 32 + (lane % 4) * 4];
    }
    if constexpr (TRAFFIC == kArith || ((MODE & kObsSpin) != 0 && TRAFFIC == kRedg)) {
#pragma unroll
      for (int j = 0; j < kObsBatch; ++j) sum += __float_as_uint(f[j]);
    }
    if (lane == 0) stamp_ns(st, 9, s);
    out[(blockIdx.x * kThreads + threadIdx.x) * 2] = sum;
    out[(blockIdx.x * kThreads + threadIdx.x) * 2 + 1] = n;
    if constexpr ((MODE & kObsPaced) != 0)
      if (lane == 0) {
        paced[(blockIdx.x * 12 + tw) * 2] = static_cast<unsigned long long>(least);
        paced[(blockIdx.x * 12 + tw) * 2 + 1] = static_cast<unsigned long long>(spaced);
      }
  }
  span_end(s);
}

using ObsKernel = void (*)(const CUtensorMap, int, int, int, int, int, int, long long, long long, int, uint8_t*, uint32_t*,
                           unsigned long long*, int*, unsigned long long*, Span*);

//: the kernels the cases run: every observer under the local unpaced traffic (and the gather at T 4); the BFLY and LDS
//: observers under the paced traffic (the arithmetic control, the 16-byte copies, the gather) and the remote copies, paced or not
template <int OBS>
ObsKernel obs_of(int traffic, int mode) {
  if (mode == 0) switch (traffic) {
      case kIdle: return obs_kernel<OBS, kIdle, 0>;
      case kArith: return obs_kernel<OBS, kArith, 0>;
      case kCopyCg16: return obs_kernel<OBS, kCopyCg16, 0>;
      case kCopyCa16: return obs_kernel<OBS, kCopyCa16, 0>;
      case kCopyCa4: return obs_kernel<OBS, kCopyCa4, 0>;
      case kLdg4: return obs_kernel<OBS, kLdg4, 0>;
      case kRedg: return obs_kernel<OBS, kRedg, 0>;
      default: return obs_kernel<OBS, kGather4, 0>;
    }
  if constexpr (OBS == kObsBfly || OBS == kObsLds) {
    if (mode == kObsPaced) switch (traffic) {
        case kArith: return obs_kernel<OBS, kArith, kObsPaced>;
        case kCopyCg16: return obs_kernel<OBS, kCopyCg16, kObsPaced>;
        case kCopyCa16: return obs_kernel<OBS, kCopyCa16, kObsPaced>;
        case kGather4: return obs_kernel<OBS, kGather4, kObsPaced>;
        default: break;
      }
    //: the reductions paced by arithmetic (adjacent, scattered; ROWS8 and staggered) and ROWS8 unpaced
    if (traffic == kRedg) {
      if (mode == (kObsPaced | kObsSpin)) return obs_kernel<OBS, kRedg, kObsPaced | kObsSpin>;
      if (mode == (kObsPaced | kObsSpin | kObsRows8)) return obs_kernel<OBS, kRedg, kObsPaced | kObsSpin | kObsRows8>;
      if (mode == (kObsPaced | kObsSpin | kObsRows8 | kObsStagger)) return obs_kernel<OBS, kRedg, kObsPaced | kObsSpin | kObsRows8 | kObsStagger>;
      if (mode == kObsRows8) return obs_kernel<OBS, kRedg, kObsRows8>;
    }
    if (mode == kObsRemote) return traffic == kCopyCg16 ? obs_kernel<OBS, kCopyCg16, kObsRemote> : obs_kernel<OBS, kCopyCa16, kObsRemote>;
    if (mode == (kObsRemote | kObsPaced))
      return traffic == kCopyCg16 ? obs_kernel<OBS, kCopyCg16, kObsRemote | kObsPaced> : obs_kernel<OBS, kCopyCa16, kObsRemote | kObsPaced>;
  }
  std::fprintf(stderr, "observer: no kernel of observer %d, traffic %d, mode %d\n", OBS, traffic, mode);
  std::exit(2);
}

inline ObsKernel obs_kernel_of(int obs, int traffic, int mode) {
  switch (obs) {
    case kObsBfly: return obs_of<kObsBfly>(traffic, mode);
    case kObsLds: return obs_of<kObsLds>(traffic, mode);
    case kObsIdx0: return obs_of<kObsIdx0>(traffic, mode);
    case kObsIdx8: return obs_of<kObsIdx8>(traffic, mode);
    default: return obs_of<kObsIdx24>(traffic, mode);
  }
}

//: THE PACE of a paced case: each traffic warp's cycles from a trip's start to the next, so the SM's traffic is `rate` warp
//: instructions a cycle (8 a trip, T warps): 8 T / rate
inline long long obs_pace(int T, double rate) { return static_cast<long long>(8.0 * T / rate + 0.5); }

//: AN OBSERVER CASE: p = {observer, traffic, traffic warps, spread, the L1 working set (1) or the L2's (0), collide, mode, the
//: paced rate in millionths of a warp instruction a cycle an SM (0: unpaced)}. The table (the destination's first 64 MiB) holds
//: bytes 1, the reductions' windows zeroed
inline void obs_case(Diag& x, const DiagCase& c) {
  const int obs = static_cast<int>(c.p[0]), traffic = static_cast<int>(c.p[1]), T = static_cast<int>(c.p[2]),
            spread = static_cast<int>(c.p[3]), collide = static_cast<int>(c.p[5]), mode = static_cast<int>(c.p[6]);
  const bool l1 = c.p[4] != 0;
  const int S = x.d.sms, trips = x.quick ? 8 : 2048, sets = obs_sets(traffic, T, l1);
  const int sa = spread == kAdjacent ? 32 : spread == kScattered ? 1 : 0, sb = spread == kAdjacent ? 1 : spread == kScattered ? 32 : 0;
  //: the SPIN pace is a reduction's: cycles a warp instruction a warp, T warps at `rate` instructions a cycle an SM
  const long long pace = (mode & kObsSpin) ? static_cast<long long>(T / (static_cast<double>(c.p[7]) * 1e-6) + 0.5)
                         : (mode & kObsPaced) ? obs_pace(T, static_cast<double>(c.p[7]) * 1e-6) : 0;
  const bool exact_redg = traffic == kRedg && (mode & (kObsSpin | kObsRows8));
  int observers = 0, carriers = 0;
  for (int cta = 0; cta < S; ++cta) {
    observers += obs_observes(mode, cta);
    carriers += obs_carries(mode, cta);
  }
  Result r;
  r.c = &c;
  ObsKernel k = obs_kernel_of(obs, traffic, mode);
  occupy(k);
  const size_t table_bytes = static_cast<size_t>(S) * 12 * sets * kObsElements * traffic_bytes(traffic);
  uint8_t* table = reinterpret_cast<uint8_t*>(x.d.dst);
  CK(cudaMemset(table, traffic == kRedg ? 0 : 1, table_bytes));
  //: the gather's map: the table as rows of 16 bytes (an element a row); every other traffic's unread
  const CUtensorMap map = bulk_map(table, 16, static_cast<uint32_t>(table_bytes / 16));
  uint32_t* out = x.scratch;
  unsigned long long* paced = reinterpret_cast<unsigned long long*>(x.scratch + (size_t{1} << 22));
  int* done = reinterpret_cast<int*>(x.scratch + (size_t{1} << 23));
  //: the remote traffic's end: the observer CTAs' count, never reset (no launch but the case's inside a profiled region), each
  //: launch's target its own multiple of the observer CTAs
  CK(cudaMemset(done, 0, 4));
  int launches = 0;
  std::vector<Sample> t = timed(x, S, [&] {
    ++launches;
    if (exact_redg) CK(cudaMemset(table, 0, table_bytes));
    k<<<S, kThreads, kDiagOccupy>>>(map, trips, T, sa, sb, sets, collide, pace, pace / T, observers * launches, table, out, paced, done,
                                    x.stamps, x.d.spans);
  }, kDiagRepeats, true);
  std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads * 2);
  CK(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0, traffic_trips = 0, gap_wrong = 0, gap_checked = 0;
  const long long steps = static_cast<long long>(trips) * kObsSteps;
  for (int w = 0; w < 4; ++w) {
    std::vector<uint32_t> x0(32);
    for (int l = 0; l < 32; ++l) x0[l] = word_of(static_cast<uint64_t>(32 * w + l));
    const std::vector<uint32_t> want = obs_host(obs, steps, x0, w), gap = obs_host_gap(obs, steps, w);
    for (int cta = 0; cta < S; ++cta) {
      if (!obs_observes(mode, cta)) continue;
      for (int l = 0; l < 32; ++l, ++checked, ++gap_checked) {
        const size_t i = (static_cast<size_t>(cta) * kThreads + 32 * w + l) * 2;
        wrong += got[i] != want[l];
        gap_wrong += got[i + 1] != gap[l];
      }
    }
  }
  r.check(counted(wrong, checked, "observer lanes' results against the host's warp"));
  r.check(counted(gap_wrong, gap_checked, "observer lanes' gap chains against the host's (each lane's own index where no gap)"));
  if (traffic != kIdle) {
    wrong = checked = 0;
    for (int cta = 0; cta < S; ++cta)
      for (int tw = 0; tw < T && obs_carries(mode, cta); ++tw)
        for (int l = 0; l < 32; ++l, ++checked) {
          const size_t i = (static_cast<size_t>(cta) * kThreads + 32 * (4 + tw) + l) * 2;
          const uint32_t n = got[i + 1], v = got[i];
          if (l == 0) traffic_trips += n;
          uint32_t want = v;
          if (traffic == kLdg4) want = n * kObsBatch * 0x01010101u;
          else if (traffic == kCopyCg16 || traffic == kCopyCa16 || traffic == kCopyCa4 || traffic == kGather4) want = 0x01010101u;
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
  }
  if (traffic == kRedg) {
    //: the last launch's reductions: 2.0 a lane an access, summed over the windows (exact: each word at most 2^24)
    std::vector<float> sums(table_bytes / 4);
    CK(cudaMemcpy(sums.data(), table, table_bytes, cudaMemcpyDeviceToHost));
    double total = 0;
    for (float v : sums) total += v;
    r.member("reduced_total", json_number(total));
    if (exact_redg && !collide) {
      //: EVERY WORD of the last launch's windows (the table zeroed before it): an element's word is the count of the warp's accesses that reached it, each adding 1.0 to both
      //: of its words; access k of a warp (t = k % 32, set (k / 32) & mask) reaches the element its spread names, so a word is the count of the k below 8 n with that t and set
      long long bad = 0, seen = 0;
      const uint32_t M = static_cast<uint32_t>(sets);
      for (int cta = 0; cta < S; ++cta)
        for (int tw = 0; tw < T && obs_carries(mode, cta); ++tw) {
          const uint32_t n = got[(static_cast<size_t>(cta) * kThreads + 32 * (4 + tw)) * 2 + 1];
          const size_t window = (static_cast<size_t>(cta) * 12 + tw) * sets;
          for (uint32_t set = 0; set < M; ++set)
            for (int e = 0; e < kObsElements; ++e) {
              const int tt = (mode & kObsRows8) ? (e % 128) / 4 : spread == kAdjacent ? e / 32 : e % 32;
              const uint32_t total_k = 8 * n, q = total_k > static_cast<uint32_t>(tt) ? (total_k - tt + 31) / 32 : 0;
              const float want = static_cast<float>(q > set ? (q - set + M - 1) / M : 0);
              const size_t at = ((window + set) * kObsElements + e) * 2;
              seen += 2;
              bad += (sums[at] != want) + (sums[at + 1] != want);
            }
        }
      r.check(counted(bad, seen, "words of the reductions' windows after the last launch, each the count of its warp's accesses that reached its element"));
    }
  }
  std::vector<double> spacing;
  if (mode & kObsPaced) {
    //: THE PACE HELD: every paced warp's smallest spacing of the last launch at least the pace (no trip started early)
    std::vector<unsigned long long> p(static_cast<size_t>(S) * 12 * 2);
    CK(cudaMemcpy(p.data(), paced, p.size() * 8, cudaMemcpyDeviceToHost));
    long long early = 0, warps = 0;
    double spaced = 0, gaps = 0;
    for (int cta = 0; cta < S; ++cta)
      for (int tw = 0; tw < T && obs_carries(mode, cta); ++tw, ++warps) {
        const size_t i = (static_cast<size_t>(cta) * 12 + tw) * 2;
        const uint32_t n = got[(static_cast<size_t>(cta) * kThreads + 32 * (4 + tw)) * 2 + 1];
        early += n < 2 || p[i] < static_cast<unsigned long long>(pace);
        spaced += static_cast<double>(p[i + 1]);
        gaps += (mode & kObsSpin) ? (n > 0 ? 8.0 * n - 1 : 0) : (n > 1 ? n - 1 : 0);
      }
    r.check(counted(early, warps, "paced traffic warps whose smallest trip spacing was below the pace of " + std::to_string(pace) +
                                      " cycles (or that ran fewer than two trips)"));
    spacing.push_back(gaps > 0 ? spaced / gaps : 0);
    r.member("pace_cycles", std::to_string(pace));
    r.member("paced_rate", json_number(static_cast<double>(c.p[7]) * 1e-6));
    if (mode & kObsSpin) r.member("pace_unit", "\"cycles from a warp's reduction to its next (a warp instruction a warp; the SM's rate is traffic warps over it)\"");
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
      rate.push_back(static_cast<double>(traffic_trips) / carriers * kObsBatch / (a.ns * card_ghz(x)));
    r.add("traffic_per_cycle", "the traffic's warp instructions a cycle an SM that carries it (8 accesses a trip a warp, the last "
          "launch's trips over each launch's span)", rate);
  }
  if (!spacing.empty())
    r.add("trip_spacing_cycles", "a paced traffic warp's mean cycles from a trip's start to the next (the last launch's: the pace "
          "kept where it is the pace)", spacing);
  r.member("trips", std::to_string(trips));
  r.member("window_bytes_a_warp", std::to_string(static_cast<size_t>(sets) * kObsElements * traffic_bytes(traffic)));
  r.member("footprint_bytes_an_sm", std::to_string(static_cast<size_t>(T) * sets * kObsElements * traffic_bytes(traffic)));
  r.member("observer_sms", std::to_string(observers));
  r.member("traffic_sms", std::to_string(traffic == kIdle ? 0 : carriers));
  write_result(x, r);
}

}  // namespace probes
