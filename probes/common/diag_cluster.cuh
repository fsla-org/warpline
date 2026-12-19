// probes/common/diag_cluster.cuh -- GROUP 10, THE CLUSTER EXCHANGE (docs/specs/probes/diagnostics.md#the-groups-sm_100a), sm_100a's alone: a
// CTA's stores into its cluster peers' shared memory (`cluster.cuh`'s primitives), alone, beside observers, into a receiver, by the
// staged bulk copy, and the hand-offs between CTAs.
//
// THE IMAGE. A CTA's landing area is two images (a trip's parity) of kCxImage = 73,728 bytes in its dynamic shared memory, each cut
// into C slots of P = 73,728 / C bytes (slot s is sender s's piece for this CTA); a sender's TRIP is one piece to each peer it
// targets ((C - 1) / C of an image from a CTA that targets every peer). A piece is N = P / 16 UNITS of 16 bytes (one `v4.b32` a lane).
// A warp INSTRUCTION is 32 lanes x one unit: its lanes' RUN is the contiguous bytes it lays at one destination (r16: every lane a
// 144-byte pitch apart, even lanes at offset 0 and odd lanes at offset 16 of a 32-byte sector; r32, r64, r128: runs of that
// many bytes a pitch of two runs apart, the gaps filled by another instruction's phase; r512: one run a warp), its DESTINATIONS the
// d peers its runs are divided among (lanes 32 / d each). The request gives r16's pitch only; the others' (two runs) is this file's
// and is recorded with each case (`pitch_bytes`). SCHEDULES (`cx_plan`): `ordered` (round r, CTA i's instructions to the d ring
// positions r .. r + d - 1 after it), `converge` (round r, every sender to the receivers r .. r + d - 1), `spread` (instruction
// k's destinations the next d ring positions in turn). Every unit of every piece is written once (the plan holds that, checked on the
// host) and every lane's words are `cx_word` of its sender and lane, set once in registers: a landed byte is exact by its place.
// SIGNAL. Plain stores: after a trip's instructions a warp `fence.release.cluster`s and each of its lanes arrives on one peer's
// barrier of that trip (a barrier a trip: the receiver's count is the senders x the sending warps); st.async and the bulk copy:
// the receiver expects the trip's bytes (`mbarrier.arrive.expect_tx`) and the stores complete them.
#pragma once
#include <string>
#include <vector>

#include "cluster.cuh"
#include "diag_observer.cuh"
#include "diag_tensor.cuh"
#include "diag_tmem.cuh"
#include "diagnose.cuh"
#include "tcgen05.cuh"

namespace probes {

constexpr int kCxImage = 73728, kCxMaxTrips = 64, kCxWarps = 16;
//: the dynamic shared memory of a push kernel: two images, the plan (4 words a instruction and destination, 160 instructions at most),
//: the bulk copy's staged piece, the cp.async observer's slots (4 warps x 8 x 512 bytes), a B slab and room to align
constexpr int kCxPlan = 160 * 4 * 4 * 3, kCxStage = 36864, kCxSlots = 4 * 8 * 512, kCxSlab = 2304;
constexpr int kCxDynamic = 2 * kCxImage + kCxPlan + kCxStage + kCxSlots + 2 * kCxSlab + 1024;
enum CxForm : int { kCxPlain = 0, kCxAsync = 1, kCxBulk = 2 };
enum CxSched : int { kCxOrdered = 0, kCxConverge = 1, kCxSpread = 2 };
//: the observers a push kernel runs (kObs* are group 8's), the three more of the carry's fold, and the receiver's own stores
enum CxObs : int { kCxNone = 10, kCxCp = 11, kCxSt = 12, kCxMma = 13, kCxSts = 14, kCxMix = 15 };
constexpr const char* kCxObsNames[] = {"shfl.bfly", "lds.chase", "shfl.idx_pair.gap0", "shfl.idx_pair.gap8", "shfl.idx_pair.gap24",
                                       "s2r.tid", "", "", "", "", "none", "cp.async.cg.16", "tcgen05.st.16x256b", "mma.m64n72k16.d32",
                                       "st.shared.v4.own_slot", "mix"};

//: a lane's four words of its unit (two bf16 of 1, 2, 4 or 8 each: exact operands of a tensor step and of a sum)
__host__ __device__ constexpr uint32_t cx_word(uint32_t rank, uint32_t lane, uint32_t j) {
  return 0x3F803F80u + (((rank + lane + j) & 3u) << 7) + ((((2 * rank + 3 * lane + j) >> 0) & 3u) << 23);
}

// ---- the host's plan

struct CxShape {
  int cluster = 8, run = 512, dests = 1, sched = kCxOrdered, form = kCxPlain, chunk = 0;
  uint32_t send_mask = 0, recv_mask = 0;
};

//: the code of THE PAIR run (the design's lane map: a warp's 32 lanes are two halves of 16, lane i of the low half and lane i of the high half two NEIGHBOURING 16-byte
//: leaves, so an instruction writes 16 aligned 32-byte sectors, each on a line of its own: a pitch of 18 units (288 bytes, past the 128-byte line, and a divisor of every
//: cluster's piece, which 146 lines of 16 bytes is not): runs of 2 units, 16 runs, 9 phases that fill the gaps)
constexpr int kCxRunPair = 1032;

//: the runs' geometry: units a run, runs an instruction, the pitch in units, the phases that fill it
struct CxGeom {
  int rho, runs, pitch, phases;
};
inline CxGeom cx_geom(int run) {
  CxGeom r{};
  if (run == kCxRunPair) return CxGeom{2, 16, 18, 9};
  r.rho = run / 16;
  r.runs = 32 / r.rho;
  r.pitch = run == 16 ? 9 : run == 512 ? 32 : 2 * r.rho;
  r.phases = r.pitch / r.rho;
  return r;
}
//: the bytes of lane `lane`'s unit within its destination's tile
inline uint32_t cx_lane_off(const CxShape& s, int lane) {
  const CxGeom g = cx_geom(s.run);
  const int per = 32 / s.dests, ln = lane % per;
  if (s.run == kCxRunPair) return 16u * static_cast<uint32_t>((ln % 16) * g.pitch + ln / 16);
  return 16u * static_cast<uint32_t>((ln / g.rho) * g.pitch + ln % g.rho);
}

struct CxPlan {
  int d = 1, K_max = 0;
  std::vector<std::vector<uint32_t>> ent;  //: [rank][k * d + e]: peer << 20 | landing offset (0xFFFFFFFF: no store)
  std::vector<std::vector<uint32_t>> src;  //: the bulk copy's staged offset a chunk
  std::vector<int> K;                      //: instructions a trip, a rank
  int piece = 0;                           //: P
};

inline std::vector<int> cx_ranks(uint32_t mask, int c) {
  std::vector<int> v;
  for (int r = 0; r < c; ++r)
    if (mask >> r & 1) v.push_back(r);
  return v;
}

//: the plan of a shape; false with its reason where the shape does not tile (the case is then listed, never run)
inline bool cx_plan(const CxShape& s, CxPlan& p, std::string& why) {
  const int C = s.cluster, d = s.form == kCxBulk ? 1 : s.dests;
  p = CxPlan{};
  p.d = d;
  p.piece = kCxImage / C;
  p.ent.assign(C, {});
  p.src.assign(C, {});
  p.K.assign(C, 0);
  const int N = p.piece / 16;
  const std::vector<int> rl = cx_ranks(s.recv_mask, C), sl = cx_ranks(s.send_mask, C);
  if (s.form == kCxBulk) {
    if (s.chunk <= 0 || p.piece % s.chunk) {
      why = "a piece of " + std::to_string(p.piece) + " bytes is not a whole number of chunks of " + std::to_string(s.chunk);
      return false;
    }
  } else {
    const CxGeom g = cx_geom(s.run);
    if (32 % d || g.rho * d > 32 || g.runs / d < 1) {
      why = "an instruction of " + std::to_string(g.runs) + " runs of " + std::to_string(s.run) + " bytes cannot be divided among " + std::to_string(d) +
            " destinations";
      return false;
    }
    const int rp = g.runs / d;
    if (N % (rp * g.pitch)) {
      why = "a piece of " + std::to_string(N) + " units is not a whole number of the run's tiles of " + std::to_string(rp * g.pitch) + " units";
      return false;
    }
  }
  for (int me = 0; me < C; ++me) {
    if (!(s.send_mask >> me & 1)) continue;
    std::vector<int> ring;  // the peers after me in the receivers
    for (int i = 1; i <= C; ++i) {
      const int r = (me + i) % C;
      if (r != me && (s.recv_mask >> r & 1)) ring.push_back(r);
    }
    const int np = static_cast<int>(ring.size());
    if (np == 0) continue;
    auto& out = p.ent[me];
    auto& so = p.src[me];
    const auto unit_base = [&](int sub) {  // tile base in units of sub-tile `sub`
      const CxGeom g = cx_geom(s.run);
      const int rp = g.runs / d, sp = sub / g.phases, ph = sub % g.phases;
      return sp * rp * g.pitch + ph * g.rho;
    };
    const auto at = [&](int peer, int sub) -> uint32_t {
      const uint32_t off = static_cast<uint32_t>(me * p.piece) + 16u * static_cast<uint32_t>(unit_base(sub));
      return static_cast<uint32_t>(peer) << 20 | off;
    };
    if (s.form == kCxBulk) {
      for (int q = 0; q < np; ++q)
        for (int c = 0; c < p.piece / s.chunk; ++c) {
          out.push_back(static_cast<uint32_t>(ring[q]) << 20 | static_cast<uint32_t>(me * p.piece + c * s.chunk));
          so.push_back(static_cast<uint32_t>(c * s.chunk));
        }
      p.K[me] = static_cast<int>(out.size());
      continue;
    }
    if (d > np && s.sched != kCxConverge) {
      why = std::to_string(d) + " destinations an instruction need that many peers (" + std::to_string(np) + ")";
      return false;
    }
    const int J = N / 32;
    if (s.sched == kCxOrdered) {
      for (int rd = 0; rd < np; ++rd)
        for (int j = 0; j < J; ++j)
          for (int e = 0; e < d; ++e) out.push_back(at(ring[(rd + e) % np], e * J + j));
    } else if (s.sched == kCxSpread) {
      for (int k = 0; k < np * J; ++k)
        for (int e = 0; e < d; ++e) {
          const int n = k * d + e;
          out.push_back(at(ring[n % np], n / np));
        }
    } else {
      const int nr = static_cast<int>(rl.size());
      if (d > nr) {
        why = "more destinations an instruction than receivers";
        return false;
      }
      for (int rd = 0; rd < nr; ++rd)
        for (int j = 0; j < J; ++j) {
          std::vector<uint32_t> row;
          bool any = false;
          for (int e = 0; e < d; ++e) {
            const int q = rl[(rd + e) % nr];
            if (q == me) row.push_back(0xFFFFFFFFu);
            else row.push_back(at(q, e * J + j)), any = true;
          }
          if (any) out.insert(out.end(), row.begin(), row.end());
        }
    }
    p.K[me] = static_cast<int>(out.size()) / d;
  }
  for (int k : p.K) p.K_max = std::max(p.K_max, k);
  if (p.K_max > 160) {
    why = "more instructions a trip than the plan's smem holds";
    return false;
  }
  return true;
}

//: THE BIJECTION held on the host: every receiver's slot of every sender covered by exactly one unit a trip; the wrong count
inline long long cx_plan_check(const CxShape& s, const CxPlan& p, long long* checked) {
  const int C = s.cluster, N = p.piece / 16;
  long long wrong = 0;
  std::vector<std::vector<int>> cover(static_cast<size_t>(C) * C, std::vector<int>(N, 0));  // [receiver * C + sender][unit]
  for (int me = 0; me < C; ++me)
    for (int k = 0; k < p.K[me]; ++k) {
      if (s.form == kCxBulk) {
        const uint32_t e = p.ent[me][k];
        for (int u = 0; u < s.chunk / 16; ++u) ++cover[(e >> 20) * C + me][((e & 0xFFFFF) - me * p.piece) / 16 + u];
        continue;
      }
      for (int lane = 0; lane < 32; ++lane) {
        const uint32_t e = p.ent[me][k * p.d + lane / (32 / p.d)];
        if (e == 0xFFFFFFFFu) continue;
        const uint32_t off = (e & 0xFFFFF) + cx_lane_off(s, lane) - static_cast<uint32_t>(me * p.piece);
        if (off % 16 || off / 16 >= static_cast<uint32_t>(N)) {
          ++wrong;
          continue;
        }
        ++cover[(e >> 20) * C + me][off / 16];
      }
    }
  for (int me = 0; me < C; ++me)
    if (s.send_mask >> me & 1)
      for (int r = 0; r < C; ++r) {
        if (r == me || !(s.recv_mask >> r & 1)) continue;
        for (int u = 0; u < N; ++u) {
          ++*checked;
          wrong += cover[r * C + me][u] != 1;
        }
      }
  return wrong;
}

//: the landed image of one receiver as the plan lays it (the words every sender's lanes hold), `sentinel` 0xFFFFFFFF elsewhere
inline std::vector<uint32_t> cx_expected(const CxShape& s, const CxPlan& p, int recv) {
  std::vector<uint32_t> img(kCxImage / 4, 0xFFFFFFFFu);
  for (int me = 0; me < s.cluster; ++me)
    for (int k = 0; k < p.K[me]; ++k) {
      if (s.form == kCxBulk) {
        const uint32_t e = p.ent[me][k];
        if (static_cast<int>(e >> 20) != recv) continue;
        for (int u = 0; u < s.chunk / 16; ++u) {
          const uint32_t src = (p.src[me][k] / 16 + u);
          for (int j = 0; j < 4; ++j) img[((e & 0xFFFFF) + 16 * u) / 4 + j] = cx_word(me, src & 31, j);
        }
        continue;
      }
      for (int lane = 0; lane < 32; ++lane) {
        const uint32_t e = p.ent[me][k * p.d + lane / (32 / p.d)];
        if (e == 0xFFFFFFFFu || static_cast<int>(e >> 20) != recv) continue;
        const uint32_t off = (e & 0xFFFFF) + cx_lane_off(s, lane);
        for (int j = 0; j < 4; ++j) img[off / 4 + j] = cx_word(me, lane, j);
      }
    }
  return img;
}

// ---- the device

//: a push kernel's arguments (a launch's, in constant memory)
struct CxArgs {
  uint32_t lane_off[32];
  uint32_t K[16];
  uint32_t send_mask, recv_mask, obs_mask;
  int cluster, trips, warps, pw0, form, d, lg, observe, obs_trips, obs_arg, pace, bar_owner, chunk, piece;
  uint32_t pace_start;
  int slow;
  //: THE MIX (kCxMix): the duration (cycles), the steps' group period (0: flat out), the reductions' rows a period (-1: flat out, 0: none), their period,
  //: and the CTAs sharing a row set
  int mix_cycles, step_period, red_rows, red_period, red_share;
  float* rows;
  float* mass;
  //: THE REDUCTION WARPS (the carry's rows8 traffic beside the push and the observers): `rr_warps` warps from warp `rr_w0` of every observing CTA, each running batches of 8
  //: `red.global.add.v2.f32` (a lane group of 4 adjacent lanes one aligned 32-byte sector, the 8 groups 1,024 bytes apart: group 8's rows8) over its window of `rr_sets` sets of 8 KiB
  //: of `rr_table`, until the observers end; `rr_pace` cycles from a reduction to its next (0: unpaced), the wait independent register arithmetic; `rr_stats` the warps' least and
  //: summed spacings
  int rr_warps, rr_w0, rr_sets;
  long long rr_pace;
  uint8_t* rr_table;
  unsigned long long* rr_stats;
};

constexpr int kCxStampObsStart = 0, kCxStampObsEnd = 1, kCxStampPush = 5, kCxStampRecvEnd = 9, kCxStampPushNote = 10, kCxStampRecvNote = 12, kCxStampRedStart = 14,
              kCxStampRedEnd = 15;

template <int OBS>
__global__ void __launch_bounds__(kThreads, 1) cx_push(const __grid_constant__ CxArgs q, const uint32_t* plan, const uint8_t* table,
                                                       uint32_t* land, uint32_t* out, unsigned long long* st, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ __align__(8) uint64_t bars[kCxMaxTrips + 2];
  __shared__ uint32_t chase[kObsSteps * 32], tbase, ended, pticket;
  __shared__ volatile uint32_t flag;
  __shared__ unsigned long long pclock;
  constexpr bool kTmem = OBS == kCxSt || OBS == kCxMma || OBS == kCxMix;
  const uint32_t rank = cl_rank(), C = q.cluster;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint32_t land0 = smem_of(dyn), plan0 = land0 + 2 * kCxImage, stage0 = plan0 + kCxPlan, slots0 = stage0 + kCxStage;
  const uint32_t slab0 = (slots0 + kCxSlots + 1023) & ~1023u;
  uint32_t* plan_d = reinterpret_cast<uint32_t*>(dyn + kCxImage * 2);        // data address a (instruction, destination)
  uint32_t* plan_b = plan_d + 160 * 4;                                       // the destination's barrier 0
  uint32_t* plan_s = plan_b + 160 * 4;                                       // the bulk copy's staged offset
  const uint32_t me_sends = q.send_mask >> rank & 1, me_recvs = q.recv_mask >> rank & 1, me_obs = q.obs_mask >> rank & 1;
  const uint32_t senders_here = __popc(q.send_mask & ~(1u << rank));
  const uint32_t K = q.K[rank], d = q.d;
  const uint32_t bars0 = smem_of(bars);
  // ---- before the span: the landing's sentinel, the plan as cluster addresses, the barriers, the staged piece, the observers' state
  for (uint32_t i = threadIdx.x; i < 2 * kCxImage / 4; i += kThreads) reinterpret_cast<uint32_t*>(dyn)[i] = 0xFFFFFFFFu;
  for (uint32_t i = threadIdx.x; i < K * d; i += kThreads) {
    const uint32_t e = plan[(rank * 160 * 8) + i];
    plan_d[i] = e == 0xFFFFFFFFu ? e : cl_map(land0 + (e & 0xFFFFF), e >> 20);
    plan_b[i] = e == 0xFFFFFFFFu ? e : cl_map(bars0, q.bar_owner ? rank : e >> 20);
    plan_s[i] = plan[(rank * 160 * 8) + 160 * 4 + i];
  }
  //: (a cluster of one CTA's piece is a whole image, 73,728 bytes: only the stage's own kCxStage bytes are staged, the bulk copy's pieces being at most that)
  for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(min(q.piece, kCxStage)) / 4; i += kThreads)
    reinterpret_cast<uint32_t*>(dyn + 2 * kCxImage + kCxPlan)[i] = cx_word(rank, (i / 4) & 31, i & 3);
  for (int i = threadIdx.x; i < kObsSteps * 32; i += kThreads)
    chase[i] = smem_of(chase) + 4u * ((i / 32 + 1) % kObsSteps * 32 + i % 32);
  if (OBS == kCxMma || OBS == kCxMix)
    for (int i = threadIdx.x; i < kCxSlab / 4; i += kThreads) reinterpret_cast<uint32_t*>(dyn + (slab0 - land0))[i] = 0x3F803F80u + ((i & 3) << 7) + (((i >> 2) & 3) << 23);
  if (kTmem) tm_alloc(&tbase);
  if (threadIdx.x == 0) {
    const bool waits_here = q.form == kCxPlain ? (me_recvs && senders_here) : q.bar_owner ? me_sends : (me_recvs && senders_here);
    for (int t = 0; t < q.trips; ++t) {
      bar_init(smem_of(&bars[t]), q.form == kCxPlain ? max(1u, senders_here * q.warps) : 1);
      if (q.form != kCxPlain && waits_here)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_of(&bars[t])),
                     "r"(q.bar_owner ? __popc(q.recv_mask & ~(1u << rank)) * q.piece : senders_here * q.piece) : "memory");
    }
    bar_init(smem_of(&bars[kCxMaxTrips]), 1);
    ended = 0;
    flag = 0;
    pticket = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  tm_sync();
  if (OBS == kCxMma || OBS == kCxSt || OBS == kCxMix) {
    if (OBS == kCxMma || OBS == kCxMix) tm_fill(tbase, kTcA, 8, [](uint32_t, int) { return kTcOnes; });
    if (OBS == kCxMma || OBS == kCxMix) tm_fill(tbase, 0, 72, [](uint32_t, int) { return 0u; });
    if (OBS == kCxMix) tm_fill(tbase, 264, 248, [](uint32_t lane, int col) { return __float_as_uint(static_cast<float>(2 * (lane % 32) + (col & 1) + 1)); });
    tm_sync();
  }
  cl_sync();
  span_begin(s);
  if (threadIdx.x == 0) pclock = clock64();
  __syncthreads();
  const bool pushing = me_sends && w >= q.pw0 && w < q.pw0 + q.warps;
  const bool observing = q.observe && me_obs;
  const int nobs = OBS == kCxMma ? 1 : 4;
  // ---- the observers
  if (observing && OBS != kCxNone && OBS != kCxMix && w < nobs) {
    uint32_t x = OBS == kObsLds ? smem_of(chase) + 4u * lane : word_of(threadIdx.x), z = threadIdx.x;
    if (threadIdx.x == 0) stamp_ns(st, kCxStampObsStart, s);
    if constexpr (OBS <= kObsIdx24) {
#pragma unroll 1
      for (int t = 0; t < q.obs_trips; ++t) {
#pragma unroll
        for (int k = 0; k < kObsSteps; ++k) obs_step<OBS>(x, z);
      }
      out[(blockIdx.x * kThreads + threadIdx.x) * 2] = OBS == kObsLds ? x - smem_of(chase) : x;
      out[(blockIdx.x * kThreads + threadIdx.x) * 2 + 1] = z;
    } else if constexpr (OBS == kCxCp) {
      // 8 cp.async.cg of 16 bytes a trip, adjacent over the warp's 128 KiB window of the table, the trip before waited
      const uint8_t* mine = table + (static_cast<size_t>(blockIdx.x) * 4 + w) * 131072;
      const uint32_t slot = slots0 + w * 4096 + lane * 16;
      uint32_t sum = 0;
#pragma unroll 1
      for (int t = 0; t < q.obs_trips; ++t) {
        //: every trip writes the same slots, and groups have no order among them: the last trip's group is issued once the one before it has landed, so its words are
        //: the slots' last (the exact word check); the trips before are one group in flight, as measured
        if (t + 1 == q.obs_trips) asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
        for (int j = 0; j < 8; ++j)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(slot + j * 512),
                       "l"(mine + (((static_cast<size_t>(t) * 8 + j) * 32 + lane) * 16) % 131072) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 1;" ::: "memory");
      }
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      const uint32_t* got = reinterpret_cast<const uint32_t*>(dyn + (slots0 - land0) + w * 4096);
#pragma unroll
      for (int j = 0; j < 8; ++j) sum += got[j * 128 + lane * 4] + got[j * 128 + lane * 4 + 3];
      out[(blockIdx.x * kThreads + threadIdx.x) * 2] = sum;
    } else if constexpr (OBS == kCxSt) {
      const uint32_t base = tbase;
#pragma unroll 1
      for (int t = 0; t < q.obs_trips; ++t) {
#pragma unroll
        for (int k = 0; k < 8; ++k)
          st16(base + (xfer_lane(kSt16, w, k) << 16) + xfer_col(kSt16, w, k), store_word(w, k, lane, 0, t + 1), store_word(w, k, lane, 1, t + 1),
               store_word(w, k, lane, 2, t + 1), store_word(w, k, lane, 3, t + 1));
        tm_wait_st();
      }
    } else if constexpr (OBS == kCxMma) {
      const uint32_t base = tbase, one = elect_one();
      constexpr uint32_t id = tc_idesc(64, 72);
      const uint64_t bd = tc_desc(q.obs_arg ? land0 + static_cast<uint32_t>(q.obs_arg) : slab0);
      const uint32_t bar = smem_of(&bars[kCxMaxTrips]);
      //: the B slab read from the landing (`obs_arg`): the steps begin once the first trip's bytes have landed (its barrier, the trip's every sender), the
      //: sentinel before it being no operand; the generic proxy's stores seen by the tensor pipe's reads
      if (q.obs_arg) {
        dwait(smem_of(&bars[0]), 0, err);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;");
      }
#pragma unroll 1
      for (int t = 0; t < q.obs_trips; ++t) {
#pragma unroll
        for (int k = 0; k < 32; ++k) dmma_warp(base, base + kTcA, bd, id, (t | k) != 0, one);
        tc_commit_warp(bar, one);
        dwait(bar, t & 1, err);
      }
    } else if constexpr (OBS == kCxSts) {
      // the receiver's own eighth of an image, 9,216 bytes (a piece), a trip: 4 warps' v4 stores into its own slot of the trip's image
#pragma unroll 1
      for (int t = 0; t < q.obs_trips; ++t) {
        uint32_t* mine = reinterpret_cast<uint32_t*>(dyn + (t & 1) * kCxImage + rank * q.piece);
        for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(q.piece) / 16; i += 128)
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(smem_of(mine + 4 * i)), "r"(cx_word(rank, i & 31, 0)),
                       "r"(cx_word(rank, i & 31, 1)), "r"(cx_word(rank, i & 31, 2)), "r"(cx_word(rank, i & 31, 3)) : "memory");
      }
    }
    __syncwarp();
    if (lane == 0) stamp_ns(st, kCxStampObsEnd + w, s);
    if (lane == 0 && atomicAdd(&ended, 1) == static_cast<uint32_t>(nobs) - 1) flag = 1;
  }
  // ---- THE MIX: steps (warp 0, A in tensor memory, a group of 32 every `step_period` cycles) beside the reductions (warps 4-7: tensor memory ->
  //: registers -> red.global.add.v2.f32 of 256-byte rows and a red.global.add.f32 mass a row, `red_rows` a `red_period` cycles), for `mix_cycles`
  if (OBS == kCxMix && observing) {
    const unsigned long long t0c = clock64(), endc = t0c + static_cast<unsigned long long>(q.mix_cycles);
    if (w == 0 && q.step_period >= 0) {
      const uint32_t base = tbase, one = elect_one();
      constexpr uint32_t id = tc_idesc(64, 72);
      const uint64_t bd = tc_desc(slab0);
      const uint32_t bar = smem_of(&bars[kCxMaxTrips]);
      unsigned long long due = t0c;
      uint32_t groups = 0, gcyc = 0, parity = 0;
#pragma unroll 1
      while (true) {
#pragma unroll 1
        while (static_cast<long long>(clock64() - due) < 0) {}
        const unsigned long long g0 = clock64();
        if (g0 >= endc) break;
#pragma unroll
        for (int k = 0; k < 32; ++k) dmma_warp(base, base + kTcA, bd, id, 1u, one);
        tc_commit_warp(bar, one);
        dwait(bar, parity, err);
        parity ^= 1;
        const unsigned long long g1 = clock64();
        gcyc += static_cast<uint32_t>(g1 - g0);
        ++groups;
        due = q.step_period ? due + q.step_period : g1;
      }
      if (lane == 0) {
        out[blockIdx.x * 16] = groups;
        out[blockIdx.x * 16 + 1] = gcyc;
      }
    } else if (w >= 4 && w < 8 && q.red_rows != 0) {
      const uint32_t quarter = tbase + ((32u * (w - 4)) << 16) + 264;
      const uint32_t set = (blockIdx.x / q.red_share) * 1024u;
      uint32_t r[8], row = 0, done = 0, issue = 0, perform = 0, trip = 0;
      unsigned long long pstart = t0c;
      bool live = true;
#pragma unroll 1
      while (live) {
        const unsigned long long p0 = clock64();
        const uint32_t want = q.red_rows < 0 ? 0xFFFFFFFFu : static_cast<uint32_t>(q.red_rows) / 16;   // trips of 4 rows by each of the 4 warps
        uint32_t n = 0;
#pragma unroll 1
        while (n < want) {
          if (clock64() >= endc) {
            live = false;
            break;
          }
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                       : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "r"(quarter + 8 * (trip % 31)));
          asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t rw = (set + (row + 4 * (w - 4) + j)) & 0xFFFFFu;
            asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(q.rows + static_cast<size_t>(rw % 65536) * 64 + 2 * lane),
                         "f"(__uint_as_float(r[2 * j])), "f"(__uint_as_float(r[2 * j + 1])) : "memory");
            if (lane == 0) asm volatile("red.global.add.f32 [%0], %1;" ::"l"(q.mass + rw % 65536), "f"(1.0f) : "memory");
          }
          row += 16;
          done += 4;
          ++trip;
          ++n;
        }
        const unsigned long long p1 = clock64();
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        const unsigned long long p2 = clock64();
        issue += static_cast<uint32_t>(p1 - p0);
        perform += static_cast<uint32_t>(p2 - p0);
        if (q.red_rows < 0) break;
        pstart += static_cast<unsigned long long>(q.red_period);
#pragma unroll 1
        while (live && clock64() < pstart && clock64() < endc) {}
        if (clock64() >= endc) live = false;
      }
      if (lane == 0) {
        out[blockIdx.x * 16 + 2 + (w - 4)] = done;
        out[blockIdx.x * 16 + 6 + (w - 4)] = issue;
        out[blockIdx.x * 16 + 10 + (w - 4)] = perform;
      }
    }
  }
  // ---- THE REDUCTION WARPS: rows8 `red.global.add.v2.f32` batches until the observers end
  if (q.rr_warps && observing && w >= q.rr_w0 && w < q.rr_w0 + q.rr_warps) {
    const int tw = w - q.rr_w0;
    constexpr int set_bytes = kObsElements * 8;
    uint8_t* mine = q.rr_table + (static_cast<size_t>(blockIdx.x) * q.rr_warps + tw) * static_cast<size_t>(q.rr_sets) * set_bytes;
    const uint32_t set_mask = static_cast<uint32_t>(q.rr_sets) - 1;
    float f[kObsBatch];
#pragma unroll
    for (int j = 0; j < kObsBatch; ++j) f[j] = static_cast<float>(lane + j);
    long long last = 0, least = 0x7fffffffffffffffll, spaced = 0;
    bool first_issue = false;
    uint32_t n = 0, sum = 0;
    if (lane == 0 && tw == 0) stamp_ns(st, kCxStampRedStart, s);
#pragma unroll 1
    while (!flag) {
#pragma unroll
      for (int j = 0; j < kObsBatch; ++j) {
        const uint32_t k = n * kObsBatch + j, t = k % 32, set = (k / 32) & set_mask;
        const uint32_t elem = static_cast<uint32_t>((lane >> 2) * 128 + t * 4 + (lane & 3));
        uint8_t* at = mine + set * set_bytes + elem * 8;
        if (q.rr_pace > 0) {
          long long now = clock64();
          if (n == 0 && j == 0) {
            last = now - q.rr_pace;
            first_issue = true;
          }
          while (now < last + q.rr_pace) {
#pragma unroll
            for (int qq = 0; qq < kObsBatch; ++qq) f[qq] = f[qq] * 1.0000001f + 1.0f;
            now = clock64();
          }
          if (!first_issue) {
            least = now - last < least ? now - last : least;
            spaced += now - last;
          }
          first_issue = false;
          last = now;
        }
        asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(at), "f"(1.0f), "f"(1.0f) : "memory");
      }
      ++n;
    }
#pragma unroll
    for (int j = 0; j < kObsBatch; ++j) sum += __float_as_uint(f[j]);
    out[(blockIdx.x * kThreads + threadIdx.x) * 2] = sum;
    out[(blockIdx.x * kThreads + threadIdx.x) * 2 + 1] = n;
    if (lane == 0) {
      q.rr_stats[(static_cast<size_t>(blockIdx.x) * q.rr_warps + tw) * 2] = static_cast<unsigned long long>(least);
      q.rr_stats[(static_cast<size_t>(blockIdx.x) * q.rr_warps + tw) * 2 + 1] = static_cast<unsigned long long>(spaced);
    }
    __syncwarp();
    if (lane == 0 && tw == 0) stamp_ns(st, kCxStampRedEnd, s);
  }
  // ---- the pushing warps
  if (pushing) {
    const int pi = w - q.pw0;
    const uint32_t eg = lane >> q.lg, lo = q.lane_off[lane];
    const uint32_t v0 = cx_word(rank, lane, 0), v1 = cx_word(rank, lane, 1), v2 = cx_word(rank, lane, 2), v3 = cx_word(rank, lane, 3);
    uint32_t peer = 0xFFFFFFFFu;
    {
      uint32_t n = 0;
      for (uint32_t r = 0; r < C; ++r)
        if (r != rank && (q.recv_mask >> r & 1)) {
          if (n == static_cast<uint32_t>(lane)) peer = r;
          ++n;
        }
    }
    bool noted = false;
    const int pe = q.observe ? kCxStampPush : 0;
#pragma unroll 1
    for (int t = 0; t < q.trips; ++t) {
      const uint32_t par = (t & 1) * kCxImage;
      if (q.pace == 0) {
        if (q.form == kCxBulk) {
#pragma unroll 1
          for (uint32_t k = pi; k < K; k += q.warps)
            if (lane == 0) {
              const uint32_t bar = plan_b[k] + 8 * t;
              cl_bulk_s2c(plan_d[k] + par, stage0 + plan_s[k], q.chunk, bar);
            }
        } else if (q.form == kCxAsync) {
#pragma unroll 4
          for (uint32_t k = pi; k < K; k += q.warps) {
            const uint32_t a = plan_d[k * d + eg];
            if (a != 0xFFFFFFFFu) cl_st_async_v4(a + par + lo, v0, v1, v2, v3, plan_b[k * d + eg] + 8 * t);
          }
        } else {
#pragma unroll 4
          for (uint32_t k = pi; k < K; k += q.warps) {
            const uint32_t a = plan_d[k * d + eg];
            if (a != 0xFFFFFFFFu) cl_st_v4(a + par + lo, v0, v1, v2, v3);
          }
        }
      } else {
        // PACED: one instruction every `pace` cycles across the pushing warps (a ticket, then arithmetic until its time)
#pragma unroll 1
        for (uint32_t k = pi; k < K; k += q.warps) {
          uint32_t n = 0;
          if (lane == 0) n = atomicAdd(&pticket, 1u);
          n = __shfl_sync(0xFFFFFFFFu, n, 0);
          const unsigned long long due = pclock + static_cast<unsigned long long>(n) * static_cast<unsigned long long>(q.pace) / 16;
#pragma unroll 1
          while (static_cast<long long>(clock64() - due) < 0) {}
          const uint32_t a = plan_d[k * d + eg];
          if (q.form == kCxBulk) {
            if (lane == 0) cl_bulk_s2c(plan_d[k] + par, stage0 + plan_s[k], q.chunk, plan_b[k] + 8 * t);
          } else if (a != 0xFFFFFFFFu) {
            if (q.form == kCxAsync) cl_st_async_v4(a + par + lo, v0, v1, v2, v3, plan_b[k * d + eg] + 8 * t);
            else cl_st_v4(a + par + lo, v0, v1, v2, v3);
          }
        }
      }
      if (q.form == kCxPlain) {
        cl_fence_release();
        __syncwarp();
        if (peer != 0xFFFFFFFFu) cl_arrive_remote(cl_map(smem_of(&bars[t]), peer));
      }
      if (lane == 0 && !noted && flag) {
        noted = true;
        st[blockIdx.x * kStampWords + kCxStampPushNote] = timer() - s[blockIdx.x].t0 + 1;
        st[blockIdx.x * kStampWords + kCxStampPushNote + 1] = static_cast<unsigned long long>(t) + 2;
      }
    }
    if (lane == 0) stamp_ns(st, pe + pi, s);
  }
  // ---- the receiver's waits, a barrier a trip in order, and the bytes landed beside the observers
  if (w == kCxWarps - 1 && lane == 0 &&
      (q.form == kCxPlain ? (me_recvs && senders_here) : q.bar_owner ? me_sends : (me_recvs && senders_here))) {
    bool noted = false;
#pragma unroll 1
    for (int t = 0; t < q.trips; ++t) {
      dwait(smem_of(&bars[t]), 0, err);
      if (!noted && flag) {
        noted = true;
        st[blockIdx.x * kStampWords + kCxStampRecvNote] = timer() - s[blockIdx.x].t0 + 1;
        st[blockIdx.x * kStampWords + kCxStampRecvNote + 1] = static_cast<unsigned long long>(t) + 2;
      }
    }
    stamp_ns(st, kCxStampRecvEnd, s);
  }
  span_end(s);
  cl_sync();
  // ---- after the span: the landing and the tensor memory out
  for (uint32_t i = threadIdx.x; i < 2 * kCxImage / 4; i += kThreads) land[static_cast<size_t>(blockIdx.x) * 2 * kCxImage / 4 + i] = reinterpret_cast<uint32_t*>(dyn)[i];
  if (kTmem) {
    tm_sync();
    tm_dump(tbase, 0, 256, reinterpret_cast<uint32_t*>(land + static_cast<size_t>(gridDim.x) * 2 * kCxImage / 4));
    tm_free(tbase);
  }
#endif
}

}  // namespace probes
