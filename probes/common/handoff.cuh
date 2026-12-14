// probes/common/handoff.cuh -- THE HAND-OFF KINDS (docs/specs/floor/floor.md#the-probes): the instructions a kernel hands work between
// its warps and its copies by, each timed in a launch that does nothing else, a CTA an SM, the warps of `active` issuing it, each
// warp its own mbarrier: an arrive; a wait that succeeds at once (`test_wait`, sm_90's `try_wait`); the block-scope fence; a
// 16-byte `cp.async` a lane (its issue, pipelined two batches deep) and its landed arrive (a copy, its
// `cp.async.mbarrier.arrive.noinc` and the wait for it: a round trip); MANY SMALL BULK COPIES (sm_90's `cp.async.bulk`, 128
// bytes a lane, each warp's batch counted on its mbarrier's transaction bytes). Each a `handoff` measure: the operations a cycle
// an SM, `batch` of them a warp a trip, back to back. A copy's wait is bounded (`bounded_test`, `bounded_wait`: a copy that never
// lands ends its warp's loop, its trips short in the check, and the waits that gave up recorded). The copies' rates are the
// L2's in SM cycles, so they move with the SM clock: the `handoff` fact is measured at every lock of a card's recording, and
// the card's writer keeps the copies' points at every clock (the schema's `clocked` ops) and the rest the highest lock's.
#pragma once
#include <string_view>

#include "core.cuh"
#include "descriptor.cuh"
#include "kinds.cuh"

namespace probes {

enum HandoffOp : int { kArrive = 0, kTestWait, kTryWait, kFence, kCpAsync, kCpAsyncLanded, kBulk };

constexpr const char* handoff_name(int op) {
  constexpr const char* names[] = {"mbarrier.arrive",  "mbarrier.test_wait", "mbarrier.try_wait", "fence.acq_rel.cta",
                                   "cp.async.cg.16", "cp.async.landed",    "cp.async.bulk.128"};
  return names[op];
}

constexpr const char* handoff_words(int op) {
  constexpr const char* words[] = {
      "every lane's mbarrier.arrive on its warp's barrier (count 32 x batch: a phase a trip), the state returned and dropped",
      "mbarrier.test_wait.parity on a phase already complete, each result anded into one predicate (a PLOP3 each), a trip's "
      "predicate counted (a SEL and an add)",
      "mbarrier.try_wait.parity on a phase already complete, each result anded into one predicate (a PLOP3 each), a trip's "
      "predicate counted (a SEL and an add)",
      "fence.acq_rel.cta, back to back, nothing between",
      "cp.async.cg 16 bytes a lane from a table the L2 holds, a commit group a trip, each waited for one trip later "
      "(cp.async.wait_group 1)",
      "one cp.async.cg of 16 bytes a lane, cp.async.mbarrier.arrive.noinc on the warp's barrier (count 32) and the wait for "
      "its phase (test_wait spun): a copy's round trip",
      "cp.async.bulk of 128 bytes a lane global to shared, its bytes completing the warp's barrier (lane 0's expect_tx of the "
      "trip's bytes first), the wait for its phase (try_wait spun): the copies of a trip in flight at once"};
  return words[op];
}

//: the dynamic shared memory: a barrier a warp (16 of 8 bytes), then each warp's landing (`handoff_bytes`), from kHandoffData
constexpr int kHandoffData = 1024, kHandoffIters = 4096, kHandoffTable = 4 << 20;

//: a warp's landing: a cp.async ring of 2 batches of 512 bytes a copy; a landed copy's 512; a bulk batch's 128 a copy a lane
__host__ __device__ constexpr int handoff_bytes(int op, int batch) {
  return op == kCpAsync ? 2 * batch * 512 : op == kCpAsyncLanded ? 512 : op == kBulk ? batch * 128 : 0;
}

constexpr int handoff_smem(int op, int batch, int warps) { return kHandoffData + warps * handoff_bytes(op, batch); }

//: THE HAND-OFF LOOP: the warps of `active` each `iters` trips of BATCH operations of kind OP (a bulk BATCH: copies a warp);
//: lane 0 of each writes its warp's evidence (`out`: the trips its waits saw complete, the phase parity), and every lane the
//: words its last trip landed
template <int OP, int BATCH>
__global__ void __launch_bounds__(kThreads, 1) handoff_loop(int iters, uint32_t active, const uint4* table, uint32_t* out,
                                                            uint4* landed, Span* s) {
  extern __shared__ __align__(1024) uint8_t hand_smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t bar = shared_address(hand_smem + 8 * warp);
  const uint32_t data = shared_address(hand_smem + kHandoffData + warp * handoff_bytes(OP, BATCH));
  const bool on = __all_sync(0xffffffffu, (active >> warp) & 1);
  if (on && lane == 0) {
    const uint32_t count = OP == kArrive ? 32 * BATCH : OP == kCpAsyncLanded ? 32 : 1;
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
    if (OP == kTestWait || OP == kTryWait) {
      unsigned long long st;
      asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(st) : "r"(bar) : "memory");
    }
  }
#if __CUDA_ARCH__ >= 900
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  span_begin(s);
  uint32_t seen = 0;
  if (on) {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(table);
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
      if constexpr (OP == kArrive) {
#pragma unroll
        for (int u = 0; u < BATCH; ++u) {
          unsigned long long st;
          asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(st) : "r"(bar) : "memory");
        }
      } else if constexpr (OP == kTestWait || OP == kTryWait) {
        uint32_t ok;
        if constexpr (OP == kTestWait)
          asm volatile("{\n\t.reg .pred a, p;\n\tsetp.eq.u32 a, %1, %1;\n\t" PROBES_R8(
                           "mbarrier.test_wait.parity.shared.b64 p, [%1], 0;\n\tand.pred a, a, p;\n\t") "selp.u32 %0, 1, 0, a;\n\t}"
                       : "=r"(ok)
                       : "r"(bar)
                       : "memory");
        else {
#if __CUDA_ARCH__ >= 900
          asm volatile("{\n\t.reg .pred a, p;\n\tsetp.eq.u32 a, %1, %1;\n\t" PROBES_R8(
                           "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tand.pred a, a, p;\n\t") "selp.u32 %0, 1, 0, "
                                                                                                             "a;\n\t}"
                       : "=r"(ok)
                       : "r"(bar)
                       : "memory");
#else
          ok = 0;
#endif
        }
        seen += ok;
      } else if constexpr (OP == kFence) {
#pragma unroll
        for (int u = 0; u < BATCH; ++u) asm volatile("fence.acq_rel.cta;" ::: "memory");
        ++seen;
      } else if constexpr (OP == kCpAsync) {
        //: the trip's batch from one base, each copy at an offset the instruction holds
        const uint8_t* from = src + (((it * BATCH) * 512u) & (kHandoffTable - 1)) + 16u * lane;
        const uint32_t to = data + 512u * BATCH * (it & 1) + 16u * lane;
#pragma unroll
        for (int u = 0; u < BATCH; ++u)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(to + 512u * u), "l"(from + 512u * u) : "memory");
        asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 1;" ::: "memory");
        ++seen;
      } else if constexpr (OP == kCpAsyncLanded) {
        const uint32_t at = (it * 512u + 16u * lane) & (kHandoffTable - 1);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n\tcp.async.mbarrier.arrive.noinc.shared.b64 [%2];" ::"r"(
                         data + 16u * lane),
                     "l"(src + at), "r"(bar)
                     : "memory");
        //: the wait spun on test_wait, bounded (`bounded_test`): a copy that never lands ends the loop, its trips short
        if (!bounded_test(bar, static_cast<uint32_t>(it & 1))) break;
        ++seen;
      } else if constexpr (OP == kBulk) {
#if __CUDA_ARCH__ >= 900
        if (lane == 0)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(BATCH * 128u) : "memory");
        __syncwarp();
#pragma unroll
        for (int u = 0; u < BATCH / 32; ++u) {
          const uint32_t copy = u * 32 + lane;
          const uint32_t at = ((it * BATCH + copy) * 128u) & (kHandoffTable - 1);
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];" ::"r"(
                           data + 128u * copy),
                       "l"(src + at), "r"(bar)
                       : "memory");
        }
        //: the wait spun on try_wait, bounded (`bounded_wait`): bytes that never complete end the loop, its trips short
        if (!bounded_wait(bar, static_cast<uint32_t>(it & 1))) break;
        ++seen;
#endif
      }
    }
    if constexpr (OP == kCpAsync) asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
    uint32_t phase = 0;
    if constexpr (OP == kArrive) {
      //: a phase a trip: after `iters` the phase of parity (iters - 1) is complete and the one of parity iters is not
      uint32_t done, open;
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(done)
                   : "r"(bar), "r"(static_cast<uint32_t>((iters - 1) & 1))
                   : "memory");
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(open)
                   : "r"(bar), "r"(static_cast<uint32_t>(iters & 1))
                   : "memory");
      phase = done * 2 + open;
      seen = iters;
    }
    if (lane == 0) {
      out[2 * (blockIdx.x * 16 + warp)] = seen;
      out[2 * (blockIdx.x * 16 + warp) + 1] = phase;
    }
    //: the words the last trip landed, a lane's 16 bytes of each copy
    const int copies = OP == kCpAsync ? BATCH : OP == kCpAsyncLanded ? 1 : OP == kBulk ? BATCH / 4 : 0;
    for (int u = 0; u < copies; ++u) {
      const uint8_t* at = OP == kCpAsync ? hand_smem + kHandoffData + warp * handoff_bytes(OP, BATCH) +
                                               512 * (BATCH * ((iters - 1) & 1) + u) + 16 * lane
                                         : hand_smem + kHandoffData + warp * handoff_bytes(OP, BATCH) + 512 * u + 16 * lane;
      landed[(static_cast<size_t>(blockIdx.x * 16 + warp) * 64 + u) * 32 + lane] = *reinterpret_cast<const uint4*>(at);
    }
  }
  span_end(s);
}

//: THE HAND-OFF'S BENCH, made once a program: its evidence and its landed words
struct HandoffBench {
  uint32_t* out = nullptr;
  uint4* landed = nullptr;
  explicit HandoffBench(const Device& d) {
    CK(cudaMalloc(&out, d.sms * 16 * 2 * 4));
    CK(cudaMalloc(&landed, static_cast<size_t>(d.sms) * 16 * 64 * 32 * 16));
  }
};

//: ONE HAND-OFF: kind OP, BATCH a warp a trip, on the warps of `active`: its rate the operations a cycle an SM, a `handoff`
//: measure. Checked exactly: each warp's waits saw every trip complete (an arrive's phases: the last complete, the next not),
//: and each copy's last trip landed the table's words
template <int OP, int BATCH>
void handoff_one(Device& d, uint32_t active) {
  static HandoffBench bench(d);
  const int S = d.sms, warps = kind_warps(active);
  const int smem = handoff_smem(OP, BATCH, 32 - __builtin_clz(active));
  CK(cudaFuncSetAttribute(handoff_loop<OP, BATCH>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  //: the operations a warp a trip: a bulk BATCH copies a warp, a wait's 8, the landed copy's one round trip
  const int ops = OP == kTestWait || OP == kTryWait ? 8 : OP == kCpAsyncLanded ? 1 : BATCH;
  std::optional<Row> r = single(measure(
      d, S, static_cast<double>(ops) * kHandoffIters * warps * S,
      {"handoff",
       std::string(", \"op\": \"") + handoff_name(OP) + "\", \"warps\": " + std::to_string(warps) + ", \"batch\": " +
           std::to_string(ops),
       std::string(handoff_words(OP)) + "; " + std::to_string(ops) + (OP == kBulk ? " copies a warp" : " a warp") +
           " a trip, " + std::to_string(warps) + (warps == 1 ? " warp" : " warps") + " a CTA an SM: the operations a cycle an SM",
       ""},
      [&] {
        handoff_loop<OP, BATCH><<<S, kThreads, smem>>>(kHandoffIters, active, d.src, bench.out, bench.landed, d.spans);
      },
      [&] {
        std::vector<uint32_t> got(S * 16 * 2);
        CK(cudaMemcpy(got.data(), bench.out, got.size() * 4, cudaMemcpyDeviceToHost));
        const int copies = OP == kCpAsync ? BATCH : OP == kCpAsyncLanded ? 1 : OP == kBulk ? BATCH / 4 : 0;
        std::vector<uint4> words(static_cast<size_t>(S) * 16 * 64 * 32);
        if (copies) CK(cudaMemcpy(words.data(), bench.landed, words.size() * 16, cudaMemcpyDeviceToHost));
        long long wrong = 0, checked = 0;
        const int it = kHandoffIters - 1;
        for (int c = 0; c < S; ++c)
          for (int w = 0; w < 16; ++w) {
            if (!((active >> w) & 1)) continue;
            wrong += got[2 * (c * 16 + w)] != static_cast<uint32_t>(kHandoffIters);
            if (OP == kArrive) wrong += got[2 * (c * 16 + w) + 1] != 2u;
            ++checked;
            for (int u = 0; u < copies; ++u)
              for (int lane = 0; lane < 32; ++lane, ++checked) {
                //: the table byte a lane's 16 landed bytes came from: a cp.async's copy u at its trip's batch; a bulk copy
                //: (128 bytes a lane's copy, read back 16 bytes a lane of each 512)
                uint64_t from;
                if (OP == kCpAsync) from = ((static_cast<uint64_t>(it) * BATCH * 512u) & (kHandoffTable - 1)) + 512u * u + 16u * lane;
                else if (OP == kCpAsyncLanded) from = (static_cast<uint64_t>(it) * 512u + 16u * lane) & (kHandoffTable - 1);
                else {
                  const uint64_t byte = 512u * u + 16u * lane, copy = byte / 128;
                  from = ((static_cast<uint64_t>(it) * BATCH + copy) * 128u + byte % 128) & (kHandoffTable - 1);
                }
                const uint64_t e = from / 16;
                const uint4 v = words[(static_cast<size_t>(c * 16 + w) * 64 + u) * 32 + lane];
                wrong += v.x != word_of(4 * e) || v.y != word_of(4 * e + 1) || v.z != word_of(4 * e + 2) ||
                         v.w != word_of(4 * e + 3);
              }
          }
        return counted(wrong, checked, "warps' trips and words landed");
      }), ops);
  if (r) d.measures.push_back(*r);
}

inline void handoffs_run(Device& d, std::string_view, const Measure&) {
  const bool hopper = d.prop.major >= 9;
  handoff_one<kArrive, 8>(d, 0x1u);
  handoff_one<kArrive, 8>(d, 0xffffu);
  handoff_one<kTestWait, 8>(d, 0x1u);
  if (hopper) handoff_one<kTryWait, 8>(d, 0x1u);
  handoff_one<kFence, 8>(d, 0x1u);
  handoff_one<kCpAsync, 2>(d, 0x1u);
  handoff_one<kCpAsync, 8>(d, 0x1u);
  handoff_one<kCpAsyncLanded, 1>(d, 0x1u);
  if (hopper) {
    handoff_one<kBulk, 32>(d, 0x1u);
    handoff_one<kBulk, 64>(d, 0x1u);
    handoff_one<kBulk, 128>(d, 0x1u);
    handoff_one<kBulk, 256>(d, 0x1u);
    handoff_one<kBulk, 128>(d, 0x000fu);
    handoff_one<kBulk, 128>(d, 0x00ffu);
    handoff_one<kBulk, 64>(d, 0xffffu);
  }
}

//: the hand-off kinds (`handoff` measures); sm_90's try_wait and bulk copies on a card of compute capability 9 or more
constexpr Measure handoffs() { return {&handoffs_run}; }

}  // namespace probes
