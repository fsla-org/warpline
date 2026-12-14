// probes/common/diag_moves.cuh -- HAND-OFFS, MATRIX MOVES AND INSTRUCTION ISSUE (docs/specs/probes/diagnostics.md#hand-offs-moves-and-issue),
// a CTA an SM.
//
// `pingpong`: two warps (0 and `partner`) pass a 32-word payload in shared memory back and forth, a round a phase of two
// mbarriers: warp 0 writes, syncs its warp, its first lane arrives (release); the partner waits (acquire), reads, writes the
// reply, arrives; warp 0 waits and reads it. A round trip's cycles; a one-way hand-off is half of it at most (an estimate,
// labelled so). `matmove<OP>`: 4 warps, each its own 256-byte tile of unique byte labels (byte i holds i), aligned and
// conflict-free (16-byte rows, 8 a 128 bytes): `ldmatrix.m16n16.x1.trans.b8` or `ldmatrix.m8n8.x2.b16` (the same 256 bytes) 8 a
// trip, each result folded by adds; `stmatrix.m8n8.x2.b16` 8 a trip of labelled halves. `issue_op<OP, CHAINS>`: one kind of
// instruction in CHAINS independent dependent chains a thread, 8 steps a chain a trip, on 1 warp (its latency, 1 chain) or 16
// (its throughput, 8 chains); a type change is a step with its conversion back, a labelled pair, and RCP's step carries an add.
#pragma once
#include <string>

#include "diagnose.cuh"

namespace probes {

__global__ void __launch_bounds__(kThreads, 1) pingpong(int rounds, int partner, uint32_t* wrong, uint32_t* err, unsigned long long* st,
                                                        Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ uint32_t payload[32], reply[32];
  __shared__ __align__(8) uint64_t ab, ba;
  if (threadIdx.x == 0) {
    bar_init(smem_of(&ab), 1);
    bar_init(smem_of(&ba), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  span_begin(s);
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  volatile uint32_t* pay = payload;
  volatile uint32_t* rep = reply;
  uint32_t bad = 0;
  if (w == 0) {
#pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
      pay[lane] = static_cast<uint32_t>(r * 32 + lane + 1);
      __syncwarp();
      bar_arrive_first(smem_of(&ab));
      dwait(smem_of(&ba), r & 1, err);
      bad += rep[lane] != static_cast<uint32_t>(r * 32 + lane + 2);
    }
    if (lane == 0) stamp(st, 0);
  } else if (w == partner) {
#pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
      dwait(smem_of(&ab), r & 1, err);
      const uint32_t v = pay[lane];
      bad += v != static_cast<uint32_t>(r * 32 + lane + 1);
      rep[lane] = v + 1;
      __syncwarp();
      bar_arrive_first(smem_of(&ba));
    }
  }
  span_end(s);
  wrong[blockIdx.x * kThreads + threadIdx.x] = bad;
#endif
}

//: A PING-PONG CASE: p = {the partner warp (1: the same sub-core group's neighbour; 4: warp 0's own sub-core, warp % 4)}
inline void pingpong_case(Diag& x, const DiagCase& c) {
  const int partner = static_cast<int>(c.p[0]), S = x.d.sms, rounds = x.quick ? 16 : 16384;
  Result r;
  r.c = &c;
  occupy(pingpong);
  std::vector<Sample> t = timed(x, S, [&] { pingpong<<<S, kThreads, kDiagOccupy>>>(rounds, partner, x.d.sums, x.err, x.stamps, x.d.spans); });
  std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads);
  CK(cudaMemcpy(got.data(), x.d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0;
  for (uint32_t g : got) wrong += g;
  r.check(counted(wrong, static_cast<long long>(S) * 64 * rounds, "payload and reply words read"));
  r.check(waits_check(x, S));
  r.add("round_trip_cycles", "cycles a round trip (write, release, acquire, read, reply and back; the card's clock)",
        cycles(x, t, rounds, [](const Sample& a) { return a.stamps[0]; }));
  r.member("one_way", json_text("an estimate: half a round trip, the two hand-offs taken as equal"));
  write_result(x, r);
}

enum MoveOp : int { kLdm16Trans = 0, kLdm8x2 = 1, kStm8x2 = 2 };

//: a `stmatrix.m8n8.x2.b16` thread's register i: its two halves' labels, the halves' places in the tile (matrix i, row t / 4,
//: columns 2 (t % 4) and + 1: label = 64 i + 8 row + column)
__host__ __device__ constexpr uint32_t stm_word(int t, int i) {
  return static_cast<uint32_t>(i * 64 + (t / 4) * 8 + 2 * (t % 4)) | static_cast<uint32_t>(i * 64 + (t / 4) * 8 + 2 * (t % 4) + 1) << 16;
}

template <int OP>
__global__ void __launch_bounds__(kThreads, 1) matmove(int iters, uint32_t* out, Span* s) {
  __shared__ __align__(128) uint8_t tiles[4 * 256];
  for (int i = threadIdx.x; i < 4 * 256; i += kThreads) tiles[i] = static_cast<uint8_t>(OP == kStm8x2 ? 0xFF : i % 256);
  __syncthreads();
  span_begin(s);
  const int w = threadIdx.x / 32, t = threadIdx.x % 32;
  uint32_t r0 = 0, r1 = 0, sum = 0;
  if (w < 4) {
    const uint32_t at = smem_of(tiles + 256 * w + 16 * (t % 16));
    const uint32_t s0 = stm_word(t, 0), s1 = stm_word(t, 1);
#pragma unroll 1
    for (int it = 0; it < iters; ++it) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if constexpr (OP == kLdm16Trans) {
          asm volatile("ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(at) : "memory");
          sum += r0 + r1;
        } else if constexpr (OP == kLdm8x2) {
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(at) : "memory");
          sum += r0 + r1;
        } else {
          asm volatile("stmatrix.sync.aligned.m8n8.x2.shared.b16 [%0], {%1, %2};" ::"r"(at), "r"(s0), "r"(s1) : "memory");
        }
      }
    }
  }
  span_end(s);
  __syncthreads();
  uint32_t* o = out + (blockIdx.x * kThreads + threadIdx.x) * 3;
  if (OP == kStm8x2) {
    o[0] = threadIdx.x < 256 ? reinterpret_cast<const uint32_t*>(tiles)[threadIdx.x] : 0u;
    o[1] = o[2] = 0;
  } else {
    o[0] = r0;
    o[1] = r1;
    o[2] = sum;
  }
}

//: the label `ldmatrix.m16n16.x1.trans.b8` puts in thread t's register i, byte j, the tile's row a at the address thread a gives
//: (row a, column c labelled 16 a + c), per the PTX ISA (9.7.16.5.15, Figure 108; `.trans` mandatory at m16n16: the matrix read
//: column-major, so each address starts a column of the fragment): the fragment's row t / 4 + 8 i, its columns 4 (t % 4) to + 3,
//: so byte j of register i is the tile's row (an address) 4 (t % 4) + j at its byte column t / 4 + 8 i: four consecutive
//: addresses at one column a register. The bijection check and warp 0's observed layout stand beside it, so a reading the
//: hardware does not follow is seen and settled from the recording
__host__ __device__ constexpr uint32_t ldm16t_label(int t, int i, int j) {
  return static_cast<uint32_t>(16 * (4 * (t % 4) + j) + t / 4 + 8 * i);
}

//: A MATRIX-MOVE CASE: p = {op}. A load's last registers are held to the tile: `ldmatrix.m8n8.x2.b16` to its layout (thread t's
//: register i the bytes 128 i + 16 (t / 4) + 4 (t % 4) to + 3), `.m16n16.x1.trans.b8` to its transposed layout (`ldm16t_label`)
//: and to a bijection (every label of the tile exactly once across the warp), warp 0's whole observed layout written beside
//: it; a store's tile to its labels (half k holds k)
inline void matmove_case(Diag& x, const DiagCase& c) {
  const int op = static_cast<int>(c.p[0]), S = x.d.sms, iters = x.quick ? 4 : 4096;
  Result r;
  r.c = &c;
  const auto k = op == kLdm16Trans ? matmove<kLdm16Trans> : op == kLdm8x2 ? matmove<kLdm8x2> : matmove<kStm8x2>;
  occupy(k);
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kThreads, kDiagOccupy>>>(iters, x.scratch, x.d.spans); });
  std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads * 3);
  CK(cudaMemcpy(got.data(), x.scratch, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  std::string observed;
  for (int cta = 0; cta < S; ++cta) {
    const uint32_t* g = got.data() + static_cast<size_t>(cta) * kThreads * 3;
    if (op == kStm8x2) {
      for (int w = 0; w < 4; ++w)
        for (int h = 0; h < 128; ++h, ++checked) {
          const uint32_t word = g[(w * 64 + h / 2) * 3];
          wrong += ((h & 1) ? word >> 16 : word & 0xFFFF) != static_cast<uint32_t>(h);
        }
      continue;
    }
    for (int w = 0; w < 4; ++w) {
      int seen[256] = {};
      for (int tt = 0; tt < 32; ++tt)
        for (int i = 0; i < 2; ++i) {
          const uint32_t word = g[(w * 32 + tt) * 3 + i];
          if (op == kLdm8x2) {
            const uint32_t b = 128 * i + 16 * (tt / 4) + 4 * (tt % 4);
            ++checked;
            wrong += word != (b | (b + 1) << 8 | (b + 2) << 16 | (b + 3) << 24);
          } else {
            for (int j = 0; j < 4; ++j) {
              ++seen[(word >> (8 * j)) & 0xFF];
              ++checked;
              wrong += ((word >> (8 * j)) & 0xFF) != ldm16t_label(tt, i, j);
            }
            if (cta == 0 && w == 0)
              observed += (observed.empty() ? "" : ", ") + std::string("{\"thread\": ") + std::to_string(tt) + ", \"register\": " +
                          std::to_string(i) + ", \"labels\": \"" + std::to_string(word & 0xFF) + " " + std::to_string((word >> 8) & 0xFF) +
                          " " + std::to_string((word >> 16) & 0xFF) + " " + std::to_string(word >> 24) + "\"}";
          }
        }
      if (op == kLdm16Trans)
        for (int l = 0; l < 256; ++l, ++checked) wrong += seen[l] != 1;
    }
  }
  r.check(counted(wrong, checked, op == kStm8x2 ? "halves of the tiles stored" : op == kLdm8x2 ? "registers at the m8n8 layout"
                                                                                               : "bytes at the transposed layout and labels, each exactly once a warp"));
  r.add("cycles_per_instruction", "cycles a warp instruction a warp (4 warps, the card's clock)", span_cycles(x, t, 8.0 * iters));
  r.add("bytes_per_cycle", "bytes moved a cycle an SM (256 an instruction)",
        per_cycle(x, t, 4.0 * 8 * iters * 256));
  if (!observed.empty()) r.member("observed_layout", "[" + observed + "]");
  write_result(x, r);
}

enum IssueOp : int { kPrmt = 0, kBf16Add = 1, kBf16Mul = 2, kCvtPair = 3, kI2F = 4, kEx2 = 5, kRcp = 6, kRsqrt = 7 };

//: an op's name, its SASS (as the assembler is expected to compile it: the check reads it), its instructions a step
constexpr const char* kIssueNames[] = {"prmt", "bf16x2.add_sub", "bf16x2.mul", "cvt.bf16x2.f32+back", "cvt.f32.s32+back", "ex2+fadd", "rcp+fadd", "rsqrt"};
//: the SASS the sm_100a assembler makes of each (read in `//probes:sm100a_kernels`' listing): the add/sub pair is HADD2.BF16_V2 and
//: HFMA2.BF16_V2 (the sub a multiply-add), the multiply HMUL2.BF16_V2 and HFMA2.BF16_V2 alternating; RCP's chain carries an
//: add of a runtime zero, without which the assembler folds two reciprocals away
constexpr const char* kIssueSass[] = {"PRMT", "HADD2.BF16_V2 and HFMA2.BF16_V2 (add and sub alternating)", "HMUL2.BF16_V2 and HFMA2.BF16_V2",
                                      "F2FP.BF16.F32.PACK_AB with LOP3.LUT and IMAD.U32 back", "I2FP.F32.S32 and F2I.TRUNC.NTZ",
                                      "MUFU.EX2 and FADD", "MUFU.RCP and FADD", "MUFU.RSQ"};
constexpr int kIssueInstr[] = {1, 1, 1, 3, 2, 2, 2, 1};

//: a chain's first value (its 32 bits) and its value after an even number of steps (every chain returns to it: a rotation by
//: whole words, an add undone by a sub, a sign flipped back, a fixed point, a pair of reciprocals)
__host__ __device__ constexpr uint32_t issue_seed(int op, int c) {
  return op == kPrmt ? 0x01020304u + static_cast<uint32_t>(c)
       : op == kBf16Add ? 0x40004040u            // bf16 (2, 3)
       : op == kBf16Mul ? 0x40004040u
       : op == kCvtPair ? 0x40400000u            // f32 3.0 (the pair's high), its low 5.0 beside it
       : op == kI2F ? static_cast<uint32_t>(7 + c)
       : op == kEx2 ? 0u                         // 0.0: ex2(0) - 1 = 0
       : op == kRcp ? 0x40000000u                // 2.0: 0.5, 2.0, ...
                    : 0x3F800000u;               // 1.0
}

template <int OP>
__device__ __forceinline__ void issue_step(uint32_t& v, uint32_t& u, uint32_t y) {
  if constexpr (OP == kPrmt) asm volatile("prmt.b32 %0, %0, %0, 0x0321;" : "+r"(v));
  if constexpr (OP == kBf16Add) {
    asm volatile("add.rn.bf16x2 %0, %0, %1;" : "+r"(v) : "r"(y));
    asm volatile("sub.rn.bf16x2 %0, %0, %1;" : "+r"(v) : "r"(y));
  }
  if constexpr (OP == kBf16Mul) asm volatile("mul.rn.bf16x2 %0, %0, %1;" : "+r"(v) : "r"(y));
  if constexpr (OP == kCvtPair) {
    uint32_t w;
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(w) : "f"(__uint_as_float(v)), "f"(__uint_as_float(u)));
    v = w & 0xFFFF0000u;
    u = w << 16;
  }
  if constexpr (OP == kI2F) {
    float f;
    asm volatile("cvt.rn.f32.s32 %0, %1;" : "=f"(f) : "r"(v));
    asm volatile("cvt.rzi.s32.f32 %0, %1;" : "=r"(v) : "f"(f));
  }
  if constexpr (OP == kEx2) {
    float f;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(f) : "f"(__uint_as_float(v)));
    v = __float_as_uint(f + __uint_as_float(y));
  }
  if constexpr (OP == kRcp) {
    float f = __uint_as_float(v);
    asm volatile("rcp.approx.ftz.f32 %0, %0;" : "+f"(f));
    v = __float_as_uint(f + __uint_as_float(u));
  }
  if constexpr (OP == kRsqrt) {
    float f = __uint_as_float(v);
    asm volatile("rsqrt.approx.ftz.f32 %0, %0;" : "+f"(f));
    v = __float_as_uint(f);
  }
}

//: ISSUE: the first `warps` warps, each thread CHAINS chains of OP, `iters` trips of 8 steps a chain (an add/sub pair a step
//: counts its two); `y` the op's other operand (bf16 (1, 1) for the add, (-1, -1) for the multiply, -1.0 for ex2's add); `zero`
//: 0 at run time, which the assembler cannot know: each thread's chains its own registers (a seed it knows is uniform goes to the
//: uniform datapath, UPRMT), and RCP's runtime zero (`u`)
template <int OP, int CHAINS>
__global__ void __launch_bounds__(kThreads, 1) issue_op(int iters, int warps, uint32_t y, uint32_t zero, uint32_t* out, Span* s) {
  uint32_t v[CHAINS], u[CHAINS];
#pragma unroll
  for (int c = 0; c < CHAINS; ++c) {
    v[c] = issue_seed(OP, c) + zero * threadIdx.x;
    u[c] = OP == kRcp ? zero : 0x40A00000u;   // the pair's 5.0; RCP's zero
  }
  span_begin(s);
  if (static_cast<int>(threadIdx.x / 32) < warps) {
#pragma unroll 1
    for (int it = 0; it < iters; ++it)
#pragma unroll
      for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int c = 0; c < CHAINS; ++c) issue_step<OP>(v[c], u[c], y);
  }
  span_end(s);
  uint32_t fold = 0;
#pragma unroll
  for (int c = 0; c < CHAINS; ++c) fold += v[c] == issue_seed(OP, c) + zero * threadIdx.x && (OP != kCvtPair || u[c] == 0x40A00000u) ? 0u : 1u;
  if (OP == kEx2 || OP == kRcp || OP == kRsqrt) {
    fold = 0;
#pragma unroll
    for (int c = 0; c < CHAINS; ++c) fold += fabsf(__uint_as_float(v[c]) - __uint_as_float(issue_seed(OP, c))) > 1e-6f;
  }
  out[blockIdx.x * kThreads + threadIdx.x] = fold;
}

using IssueKernel = void (*)(int, int, uint32_t, uint32_t, uint32_t*, Span*);

template <int OP>
IssueKernel issue_at(int chains) {
  return chains == 1 ? issue_op<OP, 1> : issue_op<OP, 8>;
}

inline IssueKernel issue_kernel(int op, int chains) {
  switch (op) {
    case kPrmt: return issue_at<kPrmt>(chains);
    case kBf16Add: return issue_at<kBf16Add>(chains);
    case kBf16Mul: return issue_at<kBf16Mul>(chains);
    case kCvtPair: return issue_at<kCvtPair>(chains);
    case kI2F: return issue_at<kI2F>(chains);
    case kEx2: return issue_at<kEx2>(chains);
    case kRcp: return issue_at<kRcp>(chains);
  }
  return issue_at<kRsqrt>(chains);
}

//: AN ISSUE CASE: p = {op, warps, chains}: 1 warp of 1 chain (a step's dependent latency) or 16 warps of 8 chains (the
//: throughput). Exact where the op is: every chain back at its seed after its even steps; the approximate ops' (ex2, rcp,
//: rsqrt) within 1e-6 of their fixed points
inline void issue_case(Diag& x, const DiagCase& c) {
  const int op = static_cast<int>(c.p[0]), warps = static_cast<int>(c.p[1]), chains = static_cast<int>(c.p[2]);
  const int S = x.d.sms, iters = x.quick ? 4 : 2048;
  Result r;
  r.c = &c;
  IssueKernel k = issue_kernel(op, chains);
  occupy(k);
  const uint32_t y = op == kBf16Add ? 0x3F803F80u : op == kBf16Mul ? 0xBF80BF80u : 0xBF800000u;
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, kThreads, kDiagOccupy>>>(iters, warps, y, 0u, x.d.sums, x.d.spans); });
  std::vector<uint32_t> got(static_cast<size_t>(S) * kThreads);
  CK(cudaMemcpy(got.data(), x.d.sums, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int th = 0; th < warps * 32; ++th, checked += chains) wrong += got[static_cast<size_t>(cta) * kThreads + th];
  r.check(counted(wrong, checked, op >= kEx2 ? "chains within 1e-6 of their fixed point" : "chains back at their seed"));
  const double steps = 8.0 * iters * (op == kBf16Add ? 2 : 1);
  if (warps == 1 && chains == 1)
    r.add("cycles_per_step", "cycles a dependent step (a pair's whole step where the op is a pair; the card's clock)",
          span_cycles(x, t, steps));
  else
    r.add("steps_per_cycle", "a warp's steps a cycle an SM (16 warps x 8 chains; the card's clock)",
          per_cycle(x, t, steps * chains * warps));
  r.member("sass", json_text(kIssueSass[op]));
  r.member("instructions_per_step", std::to_string(kIssueInstr[op]));
  write_result(x, r);
}

}  // namespace probes
