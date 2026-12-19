// probes/common/diag_regload.cuh -- GROUP 9, THE HAND-OFF TO REGISTERS (docs/specs/probes/diagnostics.md#the-groups-sm_100a), sm_100a's alone.
// `pd_regload<W>`: a finished group of accumulators (a 128 x 512 f32 tile of tensor memory, the logits `pd_logit`) loaded whole into 8
// solver warps' registers, two a lane quarter (warp w: lane quarter w % 4, the W columns from W (w / 4)): a thread its lane's row of W
// words, W / 16 independent `tcgen05.ld.32x32b.x16` issued back to back with no wait between, then ONE wait, then every word used
// once: a row of 16 words an FMNMX3 tree (a dependent `max.f32` chain the assembler fuses) into the thread's checksum and its 16 bytes
// (the words' low bytes, `cvt.rni.sat.s32.f32`) one 16-byte `st.global.v4.u32`. The cycles from the first load issued to the wait's
// return (a thread's W words landed, the clock counter around them) are summed a warp; the listing's registers and local bytes a
// thread are the kernel's (`cudaFuncGetAttributes`: a nonzero local size is a spill).
#pragma once
#include "diag_regsupply.cuh"

namespace probes {

//: `WARPS` solver warps (8: two a lane quarter, the columns W (w / 4) on; 4: one a lane quarter, the first W columns), W words a thread as W / 16 x16 loads and, where W is not a
//: multiple of 16 (200: twelve and one x8), the tail an x8 load: the row of 8 an FMNMX tree and an 8-byte store. A thread's bytes lie at a stride of W rounded up to 16
template <int W, int WARPS>
__global__ void __launch_bounds__(32 * WARPS, 1) pd_regload(int tiles, uint4* out, uint32_t* chk, unsigned long long* cycles, unsigned long long* st,
                                                     uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  __shared__ uint32_t base_s;
  __shared__ int done;
  tm_alloc(&base_s);
  if (threadIdx.x == 0) done = 0;
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 512, [](uint32_t lane, int col) { return pd_logit_bits(static_cast<int>(lane), col); });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int qd = w % 4, half = w / 4, row = 32 * qd + lane;
  const uint32_t at = base + ((32u * qd) << 16) + static_cast<uint32_t>(W * half);
  constexpr int NT = 32 * WARPS, SEGS = W / 16, TAIL = W % 16, STRIDE = (W + 15) / 16;
  uint4* o = out + (static_cast<size_t>(blockIdx.x) * NT + (WARPS == 8 ? 2 * row + half : row)) * STRIDE;
  uint32_t check = 0;
  unsigned long long held = 0;
#pragma unroll 1
  for (int t = 0; t < tiles; ++t) {
    uint32_t buf[SEGS][16], tail[8];
    const unsigned long long c0 = clock64();
#pragma unroll
    for (int i = 0; i < SEGS; ++i) pd_ld<kPd32x32b, 16>(at + 16u * i, buf[i]);
    if constexpr (TAIL == 8)
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                   : "=r"(tail[0]), "=r"(tail[1]), "=r"(tail[2]), "=r"(tail[3]), "=r"(tail[4]), "=r"(tail[5]), "=r"(tail[6]), "=r"(tail[7])
                   : "r"(at + 16u * SEGS));
    wait_ld();
    held += clock64() - c0;
    if constexpr (TAIL == 8) {
      float m = __uint_as_float(tail[0]);
#pragma unroll
      for (int j = 1; j < 8; ++j) asm volatile("max.f32 %0, %0, %1;" : "+f"(m) : "f"(__uint_as_float(tail[j])));
      check += __float_as_uint(m);
      uint32_t b[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int qi;
        asm volatile("cvt.rni.sat.s32.f32 %0, %1;" : "=r"(qi) : "f"(__uint_as_float(tail[j])));
        b[j] = static_cast<uint32_t>(qi) & 0xFFu;
      }
      asm volatile("st.global.v2.u32 [%0], {%1, %2};" ::"l"(o + SEGS), "r"(b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24),
                   "r"(b[4] | b[5] << 8 | b[6] << 16 | b[7] << 24) : "memory");
    }
#pragma unroll
    for (int i = 0; i < SEGS; ++i) {
      float m = __uint_as_float(buf[i][0]);
#pragma unroll
      for (int j = 1; j < 16; ++j) asm volatile("max.f32 %0, %0, %1;" : "+f"(m) : "f"(__uint_as_float(buf[i][j])));
      check += __float_as_uint(m);
      uint32_t b[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int qi;
        asm volatile("cvt.rni.sat.s32.f32 %0, %1;" : "=r"(qi) : "f"(__uint_as_float(buf[i][j])));
        b[j] = static_cast<uint32_t>(qi) & 0xFFu;
      }
      asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(o + i), "r"(b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24),
                   "r"(b[4] | b[5] << 8 | b[6] << 16 | b[7] << 24), "r"(b[8] | b[9] << 8 | b[10] << 16 | b[11] << 24),
                   "r"(b[12] | b[13] << 8 | b[14] << 16 | b[15] << 24) : "memory");
    }
  }
  chk[blockIdx.x * NT + threadIdx.x] = check;
  if (lane == 0) cycles[blockIdx.x * 8 + w] = held;
  __syncwarp();
  if (lane == 0 && atomicAdd(&done, 1) == WARPS - 1) stamp_ns(st, 0, s);
  span_end(s);
  tm_sync();
  tm_free(base);
#endif
}

using PdRegloadKernel = void (*)(int, uint4*, uint32_t*, unsigned long long*, unsigned long long*, uint32_t*, Span*);

inline PdRegloadKernel pd_regload_of(int w, int warps) {
  if (warps == 4) return w == 96 ? pd_regload<96, 4> : w == 128 ? pd_regload<128, 4> : w == 160 ? pd_regload<160, 4> : pd_regload<200, 4>;
  return w == 96 ? pd_regload<96, 8> : w == 128 ? pd_regload<128, 8> : w == 160 ? pd_regload<160, 8> : pd_regload<200, 8>;
}

//: the hand-off's expected stored bytes and thread checksums of a CTA's thread `th` (warps 8: two a lane quarter, 4: one): the wrong words of `got` (a thread's bytes, W of them) and of `sum`,
//: counted into `checked`. Host code: checked on the desk against a known-good fill and a faulty one
inline long long pd_regload_wrong(const uint8_t* got, uint32_t sum, int th, int W, int tiles, long long& checked) {
  const int row = 32 * ((th / 32) % 4) + th % 32, half = th / 128;
  long long wrong = 0;
  uint32_t want = 0;
  for (int i = 0; i * 16 < W; ++i) {
    const int n = std::min(16, W - 16 * i);
    int m = -1000;
    for (int j = 0; j < n; ++j, ++checked) {
      const int v = pd_logit(row, W * half + 16 * i + j);
      m = std::max(m, v);
      wrong += got[16 * i + j] != (v & 0xFF);
    }
    want += pd_bits(static_cast<float>(m));
  }
  ++checked;
  wrong += sum != want * static_cast<uint32_t>(tiles);
  return wrong;
}

//: A HAND-OFF CASE: p = {W, warps}. Every thread's checksum of its rows' maxes and every stored byte held; the listing's registers and local bytes
inline void pd_regload_case(Diag& x, const DiagCase& c) {
  const int W = static_cast<int>(c.p[0]), warps = static_cast<int>(c.p[1]), S = x.d.sms, tiles = x.quick ? 4 : 4096, NT = 32 * warps, stride = (W + 15) / 16 * 16;
  Result r;
  r.c = &c;
  PdRegloadKernel k = pd_regload_of(W, warps);
  occupy(k);
  cudaFuncAttributes attrs{};
  CK(cudaFuncGetAttributes(&attrs, k));
  uint32_t* chk = x.scratch + (size_t{1} << 23);
  unsigned long long* held = reinterpret_cast<unsigned long long*>(x.scratch + (size_t{1} << 23) + 65536);
  //: the stored bytes' room (S x 256 x W bytes) lies inside the scratch (its 2^24 words end where the old place began)
  uint4* out = reinterpret_cast<uint4*>(x.scratch + (size_t{1} << 23) + (size_t{1} << 20));
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, NT, kDiagOccupy>>>(tiles, out, chk, held, x.stamps, x.err, x.d.spans); }, kDiagRepeats, true);
  std::vector<uint8_t> got(static_cast<size_t>(S) * NT * stride);
  CK(cudaMemcpy(got.data(), out, got.size(), cudaMemcpyDeviceToHost));
  std::vector<uint32_t> sums(static_cast<size_t>(S) * NT);
  CK(cudaMemcpy(sums.data(), chk, sums.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int th = 0; th < NT; ++th) {
      const int row = 32 * ((th / 32) % 4) + th % 32, half = th / 128;
      const size_t slot = static_cast<size_t>(cta) * NT + (warps == 8 ? 2 * row + half : row);
      wrong += pd_regload_wrong(&got[slot * stride], sums[static_cast<size_t>(cta) * NT + th], th, W, tiles, checked);
    }
  r.check(counted(wrong, checked, "every stored byte (a word's low byte, its last tile) and every thread's checksum of its rows' maxes (x its tiles)"));
  r.check(waits_check(x, S));
  std::vector<unsigned long long> h(static_cast<size_t>(S) * 8);
  CK(cudaMemcpy(h.data(), held, h.size() * 8, cudaMemcpyDeviceToHost));
  double mean = 0;
  for (unsigned long long v : h) mean += static_cast<double>(v) / (static_cast<double>(S) * warps * tiles);
  r.member("cycles_first_load_to_last_word", "{\"mean\": " + json_number(mean) + ", \"unit\": \"cycles from a warp's first load issued to its wait's return, a hand-off (last launch, the clock counter)\"}");
  r.member("words_a_thread", std::to_string(W));
  r.member("warps", std::to_string(warps));
  r.member("registers_a_thread", std::to_string(attrs.numRegs));
  r.member("local_bytes_a_thread", std::to_string(attrs.localSizeBytes));
  r.member("spills", attrs.localSizeBytes > 0 ? "true" : "false");
  const double ghz = card_ghz(x);
  std::vector<double> cph, bpc;
  for (const Sample& a : t) {
    cph.push_back(a.stamps[0] * ghz / tiles);
    bpc.push_back(128.0 * (warps / 4) * W * 4 * tiles / (a.stamps[0] * ghz));
  }
  r.add("cycles_per_handoff", "cycles a hand-off (the 8 warps' last end over the tiles: the load, the wait and the words' use)", cph);
  r.add("loaded_bytes_per_cycle", "the tile columns' bytes loaded a cycle an SM (128 lanes x W words a half, a hand-off)", bpc);
  write_result(x, r);
}

}  // namespace probes
