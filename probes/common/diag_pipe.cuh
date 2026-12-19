// probes/common/diag_pipe.cuh -- GROUP 7, THE INTRA'S SECOND REQUEST (docs/specs/probes/diagnostics.md#the-groups-sm_100a), sm_100a's
// alone: the TILE PAIR'S PIPELINE whole (its staging copies, its Gram group and its value group, the read block's coefficients
// in shared memory or in tensor memory) and THE READ BLOCK'S ROUTES into tensor memory and into shared memory.
//
// THE READ BLOCK: u8 [tile][16 blocks][64 lines x 16 bytes] (a tile 16 KiB; `diag_intra.cuh`'s kReadTile), a LEVEL two consecutive
// tiles (256 digits of 128 tokens: lanes 0 to 63 the first tile's lines, 64 to 127 the second's), a term two levels: 16 K32
// slices, 64 KiB. In shared memory it is held AS THE TENSOR-MAP COPY LANDS IT (`kCopyReadBlock`'s box: block b of tile t, then
// block b of tile t + 1, 2 KiB): slice k of level l is the copies of blocks 2 (k % 8) and 2 (k % 8) + 1, its two K16 halves 2 KiB
// apart, its 8-row core matrices 128 bytes apart (a K-major, no-swizzle descriptor of LBO 2,048 and SBO 128: `pipe_a_desc`). In
// tensor memory (the TS step's A) it is a lane a token, its slice's 32 K bytes in 8 columns in K order (the layout the card's
// `a_tmem` rows wrote): `pipe_a_word`. Every route's CHECK steps a Gram from what it wrote against a K-varying B tile, so a
// layout that is not the one the TS step reads differs from the host's sums.
//
// `intra_pipe<WIDE, TS, NB, S, STAGED, SIDE>`: warp 0 issues (one lane elected once), warp 1's first lane copies. A tile pair's
// STAGE (S in flight, `STAGED`): its two levels' coefficients (two 1-D bulk copies of 16 KiB from a warmed table of bytes 1,
// K-major as the card's SS rows hold B; NARROW one of 3 KiB: three 16-digit levels, the digits' K halves of the three steps
// contiguous, the zero halves written once: LBO 3,072) behind one mbarrier, and its values (the tile-mode copy of 64 rows x 128
// bytes, row stride 512, swizzle 128B, as `g7.copy.tensor_map.64x128.sw128`; N136 two of them) behind another; the GRAM GROUP once
// the coefficients are in (WIDE 16 kind::i8 steps M128 N64 K32, 8 into each of two score tiles, A COMMIT AFTER EACH LEVEL'S 8 (two
// commits, each on a barrier of its own); NARROW 3, a step and a commit a level into each of three tiles, its second K half zero),
// the VALUE GROUP once the values are in (4 bf16 steps M128 NB K16, A one weight set in tensor memory, B the values and a ones
// tile), its commit freeing the stage; the Gram groups one tile pair ahead of the value groups. RESIDENT (not STAGED): the steps
// read one stage written once, two value groups' commits in flight, the copies off. SIDE: none, the scale FRAGMENT beside
// (`g7.fragment.per_level.w8.f2`'s warps 4 to 11, all four sub-cores, until the issuer ends), a ROUTE, or the DRAIN.
// THE ROUTES: TCGEN05.CP (the 16 slices from the shared read block by `tcgen05.cp.cta_group::1.128x256b` into the TS columns: ALONE,
// warp 2's elected lane, one commit and wait a read block; BESIDE the TS pipeline, the pipeline's own issuing lane between a value
// group and the next Gram, every `cp_every` tile pairs, the cycles of its 16 issues summed, the columns before it zeros) and the
// TENSOR MAP (warp 2's first lane, the 32 rank-4 copies of a term, 16 a level behind one barrier, two levels in flight, into the
// shared read block), alone (no tile pair) or beside the SS staged N72 pipeline, writing the bytes the pipeline reads (the same
// read block each time, from the L2).
// THE DRAIN: the M128 x (channels + 8)-column accumulator of `drain_value`s at column kPipeDrainAcc, drained by warps 12 on:
// INTERLEAVED (a unit's load, then its reductions, the next unit's load issued before them) or ROW FIRST (4 warps: every load of a
// thread's row, one wait, then its reductions: the accumulator released at that wait, the cycles from the first load issued to the
// wait's return summed), by every CTA or one in `every`, alone or beside the TS staged N72 pipeline.
#pragma once
#include <algorithm>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "diag_intra.cuh"
#include "diag_producer.cuh"

namespace probes {

enum PipeSide : int { kPipeNone = 0, kPipeFrag = 1, kRouteCp = 2, kRouteMap = 3, kPipeDrain = 4, kPipeDrainRow = 5 };
constexpr const char* kPipeSideNames[] = {"none", "fragment", "tcgen05_cp", "tensor_map", "drain", "drain_row_first"};
__host__ __device__ constexpr bool pipe_is_route(int side) { return side == kRouteCp || side == kRouteMap; }
__host__ __device__ constexpr bool pipe_is_frag(int side) { return side == kPipeFrag; }
//: THE DRAIN: its accumulator (channels + 8 columns of drain_value, written once before the span) at column kPipeDrainAcc, after the
//: TS pipeline's weights and accumulator (N72: columns 232 on; whose read block starts at 384, so 72 columns fit beside it and 136 alone)
constexpr int kPipeDrainAcc = 232, kPipeDrainFirst = 4;
//: a drain case's code (the case's last parameter): its parts (low 4 bits), columns a load (bits 4 to 15), warps (16 to 23), ROW FIRST
//: (bit 24, the kernel `kPipeDrainRow`), 128 channels (bit 25), one SM in eight (bit 26), the coefficients as one tile-mode copy (bit 27),
//: a route's `cp_every` (bits 32 to 47)
constexpr long long pipe_code(int dw, int dc, int parts, bool row_first, bool wide_rows, bool eighth, int cp_every = 0) {
  return (static_cast<long long>(cp_every) << 32) | (eighth ? 1ll << 26 : 0) | (wide_rows ? 1ll << 25 : 0) | (row_first ? 1ll << 24 : 0) |
         (static_cast<long long>(dw) << 16) | (static_cast<long long>(dc) << 4) | parts;
}

__host__ __device__ constexpr int pipe_steps(bool wide) { return wide ? 16 : 3; }
__host__ __device__ constexpr int pipe_tiles(bool wide) { return wide ? 2 : 3; }
//: the shared read block (WIDE a term's 64 KiB; NARROW three slices of a 16-digit block and a zero half each)
__host__ __device__ constexpr int pipe_rb(bool wide) { return wide ? 65536 : 12288; }
//: the read block in shared memory of a case: none where the TS pipeline's A is in tensor memory and a ring of 4 or more stages (the ring's stages are what shared memory is
//: for: 5 stages of 41,984 bytes and the read block's 64 KiB do not fit a CTA's 227 KiB, and no route reads the block there)
__host__ __device__ constexpr int pipe_rb_of(bool wide, bool ts, int side, int stages) {
  return wide && ts && side == kPipeNone && stages >= 4 ? 0 : pipe_rb(wide);
}
//: a stage's coefficients (WIDE two levels' 16 KiB; NARROW 3 KiB of digits and 3 KiB of zero halves) and the bytes copied in
__host__ __device__ constexpr int pipe_coef(bool wide) { return wide ? 32768 : 6144; }
__host__ __device__ constexpr int pipe_coef_copied(bool wide) { return wide ? 32768 : 3072; }
//: a stage's values (64 rows x 128 bytes a 64-channel slice) and the ones tile (8 rows) after them
__host__ __device__ constexpr int pipe_val(int nb) { return nb == 72 ? 8192 : 16384; }
__host__ __device__ constexpr int pipe_stage(bool wide, int nb) { return (pipe_coef(wide) + pipe_val(nb) + 1024 + 1023) / 1024 * 1024; }
//: tensor memory: the score tiles at 0, the weight set (4 K16 steps' A) after them, the accumulator after it, the fragment's
//: scores and weights after the accumulator (N72 alone), the route check's two tiles at kPipeCheck, the TS read block at kPipeA
__host__ __device__ constexpr int pipe_w0(bool wide) { return 64 * pipe_tiles(wide); }
__host__ __device__ constexpr int pipe_acc(bool wide) { return pipe_w0(wide) + 32; }
constexpr int kPipeCheck = 232, kPipeA = 384, kPipeCheckB = 2048;
//: the threads that fill and land the CTA's shared bytes (the fewest any case of the kernel launches: the drain's 8 warps)
constexpr int kPipeFill = 256;
__host__ __device__ constexpr int pipe_frag_in(bool wide, int nb) { return pipe_acc(wide) + nb; }

//: a level's tile pair (an even tile of the 16 MiB table) of CTA `cta`
__host__ __device__ inline uint32_t pipe_pair(uint32_t cta, int level) { return copy_offset(cta, level, 2 * kReadTile) / kReadTile; }
//: the table's byte of token `lane`'s line in level `level`'s block `block`, byte j
__host__ __device__ inline uint32_t pipe_offset(uint32_t cta, int level, int lane, int block, int j) {
  return (pipe_pair(cta, level) + lane / 64) * kReadTile + block * 1024 + (lane % 64) * 16 + j;
}
//: the word of token `lane`'s A in tensor memory at the read block's column c (slice c / 8, its K bytes 4 (c % 8) to + 3): WIDE
//: slice k level k / 8 blocks 2 (k % 8) and + 1; NARROW slice s block s of level 0, its second half (and a fourth slice) zero
__host__ __device__ inline uint32_t pipe_a_word(const uint8_t* table, uint32_t cta, bool wide, int lane, int c) {
  const int k = c / 8, w = c % 8;
  if (!wide && (w >= 4 || k >= 3)) return 0;
  const int level = wide ? k / 8 : 0, block = wide ? 2 * (k % 8) + w / 4 : k;
  const uint32_t at = pipe_offset(cta, level, lane, block, 4 * (w % 4));
  return table[at] | table[at + 1] << 8 | table[at + 2] << 16 | static_cast<uint32_t>(table[at + 3]) << 24;
}
//: the check's B (N64 x K32, the card's SS layout: `tc_desc`): K-varying, so a K order other than the step's moves the sums
__host__ __device__ constexpr uint32_t pipe_check_b(int n, int kb) { return 1 + (kb * 7 + n) % 11; }
//: a value row's bf16 (channel c of a 64-channel slice, the table's row a multiple of 64 plus c)
__host__ __device__ constexpr int pipe_value(int c) { return 1 + c % 4; }

//: a K-major, no-swizzle descriptor of LBO (the K halves' distance) and SBO (the 8-row groups')
__device__ __forceinline__ uint64_t pipe_desc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return (static_cast<uint64_t>(addr >> 4) & 0x3FFF) | (static_cast<uint64_t>(lbo >> 4) << 16) | (static_cast<uint64_t>(sbo >> 4) << 32) |
         (1ull << 46);
}
//: slice k of the shared read block as the copy lands it
__device__ __forceinline__ uint64_t pipe_a_desc(uint32_t rb, bool wide, int k) {
  return wide ? pipe_desc(rb + (k / 8) * 32768 + (k % 8) * 4096, 2048, 128) : pipe_desc(rb + k * 4096, 2048, 128);
}

//: THE `tcgen05.cp` ROUTE'S WORDS, A LANE AND A SLICE AT A TIME: the A columns the copy wrote (token `lane`'s word at column `kPipeA + c`, slice c / 8) held to the words the resident
//: form's fill writes there (`pipe_a_word`, which the TS step reads), the wrong ones counted by lane, by slice and by word of the slice, and (for one CTA) told apart: the
//: never-written (the columns' zeros before the copy, or the sentinel), a word that is another lane's at the same column (a lane shift: a layout), a word that is
//: this lane's at another column (a slice or word shift: a layout), and a word that is none of them (a copy cut short or a stale one: a race). A race moves between launches
//: and has no lane or slice of its own; a layout puts the same lanes and slices wrong every time
struct PipeCpReport {
  std::vector<double> by_lane = std::vector<double>(128, 0.0), by_slice = std::vector<double>(16, 0.0), by_word = std::vector<double>(8, 0.0);
  long long wrong = 0, checked = 0, never_written = 0, classified = 0, other_lane = 0, other_column = 0, neither = 0;
  std::map<int, long long> lane_delta;   //: (the lane holding the word the host expects at this lane's column) - this lane, mod 128: the wrong words equal to some lane's word
  std::map<int, long long> column_delta; //: the same lane's column that holds the word, less this one
  std::string first;
};

//: `got(lane, c)` is the word read back at column kPipeA + c of `lane`; `classify` tells the wrong words apart (a CTA's worth: 128 lanes' 128 columns' lookups each)
inline void pipe_cp_compare(PipeCpReport& rep, const uint8_t* table, uint32_t cta, bool wide, const std::function<uint32_t(int, int)>& got, bool classify) {
  for (int l = 0; l < 128; ++l)
    for (int c = 0; c < 128; ++c, ++rep.checked) {
      const uint32_t want = pipe_a_word(table, cta, wide, l, c), have = got(l, c);
      if (have == want) continue;
      ++rep.wrong;
      ++rep.by_lane[l];
      ++rep.by_slice[c / 8];
      ++rep.by_word[c % 8];
      if (rep.first.empty())
        rep.first = "{\"cta\": " + std::to_string(cta) + ", \"lane\": " + std::to_string(l) + ", \"slice\": " + std::to_string(c / 8) + ", \"word\": " + std::to_string(c % 8) +
                    ", \"got\": " + std::to_string(have) + ", \"want\": " + std::to_string(want) + "}";
      if (!classify) continue;
      ++rep.classified;
      if (have == 0u || have == 0xFFFFFFFFu) {
        ++rep.never_written;
        continue;
      }
      bool found = false;
      for (int l2 = 0; l2 < 128 && !found; ++l2)
        if (l2 != l && pipe_a_word(table, cta, wide, l2, c) == have) {
          ++rep.lane_delta[(l2 - l + 128) % 128];
          ++rep.other_lane;
          found = true;
        }
      for (int c2 = 0; c2 < 128 && !found; ++c2)
        if (c2 != c && pipe_a_word(table, cta, wide, l, c2) == have) {
          ++rep.column_delta[c2 - c];
          ++rep.other_column;
          found = true;
        }
      if (!found) ++rep.neither;
    }
}

inline std::string pipe_top_deltas(const std::map<int, long long>& m) {
  std::vector<std::pair<long long, int>> v;
  for (const auto& kv : m) v.push_back({kv.second, kv.first});
  std::sort(v.rbegin(), v.rend());
  std::string out = "[";
  for (size_t i = 0; i < v.size() && i < 4; ++i) out += (i ? ", " : "") + std::string("{\"delta\": ") + std::to_string(v[i].second) + ", \"words\": " + std::to_string(v[i].first) + "}";
  return out + "]";
}

struct PipeArgs {
  int pairs, blocks, iters;
  int source, dw, dc, dparts;
  int channels, every, cp_every, range_words;
  int coef_map;  //: the coefficients of a tile pair as one tile-mode copy of 32 KiB (the kernel's `rmap`, a map of the coefficients' table), not two bulk copies
  float* rows;
  unsigned long long* holds;
  const uint8_t* coef;
  const uint8_t* table;
};

//: THE FRAGMENT beside (per level, 2 in flight, `intra_side`'s), at its columns: warp w's lane quarter w % 4, h = (w - 4) / 4
template <int FIN, int FOUT>
__device__ __forceinline__ int pipe_fragment(uint32_t base, int w, int lane, volatile int* flag) {
  int it = 0;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  const int h = (w - 4) / 4;
  const uint32_t quarter = base + ((32u * (w % 4)) << 16);
  const float lane_scale = frag_scale(lane);
#pragma unroll 1
  for (; !*flag; ++it) {
    uint32_t r1[2][8], r2[2][8];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint32_t at = quarter + FIN + 32 * h + 16 * q;
      tm_ld8(at, r1[q]);
      tm_ld8(at + 8, r2[q]);
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint32_t packed[4];
      frag_weights<kFragLevel>(r1[q], r2[q], lane_scale, 0.5f, packed);
      asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1, %2, %3, %4};" ::"r"(quarter + FOUT + 16 * h + 4 * q),
                   "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]));
    }
    tm_wait_st();
  }
#endif
  return it;
}

//: ONE LOAD OF C COLUMNS a lane (no wait): `tcgen05.ld.32x32b.xC`
template <int C>
__device__ __forceinline__ void pipe_ldx(uint32_t at, uint32_t (&r)[C]) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  if constexpr (C == 8)
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "r"(at));
  else
    pd_ld<kPd32x32b, C>(at, r);
#endif
}

//: THE DRAIN of the 72-column accumulator at `quarter` (this warp's lane quarter): a warp of sub-index `sub` of `nsub` takes the data
//: units u = sub, sub + nsub, ... of 64 / C (C columns an instruction, each load issued before the reductions of the unit before
//: it), and the first sub-index the mass column (an x8 load, one `red.global.add.f32`). PARTS 0 the whole (load, wait, `red.global.add.v4.f32`
//: the unit's 64 channels' C / 4 reductions into the CTA's own contiguous rows, 64 f32 a row), 1 the loads alone (the registers
//: folded), 2 the reductions alone (from registers set once: drain_value depends on the column's place in its eight, so every unit
//: holds the same values). `passes` passes, or (0) until `flag`; returns the passes made
template <int C, int PARTS>
__device__ __forceinline__ int pipe_drain(uint32_t quarter, int row, float* mine, int sub, int nsub, int passes, volatile int* flag) {
  int count = 0;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  constexpr int nd = 64 / C;
  uint32_t fold = 0, buf[2][C], mass[8];
  float val[C];
#pragma unroll
  for (int j = 0; j < C; ++j) val[j] = 1.0f + static_cast<float>(row % 4) + static_cast<float>(j % 8);
  const auto reduce = [&](const float (&v)[C], int u) {
#pragma unroll
    for (int j = 0; j < C / 4; ++j)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(mine + row * 64 + C * u + 4 * j), "f"(v[4 * j]), "f"(v[4 * j + 1]),
                   "f"(v[4 * j + 2]), "f"(v[4 * j + 3]) : "memory");
  };
#pragma unroll 1
  while (passes ? count < passes : !*flag) {
    if constexpr (PARTS != 2) {
      if (sub < nd) pipe_ldx<C>(quarter + C * sub, buf[0]);
#pragma unroll
      for (int k = 0; k < nd; ++k) {
        const int u = sub + k * nsub;
        if (u < nd) {
          wait_ld();
          if (u + nsub < nd) pipe_ldx<C>(quarter + C * (u + nsub), buf[(k + 1) & 1]);
          if constexpr (PARTS == 0) {
            float f[C];
#pragma unroll
            for (int j = 0; j < C; ++j) f[j] = __uint_as_float(buf[k & 1][j]);
            reduce(f, u);
          } else {
#pragma unroll
            for (int j = 0; j < C; ++j) fold ^= buf[k & 1][j];
          }
        }
      }
      if (sub == 0) {
        pipe_ldx<8>(quarter + 64, mass);
        wait_ld();
        if constexpr (PARTS == 0)
          asm volatile("red.global.add.f32 [%0], %1;" ::"l"(mine + 128 * 64 + row), "f"(__uint_as_float(mass[0])) : "memory");
        else
          fold ^= mass[0];
      }
    } else {
#pragma unroll
      for (int k = 0; k < nd; ++k)
        if (sub + k * nsub < nd) reduce(val, sub + k * nsub);
      if (sub == 0)
        asm volatile("red.global.add.f32 [%0], %1;" ::"l"(mine + 128 * 64 + row), "f"(val[0]) : "memory");
    }
    ++count;
  }
  asm volatile("" ::"r"(fold));
#endif
  return count;
}

template <int C>
__device__ __forceinline__ int pipe_drain_parts(int parts, uint32_t quarter, int row, float* mine, int sub, int nsub, int passes, volatile int* flag) {
  return parts == 0 ? pipe_drain<C, 0>(quarter, row, mine, sub, nsub, passes, flag)
       : parts == 1 ? pipe_drain<C, 1>(quarter, row, mine, sub, nsub, passes, flag)
                    : pipe_drain<C, 2>(quarter, row, mine, sub, nsub, passes, flag);
}

//: THE DRAIN ROW FIRST, a warp a lane quarter: every load of the thread's row (CH channels in x32 loads, then the 8 mass columns' x8),
//: ONE wait (the accumulator released there), then its reductions (`red.global.add.v4.f32` of the channels into the CTA's own
//: contiguous rows of CH f32, one `red.global.add.f32` the mass). PARTS as `pipe_drain`'s. `held` takes the cycles from the first load
//: issued to the wait's return; `passes` passes, or (0) until `flag`; returns the passes made
template <int CH, int PARTS>
__device__ __forceinline__ int pipe_drain_row(uint32_t quarter, int row, float* mine, int passes, volatile int* flag, unsigned long long& held) {
  int count = 0;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  uint32_t fold = 0, buf[CH / 32][32], mass[8];
  float val[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) val[j] = 1.0f + static_cast<float>(row % 4) + static_cast<float>(j % 8);
#pragma unroll 1
  while (passes ? count < passes : !*flag) {
    if constexpr (PARTS != 2) {
      const unsigned long long c0 = clock64();
#pragma unroll
      for (int u = 0; u < CH / 32; ++u) pipe_ldx<32>(quarter + 32 * u, buf[u]);
      pipe_ldx<8>(quarter + CH, mass);
      wait_ld();
      held += clock64() - c0;
#pragma unroll
      for (int u = 0; u < CH / 32; ++u) {
        if constexpr (PARTS == 0) {
#pragma unroll
          for (int j = 0; j < 8; ++j)
            asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(mine + row * CH + 32 * u + 4 * j), "f"(__uint_as_float(buf[u][4 * j])),
                         "f"(__uint_as_float(buf[u][4 * j + 1])), "f"(__uint_as_float(buf[u][4 * j + 2])), "f"(__uint_as_float(buf[u][4 * j + 3])) : "memory");
        } else {
#pragma unroll
          for (int j = 0; j < 32; ++j) fold ^= buf[u][j];
        }
      }
      if constexpr (PARTS == 0) asm volatile("red.global.add.f32 [%0], %1;" ::"l"(mine + 128 * CH + row), "f"(__uint_as_float(mass[0])) : "memory");
      else fold ^= mass[0];
    } else {
#pragma unroll
      for (int u = 0; u < CH / 32; ++u)
#pragma unroll
        for (int j = 0; j < 8; ++j)
          asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(mine + row * CH + 32 * u + 4 * j), "f"(val[4 * j]), "f"(val[4 * j + 1]),
                       "f"(val[4 * j + 2]), "f"(val[4 * j + 3]) : "memory");
      asm volatile("red.global.add.f32 [%0], %1;" ::"l"(mine + 128 * CH + row), "f"(val[0]) : "memory");
    }
    ++count;
  }
  asm volatile("" ::"r"(fold));
#endif
  return count;
}

template <int CH>
__device__ __forceinline__ int pipe_drain_row_parts(int parts, uint32_t quarter, int row, float* mine, int passes, volatile int* flag,
                                                    unsigned long long& held) {
  return parts == 0 ? pipe_drain_row<CH, 0>(quarter, row, mine, passes, flag, held)
       : parts == 1 ? pipe_drain_row<CH, 1>(quarter, row, mine, passes, flag, held)
                    : pipe_drain_row<CH, 2>(quarter, row, mine, passes, flag, held);
}

template <bool WIDE, bool TS, int NB, int S, bool STAGED, int SIDE>
__global__ void __launch_bounds__(SIDE == kPipeDrain ? 512 : SIDE == kPipeDrainRow ? 256 : kThreads, 1) intra_pipe(const __grid_constant__ CUtensorMap vmap, const __grid_constant__ CUtensorMap rmap,
                                                          PipeArgs q, uint32_t* dump, unsigned long long* own, unsigned long long* st,
                                                          uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t cfull[S], vfull[S], empty[S], cempty[S], vbar[2], rbar[2], gbar[3], done;
  __shared__ volatile int flag;
  __shared__ int counts[32];
  __shared__ int drained;
  constexpr int rb = pipe_rb_of(WIDE, TS, SIDE, STAGED ? S : 0), stg = pipe_stage(WIDE, NB), coef = pipe_coef(WIDE), steps = pipe_steps(WIDE);
  constexpr int w0 = pipe_w0(WIDE), acc = pipe_acc(WIDE), fin = pipe_frag_in(WIDE, NB), fout = fin + 64;
  uint8_t* rbm = dyn;
  uint8_t* stages = dyn + rb;
  uint8_t* cb = stages + S * stg;
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  //: THE SHARED READ BLOCK, as the copy lands it (the tensor-map route starts from zeros: it lands it itself)
  //: (the loops over the CTA's shared bytes stride by kPipeFill and are the first kPipeFill threads': the drain launches 256 to 512 threads, and a stride of
  //: kThreads left the bytes of the others' places unwritten)
  for (int i = threadIdx.x; threadIdx.x < kPipeFill && i < rb / 16; i += kPipeFill) {
    const int o = i * 16, k = o / 4096, in = o % 4096, half = in / 2048, h = (in % 2048) / 1024, line = (in % 1024) / 16;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (SIDE != kRouteMap && (WIDE || half == 0)) {
      const int level = WIDE ? o / 32768 : 0, block = WIDE ? (o % 32768) / 2048 : k;
      v = *reinterpret_cast<const uint4*>(q.table + pipe_offset(blockIdx.x, level, 64 * h + line, block, 0));
    }
    reinterpret_cast<uint4*>(rbm)[i] = v;
  }
  //: THE STAGES: the ones tile after the values (and NARROW's zero halves); RESIDENT's stage 0 whole (coefficients 1, values)
  for (int sl = 0; sl < S; ++sl) {
    uint8_t* sg = stages + sl * stg;
    for (int i = threadIdx.x; threadIdx.x < kPipeFill && i < 512; i += kPipeFill) reinterpret_cast<uint32_t*>(sg + coef + pipe_val(NB))[i] = 0x3F803F80u;
    if (!WIDE)
      for (int i = threadIdx.x; threadIdx.x < kPipeFill && i < 768; i += kPipeFill) reinterpret_cast<uint32_t*>(sg + 3072)[i] = 0u;
    if (!STAGED) {
      for (int i = threadIdx.x; threadIdx.x < kPipeFill && i < (WIDE ? coef : 3072) / 4; i += kPipeFill) reinterpret_cast<uint32_t*>(sg)[i] = 0x01010101u;
      for (int i = threadIdx.x; threadIdx.x < kPipeFill && i < pipe_val(NB) / 4; i += kPipeFill) {
        const int row = (i * 4) / 128;
        reinterpret_cast<uint32_t*>(sg + coef)[i] = bf16_pair(static_cast<float>(pipe_value(row)));
      }
    }
  }
  for (int i = threadIdx.x; threadIdx.x < kPipeFill && i < kPipeCheckB; i += kPipeFill) {
    const int g = i / 256, c = (i % 256) / 128, r = (i % 128) / 16, b = i % 16;
    cb[i] = static_cast<uint8_t>(pipe_check_b(8 * g + r, 16 * c + b));
  }
  tc_tiles_done();
  tm_alloc(&base_s);
  if (threadIdx.x == 0) {
    for (int i = 0; i < S; ++i) {
      bar_init(smem_of(&cfull[i]), 1);
      bar_init(smem_of(&vfull[i]), 1);
      bar_init(smem_of(&empty[i]), 1);
      bar_init(smem_of(&cempty[i]), 1);
    }
    for (int i = 0; i < 2; ++i) {
      bar_init(smem_of(&vbar[i]), 1);
      bar_init(smem_of(&rbar[i]), 1);
    }
    for (int i = 0; i < 3; ++i) bar_init(smem_of(&gbar[i]), 1);
    bar_init(smem_of(&done), 1);
    flag = 0;
    drained = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tm_sync();
  const uint32_t base = base_s;
  //: tensor memory: scores and the accumulator 0, the weight set (1 and 2 by lane half), the fragment's scores, the TS read block
  tm_fill(base, 0, kPipeA, [&](uint32_t l, int c) -> uint32_t {
    if (c >= w0 && c < w0 + 32) return a_word(kF16, 0, l);
    if (pipe_is_frag(SIDE) && c >= fin && c < fout) {
      const int j = (c - fin) % 8, level = ((c - fin) / 8) % 2;
      return static_cast<uint32_t>(level ? frag_l2(static_cast<int>(l % 32), j) : frag_l1(static_cast<int>(l % 32), j));
    }
    return 0u;
  });
  tm_fill(base, kPipeA, 512 - kPipeA, [&](uint32_t l, int c) -> uint32_t {
    return TS && (SIDE == kPipeNone || SIDE == kPipeFrag || SIDE >= kPipeDrain) ? pipe_a_word(q.table, blockIdx.x, WIDE, static_cast<int>(l), c - kPipeA) : 0u;
  });
  if (SIDE >= kPipeDrain)
    tm_fill(base, kPipeDrainAcc, q.channels + 8, [](uint32_t l, int c) {
      return __float_as_uint(static_cast<float>(drain_value(static_cast<int>(l), c - kPipeDrainAcc)));
    });
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_begin(s);
  asm volatile("tcgen05.fence::after_thread_sync;");
  const uint32_t rba = smem_of(rbm), sga = smem_of(stages);
  int count = 0, end_word = -1;
  unsigned long long cp_cycles = 0, held = 0, wait_c = 0, wait_v = 0, wait_empty = 0;
  if (w == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    unsigned long long mine = 0;
#pragma unroll 1
    for (int p = 0; p <= q.pairs && q.pairs > 0; ++p) {
      if (p < q.pairs) {
        const int sl = STAGED ? p % S : 0;
        if (STAGED) {
          const unsigned long long a0 = clock64();
          dwait(smem_of(&cfull[sl]), (p / S) & 1, err);
          wait_c += clock64() - a0;
        }
        asm volatile("tcgen05.fence::after_thread_sync;");
        const unsigned long long c0 = clock64();
        const uint32_t sg = sga + sl * stg;
#pragma unroll
        for (int k = 0; k < steps; ++k) {
          const uint32_t d = t + 64 * (WIDE ? k / 8 : k), accumulate = WIDE ? (k % 8) != 0 : 0;
          const uint64_t bd = WIDE ? tc_desc(sg + k * 2048) : pipe_desc(sg + k * 1024, 3072, 128);
          if constexpr (TS) i8_step<true>(d, t + kPipeA + 8 * k, 0, bd, idesc_u8(128, 64), accumulate, one);
          else i8_step<false>(d, 0, pipe_a_desc(rba, WIDE, k), bd, idesc_u8(128, 64), accumulate, one);
          //: a level's steps are a commit of their own (WIDE its 8, NARROW its one)
          if (!WIDE || k % 8 == 7) tc_commit_warp(smem_of(&gbar[WIDE ? k / 8 : k]), one);
        }
        //: THE COEFFICIENT RING'S OWN RELEASE: the stage's coefficients are free at the commit of its tile pair's last level (the values' ring releases at the value group's)
        if (STAGED) tc_commit_warp(smem_of(&cempty[sl]), one);
        mine += clock64() - c0;
      }
      if (p >= 1) {
        const int pv = p - 1, sl = STAGED ? pv % S : 0;
        if (STAGED) {
          const unsigned long long a0 = clock64();
          dwait(smem_of(&vfull[sl]), (pv / S) & 1, err);
          wait_v += clock64() - a0;
        }
        asm volatile("tcgen05.fence::after_thread_sync;");
        const unsigned long long c0 = clock64();
        const uint64_t bd = pd_sw128(sga + sl * stg + coef);
#pragma unroll
        for (int j = 0; j < 4; ++j) dmma_warp(t + acc, t + w0 + 8 * j, bd + 2 * j, idesc_f16(128, NB), 1, one);
        tc_commit_warp(STAGED ? smem_of(&empty[sl]) : smem_of(&vbar[pv & 1]), one);
        mine += clock64() - c0;
        //: THE COPY BESIDE: the pipeline's own issuing lane puts the read block's 16 slices into the TS columns between a value group and
        //: the next Gram, once every `cp_every` tile pairs (the cycles its 16 issues take summed)
        if constexpr (SIDE == kRouteCp) {
          if (q.cp_every > 0 && pv % q.cp_every == 0) {
            const unsigned long long c1 = clock64();
#pragma unroll
            for (int k = 0; k < 16; ++k)
              asm volatile("{.reg .pred e; setp.ne.b32 e, %2, 0;\n@e tcgen05.cp.cta_group::1.128x256b [%0], %1;}"
                           ::"r"(t + kPipeA + 8 * k), "l"(pipe_a_desc(rba, true, k)), "r"(one) : "memory");
            cp_cycles += clock64() - c1;
          }
        }
        if (!STAGED && pv >= 1) dwait(smem_of(&vbar[(pv - 1) & 1]), ((pv - 1) >> 1) & 1, err);
      }
    }
    if (q.pairs > 0) {
      tc_commit_warp(smem_of(&done), one);
      dwait(smem_of(&done), 0, err);
      end_word = 1;
    }
    if (lane == 0) {
      own[blockIdx.x] = mine;
      q.holds[blockIdx.x * 32] = cp_cycles;
      q.holds[blockIdx.x * 32 + 2] = wait_c;
      q.holds[blockIdx.x * 32 + 3] = wait_v;
      flag = 1;
    }
  } else if (w == 1 && STAGED && q.pairs > 0) {
    if (lane == 0) {
#pragma unroll 1
      for (int p = 0; p < q.pairs; ++p) {
        const int sl = p % S, n = p / S;
        //: the coefficients wait their own ring's release (the tile pair's last Gram level), the values the value group's
        if (n > 0) {
          const unsigned long long a0 = clock64();
          dwait(smem_of(&cempty[sl]), (n - 1) & 1, err);
          wait_empty += clock64() - a0;
        }
        const uint32_t sg = sga + sl * stg, cbar = smem_of(&cfull[sl]), vb = smem_of(&vfull[sl]);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(cbar), "r"(pipe_coef_copied(WIDE)) : "memory");
        if constexpr (WIDE) {
          if (q.coef_map) {
            //: BOTH LEVELS' PLANES AS ONE TILE-MODE COPY: a box of 256 bytes x 128 rows (32 KiB) of the coefficients' table in place of two bulk copies of 16 KiB
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                         ::"r"(sg), "l"(&rmap), "r"(0), "r"(static_cast<uint32_t>((blockIdx.x * 977u + p * 128u) % (kCopyTable / 256 - 128))), "r"(cbar) : "memory");
          } else {
#pragma unroll
            for (int l = 0; l < 2; ++l)
              asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                           ::"r"(sg + l * 16384), "l"(q.source ? q.coef + (q.source == 1 ? blockIdx.x : 0u) * 524288ull + ((2 * p + l) % 32) * 16384ull : q.coef + copy_offset(blockIdx.x, 2 * p + l, 16384)), "n"(16384), "r"(cbar) : "memory");
          }
        } else {
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       ::"r"(sg), "l"(q.source ? q.coef + (q.source == 1 ? blockIdx.x : 0u) * 524288ull + (p % 128) * 4096ull : q.coef + copy_offset(blockIdx.x, p, 4096)), "n"(3072), "r"(cbar) : "memory");
        }
        if (n > 0) {
          const unsigned long long a0 = clock64();
          dwait(smem_of(&empty[sl]), (n - 1) & 1, err);
          wait_empty += clock64() - a0;
        }
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(vb), "r"(pipe_val(NB)) : "memory");
#pragma unroll
        for (int v = 0; v < NB / 64; ++v) {
          const uint32_t at = q.source ? (q.source == 1 ? blockIdx.x : 0u) * 256 + 64 * ((p + v) % 4) : copy_offset(blockIdx.x, p + 7919 * v, 64 * 512) / 512;
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                       ::"r"(sg + coef + v * 8192), "l"(&vmap), "r"(32 * (p % 4)), "r"(at), "r"(vb) : "memory");
        }
      }
      q.holds[blockIdx.x * 32 + 1] = wait_empty;
      end_word = 0;
    }
  } else if (pipe_is_frag(SIDE) && w >= 4 && w < 12) {
    count = pipe_fragment<fin, fout>(base, w, lane, &flag);
    end_word = 2 + (w - 4) / 4;
  } else if (SIDE >= kPipeDrain && w >= kPipeDrainFirst && w - kPipeDrainFirst < q.dw && blockIdx.x % q.every == 0) {
    //: THE DRAIN: warp w - 12 of q.dw, its lane quarter (w - 12) % 4 and sub-index (w - 12) / 4 (only the CTAs `every` apart drain)
    const int dwi = w - kPipeDrainFirst, qd = dwi % 4, row = 32 * qd + lane;
    const uint32_t quarter = base + ((32u * qd) << 16) + kPipeDrainAcc;
    float* mine = q.rows + static_cast<size_t>(blockIdx.x) * q.range_words;
    if constexpr (SIDE == kPipeDrainRow) {
      if (q.channels == 128) count = pipe_drain_row_parts<128>(q.dparts, quarter, row, mine, q.blocks, &flag, held);
      else count = pipe_drain_row_parts<64>(q.dparts, quarter, row, mine, q.blocks, &flag, held);
    } else {
      switch (q.dc) {
        case 8: count = pipe_drain_parts<8>(q.dparts, quarter, row, mine, dwi / 4, q.dw / 4, q.blocks, &flag); break;
        case 16: count = pipe_drain_parts<16>(q.dparts, quarter, row, mine, dwi / 4, q.dw / 4, q.blocks, &flag); break;
        default: count = pipe_drain_parts<32>(q.dparts, quarter, row, mine, dwi / 4, q.dw / 4, q.blocks, &flag); break;
      }
    }
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncwarp();
    if (lane == 0) q.holds[blockIdx.x * 32 + w] = held;
    if (lane == 0 && atomicAdd(&drained, 1) == q.dw - 1) stamp_ns(st, 10, s);
  } else if (SIDE == kRouteCp && w == 2 && q.pairs == 0) {
    //: TCGEN05.CP: the 16 slices from the shared read block into the TS columns, one commit and its wait a read block
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
#pragma unroll 1
    for (; q.blocks ? count < q.blocks : !flag; ++count) {
#pragma unroll
      for (int k = 0; k < 16; ++k)
        asm volatile("{.reg .pred e; setp.ne.b32 e, %2, 0;\n@e tcgen05.cp.cta_group::1.128x256b [%0], %1;}"
                     ::"r"(t + kPipeA + 8 * k), "l"(pipe_a_desc(rba, true, k)), "r"(one) : "memory");
      if (lane == 0) stamp_ns(st, 4, s);
      tc_commit_warp(smem_of(&rbar[0]), one);
      dwait(smem_of(&rbar[0]), count & 1, err);
    }
    end_word = 5;
  } else if (SIDE == kRouteMap && w == 2) {
    //: THE TENSOR MAP: a term's 32 rank-4 copies, 16 a level behind its barrier, two levels in flight, into the read block
    if (lane == 0) {
#pragma unroll 1
      for (; q.blocks ? count < q.blocks : !flag; ++count)
#pragma unroll 1
        for (int l = 0; l < 2; ++l) {
          const uint32_t bar = smem_of(&rbar[l]);
          if (count > 0) dwait(bar, (count - 1) & 1, err);
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(32768) : "memory");
#pragma unroll
          for (int b = 0; b < 16; ++b)
            asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];"
                         ::"r"(rba + l * 32768 + b * 2048), "l"(&rmap), "r"(0), "r"(0), "r"(b), "r"(pipe_pair(blockIdx.x, l)), "r"(bar)
                         : "memory");
          stamp_ns(st, 4, s);
        }
      for (int l = 0; l < 2 && count > 0; ++l) dwait(smem_of(&rbar[l]), (count - 1) & 1, err);
      end_word = 5;
    }
  }
  if (end_word >= 0 && lane == 0) stamp_ns(st, end_word, s);
  if (lane == 0 && w < 32) counts[w] = count;
  //: the route's copies (waited for through their commit) ordered before the CTA's join, for the check's steps that read what they wrote
  asm volatile("tcgen05.fence::before_thread_sync;");
  span_end(s);
  //: THE ROUTE'S CHECK: a Gram stepped from what it wrote (TS: the read block's columns; the tensor map: the landed read block)
  //: against the K-varying B, into the check's two tiles
  if (pipe_is_route(SIDE) && w == 0) {
    const uint32_t t = __shfl_sync(0xFFFFFFFFu, base, 0), one = elect_one();
    asm volatile("tcgen05.fence::after_thread_sync;");
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const uint32_t d = t + kPipeCheck + 64 * (k / 8), accumulate = (k % 8) != 0;
      if (SIDE == kRouteMap) i8_step<false>(d, 0, pipe_a_desc(rba, true, k), tc_desc(smem_of(cb)), idesc_u8(128, 64), accumulate, one);
      else i8_step<true>(d, t + kPipeA + 8 * k, 0, tc_desc(smem_of(cb)), idesc_u8(128, 64), accumulate, one);
    }
    tc_commit_warp(smem_of(&done), one);
    dwait(smem_of(&done), q.pairs > 0 ? 1 : 0, err);
  }
  __syncthreads();
  if (threadIdx.x < 32) own[gridDim.x + blockIdx.x * 32 + threadIdx.x] = static_cast<unsigned long long>(counts[threadIdx.x]);
  tm_sync();
  tm_dump(base, 0, 512, dump);
  //: the last stage and the read block as they are after the span (the landed bytes' check)
  uint32_t* landed = dump + static_cast<size_t>(gridDim.x) * 128 * 512 + static_cast<size_t>(blockIdx.x) * ((rb + stg) / 4);
  const int last = STAGED && q.pairs > 0 ? (q.pairs - 1) % S : 0;
  for (int i = threadIdx.x; threadIdx.x < kPipeFill && i < rb / 4; i += kPipeFill) landed[i] = reinterpret_cast<const uint32_t*>(rbm)[i];
  for (int i = threadIdx.x; threadIdx.x < kPipeFill && i < stg / 4; i += kPipeFill) landed[rb / 4 + i] = reinterpret_cast<const uint32_t*>(stages + last * stg)[i];
  tm_free(base);
#endif
}

using PipeKernel = void (*)(const CUtensorMap, const CUtensorMap, PipeArgs, uint32_t*, unsigned long long*, unsigned long long*, uint32_t*,
                            Span*);

//: the kernels the cases run: p = {wide, ts, nb, stages (0: resident), side}
inline PipeKernel pipe_of(bool wide, bool ts, int nb, int stages, int side) {
  if (side == kRouteCp) return intra_pipe<true, true, 72, 2, true, kRouteCp>;
  if (side == kPipeDrain) return intra_pipe<true, true, 72, 2, true, kPipeDrain>;
  if (side == kPipeDrainRow) return intra_pipe<true, true, 72, 2, true, kPipeDrainRow>;
  if (side == kRouteMap) return intra_pipe<true, false, 72, 2, true, kRouteMap>;
  if (side == kPipeFrag) return intra_pipe<true, true, 72, 2, true, kPipeFrag>;
  if (!wide) return stages == 4 ? intra_pipe<false, true, 72, 4, true, kPipeNone> : stages == 8 ? intra_pipe<false, true, 72, 8, true, kPipeNone> : intra_pipe<false, true, 72, 2, true, kPipeNone>;
  if (!ts) return stages == 0 ? intra_pipe<true, false, 72, 2, false, kPipeNone> : intra_pipe<true, false, 72, 2, true, kPipeNone>;
  if (nb == 136) return intra_pipe<true, true, 136, 2, true, kPipeNone>;
  return stages == 0 ? intra_pipe<true, true, 72, 2, false, kPipeNone>
       : stages == 2 ? intra_pipe<true, true, 72, 2, true, kPipeNone>
       : stages == 3 ? intra_pipe<true, true, 72, 3, true, kPipeNone>
       : stages == 4 ? intra_pipe<true, true, 72, 4, true, kPipeNone>
                     : intra_pipe<true, true, 72, 5, true, kPipeNone>;
}

//: THE VALUES' TABLE (the destination's second 16 MiB): rows of 512 bytes, row r's bf16 1 + r % 4 throughout
__global__ void pipe_values(uint32_t* t, uint32_t words) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
    const uint32_t v = bf16_pair(static_cast<float>(pipe_value(static_cast<int>(i / 128))));
    t[i] = v;
  }
}

//: THE SOURCE AXIS' TABLES: a 512 KiB region of coefficients (bytes 1) and a 128 KiB region of values (256 rows of 512 bytes) for each of `regions`
//: CTAs (or pairs), warmed by the warm-up launch; made once a process (and again where more regions are asked)
inline void pipe_own_tables(int regions, uint8_t*& coef, uint8_t*& values) {
  static uint8_t* coef_own = nullptr;
  static uint8_t* value_own = nullptr;
  static int have = 0;
  if (have < regions) {
    if (coef_own) CK(cudaFree(coef_own));
    if (value_own) CK(cudaFree(value_own));
    CK(cudaMalloc(&coef_own, static_cast<size_t>(regions) * 524288));
    CK(cudaMalloc(&value_own, static_cast<size_t>(regions) * 256 * 512));
    CK(cudaMemset(coef_own, 1, static_cast<size_t>(regions) * 524288));
    pipe_values<<<regions * 4, 256>>>(reinterpret_cast<uint32_t*>(value_own), static_cast<uint32_t>(regions) * 256 * 128);
    CK(cudaDeviceSynchronize());
    have = regions;
  }
  coef = coef_own;
  values = value_own;
}

//: THE SHAPES OF `tcgen05.cp` (u8 data, no decompression): each shape copies one tagged 4 KiB source (word w holds 0xA5000000 | w, K-major no-swizzle: row r's byte b of half h at
//: 128 (r / 8) + 16 (r % 8) + b + 2048 h, the descriptor of `pipe_a_desc`) into the first 8 columns of a tensor memory the sentinel fills, and the host reads off every lane's
//: words: which source rows and halves each lane holds, which lanes are written, and how many lanes hold the same source row (the multicast shapes replicate)
enum CpShape : int { kCp128x256 = 0, kCp4x256, kCp128x128, kCp64x128_02_13, kCp64x128_01_23, kCp32x128x4, kCpShapes };
constexpr const char* kCpShapeNames[] = {"128x256b", "4x256b", "128x128b", "64x128b.warpx2::02_13", "64x128b.warpx2::01_23", "32x128b.warpx4"};
constexpr const char* kCpShapeIds[] = {"128x256b", "4x256b", "128x128b", "64x128b_warpx2_02_13", "64x128b_warpx2_01_23", "32x128b_warpx4"};

#define PIPE_CP_ASM(SHAPE_STR) \
  asm volatile("{.reg .pred e; setp.ne.b32 e, %2, 0;\n@e tcgen05.cp.cta_group::1." SHAPE_STR " [%0], %1;}" ::"r"(base), "l"(desc), "r"(one) : "memory")

template <int SHAPE>
__global__ void __launch_bounds__(128, 1) cp_shape(uint32_t* dump, uint32_t* err) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ uint32_t base_s;
  __shared__ __align__(8) uint64_t bar;
  tm_alloc(&base_s);
  for (uint32_t i = threadIdx.x; i < 1024; i += 128) reinterpret_cast<uint32_t*>(dyn)[i] = 0xA5000000u | i;
  if (threadIdx.x == 0) {
    bar_init(smem_of(&bar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  tm_sync();
  const uint32_t base = base_s;
  tm_fill(base, 0, 8, [](uint32_t, int) { return 0xDEADBEEFu; });
  tm_sync();
  if (threadIdx.x < 32) {
    const uint32_t one = elect_one();
    const uint64_t desc = pipe_desc(smem_of(dyn), 2048, 128);
    if constexpr (SHAPE == kCp128x256) PIPE_CP_ASM("128x256b");
    if constexpr (SHAPE == kCp4x256) PIPE_CP_ASM("4x256b");
    if constexpr (SHAPE == kCp128x128) PIPE_CP_ASM("128x128b");
    if constexpr (SHAPE == kCp64x128_02_13) PIPE_CP_ASM("64x128b.warpx2::02_13");
    if constexpr (SHAPE == kCp64x128_01_23) PIPE_CP_ASM("64x128b.warpx2::01_23");
    if constexpr (SHAPE == kCp32x128x4) PIPE_CP_ASM("32x128b.warpx4");
    tc_commit_warp(smem_of(&bar), one);
    if (threadIdx.x == 0) dwait(smem_of(&bar), 0, err);
    __syncwarp();
  }
  tm_sync();
  tm_dump(base, 0, 8, dump);
  for (uint32_t i = threadIdx.x; i < 1024; i += 128) dump[128 * 8 + i] = reinterpret_cast<uint32_t*>(dyn)[i];
  tm_free(base);
#endif
}

//: THE SHAPE CASE: p = {shape}; one launch, no timing: the readback decoded into the lanes each source row reached
inline void cp_shape_case(Diag& x, const DiagCase& c) {
  const int shape = static_cast<int>(c.p[0]);
  Result r;
  r.c = &c;
  using K = void (*)(uint32_t*, uint32_t*);
  const K ks[] = {cp_shape<kCp128x256>, cp_shape<kCp4x256>, cp_shape<kCp128x128>, cp_shape<kCp64x128_02_13>, cp_shape<kCp64x128_01_23>, cp_shape<kCp32x128x4>};
  const int dynamic = 4096 + 1024;
  CK(cudaFuncSetAttribute(ks[shape], cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic));
  CK(cudaMemset(x.scratch, 0, (128 * 8 + 1024) * 4));
  ks[shape]<<<1, 128, dynamic>>>(x.scratch, x.err);
  CK(cudaDeviceSynchronize());
  CK(cudaGetLastError());
  std::vector<uint32_t> d(128 * 8 + 1024);
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  //: the tags: a word is the sentinel or a tag of the source (0xA5 and a word index below 1024); the source held whole
  long long bad = 0, bad_src = 0;
  for (int i = 0; i < 128 * 8; ++i) bad += !(d[i] == 0xDEADBEEFu || ((d[i] >> 24) == 0xA5u && (d[i] & 0xFFFFFF) < 1024));
  for (int i = 0; i < 1024; ++i) bad_src += d[128 * 8 + i] != (0xA5000000u | i);
  r.check(counted(bad, 128 * 8, "words read back from tensor memory: the sentinel or a tag of the source"));
  r.check(counted(bad_src, 1024, "words of the shared source after the copy: its tags"));
  r.check(waits_check(x, 1));
  //: lane l's words 0-3 and 4-7 are two 16-byte pieces, each a source (row, half): row = 8 (byte % 2048 / 128) + byte % 128 / 16, half = byte / 2048
  const auto piece = [&](int l, int p, int& row, int& half) {
    const uint32_t w = d[l * 8 + 4 * p];
    if (w == 0xDEADBEEFu) return false;
    const uint32_t byte = 4 * (w & 0xFFFFFF);
    row = static_cast<int>(8 * ((byte % 2048) / 128) + (byte % 128) / 16);
    half = static_cast<int>(byte / 2048);
    return true;
  };
  int lanes = 0, words = 0, whole_pieces = 0;
  std::vector<int> per_row(128, 0);
  std::vector<double> row0(128, -1), row1(128, -1), half0(128, -1), half1(128, -1), written(128, 0);
  for (int l = 0; l < 128; ++l) {
    int w = 0;
    for (int i = 0; i < 8; ++i) w += d[l * 8 + i] != 0xDEADBEEFu;
    words += w;
    lanes += w > 0;
    written[l] = w;
    int rr, hh;
    if (piece(l, 0, rr, hh)) row0[l] = rr, half0[l] = hh, ++per_row[rr], ++whole_pieces;
    if (piece(l, 1, rr, hh)) row1[l] = rr, half1[l] = hh;
  }
  int max_lanes_a_row = 0, rows_reached = 0;
  for (int v : per_row) max_lanes_a_row = std::max(max_lanes_a_row, v), rows_reached += v > 0;
  //: the lanes in runs of consecutive source rows
  std::string runs = "[";
  for (int l = 0; l < 128;) {
    if (row0[l] < 0) { ++l; continue; }
    int e = l;
    while (e + 1 < 128 && row0[e + 1] == row0[e] + 1 && half0[e + 1] == half0[l] && written[e + 1] == written[l]) ++e;
    runs += std::string(runs.size() > 1 ? ", " : "") + "{\"lanes\": [" + std::to_string(l) + ", " + std::to_string(e) + "], \"rows\": [" + std::to_string(static_cast<int>(row0[l])) + ", " +
            std::to_string(static_cast<int>(row0[e])) + "], \"half\": " + std::to_string(static_cast<int>(half0[l])) + ", \"second_piece_row\": " + std::to_string(static_cast<int>(row1[l])) +
            ", \"words_a_lane\": " + std::to_string(static_cast<int>(written[l])) + "}";
    l = e + 1;
  }
  runs += "]";
  r.member("shape", json_text(kCpShapeNames[shape]));
  r.member("lanes_written", std::to_string(lanes));
  r.member("words_written", std::to_string(words));
  r.member("source_rows_reached_by_first_piece", std::to_string(rows_reached));
  r.member("most_lanes_holding_one_source_row", std::to_string(max_lanes_a_row));
  r.member("runs_of_lanes", runs);
  r.member("first_piece_row_of_lane", json_list(row0));
  r.member("first_piece_half_of_lane", json_list(half0));
  r.member("second_piece_row_of_lane", json_list(row1));
  r.member("second_piece_half_of_lane", json_list(half1));
  r.member("words_written_of_lane", json_list(written));
  (void)whole_pieces;
  write_result(x, r);
}

//: THE COEFFICIENTS' TILE-MODE MAP: the table of ones as rows of 256 bytes, a box of 256 bytes x 128 rows (32 KiB: both levels' planes of a tile pair), no swizzle
inline CUtensorMap pipe_coef_map(const uint8_t* table) {
  void* entry = nullptr;
  cudaDriverEntryPointQueryResult found{};
  CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &found));
  CUtensorMap map{};
  const cuuint64_t dims[2] = {256, kCopyTable / 256}, strides[1] = {256};
  const cuuint32_t box[2] = {256, 128}, element[2] = {1, 1};
  const CUresult r = reinterpret_cast<EncodeTiled>(entry)(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(table), dims, strides, box, element,
                                                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    std::fprintf(stderr, "pipe_coef_map: cuTensorMapEncodeTiled refused the map (%d)\n", static_cast<int>(r));
    std::exit(2);
  }
  return map;
}

//: A PIPELINE OR ROUTE CASE: p = {wide, ts, nb, stages (0: resident), side, route alone (1)}
inline void intra_pipe_case(Diag& x, const DiagCase& c) {
  const bool wide = c.p[0] != 0, ts = c.p[1] != 0, alone = c.p[5] != 0;
  const int nb = static_cast<int>(c.p[2]), stages = static_cast<int>(c.p[3]), side = static_cast<int>(c.p[4]), S = x.d.sms;
  const int source = static_cast<int>(c.p[6]), dw = static_cast<int>((c.p[7] >> 16) & 0xFF), dc = static_cast<int>((c.p[7] >> 4) & 0xFFF),
            dparts = static_cast<int>(c.p[7] & 15), cp_every = static_cast<int>((c.p[7] >> 32) & 0xFFFF);
  const bool row_first = side == kPipeDrainRow, eighth = ((c.p[7] >> 26) & 1) != 0;
  const int channels = ((c.p[7] >> 25) & 1) ? 128 : 64, every = eighth ? 8 : 1;
  const bool drain = side >= kPipeDrain, route = pipe_is_route(side), frag = pipe_is_frag(side), staged = stages != 0 || route || frag || drain;
  const int S_ = stages == 0 ? 2 : stages, rb = pipe_rb_of(wide, ts, side, stages), stg = pipe_stage(wide, nb), coef = pipe_coef(wide);
  PipeArgs q{};
  q.pairs = alone ? 0 : x.quick ? 4 : 1024;
  q.blocks = alone ? (x.quick ? 2 : 256) : 0;
  q.source = source;
  q.dw = dw;
  q.dc = dc;
  q.dparts = dparts;
  q.channels = channels;
  q.every = every;
  q.cp_every = cp_every;
  q.range_words = 128 * channels + 128;
  //: the scratch's layout (its 2^24 words): the Gram's words (S x 128 x 512), the landed bytes (S x (rb + stg) / 4 words), the drain's rows (S x
  //: range_words f32), then the issuers' counts and holds (S x 33 words of 8 bytes each)
  const size_t landed_end = static_cast<size_t>(S) * 128 * 512 + static_cast<size_t>(S) * ((rb + stg) / 4);
  const size_t rows_at = (landed_end + 4095) & ~size_t{4095};
  const size_t own_at = (rows_at + (drain ? static_cast<size_t>(S) * q.range_words : 0) + 4095) & ~size_t{4095};
  if (own_at + 4 * static_cast<size_t>(S) * 33 * 2 > kScratchWords) {
    std::fprintf(stderr, "diagnose: the pipeline's buffers do not fit the scratch\n");
    std::exit(2);
  }
  q.rows = reinterpret_cast<float*>(x.scratch + rows_at);
  q.holds = reinterpret_cast<unsigned long long*>(x.scratch + own_at) + static_cast<size_t>(S) * 33;
  const size_t range = static_cast<size_t>(S) * q.range_words * 4;
  uint8_t* ones = reinterpret_cast<uint8_t*>(x.d.dst);
  uint8_t* values = ones + kCopyTable;
  CK(cudaMemset(ones, 1, kCopyTable));
  pipe_values<<<S * 4, 256>>>(reinterpret_cast<uint32_t*>(values), kCopyTable / 4);
  CK(cudaDeviceSynchronize());
  q.coef = ones;
  q.table = reinterpret_cast<const uint8_t*>(x.d.src);
  CUtensorMap vmap = head_map(values);
  if (source) {
    uint8_t *coef_own = nullptr, *value_own = nullptr;
    pipe_own_tables(S, coef_own, value_own);
    q.coef = coef_own;
    vmap = head_map(value_own, static_cast<uint64_t>(S) * 256);
  }
  const bool coef_map = ((c.p[7] >> 27) & 1) != 0;
  q.coef_map = coef_map;
  const CUtensorMap rmap = coef_map ? pipe_coef_map(ones) : read_block_map(x.d.src);
  PipeKernel k = pipe_of(wide, ts, nb, stages, side);
  const int dynamic = std::max(kDiagOccupy, rb + S_ * stg + kPipeCheckB + 1024);
  occupy(k, dynamic - kDiagOccupy);
  unsigned long long* own = reinterpret_cast<unsigned long long*>(x.scratch + own_at);
  Result r;
  r.c = &c;
  const int threads = drain ? 32 * (kPipeDrainFirst + dw) : kThreads;
  std::vector<Sample> t = timed(x, S, [&] {
    if (drain) CK(cudaMemsetAsync(q.rows, 0, range));
    k<<<S, threads, dynamic>>>(vmap, rmap, q, x.scratch, own, x.stamps, x.err, x.d.spans);
  }, kDiagRepeats, true);
  //: the host's table and the sums the Gram steps make of it
  std::vector<uint8_t> tab(kCopyTable);
  CK(cudaMemcpy(tab.data(), x.d.src, kCopyTable, cudaMemcpyDeviceToHost));
  std::vector<uint32_t> d(static_cast<size_t>(S) * 128 * 512);
  CK(cudaMemcpy(d.data(), x.scratch, d.size() * 4, cudaMemcpyDeviceToHost));
  const int tiles = pipe_tiles(wide), w0 = pipe_w0(wide), acc = pipe_acc(wide), fin = pipe_frag_in(wide, nb);
  long long wrong = 0, checked = 0, rwrong = 0, rchecked = 0, fwrong = 0, fchecked = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int l = 0; l < 128; ++l) {
      const uint32_t* row = &d[(static_cast<size_t>(cta) * 128 + l) * 512];
      if (q.pairs > 0) {
        //: the score tiles: a level's 256 digits (NARROW a block's 16) of the token's lines, B 1
        for (int tl = 0; tl < tiles; ++tl) {
          long long sum = 0;
          if (wide)
            for (int b = 0; b < 16; ++b)
              for (int j = 0; j < 16; ++j) sum += tab[pipe_offset(cta, tl, l, b, j)];
          else
            for (int j = 0; j < 16; ++j) sum += tab[pipe_offset(cta, 0, l, tl, j)];
          for (int col = 0; col < 64; ++col, ++checked) wrong += row[64 * tl + col] != static_cast<uint32_t>(sum);
        }
        //: the accumulator: every tile pair's 4 K16 steps of A (1 or 2 by lane half) by the value rows (1 + c % 4; the ones 1)
        for (int col = 0; col < nb; ++col, ++checked) {
          const float want = static_cast<float>(q.pairs) * 64.0f * a_value(0, l) * (col < nb - 8 ? pipe_value(col % 64) : 1);
          wrong += row[acc + col] != host_bits_of(want);
        }
        for (int col = 0; col < 32; ++col, ++checked) wrong += row[w0 + col] != a_word(kF16, 0, l);
      }
      if (route) {
        //: the route's check Gram: two tiles of 8 slices against the K-varying B
        for (int tl = 0; tl < 2; ++tl)
          for (int col = 0; col < 64; ++col, ++rchecked) {
            long long sum = 0;
            for (int kk = 0; kk < 8; ++kk)
              for (int kb = 0; kb < 32; ++kb)
                sum += static_cast<long long>(tab[pipe_offset(cta, tl, l, 2 * kk + kb / 16, kb % 16)]) * pipe_check_b(col, kb);
            rwrong += row[kPipeCheck + 64 * tl + col] != static_cast<uint32_t>(sum);
          }
      }
      if (frag)
        for (int col = fin + 64; col < fin + 96; ++col, ++fchecked) {
          //: a warp's weights at 16 h + 4 f, f < 2 (the rest of its 16 columns never written: 0)
          const int qq = ((col - fin - 64) % 16) / 4, j = (col - fin - 64) % 4;
          if (qq >= 2) {
            fwrong += row[col] != 0u;
            continue;
          }
          const auto weight = [&](int i) {
            return static_cast<float>(frag_l1(l % 32, i) * frag_l2(l % 32, i)) * frag_scale(l % 32) * 0.5f;
          };
          fwrong += row[col] != (bf16_of(weight(2 * j + 1)) << 16 | bf16_of(weight(2 * j)));
        }
    }
  if (side == kRouteCp) {
    PipeCpReport rep;
    for (int cta = 0; cta < S; ++cta)
      pipe_cp_compare(rep, tab.data(), static_cast<uint32_t>(cta), wide, [&](int l, int cc) { return d[(static_cast<size_t>(cta) * 128 + l) * 512 + kPipeA + cc]; }, cta == 0);
    r.check(counted(rep.wrong, rep.checked, "words of the A columns the tcgen05.cp wrote (slice c / 8, word c % 8 of every lane), each the word the resident form's fill writes there"));
    r.member("cp_wrong_by_lane", json_list(rep.by_lane));
    r.member("cp_wrong_by_slice", json_list(rep.by_slice));
    r.member("cp_wrong_by_word_of_slice", json_list(rep.by_word));
    r.member("cp_wrong_first_word", rep.first.empty() ? "null" : rep.first);
    r.member("cp_wrong_kinds_first_cta", "{\"words\": " + std::to_string(rep.classified) + ", \"never_written\": " + std::to_string(rep.never_written) + ", \"another_lanes_word\": " +
             std::to_string(rep.other_lane) + ", \"this_lanes_other_column\": " + std::to_string(rep.other_column) + ", \"neither\": " + std::to_string(rep.neither) +
             ", \"lane_shifts\": " + pipe_top_deltas(rep.lane_delta) + ", \"column_shifts\": " + pipe_top_deltas(rep.column_delta) + "}");
  }
  if (q.pairs > 0) r.check(counted(wrong, checked, "words of the score tiles (a level's digits by B 1), the accumulator and the weights"));
  if (route) r.check(counted(rwrong, rchecked, "words of the Gram stepped from what the route wrote, against the host's sums by a K-varying B"));
  if (frag) r.check(counted(fwrong, fchecked, "the fragment's stored bf16 weights"));
  //: THE LANDED BYTES: the read block (a route's or the one written before the span) and the last stage's copies
  {
    const size_t per = static_cast<size_t>(rb + stg) / 4;
    std::vector<uint32_t> landed(static_cast<size_t>(S) * per);
    CK(cudaMemcpy(landed.data(), x.scratch + static_cast<size_t>(S) * 128 * 512, landed.size() * 4, cudaMemcpyDeviceToHost));
    long long bad = 0, seen = 0;
    for (int cta = 0; cta < S; ++cta) {
      const uint8_t* got = reinterpret_cast<const uint8_t*>(&landed[cta * per]);
      for (int o = 0; o < rb; ++o, ++seen) {
        const int kk = o / 4096, in = o % 4096, half = in / 2048, h = (in % 2048) / 1024, line = (in % 1024) / 16, j = o % 16;
        uint8_t want = 0;
        if (wide) want = tab[pipe_offset(cta, o / 32768, 64 * h + line, (o % 32768) / 2048, j)];
        else if (half == 0) want = tab[pipe_offset(cta, 0, 64 * h + line, kk, j)];
        bad += got[o] != want;
      }
      if (staged && q.pairs > 0) {
        for (int o = 0; o < pipe_coef_copied(wide); ++o, ++seen) bad += got[rb + o] != 1;
        for (int o = 0; o < pipe_val(nb); o += 2, ++seen) {
          const int rrow = (o % 8192) / 128;
          const uint16_t v = static_cast<uint16_t>(got[rb + coef + o] | got[rb + coef + o + 1] << 8);
          bad += v != static_cast<uint16_t>(bf16_of(static_cast<float>(pipe_value(rrow))));
        }
      }
    }
    r.check(counted(bad, seen, "landed bytes of the read block and of the last stage's copies"));
  }
  r.check(waits_check(x, S));
  std::vector<unsigned long long> o(static_cast<size_t>(S) * 33);
  CK(cudaMemcpy(o.data(), own, o.size() * 8, cudaMemcpyDeviceToHost));
  const double ghz = card_ghz(x);
  if (q.pairs > 0) {
    double issuer = 0;
    for (int cta = 0; cta < S; ++cta) issuer += static_cast<double>(o[cta]) / S;
    r.add("cycles_per_tile_pair", "cycles a tile pair an SM (the span over the tile pairs, the card's clock)", span_cycles(x, t, q.pairs));
    r.member("issuer_cycles_per_tile_pair",
             "{\"mean\": " + json_number(issuer / q.pairs) + ", \"unit\": \"the issuer's counter cycles issuing a tile pair's steps (last launch)\"}");
    if (staged) {
      r.add("copy_cycles_per_tile_pair", "the copy lane's cycles a tile pair (its last copy issued over the tile pairs)",
            cycles(x, t, q.pairs, [](const Sample& a) { return a.stamps[0]; }));
      std::vector<double> copied;
      for (const Sample& a : t) copied.push_back(static_cast<double>(q.pairs) * (pipe_coef_copied(wide) + pipe_val(nb)) / (a.ns * ghz));
      r.add("copied_bytes_per_cycle", "the copies' bytes a cycle an SM", copied);
    }
    const double read = static_cast<double>(pipe_steps(wide)) * ((ts ? 0 : 4096) + 2048) + 4.0 * nb * 32;
    std::vector<double> operands;
    for (const Sample& a : t) operands.push_back(static_cast<double>(q.pairs) * read / (a.ns * ghz));
    r.add("operand_bytes_per_cycle", "the steps' shared-memory operand bytes a cycle an SM (A where SS, B, the values)", operands);
  }
  if (frag) {
    double iters = 0;
    for (int cta = 0; cta < S; ++cta)
      for (int w = 4; w < 12; ++w) iters += static_cast<double>(o[S + cta * 32 + w]) / (S * 8);
    r.add("fragment_cycles", "a fragment warp's cycles a fragment (its end over its fragments, 2 a trip; last launch's count)",
          cycles(x, t, std::max(1.0, 2 * iters), [](const Sample& a) { return std::max(a.stamps[2], a.stamps[3]); }));
  }
  if (staged && q.pairs > 0 && side == kPipeNone) {
    //: THE RING'S WAITS (the last launch's): the issuer's cycles waiting on a stage's coefficients and on its values, and the copy lane's waiting on a released stage (a stage's
    //: coefficients released at its last Gram level's commit, its values at the value group's)
    std::vector<unsigned long long> h(static_cast<size_t>(S) * 32);
    CK(cudaMemcpy(h.data(), q.holds, h.size() * 8, cudaMemcpyDeviceToHost));
    double wc = 0, wv = 0, we = 0;
    for (int cta = 0; cta < S; ++cta) {
      wc += static_cast<double>(h[cta * 32 + 2]) / (static_cast<double>(S) * q.pairs);
      wv += static_cast<double>(h[cta * 32 + 3]) / (static_cast<double>(S) * q.pairs);
      we += static_cast<double>(h[cta * 32 + 1]) / (static_cast<double>(S) * q.pairs);
    }
    r.add("issuer_cycles_waiting_on_coefficients_per_tile_pair", "the issuer's cycles a tile pair waiting on a stage's coefficient barrier (the last launch's)", std::vector<double>(t.size(), wc));
    r.add("issuer_cycles_waiting_on_values_per_tile_pair", "the issuer's cycles a tile pair waiting on a stage's values barrier (the last launch's)", std::vector<double>(t.size(), wv));
    r.add("copy_lane_cycles_waiting_on_released_stage_per_tile_pair", "the copy lane's cycles a tile pair waiting on a released stage (coefficients and values, the last launch's)", std::vector<double>(t.size(), we));
    r.member("stages", std::to_string(S_));
    r.member("coefficients_by", coef_map ? "\"one tile-mode tensor-map copy of 32 KiB (a box of both levels' planes)\"" : "\"bulk copies: a level's 16 KiB each\"");
  }
  const bool beside_cp = side == kRouteCp && !alone;
  if (route && !beside_cp) {
    double blocks = 0;
    for (int cta = 0; cta < S; ++cta) blocks += static_cast<double>(o[S + cta * 32 + 2]) / S;
    r.add("cycles_per_read_block", "the route's cycles a read block (its end over its read blocks: 16 K32 slices, 64 KiB)",
          cycles(x, t, std::max(1.0, blocks), [](const Sample& a) { return a.stamps[5]; }));
    std::vector<double> bpc;
    for (const Sample& a : t) bpc.push_back(blocks * 65536 / (a.stamps[5] * ghz));
    r.add("bytes_per_cycle", "the route's bytes a cycle an SM (64 KiB a read block)", bpc);
    r.add("issue_cycles_per_instruction", "the issuing lane's cycles an instruction (its last issue over its instructions)",
          cycles(x, t, std::max(1.0, blocks * (side == kRouteCp ? 16 : 32)), [](const Sample& a) { return a.stamps[4]; }));
    r.member("read_blocks", json_number(blocks));
  }
  if (beside_cp) {
    //: the pipeline's own lane's 16 issues a read block, summed: the cycles the tensor core's queue holds the issuing lane
    const double blocks = std::ceil(static_cast<double>(q.pairs) / cp_every);
    std::vector<unsigned long long> h(static_cast<size_t>(S) * 32);
    CK(cudaMemcpy(h.data(), q.holds, h.size() * 8, cudaMemcpyDeviceToHost));
    double issue = 0;
    for (int cta = 0; cta < S; ++cta) issue += static_cast<double>(h[cta * 32]) / (S * blocks);
    r.member("cp_issue_cycles_per_read_block",
             "{\"mean\": " + json_number(issue) + ", \"unit\": \"the issuing lane's cycles issuing a read block's 16 tcgen05.cp between a value group and the next Gram, the tensor core's queue holding it (last launch)\"}");
    r.member("cp_every", std::to_string(cp_every));
    r.member("read_blocks", json_number(blocks));
  }
  if (route && !alone)
    r.member("pipeline_without_the_route", side == kRouteCp ? "\"g7.pipe.ts.staged.n72.s2.own\"" : "\"g7.pipe.ss.staged.n72.s2.own\"");
  if (drain) {
    std::vector<float> got(range / 4);
    CK(cudaMemcpy(got.data(), q.rows, range, cudaMemcpyDeviceToHost));
    std::vector<unsigned long long> h(static_cast<size_t>(S) * 32);
    CK(cudaMemcpy(h.data(), q.holds, h.size() * 8, cudaMemcpyDeviceToHost));
    const int nsub = row_first ? 1 : dw / 4;
    long long wrong = 0, seen = 0;
    double passes = 0, held = 0;
    int active = 0;
    for (int cta = 0; cta < S; ++cta) {
      const bool on = cta % every == 0;
      active += on;
      for (int dwi = 0; dwi < dw && on; ++dwi) {
        passes += static_cast<double>(o[S + cta * 32 + kPipeDrainFirst + dwi]) / dw;
        held += static_cast<double>(h[cta * 32 + kPipeDrainFirst + dwi]) / dw;
      }
      for (int i = 0; i < 128 * channels + 128; ++i, ++seen) {
        const int row = i < 128 * channels ? i / channels : i - 128 * channels, col = i < 128 * channels ? i % channels : channels;
        const int sub = col < channels && !row_first ? (col / dc) % nsub : 0, dwi = row / 32 + 4 * sub;
        const double times = !on || dparts == 1 ? 0.0 : static_cast<double>(o[S + cta * 32 + kPipeDrainFirst + dwi]);
        wrong += got[static_cast<size_t>(cta) * q.range_words + i] != static_cast<float>(drain_value(row, col) * times);
      }
    }
    passes /= active;
    held /= active;
    r.check(counted(wrong, seen, "sums of the CTAs' ranges after the kernel's boundary (each unit's passes by its drain warp; the loads alone and the CTAs not draining: 0)"));
    r.add("cycles_per_pass", "cycles a pass over the whole 128 x " + std::to_string(channels + 8) + " accumulator (the drain warps' last end over the passes, the card's clock)",
          cycles(x, t, std::max(1.0, passes), [](const Sample& a) { return a.stamps[10]; }));
    r.add("warp_cycles_per_row", "a drain warp's cycles a row of its 32 (a pass's cycles over 32, the card's clock)",
          cycles(x, t, std::max(1.0, passes * 32), [](const Sample& a) { return a.stamps[10]; }));
    const double useful_pass = 128.0 * channels * 4 + 128 * 4;
    std::vector<double> c128, bpc, bpn;
    for (const Sample& a : t) {
      const double useful = passes * useful_pass, cyc = a.stamps[10] * ghz;
      c128.push_back(cyc / (useful / 128));
      bpc.push_back(useful / cyc);
      bpn.push_back(active * useful / a.stamps[10]);
    }
    r.add("cycles_per_128_useful_bytes", "cycles to perform a 128 useful bytes an SM (the pass's 128 x " + std::to_string(channels) + " f32 and 128 masses)", c128);
    r.add("useful_bytes_per_cycle", "useful bytes a cycle an SM", bpc);
    r.add("device_bytes_per_ns", "useful bytes a nanosecond, every draining SM (against the card's global.reduce)", bpn);
    r.member("passes", json_number(passes));
    r.member("draining_sms", std::to_string(active));
    if (row_first)
      r.member("cycles_first_load_to_wait_return",
               "{\"mean\": " + json_number(held / std::max(1.0, passes)) + ", \"unit\": \"cycles from a row's first load issued to the wait's return, the accumulator's release, a pass (last launch, the clock counter)\"}");
  }
  r.member("tile_pairs", std::to_string(q.pairs));
  write_result(x, r);
}

// ---- A COPY'S LATENCY AND THE COPY ENGINE'S SERVICE, APART (the intra's third request, case 2)

//: `copy_ls<MODE, C>`: one CTA an SM copies from the warmed table (`word_of`'s words): MODE 0 the 1-D bulk copy of C bytes (`cp.async.bulk.shared::cta.global`), MODE 1 the tile-mode
//: tensor-map copy of 8 KiB (64 rows x 128 bytes, swizzle 128B). LATENCY (`latency`): one copy at a time on one slot, warp 0's lane stamping the counter before it issues, warp 1's lane
//: waiting the copy's barrier and reading the counter as the wait returns (its cycles summed), the next copy issued once the wait has returned. SERVICE: `inflight` copies each on a slot and a
//: barrier of its own, the lane issuing back to back and issuing a slot's next copy once that slot's has landed, `copies` in all, its cycles first issue to the last landing summed
//: into `held`; the slots' last copies are dumped after the span.
template <int MODE, int C>
__global__ void __launch_bounds__(64, 1) copy_ls(const __grid_constant__ CUtensorMap map, const uint8_t* table, int copies, int inflight, int latency, unsigned long long* held,
                                                  uint32_t* land, uint32_t* err, Span* s) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
  extern __shared__ __align__(1024) uint8_t dyn[];
  __shared__ __align__(8) uint64_t bars[16], ack;
  __shared__ volatile unsigned long long t0s;
  if (threadIdx.x == 0) {
    for (int i = 0; i < 16; ++i) bar_init(smem_of(&bars[i]), 1);
    bar_init(smem_of(&ack), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  span_begin(s);
  const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint32_t slots = smem_of(dyn);
  const auto issue = [&](int g, int sl) {
    const uint32_t dst = slots + sl * C, bar = smem_of(&bars[sl]);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(C) : "memory");
    if constexpr (MODE == 1) {
      const uint32_t at = copy_offset(blockIdx.x, g, 64 * 512) / 512;
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(dst), "l"(&map), "r"(32 * (g % 4)), "r"(at), "r"(bar) : "memory");
    } else {
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   ::"r"(dst), "l"(table + copy_offset(blockIdx.x, g, C)), "n"(C), "r"(bar) : "memory");
    }
  };
  if (latency) {
    if (w == 0 && lane == 0) {
#pragma unroll 1
      for (int g = 0; g < copies; ++g) {
        if (g > 0) dwait(smem_of(&ack), (g - 1) & 1, err);
        t0s = clock64();
        issue(g, 0);
      }
    } else if (w == 1 && lane == 0) {
      unsigned long long total = 0;
#pragma unroll 1
      for (int g = 0; g < copies; ++g) {
        dwait(smem_of(&bars[0]), g & 1, err);
        const unsigned long long t1 = clock64();
        total += t1 - t0s;
        bar_arrive(smem_of(&ack));
      }
      held[blockIdx.x] = total;
    }
  } else if (w == 0 && lane == 0) {
    const unsigned long long c0 = clock64();
#pragma unroll 1
    for (int g = 0; g < copies; ++g) {
      const int sl = g % inflight, n = g / inflight;
      if (n > 0) dwait(smem_of(&bars[sl]), (n - 1) & 1, err);
      issue(g, sl);
    }
    //: every slot's last copy landed
#pragma unroll 1
    for (int sl = 0; sl < inflight && sl < copies; ++sl) {
      const int last = (copies - 1 - sl) / inflight;
      dwait(smem_of(&bars[sl]), last & 1, err);
    }
    held[blockIdx.x] = clock64() - c0;
  }
  span_end(s);
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(inflight) * C / 4; i += 64)
    land[static_cast<size_t>(blockIdx.x) * (static_cast<size_t>(inflight) * C / 4) + i] = reinterpret_cast<const uint32_t*>(dyn)[i];
#endif
}

using CopyLsKernel = void (*)(const CUtensorMap, const uint8_t*, int, int, int, unsigned long long*, uint32_t*, uint32_t*, Span*);
inline CopyLsKernel copy_ls_of(int mode, int bytes) {
  if (mode == 1) return copy_ls<1, 8192>;
  return bytes == 2048 ? copy_ls<0, 2048> : bytes == 8192 ? copy_ls<0, 8192> : bytes == 16384 ? copy_ls<0, 16384> : copy_ls<0, 32768>;
}

//: A COPY LATENCY OR SERVICE CASE: p = {mode (0 bulk, 1 tensor map), bytes, copies in flight, latency (1) or service (0)}. Every slot's last copy held word for word (the tensor-map copy's
//: 16-byte chunk c of row r at chunk c ^ (r % 8) of the 128-byte row: SWIZZLE_128B, the slot 1,024-byte aligned)
inline void copy_ls_case(Diag& x, const DiagCase& c) {
  const int mode = static_cast<int>(c.p[0]), bytes = static_cast<int>(c.p[1]), inflight = static_cast<int>(c.p[2]), latency = static_cast<int>(c.p[3]);
  const int S = x.d.sms, copies = x.quick ? 16 : latency ? 2048 : 4096;
  Result r;
  r.c = &c;
  CopyLsKernel k = copy_ls_of(mode, bytes);
  const int dynamic = std::max(kDiagOccupy, inflight * bytes + 1024);
  occupy(k, dynamic - kDiagOccupy);
  const CUtensorMap map = head_map(x.d.src);
  const uint8_t* table = reinterpret_cast<const uint8_t*>(x.d.src);
  unsigned long long* held = reinterpret_cast<unsigned long long*>(x.scratch + (size_t{1} << 23));
  uint32_t* land = x.scratch;
  std::vector<Sample> t = timed(x, S, [&] { k<<<S, 64, dynamic>>>(map, table, copies, inflight, latency, held, land, x.err, x.d.spans); }, kDiagRepeats, true);
  std::vector<uint32_t> got(static_cast<size_t>(S) * inflight * bytes / 4);
  CK(cudaMemcpy(got.data(), land, got.size() * 4, cudaMemcpyDeviceToHost));
  long long wrong = 0, checked = 0;
  for (int cta = 0; cta < S; ++cta)
    for (int sl = 0; sl < inflight; ++sl) {
      const int g = sl + inflight * ((copies - 1 - sl) / inflight);
      for (int i = 0; i < bytes / 4; ++i, ++checked) {
        uint64_t from;
        size_t at = static_cast<size_t>(cta) * inflight * bytes / 4 + static_cast<size_t>(sl) * bytes / 4;
        if (mode == 1) {
          const int row = i / 32, chunk = (i % 32) / 4, in = i % 4;
          from = static_cast<uint64_t>(copy_offset(cta, g, 64 * 512) / 512 + row) * 128 + 32 * (g % 4) + chunk * 4 + in;
          at += static_cast<size_t>(row) * 32 + (chunk ^ (row % 8)) * 4 + in;
        } else {
          from = copy_offset(cta, g, bytes) / 4 + i;
          at += i;
        }
        wrong += got[at] != word_of(from);
      }
    }
  r.check(counted(wrong, checked, "words of every slot's last copy (the table's words; the tensor-map copy at its swizzled place)"));
  r.check(waits_check(x, S));
  std::vector<unsigned long long> h(S);
  CK(cudaMemcpy(h.data(), held, S * 8, cudaMemcpyDeviceToHost));
  double mean = 0;
  for (unsigned long long v : h) mean += static_cast<double>(v) / S;
  const double ghz = card_ghz(x);
  if (latency) {
    r.add("latency_cycles", "cycles from a copy's issue (the counter read by the issuing lane before it) to the waiting warp's wait returning, one copy at a time (the last launch's mean over its copies and CTAs)",
          std::vector<double>(t.size(), mean / copies));
    r.add("cycles_per_round", "cycles a copy, issue to the next issue (the launch's span over its copies: the latency and the wait's hand-back)", span_cycles(x, t, copies));
  } else {
    r.add("cycles_per_copy", "cycles a copy at this count in flight (the issuing lane's first issue to the last landing, over the copies; the last launch's mean over the CTAs)",
          std::vector<double>(t.size(), mean / copies));
    std::vector<double> bpc;
    for (size_t i = 0; i < t.size(); ++i) bpc.push_back(static_cast<double>(copies) * bytes / mean);
    r.add("bytes_per_cycle", "the copies' bytes a cycle an SM at this count in flight", bpc);
  }
  r.member("copies", std::to_string(copies));
  r.member("in_flight", std::to_string(inflight));
  r.member("bytes_a_copy", std::to_string(bytes));
  (void)ghz;
  write_result(x, r);
}

}  // namespace probes
