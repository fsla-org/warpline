// probes/record/diag_checks_test.cu -- THE DIAGNOSTICS' HOST CHECKS, with no card (docs/specs/probes/diagnostics.md#the-groups-sm_100a): each exact check whose judgment is host code (the
// words a kernel left against the words the host computes) is run on a KNOWN-GOOD FILL (made here by a path of its own: the device's loops written out apart from the check's) and on a
// FAULTY one (a word changed): the check must count none wrong on the first and some on the second. A check that accepted a faulty fill, or refused a good one, is a probe that
// would call a wrong kernel right, or a right one wrong, on the card.
//
//   diag_checks_test.bin        (exit 0: every check held; a line a failure)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "probes/common/diag_cluster_red.cuh"
#include "probes/common/diag_regload.cuh"
#include "probes/common/diag_traffic.cuh"
#include "probes/common/diag_whole.cuh"
#include "probes/common/handoff.cuh"
#include "probes/common/reduce.cuh"
#include "probes/common/tcgen05.cuh"

namespace {

using namespace probes;

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    ++failures;
  }
}

//: the hand-off's stored bytes and sum of thread `th` (W words, WARPS warps): the device's loops written out
void regload_fill(std::vector<uint8_t>& bytes, uint32_t& sum, int th, int W, int tiles) {
  const int row = 32 * ((th / 32) % 4) + th % 32, half = th / 128;
  bytes.assign((W + 15) / 16 * 16, 0);
  uint32_t one_tile = 0;
  for (int first = 0; first < W; first += 16) {
    const int n = std::min(16, W - first);
    float m = -1000.0f;
    for (int j = 0; j < n; ++j) {
      const float v = static_cast<float>(pd_logit(row, W * half + first + j));
      m = std::max(m, v);
      bytes[first + j] = static_cast<uint8_t>(static_cast<int>(v) & 0xFF);
    }
    one_tile += pd_bits(m);
  }
  sum = one_tile * static_cast<uint32_t>(tiles);
}

void test_regload() {
  for (int W : {96, 160, 200}) {
    for (int th : {0, 37, 130, 255}) {
      std::vector<uint8_t> b;
      uint32_t sum = 0;
      regload_fill(b, sum, th, W, 4);
      long long checked = 0;
      expect(pd_regload_wrong(b.data(), sum, th, W, 4, checked) == 0, "the hand-off's known-good fill is accepted");
      expect(checked > 0, "the hand-off's check compared words");
      b[W - 1] ^= 1;
      checked = 0;
      expect(pd_regload_wrong(b.data(), sum, th, W, 4, checked) > 0, "the hand-off's faulty byte (the last, a tail's) is refused");
      b[W - 1] ^= 1;
      checked = 0;
      expect(pd_regload_wrong(b.data(), sum + 1, th, W, 4, checked) > 0, "the hand-off's faulty checksum is refused");
    }
  }
}

void test_reductions() {
  const int sets = 16;
  for (uint32_t n : {1u, 3u, 7u, 20u}) {
    //: the window by the closed form (group 8's): access k of a warp reaches element t = k % 32 of set (k / 32) % sets once a lane group
    std::vector<float> w(static_cast<size_t>(sets) * kObsElements * 2, 0.0f);
    const uint32_t total = 8 * n;
    for (uint32_t set = 0; set < static_cast<uint32_t>(sets); ++set)
      for (int e = 0; e < kObsElements; ++e) {
        const int tt = (e % 128) / 4;
        const uint32_t q = total > static_cast<uint32_t>(tt) ? (total - tt + 31) / 32 : 0;
        const float want = static_cast<float>(q > set ? (q - set + sets - 1) / sets : 0);
        w[(set * kObsElements + e) * 2] = want;
        w[(set * kObsElements + e) * 2 + 1] = want;
      }
    long long seen = 0;
    expect(cx_red_window_wrong(w.data(), n, sets, seen) == 0, "the reductions' known-good window is accepted");
    expect(seen == static_cast<long long>(w.size()), "the reductions' check compared every word");
    w[17] += 1.0f;
    seen = 0;
    expect(cx_red_window_wrong(w.data(), n, sets, seen) == 1, "the reductions' one faulty word is the one refused");
  }
}

void test_traffic() {
  //: the sweep's checksum of a row against the sums of its 224 columns by other arithmetic (doubles, the bits of the floats the device adds)
  for (int row : {0, 5, 127}) {
    double sum = 0, mx = -1e9;
    for (int col = 224; col < 448; ++col) {
      const double v = pd_logit(row, col);
      sum += v;
      mx = std::max(mx, v);
    }
    uint32_t bm, bs, bh;
    const float fm = static_cast<float>(mx), fs = static_cast<float>(sum), fh = static_cast<float>(0.5 * sum);
    std::memcpy(&bm, &fm, 4);
    std::memcpy(&bs, &fs, 4);
    std::memcpy(&bh, &fh, 4);
    expect(pd_traffic_check_of(row, 3) == 3u * (bm + 3u * bs + 5u * bh), "a solver row's checksum is the sweeps' times one sweep's");
    expect(pd_traffic_check_of(row, 3) != pd_traffic_check_of(row, 4), "a solver row's checksum moves with its sweeps");
  }
  //: the stores: warp w of 4 wrote units k 4 + w for k below its count, each 16 stores of 32 lanes x 4 words, at the unit's place in the CTA's range
  const int sw = 4, cap = 64;
  const uint32_t salt = 0xABCDu;
  const uint64_t first = 5ull * cap * 2048;
  std::vector<uint32_t> region(static_cast<size_t>(cap) * 2048, 0);
  const uint32_t units[4] = {3, 3, 2, 3};
  for (int wi = 0; wi < sw; ++wi)
    for (uint32_t k = 0; k < units[wi]; ++k) {
      const uint32_t u = k * sw + wi;
      for (int i = 0; i < 16; ++i)
        for (int lane = 0; lane < 32; ++lane)
          for (int j = 0; j < 4; ++j) {
            const uint64_t at = static_cast<uint64_t>(u / 2) * 4096 + (u % 2) * 128 + lane * 4 + i * 256 + j;
            region[at] = pd_word(first + at, salt);
          }
    }
  long long seen = 0;
  expect(pd_traffic_stores_wrong(region.data(), first, units, sw, salt, cap, seen) == 0, "the stores' known-good region is accepted");
  expect(seen == (3 + 3 + 2 + 3) * 16LL * 32 * 4, "the stores' check compared every word of every unit written");
  region[4096 * 2 + 128 + 7] ^= 4;
  seen = 0;
  expect(pd_traffic_stores_wrong(region.data(), first, units, sw, salt, cap, seen) > 0, "a faulty stored word is refused");
}

void test_two_accumulators() {
  //: both accumulators of a CTA (128 x 448): accumulator a the last tile with t & 1 == a
  PdFedArgs pq{8, 2048 / 256 - 1, 0, 31};
  long long uv = 0;
  for (int k = 0; k < 4096; ++k) uv += static_cast<long long>(pd_u(k)) * pd_v(k);
  std::vector<uint32_t> d(128 * 448);
  const int cta = 3, ctas = 148;
  for (int acc = 0; acc < 2; ++acc) {
    const uint32_t arow = pd_fed_arow(pq, cta, 6 + acc, ctas), brow = pd_fed_brow(pq, 224, cta, 6 + acc, ctas);
    for (int l = 0; l < 128; ++l)
      for (int col = 0; col < 224; ++col) {
        const float f = static_cast<float>(static_cast<long long>(1 + (arow + l) % 3) * (1 + (brow + col) % 4) * uv);
        std::memcpy(&d[l * 448 + 224 * acc + col], &f, 4);
      }
  }
  long long checked = 0;
  expect(pd_ts2_wrong(d.data(), pq, cta, ctas, uv, checked) == 0, "the two accumulators' known-good words are accepted");
  expect(checked == 2 * 128 * 224, "the two accumulators' check compared every word");
  d[100 * 448 + 224 + 5] ^= 1;
  checked = 0;
  expect(pd_ts2_wrong(d.data(), pq, cta, ctas, uv, checked) == 1, "the second accumulator's faulty word is the one refused");
}

void test_score() {
  //: a CTA's tiles, weights (one set or two) and accumulator by the definitions: a level's word 256 a_L, the weight a bf16 pair, the accumulator pairs x 64 x the weight x the values
  for (int sets : {1, 2}) {
    const int pairs = 8;
    std::vector<uint32_t> d(128 * 512, 0);
    for (int l = 0; l < 128; ++l) {
      for (int lv = 0; lv < 2; ++lv)
        for (int col = 0; col < 64; ++col) d[l * 512 + 64 * lv + col] = 256u * (lv == 0 ? 1 + l % 2 : 1 + (l / 2) % 2);
      const float weight = 256.0f * (1 + l % 2) * 256.0f * (1 + (l / 2) % 2) / static_cast<float>(1 << (l % 4)) / 131072.0f;
      const uint32_t wb = bf16_pair(weight);
      for (int col = 0; col < 32; ++col) {
        d[l * 512 + 128 + col] = wb;
        if (sets == 2) d[l * 512 + kScoreSecondSet + col] = wb;
      }
      for (int col = 0; col < 72; ++col) {
        const float want = static_cast<float>(pairs) * 64.0f * weight * (col < 64 ? static_cast<float>(1 + (col % 64) % 4) : 1.0f);
        std::memcpy(&d[l * 512 + 160 + col], &want, 4);
      }
    }
    long long checked = 0;
    expect(score_pass_dump_wrong(d.data(), pairs, sets, 1, checked) == 0, "the score loop's known-good CTA is accepted");
    expect(checked > 0, "the score loop's check compared words");
    d[7 * 512 + 3] ^= 1;
    checked = 0;
    expect(score_pass_dump_wrong(d.data(), pairs, sets, 1, checked) == 1, "a faulty score word is the one refused");
    d[7 * 512 + 3] ^= 1;
    if (sets == 2) {
      d[9 * 512 + kScoreSecondSet + 4] ^= 8;
      checked = 0;
      expect(score_pass_dump_wrong(d.data(), pairs, sets, 1, checked) == 1, "a faulty word of the second weight set is refused");
    }
  }
  for (int sw : {8, 16}) {
    const int pairs = 4, C = 256 / sw;
    std::vector<uint32_t> sums(32 + 32 * sw, 0);
    for (int th = 32; th < 32 + 32 * sw; ++th) {
      const int l = 32 * ((th / 32) % 4) + th % 32;
      sums[th] = static_cast<uint32_t>(pairs * C) * (256u * (1 + l % 2) + 256u * (1 + (l / 2) % 2));
    }
    long long checked = 0;
    expect(score_pass_sums_wrong(sums.data(), pairs, sw, checked) == 0, "the scale threads' known-good sums are accepted");
    sums[40] += 1;
    checked = 0;
    expect(score_pass_sums_wrong(sums.data(), pairs, sw, checked) == 1, "a faulty scale thread's sum is refused");
  }
}

void test_whole() {
  //: a table of its own words, the CTA's dump by the definitions of the pipeline (score tiles the last block's sums, the weights from them, the accumulator, the route's check Gram)
  std::vector<uint8_t> tab(kCopyTable);
  for (size_t i = 0; i < tab.size(); ++i) tab[i] = static_cast<uint8_t>((i * 2654435761u) >> 13);
  const uint32_t cta = 2;
  for (int score : {0, 1}) {
    const int pairs = 8, bsel = 1;
    std::vector<uint32_t> d(128 * 512, 0);
    for (int l = 0; l < 128; ++l) {
      uint32_t s[2] = {0, 0};
      for (int lv = 0; lv < 2; ++lv)
        for (int b = 0; b < 16; ++b)
          for (int j = 0; j < 16; ++j) s[lv] += tab[whole_offset(cta, lv, l, b, j, bsel)];
      for (int lv = 0; lv < 2; ++lv)
        for (int col = 0; col < 64; ++col) d[l * 512 + 64 * lv + col] = s[lv];
      uint32_t wb;
      float weight;
      if (score) {
        const float a = static_cast<float>(static_cast<int>(s[0])), b = static_cast<float>(static_cast<int>(s[1]));
        float w = a * b;
        w = w * (1.0f / static_cast<float>(1 << (l % 4)));
        w = w * kScoreRegScale;
        wb = bf16_pair(w);
        weight = w;
        uint32_t u = wb & 0xFFFFu;
        u <<= 16;
        std::memcpy(&weight, &u, 4);
      } else {
        wb = a_word(kF16, 0, l);
        weight = static_cast<float>(a_value(0, l));
      }
      for (int col = 0; col < 32; ++col) d[l * 512 + 128 + col] = wb;
      for (int col = 0; col < 72; ++col) {
        const float want = static_cast<float>(pairs) * 64.0f * weight * (col < 64 ? static_cast<float>(1 + col % 4) : 1.0f);
        std::memcpy(&d[l * 512 + 160 + col], &want, 4);
      }
      for (int tl = 0; tl < 2; ++tl)
        for (int col = 0; col < 64; ++col) {
          long long sm = 0;
          for (int kk = 0; kk < 8; ++kk)
            for (int kb = 0; kb < 32; ++kb) sm += static_cast<long long>(tab[whole_offset(cta, tl, l, 2 * kk + kb / 16, kb % 16, bsel)]) * (1 + (kb * 7 + col) % 11);
          d[l * 512 + kPipeCheck + 64 * tl + col] = static_cast<uint32_t>(sm);
        }
    }
    long long checked = 0;
    expect(whole_dump_wrong(d.data(), tab.data(), cta, pairs, bsel, score != 0, 1, true, checked) == 0, "the tile pair whole's known-good CTA is accepted");
    expect(checked > 0, "the tile pair whole's check compared words");
    d[11 * 512 + 3] ^= 1;
    checked = 0;
    expect(whole_dump_wrong(d.data(), tab.data(), cta, pairs, bsel, score != 0, 1, true, checked) == 1, "a faulty score tile word is the one refused");
    d[11 * 512 + 3] ^= 1;
    d[20 * 512 + kPipeCheck + 70] ^= 2;
    checked = 0;
    expect(whole_dump_wrong(d.data(), tab.data(), cta, pairs, bsel, score != 0, 1, true, checked) == 1, "a faulty word of the route's check Gram is the one refused");
    d[20 * 512 + kPipeCheck + 70] ^= 2;
    d[30 * 512 + 160 + 10] ^= 1;
    checked = 0;
    expect(whole_dump_wrong(d.data(), tab.data(), cta, pairs, bsel, score != 0, 1, true, checked) == 1, "a faulty accumulator word is the one refused");
  }
}

void test_pdl() {
  //: 2 clusters of 2 CTAs in two waves on the same SMs (0 to 3) and short CTAs: the account's starts, the SMs the short CTAs held, the waits and the waves
  const int C = 2;
  std::vector<unsigned long long> a0 = {1000, 1010, 1000, 1005, 1300, 1310, 1305, 1300}, a1 = {1200, 1210, 1200, 1205, 1500, 1510, 1505, 1500};
  std::vector<uint32_t> asm_ = {0, 1, 2, 3, 0, 1, 2, 3};
  std::vector<unsigned long long> b0 = {1100, 1100, 1250}, b1 = {1160, 1160, 1280};
  std::vector<uint32_t> bsm = {4, 5, 4};
  const CxPdlAccount o = cx_pdl_account(a0, a1, asm_, C, b0, b1, bsm);
  expect(o.start.size() == 4 && o.start[0] == 0 && o.start[1] == 0 && o.start[2] == 300 && o.start[3] == 300, "the account's cluster starts, from the first");
  expect(o.waves == 2 && o.wave[0] == 1 && o.wave[2] == 2, "the account's waves");
  expect(o.wait[2] == 90 && o.wait[3] == 95, "the account's waits past the cluster whose SMs a cluster took");
  expect(o.held[0] == 0 && o.held[2] == 0, "the account's short CTAs held at a cluster's start");
  //: a short CTA running at a cluster's start holds its SM
  b0 = {1290, 1100, 1250};
  b1 = {1340, 1160, 1280};
  const CxPdlAccount p = cx_pdl_account(a0, a1, asm_, C, b0, b1, bsm);
  expect(p.held[2] == 1, "a short CTA running at a cluster's start is counted");
  expect(cx_pdl_stamps_wrong(a0, a1, 190) == 0, "the stamps of whole spins are accepted");
  std::vector<unsigned long long> bad0 = a0;
  bad0[3] = 0;
  expect(cx_pdl_stamps_wrong(bad0, a1, 190) == 1, "a CTA that did not stamp is refused");
  expect(cx_pdl_stamps_wrong(a0, a1, 250) == 8, "spins shorter than asked are refused");
}

void test_global_reduce() {
  //: lines of 128 floats (the four-wide form's) and of 32, each float the count of reductions that landed on its line
  for (uint32_t width : {32u, 64u, 128u}) {
    const std::vector<uint32_t> landed = {3, 0, 7, 1};
    std::vector<float> got(landed.size() * width);
    for (size_t f = 0; f < got.size(); ++f) got[f] = static_cast<float>(landed[f / width]);
    expect(reduce_wrong(got.data(), got.size(), landed.data(), width) == 0, "the reductions' known-good lines are accepted");
    got[2 * width + width - 1] += 1.0f;
    expect(reduce_wrong(got.data(), got.size(), landed.data(), width) == 1, "a line's faulty last float is the one refused");
    got[2 * width + width - 1] -= 1.0f;
    got[width] = 5.0f;  // one float of line 1, which no reduction reached
    expect(reduce_wrong(got.data(), got.size(), landed.data(), width) == 1, "a float written on a line no reduction reached is refused");
  }
}

void test_cp_and_tile() {
  //: the copy's 8 groups each the tile's words, permuted another way each
  std::vector<uint32_t> d(128 * kTmemCpColumns);
  for (int g = 0; g < kTmemCpGroups; ++g)
    for (int i = 0; i < 1024; ++i) {
      const int pos = (i * (2 * g + 1) + g) % 1024;
      d[(pos / 8) * kTmemCpColumns + 8 * g + pos % 8] = tmem_cp_word(i);
    }
  long long checked = 0;
  expect(tmem_cp_wrong(d.data(), checked) == 0, "the copy's known-good groups are accepted (any layout)");
  expect(checked == 8 * 1024, "the copy's check compared every word");
  d[5 * kTmemCpColumns + 3] = d[6 * kTmemCpColumns + 3];
  checked = 0;
  expect(tmem_cp_wrong(d.data(), checked) > 0, "a copy that landed a word twice is refused");
  //: the tile copy's landed words: unit u's lane 16 bytes from the table byte the boxes' rows say
  for (int bytes : {2048, 8192}) {
    const int batch = 4, iters = 4096, units = std::min(batch * bytes, 32768) / 512;
    std::vector<uint4> w(static_cast<size_t>(units) * 32);
    for (int u = 0; u < units; ++u)
      for (int lane = 0; lane < 32; ++lane) {
        const int byte = 512 * u + 16 * lane, c = byte / bytes;
        const uint64_t row = static_cast<uint64_t>((iters - 1) * batch + c) * (bytes / 128) & (kHandoffTable / 128 - 1);
        const uint64_t from = row * 128 + byte % bytes, e = from / 16;
        w[u * 32 + lane] = make_uint4(word_of(4 * e), word_of(4 * e + 1), word_of(4 * e + 2), word_of(4 * e + 3));
      }
    checked = 0;
    expect(handoff_tile_wrong(w.data(), bytes, batch, iters, units, checked) == 0, "the tile copy's known-good landed words are accepted");
    w[17].y ^= 1;
    checked = 0;
    expect(handoff_tile_wrong(w.data(), bytes, batch, iters, units, checked) == 1, "a faulty landed word is the one refused");
  }
}

}  // namespace

int main() {
  test_regload();
  test_reductions();
  test_traffic();
  test_two_accumulators();
  test_score();
  test_whole();
  test_pdl();
  test_cp_and_tile();
  test_global_reduce();
  std::printf(failures ? "%d check(s) failed\n" : "every host check held a known-good fill and refused a faulty one\n", failures);
  return failures ? 1 : 0;
}
