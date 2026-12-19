// probes/sm100a.cu -- THE SM_100A DESCRIPTOR (docs/specs/floor/floor.md#the-probes): how a card of compute capability 10.0 (the B200) measures
// each fact of warpline's facts list, by the primitives of `probes/common/` with their parameters, or why it cannot. The
// program (`probes/common/program.cuh`) refuses to compile where a fact is left unanswered, and writes the card's table:
//
//   sm100a.bin rates.json COMMIT
//
// and THE DIAGNOSTICS of the card (`sm100a_cases`, docs/specs/probes/diagnostics.md), each a case of its own identifier, written apart
// from the card's table (`probes/common/diagnose.cuh`):
//
//   sm100a.bin --cases cases.json
//   sm100a.bin --diagnose OUT.jsonl COMMIT [--quick] CASE...
#include "common/diag_intra.cuh"
#include "common/diag_observer.cuh"
#include "common/diag_pipe.cuh"
#include "common/diag_score.cuh"
#include "common/diag_whole.cuh"
#include "common/diag_traffic.cuh"
#include "common/diag_fed.cuh"
#include "common/diag_pair.cuh"
#include "common/diag_cluster_list.cuh"
#include "common/diag_regsupply.cuh"
#include "common/diag_regload.cuh"
#include "common/diag_rows16.cuh"
#include "common/diag_producer.cuh"
#include "common/diag_tensor.cuh"
#include "common/diag_moves.cuh"
#include "common/diag_register.cuh"
#include "common/diag_supply.cuh"
#include "common/diag_tmem.cuh"
#include "common/diagnose.cuh"
#include "common/program.cuh"
#include "common/tcgen05_i8.cuh"
#include "common/tcgen05_mn.cuh"

namespace {

using namespace probes;

constexpr const char* kHintIds[] = {"nohint", "cg", "ca"};

constexpr Answer kSm100a[] = {
    // an architecture's facts: the runtime's attributes where it states them
    {"cc", compute_capability()},
    {"warp_size", attribute("cudaDevAttrWarpSize")},
    {"schedulers_per_sm", not_measurable("no runtime attribute states it, and no primitive measures it yet (an issue rate "
                                         "swept over the warps an SM holds would)")},
    {"regs_per_thread", not_measurable("no runtime attribute states it: the ISA's limit on a thread's registers, which the "
                                       "assembler enforces and no run can exceed")},
    {"regs_per_cta", attribute("cudaDevAttrMaxRegistersPerBlock")},
    {"regs_per_sm", attribute("cudaDevAttrMaxRegistersPerMultiprocessor")},
    {"max_threads_per_cta", attribute("cudaDevAttrMaxThreadsPerBlock")},
    {"max_threads_per_sm", attribute("cudaDevAttrMaxThreadsPerMultiProcessor")},
    {"max_ctas_per_sm", attribute("cudaDevAttrMaxBlocksPerMultiprocessor")},
    {"smem_per_sm", attribute("cudaDevAttrMaxSharedMemoryPerMultiprocessor")},
    {"smem_per_cta_optin", attribute("cudaDevAttrMaxSharedMemoryPerBlockOptin")},
    {"shared_banks", not_measurable("no runtime attribute states it, and no primitive measures it yet (a shared-memory "
                                    "stream swept over strides would)")},
    {"shared_bank_bytes", not_measurable("no runtime attribute states it, and no primitive measures it yet (a shared-memory "
                                         "stream swept over widths would)")},
    {"warpgroup_warps", not_measurable("sm_100 has no warpgroup MMA (wgmma is sm_90a's; tcgen05.mma is issued by one thread)")},
    {"tmem_lanes", not_measurable("no runtime attribute states it: the PTX ISA's tensor memory, which tcgen05.alloc hands out by "
                                  "columns of all its lanes")},
    {"tmem_columns", not_measurable("no runtime attribute states it, and no primitive measures it yet (a tcgen05.alloc of "
                                    "growing columns would)")},
    {"tmem_bytes_per_sm", not_measurable("no runtime attribute states it: tmem_lanes x tmem_columns x 4, the PTX ISA's")},
    // a card's
    {"sm_count", attribute("cudaDevAttrMultiProcessorCount")},
    {"l2_bytes", attribute("cudaDevAttrL2CacheSize")},
    // the rates' streams
    {"hbm.read", global_stream(Global::read)},
    {"hbm.write", global_stream(Global::write)},
    {"hbm", global_stream(Global::copy)},
    {"l2.own", l2_stream(L2::own)},
    {"l2.shared", l2_stream(L2::shared, 131072), l2_stream(L2::shared, 1048576), l2_stream(L2::shared, 4194304),
     l2_stream(L2::shared, 16777216)},
    {"shared.read", shared_stream(Shared::read)},
    {"shared.write", shared_stream(Shared::write)},
    {"shared", not_measurable("no primitive measures a mix of shared-memory loads and stores yet: a floor prices shared "
                              "memory at its read and write rows")},
    {"tensor", mma_rate(), mma_rate(MmaInputs::bf16), tcgen05_rate(64, false), tcgen05_rate(128, false), tcgen05_rate(192, false),
     tcgen05_rate(256, false), tcgen05_rate(64, true), tcgen05_rate(128, true), tcgen05_rate(192, true),
     tcgen05_rate(256, true), tcgen05_pair_rate(128), tcgen05_pair_rate(256), tcgen05_i8_rate(32, false, 1),
     tcgen05_i8_rate(64, false, 1), tcgen05_i8_rate(128, false, 1), tcgen05_i8_rate(32, true, 1), tcgen05_i8_rate(64, true, 1),
     tcgen05_i8_rate(128, true, 1), tcgen05_i8_rate(32, false, 2), tcgen05_i8_rate(64, false, 2), tcgen05_i8_rate(128, false, 2),
     tcgen05_i8_rate(32, true, 2), tcgen05_i8_rate(64, true, 2), tcgen05_i8_rate(128, true, 2), tcgen05_mn_rate(64, 72, true, 1),
     tcgen05_mn_rate(64, 72, false, 1), tcgen05_mn_rate(64, 72, true, 2), tcgen05_mn_rate(64, 72, false, 2),
     // M128 N72, PTX-legal and CUTLASS-refused: isolated, each its own measure, the fact's last
     tcgen05_mn_rate(128, 72, true, 1), tcgen05_mn_rate(128, 72, false, 1), tcgen05_mn_rate(128, 72, true, 2),
     tcgen05_mn_rate(128, 72, false, 2)},
    {"issue", issue_rate(Issue::mix), issue_rate(Issue::float_pipe)},
    // the rates' costs
    {"shared.port", shared_port(Port::ld_global_cg), shared_port(Port::cp_async_cg), shared_port(Port::cp_async_ca), shared_port_dma(PortDma::bulk),
     shared_port_dma(PortDma::tile)},
    {"global.reduce", reduce_rate(Reduce::f32, Lines::own), reduce_rate(Reduce::f32, Lines::spread),
     reduce_rate(Reduce::v2_f32, Lines::own), reduce_rate(Reduce::v2_f32, Lines::spread), reduce_rate(Reduce::v4_f32, Lines::own),
     reduce_rate(Reduce::v4_f32, Lines::spread)},
    // the measures: facts no floor prices yet
    {"hbm.scatter", scatter_reads(16), scatter_reads(32), scatter_reads(64)},
    // the returning atom's sweep stops at 60 in flight, the most sm_100a's assembler holds in registers (61 spills)
    {"l2.atomic", atomic_rate_to<2, 4, 8, 16, 32, kAtomReturnsMost100a>(Atomic::atom, 1), atomic_rate(Atomic::atom, 32),
     atomic_rate(Atomic::red, 1), atomic_rate(Atomic::red, 32)},
    {"issue.kind", issue_kinds(KindClass::integer_address), issue_kinds(KindClass::select_compare),
     issue_kinds(KindClass::shuffle), issue_kinds(KindClass::shared_load), issue_kinds(KindClass::shared_store),
     issue_kinds(KindClass::other), issue_kinds(KindClass::conversion_unit), issue_kinds(KindClass::float_class),
     issue_kinds(KindClass::pack), issue_kinds(KindClass::ballot)},
    {"issue.placed", placed_kinds(), placed_conversions(), placed_floats()},
    {"issue.beside", beside_kinds()},
    {"branch.taken", taken_branches()},
    {"tmem.access", tmem_access(Tmem::store), tmem_access(Tmem::load), tmem_access(Tmem::cp)},
    {"bulk.rows", bulk_gather4(16), bulk_gather4(32), bulk_gather4(64), bulk_gather4(128), bulk_scatter4(16), bulk_scatter4(32),
     bulk_scatter4(64), bulk_scatter4(128)},
    {"handoff", handoffs(), handoff_tiles()},
};

std::string num(long long v) { return std::to_string(v); }

std::string bf16_params(int m, int n, int depth, const std::string& mode, const char* a) {
  return "\"m\": " + num(m) + ", \"n\": " + num(n) + ", \"depth\": " + num(depth) + ", \"mode\": \"" + mode + "\", \"a\": \"" + a +
         "\", \"dtype\": \"bf16.f32\"";
}

//: THE DIAGNOSTIC CASES (docs/specs/probes/diagnostics.md), each group's core cases first: group 1 (the tensor step's shapes,
//: lane placements, issue and bursts), 2 (tensor memory's transfers and their overlap with the step), 3 (the unsigned integer Gram
//: and its mix with bf16), 4 (hand-offs, matrix moves, instruction issue), 5 (contention and supply), 6 (the register MMA carry:
//: the warp MMA's rate, the wide tensor-memory round trip, the fold and the readout on one SM), 7 (the intra's request), 8 (an
//: observer under load), 9 (the producer's request: the drain a row a lane, the supply from the L2 and the step it feeds, the
//: output stores). Every shape run is legal by
//: the PTX ISA (Table 48: kind::f16, cta_group::1, M64 and M128 take N 8 to 256 in steps of 8); the M128 widths CUTLASS's UMMA
//: refuses (N not a multiple of 16) are ISOLATED (each its own process, early in the correctness pass), their neighbour 8
//: columns wider run beside them. A hand-off item not implemented is listed, never run, with its reason
std::vector<DiagCase> sm100a_cases() {
  std::vector<DiagCase> v;
  const char* modes[] = {"fixed", "columns", "halves"};
  const auto tier_of = [](int depth) { return depth == 8 ? Tier::core : Tier::sweep; };
  const std::string restricted = ", PTX-legal (Table 48: N 8 to 256 in steps of 8), CUTLASS-restricted (its UMMA asserts N a "
                                 "multiple of 16 at M128): isolated";
  //: a case of an M128 kind::f16 width CUTLASS refuses, or of a form new to the probes: its own process, early in the correctness pass
  const auto isolate = [&](bool yes) {
    if (yes) v.back().isolated = true;
  };
  const auto omitted = [&](const std::string& id, int group, const std::string& params, const std::string& why) {
    v.push_back(diag_case(id, group, Tier::optional, nullptr, {}, params, "omitted: not implemented: " + why, 0, false));
  };
  // ---- group 1: M64 placements against M128 (N40, N64, N72; A in tensor memory), 8 steps a commit group first, then 4, 16, 32
  for (int depth : {8, 4, 16, 32})
    for (int n : {40, 64, 72}) {
      for (int mode : {kFixed, kColumns, kHalves})
        v.push_back(diag_case("g1.m64." + std::string(modes[mode]) + ".n" + num(n) + ".d" + num(depth), 1, tier_of(depth), seq_case,
                              {mode, 64, n, depth, 1, kF16}, bf16_params(64, n, depth, modes[mode], "tmem"),
                              "m64n" + num(n) + "k16 kind::f16, A in tensor memory, " + modes[mode] + ": 16384 steps, the cycles a step",
                              0.5));
      v.push_back(diag_case("g1.m128.full.n" + num(n) + ".d" + num(depth), 1, tier_of(depth), seq_case, {kFixed, 128, n, depth, 1, kF16},
                            bf16_params(128, n, depth, "full", "tmem"),
                            "m128n" + num(n) + "k16 kind::f16, A in tensor memory, one A and D: 16384 steps" +
                                (n % 16 ? restricted : std::string()),
                            0.5));
      isolate(n % 16 != 0);
      if (n % 16)
        v.push_back(diag_case("g1.m128.full.n" + num(n + 8) + ".d" + num(depth), 1, Tier::sweep, seq_case,
                              {kFixed, 128, n + 8, depth, 1, kF16}, bf16_params(128, n + 8, depth, "full", "tmem"),
                              "m128n" + num(n + 8) + "k16 kind::f16, A in tensor memory: the neighbour 8 columns wider than N" + num(n) +
                                  " (whether the step's cost moves with N)",
                              0.5));
    }
  // M128 TWO CHAINS (Columns at M128: D0 [0, N) and D1 [128, 128 + N), every lane, alternating): R's denominator against two
  // independent accumulators, so a Full slowed by one chain's accumulate latency is seen
  for (int depth : {8, 32})
    for (int n : {40, 64, 72}) {
      v.push_back(diag_case("g1.m128.columns.n" + num(n) + ".d" + num(depth), 1, tier_of(depth), seq_case,
                            {kColumns, 128, n, depth, 1, kF16}, bf16_params(128, n, depth, "columns", "tmem"),
                            "m128n" + num(n) + "k16 kind::f16, A in tensor memory, two D tiles alternating (Full's two-chain "
                            "control)" + (n % 16 ? restricted : std::string()),
                            0.5));
      isolate(n % 16 != 0);
    }
  // THE ISSUER'S FLOOR: M64 N8 (a step of 2 to 4 pipe cycles), so its cycles a step are the single issuer's own: a row whose
  // cycles a step are near it is issue-bound, not the tensor pipe's; Halves at N8 beside Fixed (two chains), so the floor is the
  // issue's and not one chain's accumulate latency (the reader takes the least of the two)
  for (int depth : {8, 4, 16, 32})
    v.push_back(diag_case("g1.m64.fixed.n8.d" + num(depth), 1, Tier::core, seq_case, {kFixed, 64, 8, depth, 1, kF16},
                          bf16_params(64, 8, depth, "fixed", "tmem"),
                          "m64n8k16 kind::f16, A in tensor memory, one A and D: the issuer's floor (the pipe's time a step far below it)",
                          0.5));
  for (int depth : {8, 32})
    v.push_back(diag_case("g1.m64.halves.n8.d" + num(depth), 1, Tier::core, seq_case, {kHalves, 64, 8, depth, 1, kF16},
                          bf16_params(64, 8, depth, "halves", "tmem"),
                          "m64n8k16 kind::f16, A in tensor memory, halves: the issuer's floor at two chains", 0.5));
  // THE WARP'S ISSUE: the same steps from warp 0 whole, one lane elected once before the loop, no loop over the warp's lanes
  // around a step (the floor, the placements, M128 Full and its two-chain control at N40, N64, N72), to depth 32: the
  // wrapper-free form, whose saturation decides R
  for (int depth : {8, 16, 32}) {
    v.push_back(diag_case("g1.warp.m64.fixed.n8.d" + num(depth), 1, tier_of(depth), seq_case, {kFixed, 64, 8, depth, 1, kF16, 0, 1},
                          bf16_params(64, 8, depth, "fixed", "tmem") + ", \"issue\": \"warp\"",
                          "m64n8k16 issued by warp 0, elect.sync once: the warp's issue floor", 0.5));
    v.push_back(diag_case("g1.warp.m64.halves.n8.d" + num(depth), 1, tier_of(depth), seq_case, {kHalves, 64, 8, depth, 1, kF16, 0, 1},
                          bf16_params(64, 8, depth, "halves", "tmem") + ", \"issue\": \"warp\"",
                          "m64n8k16, halves, issued by warp 0, elect.sync once: the warp's issue floor at two chains", 0.5));
    for (int n : {40, 64, 72}) {
      if (depth != 16) {
        v.push_back(diag_case("g1.warp.m128.columns.n" + num(n) + ".d" + num(depth), 1, tier_of(depth), seq_case,
                              {kColumns, 128, n, depth, 1, kF16, 0, 1}, bf16_params(128, n, depth, "columns", "tmem") + ", \"issue\": \"warp\"",
                              "m128n" + num(n) + "k16, two D tiles alternating, issued by warp 0, elect.sync once" +
                                  (n % 16 ? restricted : std::string()),
                              0.5));
        isolate(n % 16 != 0);
      }
      for (int mode : {kFixed, kColumns, kHalves})
        v.push_back(diag_case("g1.warp.m64." + std::string(modes[mode]) + ".n" + num(n) + ".d" + num(depth), 1, tier_of(depth), seq_case,
                              {mode, 64, n, depth, 1, kF16, 0, 1}, bf16_params(64, n, depth, modes[mode], "tmem") + ", \"issue\": \"warp\"",
                              "m64n" + num(n) + "k16, " + modes[mode] + ", issued by warp 0, elect.sync once", 0.5));
      v.push_back(diag_case("g1.warp.m128.full.n" + num(n) + ".d" + num(depth), 1, tier_of(depth), seq_case,
                            {kFixed, 128, n, depth, 1, kF16, 0, 1}, bf16_params(128, n, depth, "full", "tmem") + ", \"issue\": \"warp\"",
                            "m128n" + num(n) + "k16, one A and D, issued by warp 0, elect.sync once" + (n % 16 ? restricted : std::string()),
                            0.5));
      isolate(n % 16 != 0);
    }
  }
  // the producer's and the denominator's narrow shapes, M128: SS at N16, N32 (beside the card's N64 to N256), TS at N8 (intra's
  // denominator), N16, N32
  for (int depth : {8, 4, 16}) {
    for (int n : {16, 32})
      v.push_back(diag_case("g1.m128.ss.n" + num(n) + ".d" + num(depth), 1, tier_of(depth), seq_case, {kFixed, 128, n, depth, 0, kF16},
                            bf16_params(128, n, depth, "full", "smem"),
                            "m128n" + num(n) + "k16 kind::f16, A and B shared tiles: 16384 steps", 0.5));
    for (int n : {8, 16, 32}) {
      v.push_back(diag_case("g1.m128.ts.n" + num(n) + ".d" + num(depth), 1, tier_of(depth), seq_case, {kFixed, 128, n, depth, 1, kF16},
                            bf16_params(128, n, depth, "narrow", "tmem"),
                            "m128n" + num(n) + "k16 kind::f16, A in tensor memory: 16384 steps" +
                                (n == 8 ? ", intra's denominator" + restricted : std::string()),
                            0.5));
      isolate(n == 8);
    }
  }
  // short bursts at N72 (M64 and M128), issue through completion, a commit and its wait a burst; M128 N80 the neighbour
  const auto burst_params = [](int m, int n, int burst) {
    return "\"m\": " + num(m) + ", \"n\": " + num(n) + ", \"burst\": " + num(burst) + ", \"a\": \"tmem\", \"dtype\": \"bf16.f32\"";
  };
  for (int burst : {1, 2, 4, 8, 0}) {
    v.push_back(diag_case("g1.burst.m64.n72.b" + num(burst), 1, Tier::core, burst_case, {64, 72, burst, 1, kF16, 2048, 0, 0},
                          burst_params(64, 72, burst),
                          burst ? "m64n72k16 TS: 2048 bursts of " + num(burst) + " steps, each committed and waited for"
                                : std::string("the commit and its wait alone (no step): the empty burst"),
                          0.5));
    if (!burst) continue;
    v.push_back(diag_case("g1.burst.m128.n72.b" + num(burst), 1, Tier::core, burst_case, {128, 72, burst, 1, kF16, 2048, 0, 0},
                          burst_params(128, 72, burst), "m128n72k16 TS: 2048 bursts of " + num(burst) + " steps" + restricted, 0.5));
    isolate(true);
    v.push_back(diag_case("g1.burst.m128.n80.b" + num(burst), 1, Tier::sweep, burst_case, {128, 80, burst, 1, kF16, 2048, 0, 0},
                          burst_params(128, 80, burst), "m128n80k16 TS, the neighbour 8 columns wider: 2048 bursts of " + num(burst) + " steps",
                          0.5));
  }
  // active output rows by the disable-output-lane mask: M64 N72 TS, the same steps, D onto a sentinel
  for (int depth : {8, 16})
    for (int rows : {64, 32, 16})
      v.push_back(diag_case("g1.mask.m64.n72.rows" + num(rows) + ".d" + num(depth), 1, tier_of(depth), seq_case,
                            {kFixed, 64, 72, depth, 1, kF16, rows}, bf16_params(64, 72, depth, "fixed", "tmem") + ", \"rows\": " + num(rows),
                            "m64n72k16 TS, " + num(rows) + " rows enabled by the mask (the low halves of the first " + num(rows / 16) +
                                " lane quarters), every other lane's bit set; D accumulates onto -1: cycles a physical step and a useful row",
                            0.5));
  // ---- group 2: register <-> tensor memory transfers, 4 warps then 16
  for (int warps : {4, 16})
    for (int batch : {8, 4, 16}) {
      const Tier t = batch == 8 ? Tier::core : Tier::sweep;
      const std::string w = ", \"warps\": " + num(warps) + ", \"batch\": " + num(batch);
      v.push_back(diag_case("g2.st.16x256b.w" + num(warps) + ".b" + num(batch), 2, t, xfer_case, {kSt16, batch, warps},
                            "\"op\": \"tcgen05.st\", \"shape\": \"16x256b.x1\"" + w, "16x256b.x1 stores, 512 bytes an instruction", 0.6));
      v.push_back(diag_case("g2.ld.16x256b.dep.w" + num(warps) + ".b" + num(batch), 2, t, xfer_case, {kLd16Dep, batch, warps},
                            "\"op\": \"tcgen05.ld\", \"shape\": \"16x256b.x1\", \"dependent\": true" + w,
                            "16x256b.x1 loads, each address dependent on the sum so far: dependency-limited", 0.6));
      v.push_back(diag_case("g2.ld.16x256b.ind.w" + num(warps) + ".b" + num(batch), 2, t, xfer_case, {kLd16Ind, batch, warps},
                            "\"op\": \"tcgen05.ld\", \"shape\": \"16x256b.x1\", \"dependent\": false" + w,
                            "16x256b.x1 independent burst, folded a trip late: sustained transfer", 0.6));
      if (batch != 16)
        v.push_back(diag_case("g2.ld.32x32b.x8.ind.w" + num(warps) + ".b" + num(batch), 2, t, xfer_case, {kLd32Ind, batch, warps},
                              "\"op\": \"tcgen05.ld\", \"shape\": \"32x32b.x8\", \"dependent\": false" + w,
                              "32x32b.x8 independent burst (the 32-lane control), folded a trip late", 0.6));
    }
  // the overlap of the step (M64 N72 TS) with stores and loads, calibrated; the dependent hand-off at 1 and 2 stages
  v.push_back(diag_case("g2.overlap.mma_st_ld", 2, Tier::core, overlap_case<true>, {7, 64, 72},
                        "\"roles\": \"mma+stores+loads\", \"m\": 64, \"n\": 72, \"a\": \"tmem\"",
                        "M64 N72 TS issuer, 4 store warps, 4 load warps: each alone (calibrated), every pair and all three", 4));
  for (int stages : {1, 2})
    v.push_back(diag_case("g2.handoff.stages" + num(stages), 2, Tier::core, handoff_case, {stages}, "\"stages\": " + num(stages),
                          "a producer's A store, the step, a consumer's read of D: a transaction's cycles", 0.5));
  // ---- group 3: u8 x u8 -> s32 K32, SS, M64 and M128 at N64 and N128; the eight-step Gram; the mix; the relay
  for (int depth : {8, 4, 16})
    for (int m : {64, 128})
      for (int n : {64, 128})
        v.push_back(diag_case("g3.u8.m" + num(m) + ".n" + num(n) + ".ss.d" + num(depth), 3, tier_of(depth), seq_case,
                              {kFixed, m, n, depth, 0, kI8},
                              "\"m\": " + num(m) + ", \"n\": " + num(n) + ", \"depth\": " + num(depth) + ", \"a\": \"smem\", \"dtype\": \"u8.s32\", \"k\": 32",
                              "kind::i8 u8 x u8 -> s32, A bytes 129 and 255 alternating, B 1: 16384 steps", 0.5));
  for (int depth : {8, 4, 16})
    v.push_back(diag_case("g3.u8.m128.n64.ts.d" + num(depth), 3, Tier::optional, seq_case, {kFixed, 128, 64, depth, 1, kI8},
                          "\"m\": 128, \"n\": 64, \"depth\": " + num(depth) + ", \"a\": \"tmem\", \"dtype\": \"u8.s32\", \"k\": 32",
                          "kind::i8 with A in tensor memory (the reader operand reused)", 0.5));
  for (int m : {64, 128})
    for (int n : {64, 128})
      v.push_back(diag_case("g3.u8.gram8.m" + num(m) + ".n" + num(n), 3, Tier::core, burst_case, {m, n, 8, 0, kI8, 2048, 2, 1},
                            "\"m\": " + num(m) + ", \"n\": " + num(n) + ", \"burst\": 8, \"a\": \"smem\", \"dtype\": \"u8.s32\", \"k\": 32",
                            "the eight-step sequence (256 digits), a fresh Gram each burst: issue through completion", 0.5));
  v.push_back(diag_case("g3.u8.gram255", 3, Tier::core, burst_case, {128, 64, 8, 0, kI8, 1, 3, 1},
                        "\"m\": 128, \"n\": 64, \"burst\": 8, \"dtype\": \"u8.s32\", \"bytes\": 255",
                        "one 256-digit Gram of all-255 bytes: every word 16,646,400", 0.3));
  const char* orders[] = {"interleaved", "blocks", "i8_alone", "f16_alone"};
  for (int fn : {72, 80})
    for (int order : {0, 1, 2, 3})
      for (int block : order == 1 ? std::initializer_list<int>{3, 24} : std::initializer_list<int>{0}) {
        if (fn == 80 && order == 2) continue;   // i8 alone issues no f16 step: one case
        const std::string name = std::string(orders[order]) + (order == 1 ? num(block) : std::string());
        v.push_back(diag_case("g3.mixed." + (fn == 80 ? std::string("n80.") : std::string()) + name, 3, fn == 72 ? Tier::core : Tier::sweep,
                              mixed_case, {order, block, 128, fn},
                              "\"schedule\": \"" + name + "\", \"i8\": \"m128n64k32 SS\", \"f16\": \"m128n" + num(fn) + "k16 TS\"",
                              "kind::i8 and kind::f16 (M128 N" + num(fn) + " TS) in commit groups of 12 steps, " + name +
                                  (fn == 80 ? std::string(": the neighbour 8 columns wider") : order == 2 ? std::string() : restricted),
                              0.5));
        isolate(fn == 72 && order != 2);
      }
  for (int f : {1, 2})
    v.push_back(diag_case("g3.relay.f" + num(f), 3, Tier::core, relay_case, {f}, "\"fragments\": " + num(f),
                          "s32 fragment -> f32 -> x0.5 -> bf16 pairs -> tensor memory, " + num(f) + " in flight", 0.4));
  // ---- group 4: hand-offs, matrix moves, issue
  for (int partner : {1, 4})
    v.push_back(diag_case("g4.pingpong.w0w" + num(partner), 4, Tier::core, pingpong_case, {partner}, "\"warps\": \"0/" + num(partner) + "\"",
                          "two warps' round trip through shared memory and two mbarriers", 0.4));
  const char* moves[] = {"ldmatrix.m16n16.x1.trans.b8", "ldmatrix.m8n8.x2.b16", "stmatrix.m8n8.x2.b16"};
  for (int op : {kLdm16Trans, kLdm8x2, kStm8x2})
    v.push_back(diag_case(std::string("g4.move.") + moves[op], 4, Tier::core, matmove_case, {op}, std::string("\"op\": \"") + moves[op] + "\"",
                          "4 warps, 256 labelled bytes an instruction, 8 a trip", 0.4));
  for (int op = kPrmt; op <= kRsqrt; ++op) {
    v.push_back(diag_case(std::string("g4.issue.") + kIssueNames[op] + ".latency", 4, Tier::core, issue_case, {op, 1, 1},
                          std::string("\"op\": \"") + kIssueNames[op] + "\", \"warps\": 1, \"chains\": 1", kIssueSass[op], 0.3));
    v.push_back(diag_case(std::string("g4.issue.") + kIssueNames[op] + ".throughput", 4, Tier::core, issue_case, {op, 16, 8},
                          std::string("\"op\": \"") + kIssueNames[op] + "\", \"warps\": 16, \"chains\": 8", kIssueSass[op], 0.3));
  }
  omitted("g4.move.skew", 4, "\"op\": \"single-step skew\"",
          "the hand-off's comparison of the matrix moves with a known single-step skew (\"if time permits\")");
  omitted("g4.mixed_issue.prmt_lop3_bf16", 4, "\"mix\": \"prmt+lop3+bf16x2\", \"warps_per_scheduler\": [1, 2]",
          "the hand-off's optional mixed issue: a PRMT/LOP3 plus packed bf16 sequence at one against two warps a scheduler");
  omitted("g4.mixed_issue.shfl_reduce_rcp", 4, "\"mix\": \"shfl+f32 reduction+rcp\", \"warps_per_scheduler\": [1, 2]",
          "the hand-off's optional mixed issue: a shuffle and f32 reduction plus reciprocal sequence at one against two warps a scheduler");
  // ---- group 5: the drain's reductions, the warmed gather, contiguous tiles, the producer's overlap
  for (int rotated : {0, 1})
    for (int extra : {0, 1, 2}) {
      const std::string name = std::string(rotated ? "rotated" : "in_phase") + (extra == 1 ? ".denominator" : extra == 2 ? ".beside_mma" : "");
      v.push_back(diag_case("g5.red." + name, 5, extra ? Tier::sweep : Tier::core, red_case, {rotated, extra == 1, extra == 2},
                            "\"rows\": 1024, \"channels\": 64, \"op\": \"red.global.add.v2.f32\", \"drain_warps\": 4, \"source\": \"l2\", \"start\": \"" +
                                std::string(rotated ? "rotated" : "in_phase") + "\", \"denominator\": " + (extra == 1 ? "true" : "false") +
                                ", \"beside_mma\": " + (extra == 2 ? "true" : "false"),
                            "every CTA the same 1,024 rows a pass, " + std::string(rotated ? "from its own start" : "from row 0"), 0.4));
    }
  //: the bulk-row reduction from tensor memory, the whole path each way and its halves, on the reductions' row lists; a form new
  //: to the probes (the copy engine's non-tensor bulk reduction, the v4 f32 reduction): isolated
  for (int mode = kTmemRedV2; mode <= kSmemBulk; ++mode)
    for (int rotated : {0, 1}) {
      v.push_back(diag_case(std::string("g5.bulk_red.") + kBulkRedNames[mode] + "." + (rotated ? "rotated" : "in_phase"), 5, Tier::core,
                            bulk_red_case, {mode, rotated},
                            "\"rows\": 1024, \"channels\": 64, \"path\": \"" + std::string(kBulkRedNames[mode]) +
                                "\", \"drain_warps\": 4, \"source\": \"l2\", \"start\": \"" + (rotated ? "rotated" : "in_phase") + "\"",
                            std::string(mode == kTmemRedV2 ? "tensor memory -> registers -> red.global.add.v2.f32, a row a warp instruction"
                                        : mode == kTmemRedV4 ? "tensor memory -> registers -> red.global.add.v4.f32, a row pair a warp instruction"
                                        : mode == kTmemBulk ? "tensor memory -> registers -> st.shared -> fence.proxy.async -> "
                                                              "cp.reduce.async.bulk .add.f32 a 256-byte row, a bulk group a trip"
                                        : mode == kStageOnly ? "the staging alone: tensor memory -> registers -> st.shared -> fence.proxy.async"
                                                             : "the bulk reduction alone, from rows staged once: cp.reduce.async.bulk .add.f32 a row") +
                                ", every CTA the same 1,024 rows a pass, " + (rotated ? "from its own start" : "from row 0"), 0.4));
      isolate(mode == kTmemRedV4 || mode == kTmemBulk || mode == kSmemBulk);
    }
  for (int row : {128, 64})
    for (int path : {0, 1})
      v.push_back(diag_case(std::string("g5.gather.") + (path ? "cp_async" : "gather4") + ".row" + num(row), 5, row == 128 ? Tier::core : Tier::sweep,
                            gather_case, {path, row}, std::string("\"path\": \"") + (path ? "cp.async.cg.16" : "tile::gather4") +
                                "\", \"row_bytes\": " + num(row) + ", \"slot_rows\": 64, \"slots_in_flight\": 2, \"table_bytes\": 16777216, \"source\": \"l2\"",
                            "irregular rows of a warmed 16 MiB table into 64-row slots, two in flight, a consumer warp", 0.5));
  for (int bytes : {8192, 16384})
    for (int stages : {1, 2})
      v.push_back(diag_case("g5.tile." + num(bytes / 1024) + "k.s" + num(stages), 5, Tier::core, tile_case, {bytes, stages},
                            "\"tile_bytes\": " + num(bytes) + ", \"stages\": " + num(stages) + ", \"source\": \"hbm\"",
                            "contiguous 2D tiles of the 1 GiB table by tile-mode TMA, a consumer warp: HBM-sourced (148 CTAs' tiles past the L2)", 0.5));
  v.push_back(diag_case("g5.overlap.mma_math", 5, Tier::core, overlap_case<false>, {9, 128, 128},
                        "\"roles\": \"mma+math\", \"m\": 128, \"n\": 128, \"a\": \"smem\"",
                        "M128 N128 SS projection beside 4 warps of f32 multiply-adds, a warp reduction, rcp and rsqrt", 3));
  v.push_back(diag_case("g5.overlap.mma_math_drain", 5, Tier::sweep, overlap_case<false>, {13, 128, 128},
                        "\"roles\": \"mma+loads+math\", \"m\": 128, \"n\": 128, \"a\": \"smem\"",
                        "the same with 4 warps draining an independent completed tile from tensor memory", 6));
  // ---- group 6: the register MMA carry: the warp MMA (bf16, f16 the control) at 1, 4, 8 and 12 warps, one chain and nine (five)
  // independent N8 groups at K16 and K32; the wide tensor-memory round trip; the fold and the readout alone and together
  const auto rmma_params = [](const char* dtype, int groups, int ksteps, int warps) {
    return std::string("\"op\": \"mma.sync.m16n8k16\", \"dtype\": \"") + dtype + "\", \"groups\": " + num(groups) + ", \"n\": " +
           num(8 * groups) + ", \"k\": " + num(16 * ksteps) + ", \"warps\": " + num(warps) + ", \"chain\": " + (groups == 1 ? "true" : "false");
  };
  for (int warps : {1, 4, 8, 12}) {
    v.push_back(diag_case("g6.rmma.bf16.chain.w" + num(warps), 6, Tier::core, rmma_case, {kRmmaBf16, 1, 1, warps},
                          rmma_params("bf16.f32", 1, 1, warps),
                          "mma.sync m16n8k16 bf16 into f32, one accumulator a warp, each MMA into the one before it, " + num(warps) +
                              " warps a CTA alone on its SM",
                          0.3));
    for (int ksteps : {1, 2})
      v.push_back(diag_case("g6.rmma.bf16.n72.k" + num(16 * ksteps) + ".w" + num(warps), 6, Tier::core, rmma_case,
                            {kRmmaBf16, 9, ksteps, warps}, rmma_params("bf16.f32", 9, ksteps, warps),
                            "mma.sync m16n8k16 bf16 into f32, 9 independent N8 groups a warp (M16 N72, 36 f32 a thread) sharing one A, "
                            "each its own B, " + num(ksteps) + " K16 step(s) into a group before the next (" + (ksteps == 1 ? "a K16 fold" : "a K32 readout") +
                                "), " + num(warps) + " warps",
                            0.3));
  }
  for (int warps : {1, 4, 8, 12}) {
    for (int ksteps : {1, 2})
      v.push_back(diag_case("g6.rmma.bf16.n40.k" + num(16 * ksteps) + ".w" + num(warps), 6, Tier::sweep, rmma_case,
                            {kRmmaBf16, 5, ksteps, warps}, rmma_params("bf16.f32", 5, ksteps, warps),
                            "the same at 5 groups (N40), " + num(ksteps) + " K16 step(s) a group, " + num(warps) + " warps", 0.3));
    v.push_back(diag_case("g6.rmma.f16.chain.w" + num(warps), 6, Tier::sweep, rmma_case, {kRmmaF16, 1, 1, warps},
                          rmma_params("f16.f32", 1, 1, warps), "the f16 control (the card's tensor row's instruction): one chain, " + num(warps) + " warps",
                          0.3));
    v.push_back(diag_case("g6.rmma.f16.n72.k16.w" + num(warps), 6, Tier::sweep, rmma_case, {kRmmaF16, 9, 1, warps},
                          rmma_params("f16.f32", 9, 1, warps), "the f16 control: 9 independent N8 groups, K16, " + num(warps) + " warps", 0.3));
  }
  const char* wide_about[] = {"the load pair and its one wait::ld, every word folded into a sum", "the store pair alone (wait::st once a rotation)",
                              "load, every word + 1.0, store", "load, a K16 x N bf16 burst (one MMA an N8 group, C the loaded words), store",
                              "the load pair, its one wait and a first dependent use between two reads of the cycle counter"};
  for (int groups : {9, 5})
    for (int mode = kWLoad; mode <= kWFirst; ++mode)
      for (int pre : {0, 1}) {
        if (pre && mode != kWLoad && mode != kWTripMma) continue;
        const std::string pair = groups == 9 ? "16x256b.x8+x1" : "16x256b.x4+x1";
        v.push_back(diag_case("g6.tmem.n" + num(8 * groups) + "." + kWideNames[mode] + (pre ? ".prefetch" : ""), 6,
                              groups == 9 ? Tier::core : Tier::sweep, wide_case, {mode, groups, pre},
                              "\"op\": \"tcgen05." + pair + "\", \"n\": " + num(8 * groups) + ", \"mode\": \"" + kWideNames[mode] +
                                  "\", \"prefetch\": " + (pre ? "true" : "false") + ", \"warps\": 4",
                              std::string("4 warps, each its quarter's 8 stripes of 16 rows x ") + num(8 * groups) + " f32 (" + pair + "), " +
                                  wide_about[mode] + (pre ? "; the next stripe's load issued before the current one is consumed" : "; one live stripe"),
                              0.3));
      }
  for (int dense : {0, 1})
    for (int red : {0, 1})
      for (int shared : {0, 1}) {
        if (shared && !red) continue;
        v.push_back(diag_case(std::string("g6.mix.") + (dense ? "dense" : "sparse") + (red ? ".red" : ".local") + (shared ? ".shared_rows" : ""),
                              6, shared ? Tier::sweep : Tier::core, carry_case, {dense, red, shared},
                              std::string("\"mix\": \"") + (dense ? "dense" : "sparse") + "\", \"epilogue\": \"" + (red ? "red" : "local") +
                                  "\", \"rows\": \"" + (shared ? "shared" : "own") + "\", \"fold_warps\": 4, \"read_warps\": 8",
                              std::string("4 fold warps (the N72 round trip, ") + (dense ? "64" : "46") + " K16 bursts an epoch) and 8 readout warps (" +
                                  (dense ? "24" : "23") + " K32 x N72 strips an epoch, " +
                                  (red ? std::string("16 red.global.add.v2.f32 and 2 mass reductions a warp a strip, ") + (shared ? "every CTA's rows one" : "a CTA's own rows")
                                       : std::string("the totals kept in registers")) +
                                  "), one 512-thread CTA an SM: each role alone and both together",
                              1));
      }
  // ---- group 7: the intra's request: four i8 accumulators; the commit group; the score-to-weight fragment, the drain and the
  // staging copies alone and beside it; the bf16 Gram's exactness
  const std::string bf16_restricted = ": its bf16 steps M128 at an N CUTLASS refuses (not a multiple of 16), PTX-legal: isolated";
  for (int depth : {64, 16, 32, 128, 256, 512})
    for (int n : {32, 64, 128})
      for (int tm : {0, 1}) {
        const std::string id = "g7.u8.c4.m128.n" + num(n) + (tm ? ".ts" : ".ss") + ".d" + num(depth);
        const std::string params = "\"m\": 128, \"n\": " + num(n) + ", \"k\": 32, \"dtype\": \"u8.s32\", \"a\": \"" +
                                   (tm ? "tmem" : "smem") + "\", \"accumulators\": 4, \"depth\": " + num(depth) + ", \"issue\": \"warp\"";
        if (n == 128 && tm) {
          if (depth == 64)
            omitted("g7.u8.c4.m128.n128.ts", 7, "\"m\": 128, \"n\": 128, \"a\": \"tmem\", \"accumulators\": 4",
                    "four N128 s32 accumulators take tensor memory's 512 columns, and a TS step's A needs 8 more: no layout holds "
                    "them (the card's rows hold this shape at one and two accumulators)");
          continue;
        }
        if (n == 128) {
          if (depth == 64)
            omitted("g7.u8.c4.m128.n128.ss", 7, "\"m\": 128, \"n\": 128, \"a\": \"smem\", \"accumulators\": 4",
                    "the four-accumulator kernel is compiled at N32 and N64 alone (four N128 accumulators fill tensor memory's 512 "
                    "columns; the card's rows hold this shape at one and two accumulators)");
          continue;
        }
        v.push_back(diag_case(id, 7, depth == 64 ? Tier::core : Tier::sweep, i8_quad_case, {n, tm, depth}, params,
                              "kind::i8 u8 x u8 -> s32 K32 M128 N" + num(n) + (tm ? " TS" : " SS") +
                                  ", warp-issued, four accumulators alternating a step, " + num(depth) + " steps a commit group",
                              0.4));
      }
  for (int form : {kWide, kWide32, kNarrow})
    for (int body : {kBoth, kI8Alone, kBf16Alone})
      for (int inflight : {2, 1}) {
        const IntraSpec f = intra_spec(form);
        v.push_back(diag_case(std::string("g7.group.") + kIntraFormNames[form] + "." + kIntraBodyNames[body] + ".f" + num(inflight), 7,
                              Tier::core, intra_mma_case, {form, body, inflight},
                              std::string("\"form\": \"") + kIntraFormNames[form] + "\", \"body\": \"" + kIntraBodyNames[body] +
                                  "\", \"i8\": \"" + num(f.i8_steps) + " x m128n" + num(f.i8_n) + "k32 SS into " + num(f.i8_accs) +
                                  "\", \"bf16\": \"" + num(f.bf_steps) + " x m128n" + num(f.bf_n) + "k16 TS\", \"in_flight\": " +
                                  num(inflight) + ", \"issue\": \"warp\"",
                              "the commit group warp-issued, " + num(inflight) + " in flight, each group its own barrier" +
                                  (body == kI8Alone ? std::string(": the i8 steps alone") : bf16_restricted),
                              0.4));
        isolate(body != kI8Alone);
      }
  for (int side : {kFragLevel, kFragPair})
    for (int warps : {4, 8, 16})
      for (int F : {1, 2})
        for (int beside : {0, 1}) {
          v.push_back(diag_case(std::string("g7.fragment.") + kIntraSideNames[side] + ".w" + num(warps) + ".f" + num(F) +
                                    (beside ? ".beside" : ".alone"),
                                7, warps == 4 || beside ? Tier::core : Tier::sweep, intra_side_case, {side, warps, F, beside, 0},
                                std::string("\"fragment\": \"") + kIntraSideNames[side] + "\", \"warps\": " + num(warps) +
                                    ", \"in_flight\": " + num(F) + ", \"beside\": " + (beside ? "\"wide\"" : "null"),
                                std::string("the score-to-weight fragment ") + (side == kFragLevel ? "per level" : "pairwise") + " on " +
                                    num(warps) + " warps, " + num(F) + " in flight" +
                                    (beside ? ", beside the WIDE commit group" + bf16_restricted : std::string(", alone")),
                                0.4));
          isolate(beside);
        }
  for (int side : {kDrainBulk, kDrainRedV2, kDrainRedV4, kDrainStage, kDrainReduce})
    for (int size : side == kDrainBulk ? std::initializer_list<int>{32768, 4096, 256} : std::initializer_list<int>{32768})
      for (int beside : {0, 1}) {
        const std::string name = side == kDrainBulk ? "bulk" + num(size) : std::string(kIntraSideNames[side]);
        v.push_back(diag_case("g7.drain." + name + (beside ? ".beside" : ".alone"), 7, Tier::core, intra_side_case,
                              {side, 4, 1, beside, size},
                              "\"drain\": \"" + name + "\", \"accumulator\": \"m128 x 72 f32\", \"bytes_an_instruction\": " +
                                  (side == kDrainBulk || side == kDrainReduce ? num(size) : std::string("null")) + ", \"beside\": " +
                                  (beside ? "\"wide\"" : "null"),
                              "the M128 x 72 accumulator drained to its CTA's contiguous range: " + name +
                                  (beside ? ", beside the WIDE commit group" + bf16_restricted : std::string(", alone")),
                              0.4));
        isolate(beside || side == kDrainBulk || side == kDrainRedV4 || side == kDrainReduce);
      }
  for (int bytes : {1024, 2048, 16384, 32768, 65536})
    v.push_back(diag_case("g7.copy.bulk." + num(bytes / 1024) + "k", 7, Tier::core, intra_copy_case, {kCopyBulk, bytes, 1},
                          "\"copy\": \"cp.async.bulk\", \"bytes\": " + num(bytes) + ", \"copies_a_slot\": 1, \"slots_in_flight\": 2, \"source\": \"l2\"",
                          "1-D bulk copies of " + num(bytes / 1024) + " KiB from a warmed 16 MiB table, two in flight", 0.4));
  v.push_back(diag_case("g7.copy.bulk.1k.x16", 7, Tier::core, intra_copy_case, {kCopyBulk, 1024, 16},
                        "\"copy\": \"cp.async.bulk\", \"bytes\": 1024, \"copies_a_slot\": 16, \"slots_in_flight\": 2, \"source\": \"l2\"",
                        "16 1-D bulk copies of 1 KiB a slot from one lane: its own copies a cycle", 0.4));
  //: A COPY'S LATENCY AND THE ENGINE'S SERVICE APART (the intra's third request, case 2): `cp.async.bulk` of 2, 8, 16 and 32 KiB and the tile-mode tensor-map copy of 8 KiB (64 rows x 128
  //: bytes, swizzle 128B) from the warmed table, every SM copying: the latency one copy at a time (issue to the waiting warp's return), the service at 1, 2, 4, 8 and 16 copies in flight
  //: each on a slot of its own (the counts whose slots fit a CTA's 227 KiB; the others listed with their reason)
  for (int mode : {0, 1})
    for (int kib : mode ? std::initializer_list<int>{8} : std::initializer_list<int>{2, 8, 16, 32}) {
      const std::string form = mode ? "tensor_map." + num(kib) + "k" : "bulk." + num(kib) + "k";
      const std::string what = mode ? "the tile-mode tensor-map copy of 8 KiB (64 rows x 128 bytes, swizzle 128B)" : "cp.async.bulk of " + num(kib) + " KiB";
      v.push_back(diag_case("g7.copy.latency." + form, 7, Tier::core, copy_ls_case, {mode, kib * 1024, 1, 1},
                            "\"copy\": \"" + form + "\", \"in_flight\": 1, \"measure\": \"latency\"",
                            what + " from a warmed table, one at a time on one slot: the cycles from its issue to its barrier's completion seen by a waiting warp, every SM copying", 0.5));
      isolate(true);
      for (int n : {1, 2, 4, 8, 16}) {
        const std::string id = "g7.copy.service." + form + ".n" + num(n);
        if (n * kib > 200) {
          omitted(id, 7, "\"copy\": \"" + form + "\", \"in_flight\": " + num(n) + ", \"measure\": \"service\"",
                  num(n) + " slots of " + num(kib) + " KiB are " + num(n * kib) + " KiB, past a CTA's 227 KiB with its barriers");
          continue;
        }
        v.push_back(diag_case(id, 7, Tier::core, copy_ls_case, {mode, kib * 1024, n, 0},
                              "\"copy\": \"" + form + "\", \"in_flight\": " + num(n) + ", \"measure\": \"service\"",
                              what + " from a warmed table, " + num(n) + " in flight each on a slot of its own, issued back to back (a slot's next copy once its last has landed): the cycles a copy and the bytes a cycle an SM, every SM copying",
                              0.6));
        isolate(true);
      }
    }
  v.push_back(diag_case("g7.copy.beside_steps.16k", 7, Tier::core, intra_copy_case, {kCopyBesideSteps, 16384, 1},
                        "\"copy\": \"cp.async.bulk\", \"bytes\": 16384, \"steps\": \"8 x m128n64k32 SS, B the copied tile\", \"source\": \"l2\"",
                        "16 KiB copies, each the B operands of 8 integer SS steps (its barrier waited first, their commit freeing it)", 0.4));
  v.push_back(diag_case("g7.copy.steps_alone.16k", 7, Tier::core, intra_copy_case, {kStepsAlone, 16384, 1},
                        "\"copy\": null, \"steps\": \"8 x m128n64k32 SS, B a fixed tile\"",
                        "the same steps alone, the same counts", 0.4));
  v.push_back(diag_case("g7.copy.tensor_map.64x128.sw128", 7, Tier::core, intra_copy_case, {kCopyTensorMap, 8192, 1},
                        "\"copy\": \"cp.async.bulk.tensor.2d tile\", \"box\": \"64 x 128 bytes\", \"row_stride\": 512, \"swizzle\": \"128B\", \"source\": \"l2\"",
                        "a tile-mode tensor-map copy of a 64-row x 128-byte box at a row stride of 512 bytes, swizzle 128B", 0.4));
  isolate(true);
  v.push_back(diag_case("g7.copy.read_block.16x2k", 7, Tier::core, intra_copy_case, {kCopyReadBlock, 2048, 16},
                        "\"copy\": \"cp.async.bulk.tensor.4d tile\", \"layout\": \"u8 [tile][16 blocks][64 lines x 16 bytes]\", "
                        "\"box\": \"1 block of 2 consecutive tiles (2 KiB)\", \"copies_a_level\": 16, \"levels_in_flight\": 2, "
                        "\"swizzle\": \"none\", \"source\": \"l2\"",
                        "THE READ BLOCK's copy: a tile-mode tensor-map copy, no swizzle, of a block of two consecutive tiles of the "
                        "[tile][16 blocks][64 lines x 16 bytes] u8 layout, 16 a level from one lane, two levels in flight, every landed "
                        "byte of the last two levels held",
                        0.4));
  isolate(true);
  // ---- the intra's second request: case 1, the tile pair's pipeline in nine named cases (each level's 8 steps a commit of their own), case
  // 2's routes into the read block (tcgen05.cp and the rank-4 tensor map), case 6, what binds the drain, and case 7, the score loop
  const auto pipe_params = [&](bool wide, bool ts, int nb, int stages, int side, bool alone, int source = 0, long long code = 0) {
    static const char* const kSources[] = {"hashed (16 MiB table)", "own (a 512 KiB region of a warmed table a CTA)", "shared (one region, every CTA)"};
    static const char* const kParts[] = {"whole", "loads", "reductions"};
    std::string out = std::string("\"form\": \"") + (wide ? "wide" : "narrow") + "\", \"a\": \"" + (ts ? "tmem" : "smem") + "\", \"n\": " +
           num(nb) + ", \"staging\": \"" + (stages ? "staged" : "resident") + "\", \"in_flight\": " + (stages ? num(stages) : "null") +
           ", \"side\": \"" + kPipeSideNames[side] + "\", \"route_alone\": " + (alone ? "true" : "false");
    if (source) out += std::string(", \"source\": \"") + kSources[source] + "\"";
    if (side == kRouteCp && !alone) out += ", \"cp_every\": " + num(static_cast<int>((code >> 32) & 0xFFFF));
    if ((code >> 27) & 1) out += ", \"coefficients\": \"one tile-mode tensor-map copy of 32 KiB\"";
    if (side >= kPipeDrain)
      out += ", \"drain_warps\": " + num(static_cast<int>((code >> 16) & 0xFF)) + ", \"load_columns\": " + num(static_cast<int>((code >> 4) & 0xFFF)) +
             ", \"part\": \"" + kParts[code & 15] + "\", \"order\": \"" + (((code >> 24) & 1) ? "row_first" : "interleaved") +
             "\", \"channels\": " + (((code >> 25) & 1) ? "128" : "64") + ", \"draining_sms\": \"" + (((code >> 26) & 1) ? "one in eight" : "every") + "\"";
    return out;
  };
  const auto pipe_add = [&](const std::string& id, bool wide, bool ts, int nb, int stages, int side, bool alone, const std::string& words,
                            int source = 0, long long code = 0, Tier tier = Tier::core) {
    v.push_back(diag_case(id, 7, tier, intra_pipe_case, {wide, ts, nb, stages, side, alone, source, code},
                          pipe_params(wide, ts, nb, stages, side, alone, source, code), words, 0.6));
    isolate(true);
  };
  const std::string kLevels = "each level's 8 steps a commit of their own";
  pipe_add("g7.pipe.ts.resident.n72", true, true, 72, 0, kPipeNone, false,
           "the tile pair's pipeline, the read block's A in tensor memory, N72, no copy (one stage written once: the control), " + kLevels);
  pipe_add("g7.pipe.ss.resident.n72", true, false, 72, 0, kPipeNone, false,
           "the tile pair's pipeline, the read block's A in shared memory, N72, no copy (the control, the read side from shared memory), " + kLevels);
  pipe_add("g7.pipe.ts.staged.n72.s2.own", true, true, 72, 2, kPipeNone, false,
           "THE KERNEL'S FORM: the tile pair's pipeline, A in tensor memory, N72, its staging copies running, 2 stages in flight, the copies from each "
           "CTA's own 512 KiB region of a warmed table, " + kLevels, 1);
  pipe_add("g7.pipe.ts.staged.n72.s3.own", true, true, 72, 3, kPipeNone, false,
           "the kernel's form with 3 stages in flight, the copies from each CTA's own region, " + kLevels, 1);
  //: THE RING'S DEPTH (the intra's third request, case 1): the coefficients and the values separate rings of one depth (a stage's coefficients released at the commit of its tile pair's
  //: last Gram level, its values at the value group's), the Grams one tile pair ahead, at 4 and 5 stages (the read block is not in shared memory there: its A is in tensor memory); 6 stages
  //: (251,904 bytes) do not fit a CTA's 227 KiB; and the narrow form at 4 and 8; and at 4 stages the coefficients of a tile pair as ONE tile-mode copy of 32 KiB
  for (int stages : {4, 5})
    pipe_add("g7.pipe.ts.staged.n72.s" + num(stages) + ".own", true, true, 72, stages, kPipeNone, false,
             "the kernel's form with " + num(stages) + " stages in flight (the coefficients' and the values' rings apart, no read block in shared memory), the copies from each CTA's own region, " + kLevels, 1);
  omitted("g7.pipe.ts.staged.n72.s6.own", 7, "\"stages\": 6, \"wide\": true, \"ts\": true, \"n\": 72",
          "6 stages of 41,984 bytes (a tile pair's 32 KiB of coefficients, 8 KiB of values and 1 KiB of ones) are 251,904 bytes, past a CTA's 227 KiB (232,448): 5 stages is the deepest ring that fits");
  for (int stages : {4, 8})
    pipe_add("g7.pipe.narrow.ts.staged.s" + num(stages) + ".own", false, true, 72, stages, kPipeNone, false,
             "NARROW: three 16-digit levels, 3 i8 steps, the stage's coefficients one copy of 3 KiB, A in tensor memory, " + num(stages) + " stages in flight, the copies from each CTA's own region", 1);
  pipe_add("g7.pipe.ts.staged.n72.s4.own.coef_map", true, true, 72, 4, kPipeNone, false,
           "the kernel's form with 4 stages, the tile pair's two levels' coefficients as ONE tile-mode tensor-map copy of 32 KiB (a box of 256 bytes x 128 rows) in place of two bulk copies of 16 KiB, " + kLevels,
           1, pipe_code(0, 0, 0, false, false, false) | (1ll << 27));
  pipe_add("g7.pipe.ts.staged.n72.s2.shared", true, true, 72, 2, kPipeNone, false,
           "the kernel's form with every CTA the same region (L2 at its easiest), " + kLevels, 2);
  pipe_add("g7.pipe.ss.staged.n72.s2.own", true, false, 72, 2, kPipeNone, false,
           "a level that did not fit: the read block's A in shared memory, N72, 2 stages in flight, the copies from each CTA's own region, " + kLevels, 1);
  pipe_add("g7.pipe.ts.staged.n136.s2.own", true, true, 136, 2, kPipeNone, false,
           "128 channels: the value group 4 steps M128 N136 (the values copy two 64-channel slices), A in tensor memory, 2 stages in flight, the "
           "copies from each CTA's own region, " + kLevels, 1);
  pipe_add("g7.pipe.narrow.ts.staged.s2.own", false, true, 72, 2, kPipeNone, false,
           "NARROW: three 16-digit levels, 3 i8 steps (a step and a commit a level, the second K half zeros), the stage's coefficients one copy of 3 KiB, "
           "A in tensor memory, 2 stages in flight, the copies from each CTA's own region", 1);
  pipe_add("g7.pipe.ts.staged.n72.s2.own.beside_fragment", true, true, 72, 2, kPipeFrag, false,
           "the kernel's form beside the scale fragment (per level, 8 warps, 2 in flight: `g7.fragment.per_level.w8.f2`), the scale work on the other "
           "sub-cores", 1);
  // case 2: the read block's way in: tcgen05.cp (alone: warp 2's lane, one commit and wait a read block; beside the kernel's pipeline: its own
  // issuing lane between a value group and the next Gram, every tile pair and once every 32) and the tensor map (alone, beside the SS pipeline)
  pipe_add("g7.route.tcgen05_cp.alone", true, true, 72, 2, kRouteCp, true,
           "the read block shared -> tensor memory by tcgen05.cp.cta_group::1.128x256b, 16 slices a read block, alone");
  for (int every : {1, 32})
    pipe_add("g7.route.tcgen05_cp.beside_ts.every" + num(every), true, true, 72, 2, kRouteCp, false,
             "the tcgen05.cp route beside the kernel's pipeline (ts.staged.n72.s2.own): its own issuing lane puts the read block's 16 slices into the TS "
             "columns between a value group and the next Gram, once every " + num(every) + " tile pair" + (every == 1 ? "" : "s") +
                 "; the cycles its issues are held by the tensor core's queue",
             1, pipe_code(0, 0, 0, false, false, false, every));
  pipe_add("g7.route.tensor_map.alone", true, false, 72, 2, kRouteMap, true,
           "the read block's rank-4 tensor-map copy, 32 a term, 16 a level behind one barrier, two levels in flight, alone");
  pipe_add("g7.route.tensor_map.beside_ss", true, false, 72, 2, kRouteMap, false,
           "the tensor-map route beside the SS staged N72 pipeline (ss.staged.n72.s2.own, 2 in flight)", 1);
  // case 6: what binds the drain: 4, 8 and 12 warps, 8, 16 and 32 columns a load, the parts apart, alone and beside the kernel's TS pipeline;
  // the order (4 warps, C 32: interleaved or row first, at 72 and 136) and the SMs draining (every SM or one in eight, alone)
  static const char* const kPartText[] = {"the whole drain (load, then red.global.add.v4.f32)", "the loads alone (the registers folded, no reduction)",
                                          "the reductions alone (from registers set once, no load)"};
  static const char* const kPartId[] = {"whole", "loads", "reductions"};
  for (int beside : {0, 1})
    for (int parts : {0, 1, 2})
      for (int dw : {4, 8, 12})
        for (int dc : {8, 16, 32}) {
          const std::string id = std::string("g7.drain.w") + num(dw) + ".c" + num(dc) + "." + kPartId[parts] + (beside ? ".beside_ts" : ".alone");
          pipe_add(id, true, true, 72, 2, kPipeDrain, beside == 0,
                   std::string("the M128 x 72 accumulator drained by ") + num(dw) + " warps, " + num(dc) + " columns a tcgen05.ld.32x32b load: " + kPartText[parts] +
                       (beside == 0 ? ", alone" : ", beside the kernel's pipeline (ts.staged.n72.s2.own, 2 in flight)"),
                   beside ? 1 : 0, pipe_code(dw, dc, parts, false, false, false), beside == 0 || parts == 0 ? Tier::core : Tier::sweep);
        }
  for (int wide_rows : {0, 1})
    for (int beside : {0, 1}) {
      if (wide_rows && beside) continue;
      for (int parts : {0, 1, 2}) {
        const std::string id = std::string("g7.drain.row_first.n") + (wide_rows ? "136" : "72") + "." + kPartId[parts] + (beside ? ".beside_ts" : ".alone");
        pipe_add(id, true, true, 72, 2, kPipeDrainRow, beside == 0,
                 std::string("ROW FIRST: 4 warps, every load of a thread's row (") + (wide_rows ? "128 channels and the masses: 136" : "64 channels and the masses: 72") +
                     " fp32, x32 loads and an x8), one wait (the accumulator released there), then its reductions: " + kPartText[parts] +
                     (beside == 0 ? ", alone" : ", beside the kernel's pipeline (ts.staged.n72.s2.own, 2 in flight)"),
                 beside ? 1 : 0, pipe_code(4, 32, parts, true, wide_rows, false), parts == 0 ? Tier::core : Tier::sweep);
      }
    }
  pipe_add("g7.drain.w4.c32.whole.alone.sm8", true, true, 72, 2, kPipeDrain, true,
           "the whole drain, 4 warps, 32 columns a load, one SM in eight draining and the others idle: whether a lone SM's reductions run faster than "
           "every SM's all at once",
           0, pipe_code(4, 32, 0, false, false, true));
  omitted("g7.drain.beside_ts_fragment", 7, "\"side\": \"drain_fragment\"",
          "the drain beside the kernel's pipeline and the scale fragment needs tensor memory for the pipeline's 360 columns (two score tiles, a weight "
          "set, the accumulator and the read block), the fragment's 96 and the drained accumulator's 72: 528 of the 512 columns");
  //: THE TILE PAIR WHOLE (the intra's third request, case 7): the 4-stage pipeline of case 1 with case 3's scale warps (the Gram into a tile waits its FREE barrier, the value group waits the
  //: weights: a chain), two weight sets, serial and rotated at one Gram ahead and at two
  for (int ahead : {1, 2})
    for (int rot : {0, 1}) {
      v.push_back(diag_case(std::string("g7.whole.score.") + kScoreFormNames[rot] + ".sets2.a" + num(ahead), 7, Tier::core, whole_case, {rot + 1, 2, ahead, kWNone, 0, 0, 0, 0},
                            std::string("\"form\": \"tile_pair_whole\", \"stages\": 4, \"pass\": \"") + kScoreFormNames[rot] + "\", \"scale_warps\": 8, \"weight_sets\": 2, \"grams_ahead\": " + num(ahead) +
                                ", \"after_the_loads\": \"chain\", \"source\": \"own (a 512 KiB region of a warmed table a CTA)\"",
                            std::string("THE TILE PAIR WHOLE: `g7.pipe.ts.staged.n72.s4.own` (coefficients and values in rings of 4, a commit a level) with the score loop's scale warps on it (") +
                                kScoreFormNames[rot] + ", chain, two weight sets), Grams " + num(ahead) + " tile pair" + (ahead == 1 ? "" : "s") +
                                " ahead: the Gram into a tile waits its FREE barrier, the value group waits the stored weights; every wait series of the ring and of the loop",
                            0.8));
      isolate(true);
    }
  //: THE READ BLOCK THROUGH REGISTERS (case 4): alone and beside the 4-stage pipeline at each hint; the kernel's form (the drain warps holding the next block, 8 tile pairs a block) with the
  //: loads and stores and with the block already in place; the degraded form (1 and 9 slices brought again every tile pair)
  for (int beside : {0, 1})
    for (int hint : {0, 1, 2}) {
      v.push_back(diag_case(std::string("g7.rb.regs.") + (beside ? "beside_ts_s4" : "alone") + "." + kHintIds[hint], 7, Tier::core, whole_case,
                            {0, 1, 1, kWBeside, hint, beside ? 0 : 2, 0, 0},
                            std::string("\"form\": \"read_block_through_registers\", \"warps\": 4, \"slices_a_trip\": 4, \"hint\": \"") + kWholeHintNames[hint] + "\", \"beside\": " +
                                (beside ? "\"the 4-stage TS pipeline of g7.pipe.ts.staged.n72.s4.own\"" : "null"),
                            std::string("THE READ BLOCK THROUGH REGISTERS, four warps (a lane quarter each): a thread loads its token's line of a K32 slice's two 16-digit blocks (two 16-byte ld.global, ") +
                                kWholeHintNames[hint] + ") and stores them with one tcgen05.st.32x32b.x8 at the slice's columns, 4 slices a trip with the trip's loads issued before its stores, 16 slices a read block (64 KiB)" +
                                (beside ? ", beside the 4-stage pipeline: its cycles a tile pair against `g7.pipe.ts.staged.n72.s4.own`" : ", alone") + "; a TS Gram stepped from what it wrote is held against the host's sums",
                            0.8));
      isolate(true);
    }
  for (int place : {0, 1}) {
    v.push_back(diag_case(std::string("g7.rb.regs.kernel_form.") + (place ? "in_place" : "loaded"), 7, Tier::core, whole_case, {0, 1, 1, kWBlock, 0, place, 0, 8},
                          std::string("\"form\": \"read_block_drain_warps\", \"warps\": 4, \"tile_pairs_a_block\": 8, \"block\": \"") + (place ? "already in place" : "loaded by the drain warps") + "\", \"hint\": \"no hint\"",
                          std::string("THE KERNEL'S FORM: the four drain warps hold the next read block (32 loads a thread) in registers, their loads starting when the Gram of the current block's second to last tile pair "
                                      "has been issued and their stores (a trip's loads before its stores) when the last Gram has committed; the first Gram of the next block waits them, 8 tile pairs a block; reports the cycles from the "
                                      "last Gram commit to the next block's first Gram step") + (place ? " with the block already in place (no loads, no stores: the same waits and arrivals)" : ""),
                          0.8));
    isolate(true);
  }
  for (int slices : {1, 9}) {
    v.push_back(diag_case("g7.rb.regs.slices" + num(slices) + "_every_pair.beside_ts_s4", 7, Tier::core, whole_case, {0, 1, 1, kWSlice, 0, 0, slices, 0},
                          "\"form\": \"read_block_degraded\", \"warps\": 4, \"slices\": " + num(slices) + ", \"bytes\": " + num(slices * 4096) + ", \"hint\": \"no hint\"",
                          "THE DEGRADED FORM: " + num(slices) + " slice" + (slices == 1 ? "" : "s") + " (" + num(slices * 4) + " KiB) brought again through registers for every tile pair, the loads issued ahead and the stores after the Gram "
                          "before has committed, the Gram waiting them, beside the 4-stage pipeline: the pipeline's cycles a tile pair against `g7.pipe.ts.staged.n72.s4.own`",
                          0.8));
    isolate(true);
  }
  score_add_cases(v);
  for (int fill : {1, 0}) {
    v.push_back(diag_case(std::string("g7.bf16_gram.") + (fill ? "all255" : "mixed"), 7, Tier::optional, bf16_gram_case, {fill},
                          std::string("\"kind\": \"f16\", \"dtype\": \"bf16.f32\", \"m\": 128, \"n\": 64, \"k\": 16, \"steps\": 16, \"values\": \"") +
                              (fill ? "255" : "0 to 255") + "\"",
                          "bf16 operands holding integers, 16 K16 steps into one f32 accumulator: the Gram held bitwise", 0.2));
    isolate(true);
  }
  //: THE SHAPES OF tcgen05.cp (u8 data): each of the six shapes the assembler accepts copies a tagged source into an unwritten tensor memory, and the result says which lanes
  //: it wrote, from which source rows, and how many lanes hold one row
  for (int shape = 0; shape < kCpShapes; ++shape) {
    v.push_back(diag_case(std::string("g7.tcgen05_cp.shape.") + kCpShapeIds[shape], 7, Tier::core, cp_shape_case, {shape},
                          std::string("\"op\": \"tcgen05.cp.cta_group::1.") + kCpShapeNames[shape] + "\", \"data\": \"u8\"",
                          std::string("one tcgen05.cp.cta_group::1.") + kCpShapeNames[shape] + " of a tagged 4 KiB source (K-major, no swizzle, LBO 2,048, SBO 128) into the first 8 columns of an unwritten tensor memory: the lanes it wrote, the source row and half each holds, the lanes holding one row",
                          0.2));
    isolate(true);
  }
  // ---- group 8: an observer under load (four observer warps, traffic warps beside them on all four sub-cores); THE MATCHED
  // L1-BYPASS CELLS first (16-byte cp.async .cg and .ca, adjacent and scattered over one address set, both working sets, the
  // idle and arithmetic controls, the BFLY and LDS observers), then the 4-byte copy, LDG and REDG, then the other observers
  //: a case's pace: the paced cells' traffic at 0.025 warp instructions a cycle an SM (8 accesses a trip), below every unpaced
  //: scattered cell's (0.0277 to 0.0298 at T 4, 8 and 12 on 2026-12-17), so adjacent and scattered run at one rate; in its id as
  //: thousandths (`paced25`)
  constexpr int kPacedRate = 25000;
  const auto obs_params = [&](int obs, int traffic, int T, int spread, int l1, int collide, int mode) {
    return std::string("\"observer\": \"") + kObsNames[obs] + "\", \"traffic\": \"" + kTrafficNames[traffic] + "\", \"spread\": " +
           (traffic <= kArith ? std::string("null") : "\"" + std::string(kSpreadNames[spread]) + "\"") + ", \"working_set\": " +
           (traffic <= kArith ? std::string("null") : l1 ? "\"l1\"" : "\"l2\"") + ", \"collide\": " + (collide ? "true" : "false") +
           ", \"observer_warps\": 4, \"traffic_warps\": " + num(traffic == kIdle ? 0 : T) + ", \"traffic_sms\": \"" +
           (mode & kObsRemote ? "others" : "own") + "\", \"paced_rate\": " + (mode & kObsPaced ? "0.025" : "null");
  };
  const auto obs_add = [&](int obs, int traffic, int T, int spread, int l1, int collide, Tier tier, int mode = 0) {
    std::string id = std::string("g8.") + kObsNames[obs] + "." + kTrafficNames[traffic];
    if (traffic > kArith) id += std::string(".") + kSpreadNames[spread] + (l1 ? ".l1" : ".l2");
    if (collide) id += ".collide";
    if (mode & kObsRemote) id += ".remote";
    if (mode & kObsPaced) id += ".paced" + num(kPacedRate / 1000);
    id += ".t" + num(traffic == kIdle ? 0 : T);
    v.push_back(diag_case(id, 8, tier, obs_case, {obs, traffic, T, spread, l1, collide, mode, mode & kObsPaced ? kPacedRate : 0},
                          obs_params(obs, traffic, T, spread, l1, collide, mode),
                          std::string("4 observer warps' ") + kObsNames[obs] + " beside " +
                              (traffic == kIdle ? std::string("idle neighbours")
                                                : num(T) + " warps of " + kTrafficNames[traffic] +
                                                      (mode & kObsRemote ? " an SM on the other SMs alone" : "") +
                                                      (mode & kObsPaced ? ", paced to 0.025 warp instructions a cycle an SM" : "")),
                          0.3));
  };
  for (int obs : {kObsBfly, kObsLds}) {
    obs_add(obs, kIdle, 4, 0, 0, 0, Tier::core);
    obs_add(obs, kArith, 4, 0, 0, 0, Tier::core);
    for (int traffic : {kCopyCg16, kCopyCa16})
      for (int spread : {kAdjacent, kScattered})
        for (int l1 : {0, 1}) obs_add(obs, traffic, 4, spread, l1, 0, Tier::core);
    //: the copy engine's gather of the same elements, and the 16-byte copies from the other SMs alone
    for (int spread : {kAdjacent, kScattered}) obs_add(obs, kGather4, 4, spread, 0, 0, Tier::core);
    for (int traffic : {kCopyCg16, kCopyCa16})
      for (int spread : {kAdjacent, kScattered}) obs_add(obs, traffic, 4, spread, 0, 0, Tier::core, kObsRemote);
    //: THE MATCHED RATES: the paced arithmetic control, the paced 16-byte cells, the paced gather, the paced remote copies
    obs_add(obs, kArith, 4, 0, 0, 0, Tier::core, kObsPaced);
    for (int traffic : {kCopyCg16, kCopyCa16, kGather4})
      for (int spread : {kAdjacent, kScattered}) obs_add(obs, traffic, 4, spread, 0, 0, Tier::core, kObsPaced);
    for (int traffic : {kCopyCg16, kCopyCa16})
      for (int spread : {kAdjacent, kScattered}) obs_add(obs, traffic, 4, spread, 0, 0, Tier::core, kObsRemote | kObsPaced);
  }
  for (int obs : {kObsBfly, kObsLds})
    for (int T : {8, 12}) {
      obs_add(obs, kArith, T, 0, 0, 0, Tier::sweep);
      obs_add(obs, kArith, T, 0, 0, 0, Tier::sweep, kObsPaced);
      for (int traffic : {kCopyCg16, kCopyCa16})
        for (int spread : {kAdjacent, kScattered}) {
          for (int l1 : {0, 1}) obs_add(obs, traffic, T, spread, l1, 0, Tier::sweep);
          obs_add(obs, traffic, T, spread, 0, 0, Tier::sweep, kObsPaced);
        }
      if (T == 12)
        for (int traffic : {kCopyCg16, kCopyCa16})
          for (int spread : {kAdjacent, kScattered}) obs_add(obs, traffic, T, spread, 0, 0, Tier::sweep, kObsRemote);
    }
  for (int obs : {kObsBfly, kObsLds}) {
    for (int traffic : {kCopyCa4, kLdg4, kRedg})
      for (int spread : {kAdjacent, kScattered}) obs_add(obs, traffic, 4, spread, 0, 0, Tier::sweep);
    obs_add(obs, kLdg4, 4, kSame, 0, 0, Tier::sweep);
    obs_add(obs, kCopyCa16, 4, kSame, 0, 0, Tier::sweep);
    obs_add(obs, kRedg, 4, kAdjacent, 0, 1, Tier::sweep);
  }
  //: THE REDUCTIONS PACED AND IN THE DRAIN'S SHAPE (the carry's second request, part B3): `redg.f32x2` adjacent and scattered paced to 0.005, 0.01, 0.02 and 0.04 warp
  //: instructions a cycle an SM, the pace independent register arithmetic between reductions (never a sleep); ROWS8 (a warp instruction's 32 lanes eight groups of 4 adjacent
  //: lanes, each group one aligned 32-byte sector, the 8 groups on 8 lines 1,024 bytes apart) unpaced and at the four paces; and ROWS8 from 8 warps each at an eighth of the SM's
  //: rate, their reductions STAGGERED (warp w at phase w / 8 of its period) against all 8 in the same cycle, at 0.01 and 0.04
  const auto spin_add = [&](int obs, int spread, int rate_micro, int T, bool stagger, bool together) {
    const int rows8 = spread == kRows8;
    const int mode = rate_micro == 0 ? kObsRows8 : (kObsPaced | kObsSpin | (rows8 ? kObsRows8 : 0) | (stagger ? kObsStagger : 0));
    std::string id = std::string("g8.") + kObsNames[obs] + ".redg.f32x2." + kSpreadNames[spread] + ".l2";
    if (rate_micro) id += ".spin" + std::to_string(rate_micro / 1000) + "e-3";
    if (stagger) id += ".staggered";
    if (together) id += ".together";
    id += ".t" + num(T);
    const std::string rate = rate_micro ? std::to_string(rate_micro * 1e-6).substr(0, 5) : std::string("null");
    v.push_back(diag_case(id, 8, Tier::core, obs_case, {obs, kRedg, T, spread, 0, 0, mode, rate_micro},
                          std::string("\"observer\": \"") + kObsNames[obs] + "\", \"traffic\": \"redg.f32x2\", \"spread\": \"" + kSpreadNames[spread] +
                              "\", \"working_set\": \"l2\", \"collide\": false, \"observer_warps\": 4, \"traffic_warps\": " + num(T) + ", \"traffic_sms\": \"own\", \"paced_rate\": " + rate +
                              ", \"pace\": \"" + (rate_micro ? "arithmetic" : "none") + "\", \"phase\": \"" + (stagger ? "staggered" : "together") + "\"",
                          std::string("4 observer warps' ") + kObsNames[obs] + " beside " + num(T) + " warps of red.global.add.v2.f32 (" + kSpreadNames[spread] + "), " +
                              (rate_micro ? "paced to " + rate + " warp instructions a cycle an SM by independent register arithmetic" : std::string("unpaced")) +
                              (T == 8 && rate_micro ? std::string(stagger ? ", each warp's reductions staggered (warp w at phase w / 8 of its period)" : ", all 8 warps' reductions in the same cycle") : std::string()) +
                              ": the observer's cycles a step, the reductions' every word held",
                          0.5));
  };
  for (int obs : {kObsBfly, kObsLds}) {
    for (int spread : {kAdjacent, kScattered, kRows8})
      for (int rate : {5000, 10000, 20000, 40000}) spin_add(obs, spread, rate, 4, false, false);
    spin_add(obs, kRows8, 0, 4, false, false);
    for (int rate : {10000, 40000})
      for (bool stagger : {false, true}) spin_add(obs, kRows8, rate, 8, stagger, !stagger);
  }
  for (int obs : {kObsIdx0, kObsIdx8, kObsIdx24}) {
    obs_add(obs, kIdle, 4, 0, 0, 0, Tier::sweep);
    for (int T : {4, 8, 12}) {
      obs_add(obs, kArith, T, 0, 0, 0, Tier::sweep);
      for (int traffic : {kCopyCg16, kCopyCa16})
        for (int spread : {kAdjacent, kScattered}) obs_add(obs, traffic, T, spread, 0, 0, Tier::sweep);
    }
  }
  omitted("g8.s2r.tid", 8, "\"observer\": \"s2r.tid\"",
          "the S2R observer: the assembler reads %tid.x once before the loop and keeps it in a register (no S2R in the trip, "
          "held in the listing), so the compiled loop does not retain the instruction the case would time");
  omitted("g8.redg_lifetime", 8, "\"op\": \"red.global.add.v2.f32 x 8\", \"second_bank\": [\"early overwrite\", \"disjoint\"]",
          "the request's second priority, REDG's source lifetime: PTX names no physical register, so whether a second burst's "
          "sources reuse the first's is ptxas's choice, held by no check here yet (a case the assembler renamed away would be no "
          "early reuse)");
  // ---- group 9: the producer's request: the drain a row a lane (the loads alone, then the sweep alone and beside an M128 N256
  // chain), the supply from the L2 (tile-mode loads, then the step fed by them, A resident or both streamed), the output stores
  for (int warps : {4, 8})
    for (int n : {16, 32, 64})
      for (int batch : {2, 4}) {
        const std::string id = "g9.ld.32x32b.x" + num(n) + ".b" + num(batch) + ".w" + num(warps);
        const std::string params = "\"op\": \"tcgen05.ld.32x32b.x" + num(n) + "\", \"n\": " + num(n) + ", \"batch\": " + num(batch) +
                                   ", \"warps\": " + num(warps) + ", \"registers\": " + num(batch * n);
        if (n * batch > 128) {
          omitted(id, 9, params, "a batch of " + num(batch) + " loads of " + num(n) + " registers each holds " + num(n * batch) +
                                     " a thread in flight, past the most a thread's 255 registers leave beside the fold");
          continue;
        }
        v.push_back(diag_case(id, 9, Tier::core, pd_load_case, {kPd32x32b, n, batch, warps}, params,
                              "tcgen05.ld.32x32b.x" + num(n) + ", " + num(batch) + " a trip independent (one wait a trip, folded a trip "
                              "late), on " + num(warps) + " warps" + (warps == 8 ? " (two a lane quarter, disjoint column halves)" : " (one a lane quarter)"),
                              0.3));
      }
  omitted("g9.ld.32x32b.x128", 9, "\"op\": \"tcgen05.ld.32x32b.x128\", \"n\": 128, \"batch\": [2, 4]",
          "an x128 load is 128 registers a thread: two in flight need 256, past the 255 a thread holds (one at a time is no "
          "independent batch)");
  for (int ops : {1, 3})
    for (int n : {32, 16, 64})
      for (int warps : {4, 8})
        for (int mode : {kSweepAlone, kSweepBeside}) {
          if (warps == 8 && mode == kSweepBeside) continue;
          const std::string name = ops == 1 ? "max" : "three";
          if (ops == 3 && n == 64) {
            if (warps == 4 && mode == kSweepAlone)
              omitted("g9.sweep.three.n64", 9, "\"sweep\": \"FMNMX+FADD+FFMA\", \"n\": 64",
                      "the three-instruction sweep in chunks of x64: the assembler spills 64 words (512 bytes of stores) of its two "
                      "64-register buffers beside the three running values, so its time would be local memory's; x16 and x32 run, "
                      "and the max alone at x64");
            continue;
          }
          v.push_back(diag_case("g9.sweep." + name + ".n" + num(n) + ".w" + num(warps) + "." + kPdSweepModeNames[mode], 9,
                                warps == 4 ? Tier::core : Tier::sweep, pd_sweep_case, {n, ops, warps, mode},
                                "\"sweep\": \"" + std::string(ops == 1 ? "FMNMX" : "FMNMX+FADD+FFMA") + "\", \"n\": " + num(n) +
                                    ", \"warps\": " + num(warps) + ", \"tiles\": " + num(warps / 4) + ", \"beside\": " +
                                    (mode == kSweepBeside ? "\"m128n256k16 bf16 SS chain\"" : "null"),
                                num(warps) + " warps sweep " + (warps == 4 ? "a 128 x 256 f32 tile" : "two 128 x 256 f32 tiles") +
                                    " a row a lane in chunks of x" + num(n) + ", the next chunk's load in flight, " +
                                    (ops == 1 ? "one FMNMX a word" : "FMNMX, FADD and FFMA a word") +
                                    (mode == kSweepBeside ? ", beside an M128 N256 K16 bf16 SS chain into the other 256 columns" : ", alone"),
                                0.4));
        }
  v.push_back(diag_case("g9.sweep.chain_alone", 9, Tier::core, pd_sweep_case, {32, 1, 4, kMmaAlone},
                        "\"sweep\": null, \"beside\": \"m128n256k16 bf16 SS chain\", \"steps\": 32768",
                        "the M128 N256 K16 bf16 SS chain alone (warp 4, groups of 8 steps, the one before waited)", 0.4));
  for (int bytes : {16384, 32768, 65536, 131072}) {
    const int rows = bytes == 16384 || bytes == 65536 ? 128 : 256, row_bytes = bytes / rows;
    const std::string size = num(bytes / 1024) + "k";
    if (row_bytes == 512)
      omitted("g9.tile." + size + ".sw128", 9, "\"bytes\": " + num(bytes) + ", \"row_bytes\": 512, \"swizzle\": \"128B\", \"boxes\": 1",
              "one box of 512-byte rows at the 128B swizzle: a swizzled box's inner extent is at most its swizzle span (128 bytes), "
              "which the driver's tensor-map encoder refuses past; the same tile as four 128-byte boxes on one barrier is run "
              "(`g9.tile." + size + ".sw128x4.*`)");
    if (bytes == 131072)
      omitted("g9.tile.128k.s2", 9, "\"bytes\": 131072, \"stages\": 2",
              "two 128 KiB stages are 256 KiB of shared memory, past the 227 KiB a CTA holds");
    for (int sw : {0, 1})
      for (int stages : {2, 1})
        for (int own : {0, 1}) {
          if (bytes == 131072 && stages == 2) continue;
          const int boxes = sw && row_bytes == 512 ? 4 : 1;
          const std::string form = !sw ? "none" : boxes == 4 ? "sw128x4" : "sw128";
          v.push_back(diag_case("g9.tile." + size + "." + form + ".s" + num(stages) + (own ? ".own" : ".shared"), 9, Tier::core,
                                pd_tile_case, {bytes, rows, sw, stages, own, boxes},
                                "\"bytes\": " + num(bytes) + ", \"rows\": " + num(rows) + ", \"row_bytes\": " + num(row_bytes) +
                                    ", \"swizzle\": \"" + (sw ? "128B" : "none") + "\", \"boxes\": " + num(boxes) + ", \"stages\": " +
                                    num(stages) + ", \"table\": \"" + (own ? "32 MiB, a distinct tile a CTA" : "2 MiB, every CTA") +
                                    "\", \"source\": \"l2\"",
                                "tile-mode tensor-map loads of " + num(rows) + " bf16 rows of " + num(row_bytes) + " bytes" +
                                    (boxes == 4 ? " (four 128-byte boxes)" : "") + ", swizzle " + (sw ? "128B" : "none") + ", " +
                                    num(stages) + (stages == 1 ? " stage" : " stages") + ", from " +
                                    (own ? "a 32 MiB table, a distinct tile a CTA" : "a 2 MiB table every CTA reads"),
                                0.3));
        }
  }
  v.push_back(diag_case("g9.fed.resident.n256.d2", 9, Tier::core, pd_fed_case, {256, 2, 1, 0},
                        "\"m\": 128, \"n\": 256, \"k\": 16, \"dtype\": \"bf16.f32\", \"a\": \"resident 64 KiB (128 x 256)\", "
                        "\"b\": \"2 MiB table, every CTA\", \"stage\": \"K 64: 32 KiB\", \"depth\": 2, \"swizzle\": \"128B\"",
                        "M128 N256 K16 bf16 SS, A one resident 64 KiB tile, B streamed from a 2 MiB table in K-64 stages of 32 KiB, two in "
                        "flight, the full barrier waited before a stage's four steps",
                        0.5));
  isolate(true);
  for (int n : {256, 128})
    for (int depth : {2, 3, 4})
      for (int big : {0, 1}) {
        v.push_back(diag_case("g9.fed.stream.n" + num(n) + ".d" + num(depth) + (big ? ".hbm" : ".l2"), 9, Tier::core, pd_fed_case,
                              {n, depth, 0, big},
                              "\"m\": 128, \"n\": " + num(n) + ", \"k\": 16, \"dtype\": \"bf16.f32\", \"a\": \"512 MiB table, a "
                              "distinct tile a CTA\", \"b\": \"" + (big ? "512 MiB table, past the L2" : "16 MiB table, every CTA") +
                                  "\", \"k_a_tile\": 4096, \"stage\": \"K 64: " + num(16 + n / 8) + " KiB\", \"depth\": " + num(depth) +
                                  ", \"swizzle\": \"128B\"",
                              "M128 N" + num(n) + " K16 bf16 SS, A and B both streamed in K-64 stages (" + num(16 + n / 8) +
                                  " KiB a stage), ring depth " + num(depth) + ", K 4,096 a tile, tile after tile, B from " +
                                  (big ? "a 512 MiB table past the L2" : "a 16 MiB table every CTA reads"),
                              0.5));
        isolate(true);
      }
  for (int mode : {kStDirect, kStDirectFfma, kStLane, kStStaged})
    for (int warps : {4, 8}) {
      v.push_back(diag_case(std::string("g9.store.") + kPdStoreNames[mode] + ".w" + num(warps), 9, Tier::core, pd_store_case,
                            {mode, warps},
                            std::string("\"store\": \"") + kPdStoreNames[mode] + "\", \"warps\": " + num(warps) +
                                ", \"bytes_a_launch\": \"1 GiB over the card\"",
                            std::string("the output stores on ") + num(warps) + " warps: " +
                                (mode == kStDirect       ? "st.global.v4.u32, 16 a warp at 1 KiB strides, 512 contiguous bytes each"
                                 : mode == kStDirectFfma ? "the direct stores with 32 FFMA (4 chains) a store"
                                 : mode == kStLane       ? "8 st.global.v4.u32 a lane contiguous (128 bytes a lane), lanes 512 bytes apart"
                                                         : "st.shared.v4 into a 16 KiB block, fence.proxy.async, one cp.async.bulk of the block"),
                            0.5));
      isolate(mode == kStStaged);
    }
  // ---- the producer's follow-up: what binds the fed step (the port alone, the stage size), a weight stage used twice, the values'
  // store staged token-major
  const auto fed2_add = [&](const std::string& id, int form, int n, int depth, int kb, int h, int big, const std::string& words, int a32 = 0) {
    v.push_back(diag_case(id, 9, Tier::core, pd_fed2_case, {form, n, depth, kb, h, big, a32},
                          std::string("\"form\": \"") + kFedFormNames[form] + "\", \"m\": 128, \"n\": " + num(n) + ", \"k\": 16, \"depth\": " +
                              num(depth) + ", \"stage_k\": " + (form == kFedPort ? std::string("null") : num(kb)) + ", \"hidden\": " +
                              (h ? num(h) : std::string("null")) + ", \"b_source\": \"" + (big ? "hbm" : "l2") + "\"" +
                              (form == kFedResident || form == kFedTwoA || form == kFedPort ? std::string() : std::string(", \"a_source\": \"") + (a32 ? "l2, a warmed 32 MiB" : "hbm, 512 MiB") + "\"") +
                              (form == kFedPort ? ", \"tile_bytes\": " + num(kb * 1024) : std::string("")),
                          words, 0.6));
    isolate(true);
  };
  fed2_add("g9.fed.port.32k.s2", kFedPort, 256, 2, 32, 0, 0,
           "THE PORT ALONE: the static M128 N256 chain beside 32 KiB tile loads (two in flight) it does not read");
  fed2_add("g9.fed.port.64k.s2", kFedPort, 256, 2, 64, 0, 0,
           "THE PORT ALONE: the static M128 N256 chain beside 64 KiB tile loads (two in flight) it does not read");
  fed2_add("g9.fed.stream.n256.k128.d2.l2", kFedStream, 256, 2, 128, 0, 0, "the streamed step in K-128 stages (32 KiB of A, 64 KiB of B), depth 2");
  for (int depth : {4, 8})
    fed2_add("g9.fed.stream.n256.k32.d" + num(depth) + ".l2", kFedStream, 256, depth, 32, 0, 0,
             "the streamed step in K-32 stages (8 KiB of A, 16 KiB of B, swizzle 64B), depth " + num(depth));
  fed2_add("g9.fed.resident.n256.k128.d2", kFedResident, 256, 2, 128, 256, 0, "A resident (hidden 256), B in K-128 stages, depth 2");
  fed2_add("g9.fed.two_a.n256.d2", kFedTwoA, 256, 2, 64, 0, 0,
           "two resident A blocks, each K-64 B stage's four steps issued for both into two accumulators (512 columns)");
  //: THE REAL-WIDTH FORMS (the producer's third request): two token blocks a CTA both streamed (a stage two A tiles and one B tile, K-64 stages at depth 2 and 3, K-96 at depth 2
  //: where K-128's 256 KiB does not fit), A from a warmed 32 MiB table and the 512 MiB one, B from the 16 MiB table and the 512 MiB one
  for (int nn : {256, 192})
   for (int kb : {64, 96})
    for (int depth : (kb == 64 ? std::initializer_list<int>{2, 3} : std::initializer_list<int>{2}))
      for (int a32 : {1, 0})
        for (int big : {0, 1})
          fed2_add("g9.fed.two_a_stream.n" + num(nn) + ".k" + num(kb) + ".d" + num(depth) + (a32 ? ".a32m" : ".a512m") + (big ? ".b512m" : ".b16m"), kFedTwoAStream, nn, depth, kb, 0, big,
                   "M128 N" + num(nn) + " K16 SS, two token blocks both streamed: a stage is two A tiles (128 rows x K " + num(kb) + ") and one B tile (" + num(nn) + " rows), each stage's " + num(2 * kb / 16) +
                       " steps issued for both blocks into two accumulators (" + num(2 * nn) + " columns), depth " + num(depth) + ", K " + (kb == 96 ? "4,032" : "4,096") + " a tile; A " +
                       (a32 ? "from a warmed 32 MiB table" : "from the 512 MiB table") + ", B " + (big ? "from the 512 MiB table" : "from the 16 MiB table"),
                   a32);
  omitted("g9.fed.two_a_stream.n256.k128.d2", 9, "\"form\": \"two_a_stream\", \"n\": 256, \"stage_k\": 128, \"depth\": 2",
          "a K-128 stage is two A tiles of 32 KiB and a B tile of 64 KiB (128 KiB), two of them 256 KiB past a CTA's 227 KiB: the K-96 stage (48 + 48 KiB, `g9.fed.two_a_stream.n256.k96.d2.*`) is the request's fallback");
  //: ONE TOKEN BLOCK: the ring's depth (2, 3 and 4 K-64 stages) with A from the warmed 32 MiB table and B from the 16 MiB one, and the resident form's depth 3 and 4 (160 and 192 KiB)
  for (int depth : {2, 3, 4})
    fed2_add("g9.fed.stream.n256.k64.d" + num(depth) + ".a32m.b16m", kFedStream, 256, depth, 64, 0, 0,
             "M128 N256 K16 SS, A and B both streamed in K-64 stages (16 KiB and 32 KiB), depth " + num(depth) + ", K 4,096 a tile, A from a warmed 32 MiB table, B from the 16 MiB one", 1);
  for (int depth : {3, 4})
    fed2_add("g9.fed.resident.n256.k64.d" + num(depth), kFedResident, 256, depth, 64, 256, 0,
             "A resident (hidden 256, 64 KiB), B in K-64 stages of 32 KiB, depth " + num(depth) + " (" + num(64 + 32 * depth) + " KiB)");
  fed2_add("g9.fed.stream_a2.n256.d2.l2", kFedStreamA2, 256, 2, 64, 0, 0,
           "both streamed (hidden 4,096), each K-64 A stage used for two B stages (two column tiles, two accumulators), depth 2");
  omitted("g9.fed.stream_a2.n256.d3.l2", 9, "\"form\": \"stream_a2\", \"n\": 256, \"depth\": 3",
          "three stages of 16 KiB of A and two 32 KiB B stages each are 240 KiB, past the 227 KiB a CTA's shared memory holds");
  // ---- the producer's CTA-pair step: tcgen05.mma.cta_group::2 M256 N256 K16 SS, each CTA its own 128 rows of A and its half of B's columns
  for (int mode : {0, 1}) {
    v.push_back(diag_case(std::string("g9.pair.layout.") + (mode ? "full_b_in_cta0" : "own_half"), 9, Tier::core, pd_pair_layout_case, {mode},
                          std::string("\"form\": \"layout\", \"m\": 256, \"n\": 256, \"k\": 16, \"b_in_shared\": \"") +
                              (mode ? "a full B in CTA 0 alone, CTA 1's tile the sentinel" : "each CTA only its half, the other half a sentinel") + "\"",
                          std::string("one cta_group::2 M256 N256 K16 SS step, A a lane's tag, B tagged (1 + n % 32): ") +
                              (mode ? "CTA 0's shared memory holds a full B (256 rows), CTA 1's only the sentinel"
                                    : "each CTA's shared memory holds only its half (128 rows), the other half a sentinel") +
                              "; every cell of D held against the two readings (each CTA's own half from its own shared memory; the issuing "
                              "CTA's alone), which half each CTA's D proves it read written",
                          0.3));
    isolate(true);
  }
  for (int depth : {2, 3, 4})
    for (int bbig : {0, 1})
      for (int abig : {0, 1}) {
        v.push_back(diag_case("g9.pair.stream.d" + num(depth) + (bbig ? ".b512m" : ".b16m") + (abig ? ".a512m" : ".a32m"), 9, Tier::core,
                              pd_pair_case, {0, depth, bbig, abig, 0},
                              "\"form\": \"pair_stream\", \"m\": 256, \"n\": 256, \"k\": 16, \"depth\": " + num(depth) +
                                  ", \"stage_k\": 64, \"b_source\": \"" + (bbig ? "hbm, 512 MiB" : "l2, 16 MiB") + "\", \"a_source\": \"" +
                                  (abig ? "hbm, 512 MiB" : "l2, a warmed 32 MiB") + "\"",
                              "a CTA pair (cta_group::2 M256 N256 K16 SS, one thread of the even CTA issuing), each CTA loading its own A (K-64 stages of 16 "
                              "KiB) and its half of B's columns (16 KiB a stage: B fetched once a pair, no multicast) by tile-mode loads, depth " +
                                  num(depth) + ", K 4,096 a tile",
                              0.8));
        isolate(true);
      }
  for (int depth : {2, 3}) {
    v.push_back(diag_case("g9.pair.resident.d" + num(depth), 9, Tier::core, pd_pair_case, {1, depth, 0, 0, 0},
                          "\"form\": \"pair_resident\", \"m\": 256, \"n\": 256, \"k\": 16, \"depth\": " + num(depth) +
                              ", \"hidden\": 256, \"b_source\": \"l2, a warm 2 MiB table\"",
                          "the pair with each CTA's A resident (hidden 256, 64 KiB) and B's halves streamed in K-64 stages, depth " + num(depth), 0.8));
    isolate(true);
  }
  v.push_back(diag_case("g9.pair.stream.d4.beside_sweep", 9, Tier::core, pd_pair_case, {0, 4, 0, 0, 1},
                        "\"form\": \"pair_stream_beside_sweep\", \"depth\": 4, \"solver_warps\": 8, \"b_source\": \"l2, 16 MiB\", \"a_source\": \"l2, a warmed 32 MiB\"",
                        "the both-streamed pair (depth 4) beside 8 solver warps a CTA sweeping the other 256 columns (three instructions a logit, x32)", 0.8));
  isolate(true);
  v.push_back(diag_case("g9.pair.resident.d3.beside_sweep", 9, Tier::core, pd_pair_case, {1, 3, 0, 0, 1},
                        "\"form\": \"pair_resident_beside_sweep\", \"depth\": 3, \"solver_warps\": 8, \"hidden\": 256",
                        "the A-resident pair (depth 3) beside 8 solver warps a CTA sweeping the other 256 columns (three instructions a logit, x32)", 0.8));
  isolate(true);
  // ---- the TS fed step by tcgen05.cp (A by tile-mode load into shared memory, moved into tensor memory) and the supply by per-thread copies
  for (int depth : {2, 4}) {
    v.push_back(diag_case("g9.ts.cp.d" + num(depth) + ".a32m", 9, Tier::core, pd_ts_case, {depth, 0},
                          "\"form\": \"ts_fed\", \"m\": 128, \"n\": 256, \"k\": 16, \"depth\": " + num(depth) +
                              ", \"a_path\": \"tile-mode load, tcgen05.cp into the tensor-memory ring\", \"a_source\": \"l2, a warmed 32 MiB\"",
                          "the TS fed step, A by tile-mode load into shared memory then tcgen05.cp (one a K16 step) into the tensor-memory ring, B by tile-mode loads, depth " +
                              num(depth),
                          0.8));
    isolate(true);
  }
  //: A's SOURCE APART FROM A's PATH: the same step with A from the 512 MiB table
  v.push_back(diag_case("g9.ts.cp.d4.a512m", 9, Tier::core, pd_ts_case, {4, 1},
                        "\"form\": \"ts_fed\", \"m\": 128, \"n\": 256, \"k\": 16, \"depth\": 4, \"a_path\": \"tile-mode load, tcgen05.cp into the tensor-memory ring\", \"a_source\": \"hbm, 512 MiB\"",
                        "the TS fed step at depth 4, A by tile-mode load into shared memory then tcgen05.cp into the tensor-memory ring, A from the 512 MiB table (`g9.ts.cp.d4.a32m` is the warmed 32 MiB one)",
                        0.8));
  isolate(true);
  //: TWO ACCUMULATORS OF N224 (the producer's third request, A2): alternating by token tile (448 columns), A's ring of two K-64 stages in tensor memory (64 columns), A from the
  //: warmed 32 MiB table by a staging of two 16 KiB stages and tcgen05.cp, B (224 rows: 28 KiB a stage) in a shared ring of 4 and 6 stages
  for (int depth : {4, 6}) {
    v.push_back(diag_case("g9.ts.cp.two_n224.b" + num(depth) + ".a32m", 9, Tier::core, pd_ts2_case, {depth},
                          "\"form\": \"ts_fed_two_accumulators\", \"m\": 128, \"n\": 224, \"accumulators\": 2, \"k\": 16, \"b_depth\": " + num(depth) +
                              ", \"a_ring_stages\": 2, \"a_path\": \"tile-mode load into a 2-stage staging, tcgen05.cp into the tensor-memory ring\", \"a_source\": \"l2, a warmed 32 MiB\", \"b_stage_bytes\": 28672",
                          "the TS fed step with two N224 accumulators alternating by token tile (448 columns) and A's ring two K-64 stages deep in tensor memory (64 columns), A by tile-mode load and "
                          "tcgen05.cp, B in a shared ring of " + num(depth) + " stages (28 KiB each: 224 rows x 128 bytes), K 4,096 a tile, tile after tile",
                          0.8));
    isolate(true);
  }
  for (int depth : {2, 3, 4}) {
    v.push_back(diag_case("g9.cpa.w4.d" + num(depth), 9, Tier::core, pd_cpa_case, {0, 4, depth},
                          "\"form\": \"cp_async_stream\", \"m\": 128, \"n\": 256, \"k\": 16, \"depth\": " + num(depth) + ", \"supply_warps\": 4"
                              ", \"a_source\": \"l2, a warmed 32 MiB\", \"b_source\": \"l2, 16 MiB\"",
                          "the SS fed step, A and B both streamed by cp.async.cg (16 bytes a thread, the 128B swizzled layout, one mbarrier a stage), 4 supply warps, depth " +
                              num(depth),
                          0.8));
    isolate(true);
  }
  for (int depth : {2, 3}) {
    v.push_back(diag_case("g9.cpa.resident.d" + num(depth), 9, Tier::core, pd_cpa_case, {1, 4, depth},
                          "\"form\": \"cp_async_resident\", \"depth\": " + num(depth) + ", \"hidden\": 256, \"supply_warps\": 4",
                          "A resident (hidden 256) and only B by cp.async.cg (4 supply warps), depth " + num(depth), 0.8));
    isolate(true);
  }
  // ---- the producer's 16-wide row held in registers: an x16 load, the max, the special-function pair, 16 FFMA (or EX2) and one 16-byte store
  for (int warps : {8, 4})
    for (int ex2 : {0, 1})
      for (int chain : {0, 1}) {
        v.push_back(diag_case(std::string("g9.rows16.") + (ex2 ? "ex2" : "ffma") + (chain ? ".beside_chain" : ".alone") + (warps == 4 ? ".w4" : ""), 9, Tier::core, pd_rows_case,
                              {ex2, chain, warps},
                              std::string("\"op\": \"tcgen05.ld.32x32b.x16\", \"warps\": ") + num(warps) + ", \"rows_a_lane\": 16, \"per_word\": \"" + (ex2 ? "ex2.approx" : "ffma") +
                                  "\", \"chain\": " + (chain ? "true" : "false"),
                              num(warps) + " warps over a 128 x 256 f32 tile as sixteen 16-column rows a lane" + (warps == 4 ? " (one warp a lane quarter, 16 rows each)" : "") +
                                  ": an x16 load (the next row's in flight), the row's max (a fused FMNMX3 chain), rsqrt and rcp, 16 " + (ex2 ? "ex2.approx (the softmax row)" : "FFMA") +
                                  ", the bytes packed and one 16-byte st.global" + (chain ? ", beside the M128 N256 chain into the other 256 columns" : ", alone"),
                              0.5));
        isolate(true);
      }
  // ---- the producer's hand-off to registers: a finished accumulator group loaded whole into 8 solver warps' registers, W words a thread
  //: THE HAND-OFF at 8 warps (two a lane quarter) and at 4 (one a lane quarter), W words a thread as W / 16 x16 loads (W = 200: twelve x16 and one x8)
  for (int warps : {8, 4})
    for (int w : {96, 128, 160, 200}) {
      const std::string loads = w == 200 ? "twelve x16 loads and one x8" : num(w / 16) + " independent x16 loads";
      v.push_back(diag_case("g9.handoff.w" + num(w) + (warps == 4 ? ".w4" : ""), 9, Tier::core, pd_regload_case, {w, warps},
                            std::string("\"op\": \"tcgen05.ld.32x32b.x16\", \"warps\": ") + num(warps) + ", \"words_a_thread\": " + num(w) + ", \"loads_a_thread\": " +
                                (w == 200 ? "13" : num(w / 16)),
                            num(warps) + " solver warps (" + (warps == 8 ? "two" : "one") + " a lane quarter) each thread " + num(w) + " words of its token's rows by " + loads +
                                ", one wait, every word then used once (an FMNMX3 tree a row of 16 and a 16-byte store; the x8 tail's row an 8-byte store); the cycles "
                                "from the first load to the last word landed and whether the listing spills",
                            0.5));
      isolate(true);
    }
  v.push_back(diag_case("g9.store.token_staged.w4", 9, Tier::core, pd_store_token_case, {4},
                        "\"store\": \"token_staged\", \"warps\": 4, \"token_bytes\": 128, \"block_bytes\": 16384",
                        "the values' store: 128 tokens x 128 bytes staged token-major (8 st.shared.v4 a lane) into a 16 KiB block, one "
                        "bulk store, 4 warps",
                        0.5));
  isolate(true);
  for (int n : {16, 32, 64}) {
    v.push_back(diag_case("g9.ld.16x64b.x" + num(n) + ".b2.w4", 9, Tier::optional, pd_load_case, {kPd16x64b, n, 2, 4},
                          "\"op\": \"tcgen05.ld.16x64b.x" + num(n) + "\", \"n\": " + num(n) + ", \"batch\": 2, \"warps\": 4, \"registers\": " +
                              num(2 * n),
                          "tcgen05.ld.16x64b.x" + num(n) + " (a row split across a lane pair), 2 a trip independent, 4 warps, the 16 lanes "
                          "alternating halves of the quarter",
                          0.3));
    isolate(true);
  }
  for (int n : {16, 32}) {
    v.push_back(diag_case("g9.ld.16x128b.x" + num(n) + ".b2.w4", 9, Tier::optional, pd_load_case, {kPd16x128b, n, 2, 4},
                          "\"op\": \"tcgen05.ld.16x128b.x" + num(n) + "\", \"n\": " + num(n) + ", \"batch\": 2, \"warps\": 4, \"registers\": " +
                              num(4 * n),
                          "tcgen05.ld.16x128b.x" + num(n) + ", 2 a trip independent, 4 warps, the 16 lanes alternating halves of the quarter",
                          0.3));
    isolate(true);
  }
  omitted("g9.ld.16x128b.x64", 9, "\"op\": \"tcgen05.ld.16x128b.x64\", \"n\": 64, \"batch\": 2",
          "an x64 of 16x128b is 128 registers a thread: two in flight need 256, past the 255 a thread holds");
  //: THE WHOLE KERNEL'S TRAFFIC AT ONCE (the producer's third request, B): the one-block form with two N224 accumulators (A2's `g9.ts.cp.two_n224`, every tile into the first accumulator, B ring 4 and 6)
  //: beside 4 and 8 solver warps running `g9.sweep.three.n32` on the other accumulator and issuing `g9.store.direct` stores at 3,000 and 5,000 bytes a nanosecond over the card; the form alone, the
  //: solvers and stores alone, and all together
  for (int depth : {4, 6})
    for (int warps : {4, 8})
      for (int rate : {3000, 5000}) {
        v.push_back(diag_case("g9.traffic.b" + num(depth) + ".sw" + num(warps) + ".r" + num(rate), 9, Tier::core, pd_traffic_case, {depth, warps, rate},
                              "\"form\": \"ts_fed_two_accumulators\", \"b_depth\": " + num(depth) + ", \"solver_warps\": " + num(warps) + ", \"sweep\": \"three.n32\", \"store\": \"direct\", \"store_bytes_per_ns_card\": " + num(rate),
                              "the whole kernel's traffic at once: the one-block form (M128 N224 TS, A by tile-mode load and tcgen05.cp, B in a shared ring of " + num(depth) + ") beside " + num(warps) +
                                  " solver warps sweeping the other accumulator (three instructions a logit, x32) and issuing direct stores at " + num(rate) +
                                  " bytes a nanosecond over the card; the form alone, the solvers and stores alone and all together: each rate against its value alone",
                              1.5));
        isolate(true);
      }
  omitted("g9.second_wave.a_slab", 9, "\"item\": 9, \"form\": \"one A slab for a whole depth-4 head\"",
          "the producer's second wave waits on the first wave's results: item 9 is built only if item 7's hand-off holds without a spill, which only "
          "the first wave's run names");
  omitted("g9.fragment.whole", 9, "\"fragment\": \"128 x 256 drained, solved (softmax and entmax), digits and mask words stored\"",
          "the request's optional whole fragment, wanted only if items 1 to 6 leave the per-logit price uncertain: their card rows "
          "and cases decide it first");
  cx_add_cases(v);
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]).rfind("--", 0) == 0)
    return probes::diagnose(argc, argv, sm100a_cases(), "probes/sm100a.cu", 10, 0);
  return probes::run<kSm100a>(argc, argv, {"probes/sm100a.cu", 10, 0});
}
