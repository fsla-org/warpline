// probes/sm100a.cu -- THE SM_100A DESCRIPTOR (docs/specs/floor/floor.md#the-probes): how a card of compute capability 10.0 (the B200) measures
// each fact of warpline's facts list, by the primitives of `probes/common/` with their parameters, or why it cannot. The
// program (`probes/common/program.cuh`) refuses to compile where a fact is left unanswered, and writes the card's table:
//
//   sm100a.bin rates.json COMMIT
#include "common/program.cuh"

namespace {

using namespace probes;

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
    {"tensor", mma_rate(), tcgen05_rate(64, false), tcgen05_rate(128, false), tcgen05_rate(192, false),
     tcgen05_rate(256, false), tcgen05_rate(64, true), tcgen05_rate(128, true), tcgen05_rate(192, true),
     tcgen05_rate(256, true), tcgen05_pair_rate(128), tcgen05_pair_rate(256)},
    {"issue", issue_rate(Issue::mix), issue_rate(Issue::float_pipe)},
    // the rates' costs
    {"shared.port", shared_port(Port::ld_global_cg), shared_port(Port::cp_async_cg), shared_port(Port::cp_async_ca)},
    {"global.reduce", reduce_rate(Reduce::f32, Lines::own), reduce_rate(Reduce::f32, Lines::spread),
     reduce_rate(Reduce::v2_f32, Lines::own), reduce_rate(Reduce::v2_f32, Lines::spread)},
    // the measures: facts no floor prices yet
    {"hbm.scatter", scatter_reads(16), scatter_reads(32), scatter_reads(64)},
    // the returning atom's sweep stops at 60 in flight, the most sm_100a's assembler holds in registers (61 spills)
    {"l2.atomic", atomic_rate_to<2, 4, 8, 16, 32, kAtomReturnsMost100a>(Atomic::atom, 1), atomic_rate(Atomic::atom, 32),
     atomic_rate(Atomic::red, 1), atomic_rate(Atomic::red, 32)},
    {"issue.kind", issue_kinds(KindClass::integer_address), issue_kinds(KindClass::select_compare),
     issue_kinds(KindClass::shuffle), issue_kinds(KindClass::shared_load), issue_kinds(KindClass::shared_store),
     issue_kinds(KindClass::other)},
    {"issue.placed", placed_kinds()},
    {"issue.beside", beside_kinds()},
    {"branch.taken", taken_branches()},
    {"tmem.access", tmem_access(Tmem::store), tmem_access(Tmem::load)},
    {"bulk.rows", bulk_gather4(16), bulk_gather4(32), bulk_gather4(64), bulk_gather4(128), bulk_scatter4(16), bulk_scatter4(32),
     bulk_scatter4(64), bulk_scatter4(128)},
    {"handoff", handoffs()},
};

}  // namespace

int main(int argc, char** argv) { return probes::run<kSm100a>(argc, argv, {"probes/sm100a.cu", 10, 0}); }
