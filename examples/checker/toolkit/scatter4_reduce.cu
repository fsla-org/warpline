// examples/checker/toolkit/scatter4_reduce.cu -- A FACT OF THE PINNED TOOLKIT, not a rule's: the tensor-map bulk REDUCTION in the
// four-row scatter mode, `cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile::scatter4`, is accepted by ptxas (13.5,
// `sm_100a`) and compiled to the plain scatter STORE, `UTMASTG.2D.SCATTER4`, where a reduction (`UTMAREDG`) was asked: the
// rows are overwritten, not added to, with no message. `tests/checker/test_toolkit.py` states what the toolkit emits, so a
// toolkit that fixes or changes it turns the test red.
#include <cstdint>

__global__ void scatter4_reduce(const __grid_constant__ uint64_t tensor_map, int column, int r0, int r1, int r2, int r3) {
  extern __shared__ __align__(1024) unsigned char tile[];
  const uint32_t source = (uint32_t)__cvta_generic_to_shared(tile);
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile::scatter4.bulk_group [%0, {%1, %2, %3, %4, %5}], [%6];"
               :: "l"(&tensor_map), "r"(column), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(source) : "memory");
}
