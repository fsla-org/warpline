---
id: probes/diagnostics
spec: A card's diagnostics are cases of explicit identifiers, run at one locked SM clock with every sample kept and every check exact, written as a result of their own beside the card and never into it, in one session on the card's recording box.
applies-to:
  - "probes/common/diagnose.cuh"
  - "probes/common/diag_tensor.cuh"
  - "probes/common/diag_tmem.cuh"
  - "probes/common/diag_moves.cuh"
  - "probes/common/diag_supply.cuh"
  - "probes/common/diag_register.cuh"
  - "probes/common/diag_intra.cuh"
  - "probes/common/diag_observer.cuh"
  - "probes/common/diag_producer.cuh"
  - "probes/common/diag_pipe.cuh"
  - "probes/common/diag_score.cuh"
  - "probes/common/diag_whole.cuh"
  - "probes/common/diag_traffic.cuh"
  - "probes/common/diag_fed.cuh"
  - "probes/common/diag_pair.cuh"
  - "probes/common/diag_regsupply.cuh"
  - "probes/common/diag_rows16.cuh"
  - "probes/common/diag_regload.cuh"
  - "probes/common/cluster.cuh"
  - "probes/common/diag_cluster.cuh"
  - "probes/common/diag_cluster_cases.cuh"
  - "probes/common/diag_cluster_hand.cuh"
  - "probes/common/diag_cluster_obs.cuh"
  - "probes/common/diag_cluster_mix.cuh"
  - "probes/common/diag_cluster_red.cuh"
  - "probes/common/diag_cluster_roll.cuh"
  - "probes/common/diag_cluster_list.cuh"
  - "probes/sm100a.cu"
  - "probes/record/diagnose.py"
  - "bazel/private/recording.bzl"
---
## What

### A case

A DIAGNOSTIC is a measurement of a card that is no rate of the card: a schedule's cost, a mixed test, a transfer's layout, a
contention. Each is a CASE: an identifier unique in the program (`g1.m64.halves.n72.d8`), its group (1 to 10), its tier (`core`,
`sweep`, `optional`), its parameters as JSON (its identity in the result, unique within its group), what it measures, its expected
seconds, whether it is RUN (an item of the hand-off not implemented is listed `supported: false`, never run, its reason
`omitted: not implemented: ...`) and whether it is ISOLATED (a shape the PTX ISA allows whose acceptance by the hardware is
unproven: the runner gives it a process of its own, early in the correctness pass, so a rejected descriptor costs that case
alone). An architecture's descriptor lists its cases beside its facts (`probes/sm100a.cu`'s `sm100a_cases`), and the
program answers them (`probes/common/diagnose.cuh`):

    sm100a.bin --cases cases.json                              # the manifest; refused where two cases share an id or a dispatch
    sm100a.bin --diagnose OUT.jsonl COMMIT [--quick] CASE...   # the cases in order, a JSON line each, flushed as each ends

A case's line holds OBSERVATIONS alone: its identity, its checks' comparisons (`checks`: what each compared, how many, how
many differed), the waits that gave up (`waits_gave_up`) and whether its launches stopped at one (`stopped`), the clocks (the
card's NVML clock over its launches, each launch's counter clock, the lock) and its SERIES, each a unit and every sample: a
warm-up and 7 timed launches, a CTA an SM, the same for every case; an omitted case's line says why (`omitted`). The READER
judges each line: VALID where every check compared something and nothing differed, no wait gave up and its launches did not
stop; flagged with each check that did not hold, the waits that gave up, `throttled` where the card's own clock ran below 0.97
of the lock, `light load` where a launch's cycle counter read below 0.8 of the card's clock, and how the runner lost it. A launch's cycles are
its CTAs' mean span in nanoseconds times the card's clock (a lightly loaded SM's counter undercounts, [the
clocks](clocks.md#light-load)); a role's stamp is its counter's, scaled by its CTA's nanoseconds a count (the coexistence cases' warp ends are the global timer's, from the span's start: a CTA whose warp 0 runs no role reads its own counter short). Initialization and
validation are outside the timed span. A wait on an mbarrier is BOUNDED by the global timer and its give-up sticky (`dwait`, core.cuh's
`bounded`: 100 ms, then every wait that has waited 20 us gives up at once), and the timed launches stop at the first launch
after which a wait gave up: a hang ends in bounded time as its case's line (its flagged CTAs and the waits that gave up),
never a lost session. `--quick` is the correctness pass: each case once, its work cut short, its checks whole.

### The groups (sm_100a)

1. THE TENSOR STEP'S SHAPES (`diag_tensor.cuh`): `tcgen05.mma.cta_group::1.kind::f16`, bf16 with f32 D, K16, one thread of a CTA
   an SM issuing 16,384 steps in the two-group pipeline at 4, 8, 16 and 32 steps a commit group. M64 with A in tensor memory at
   N40, N64 and N72 placed FIXED (one A, one D: a chain), COLUMNS (D alternating between two column ranges of the low lane
   half: two chains on the same lanes) and HALVES (`16 << 16` added to both A's and D's addresses on alternate steps: two chains
   on complementary lanes); M128 FULL at the same width. Every shape run is legal by the PTX ISA (Table 48: kind::f16,
   cta_group::1, M64 and M128 take N 8 to 256 in steps of 8); M128 at N8, N40 and N72 (and the burst and the mix at N72), which
   CUTLASS's UMMA refuses (it asserts N a multiple of 16 at M128), are ISOLATED, and M128 8 columns wider (N48, N80) runs beside
   them as their neighbour (whether the step's cost moves with N, and the comparison's fallback). M128 TWO CHAINS (COLUMNS at
   M128: D0 [0, N) and D1 [128, 128 + N) alternating, every lane) at N40, N64 and N72, depths 8 and 32, beside Full: whether one
   chain's accumulate latency, not the pipe, binds Full at a narrow N. A's value is a lane's: 1 in
   each 32-lane quarter's low half and 2 in its high half, B is 1; a first untimed launch (TAGS) with A 1 + the lane and B
   1 + n % 32 at its row n (distinct across any 32 consecutive columns) is checked whole, so a permutation of lanes, any
   permutation of columns within 32, or B read at the wrong rows, is seen; then
   every word of D's 256 columns after the last timed launch: each active cell 16 x its chain's steps x A, every other the
   sentinel -1. THE ISSUER'S FLOOR: M64 N8 FIXED at every depth and HALVES at depths 8 and 32 (a step of 2 to 4 of the pipe's
   cycles, one chain and two), whose cycles a step are the single issuer's own: X is the least of the two, so X is the issue's
   and not one chain's accumulate latency. THE ISSUE: a thread's steps (thread 0, as the hand-off asks) are wrapped by the
   assembler each in a loop over the warp's active lanes (`ELECT`, `PLOP3`, `BRA.U.ANY`: six instructions a step from one warp);
   the WARP's (`g1.warp.*`, at depths 8, 16 and 32: warp 0 whole in the loop, its index and the tensor memory base made the
   warp's by a shuffle, one lane `elect.sync` chose once before the loop predicating each step and commit) compile to the steps
   back to back, no wrapper, and run to depth 32 so R's wrapper-free form shows whether it saturates. The floor (both), the
   placements and Full at N40, N64 and N72 run in both; M128's two chains at depths 8 and 32 in both. The producer's and the denominator's
   narrow M128 shapes (SS at N16 and N32, TS at N8, N16 and N32); short BURSTS (1, 2, 4, 8 steps and the empty commit, each
   committed and waited for, at M64 N72 and M128 N72, M128 N80 the neighbour: a burst's cycles, the issuer's counter beside); the
   disable-output-lane MASK at M64 N72 with 16, 32 and 64 rows enabled, D accumulating onto its sentinel (every disabled lane
   unchanged, the lanes reached written): the cycles a physical step and a useful row.
2. TENSOR MEMORY (`diag_tmem.cuh`): `.16x256b.x1` stores and loads (512 bytes an instruction, a quarter's low and high 16 lanes
   alternating), loads dependent (each address reads the sum so far) and an independent burst (a trip's loads into distinct
   registers, folded by the next trip after its one wait, so no add of a trip waits on its own loads and the assembler keeps
   the burst's loads together: `//probes:sm100a_check` holds that no loop reads a load in its own trip), and the `.32x32b.x8`
   independent burst as the control, on 4 and 16 warps, 4, 8 and 16 instructions a trip (the card's `tmem.access` loads are the
   dependent form: a latency's rate, these bursts the bandwidth). Every word is tagged with its place or
   its writer and read back through `.32x32b`, held to PTX Figure 189 as read here (thread t's words 0 and 1 at lane t / 4,
   columns 2 (t % 4) and + 1; words 2 and 3 eight lanes below), the layout observed written beside. THE OVERLAP: an M64 N72 TS
   issuer, four store warps and four load warps, from one start to one end, no role waiting on another; each role alone at a base
   work, its work then scaled so its time alone matches the issuer's (the calibration, in the case), then each alone and every
   combination: each combination's whole span and each role's end, over max(alone) and over sum(alone). The issuer is warp 0
   whole, one lane elected once (the warp's issue of group 1), so no per-step election issues from the sub-core the store, load
   and math warps 4, 8 and 12 share; the load warps' 8 a trip folded a trip late, as the burst's. THE DEPENDENT HAND-OFF:
   producers store A, the issuer steps once, consumers read D back, at 1 and 2 stages, with the mbarriers and tcgen05 fences it
   needs: a completed transaction's cycles.
3. THE UNSIGNED GRAM (`diag_tensor.cuh`): `kind::i8`, u8 x u8 -> s32, K32, SS at M64 and M128, N64 and N128 (A bytes 129 and 255,
   so a signed reading differs; 16,384 steps stay below 2^31), its eight-step sequence (256 digits) as a burst, and one all-255
   Gram whose every word is 16,646,400; TS at M128 N64 (optional). THE MIX: 8 i8 steps (M128 N64 SS) then 4 bf16 steps (M128 N72
   TS, intra's fused value and mass, isolated; N80 the neighbour) a commit group of 12, against blocks of 3 and 24 groups,
   against each kind alone, the counts and the commits equal. THE
   RELAY: an s32 fragment loaded, converted, scaled by a half, packed to bf16 pairs and stored back, 1 and 2 in flight.
4. HAND-OFFS, MOVES, ISSUE (`diag_moves.cuh`): two warps' round trip (warps 0/1 and 0/4) through shared memory and two
   mbarriers (a one-way hand-off is half of it, an estimate); `ldmatrix.m16n16.x1.trans.b8` and `ldmatrix.m8n8.x2.b16` over the
   same 256 labelled bytes, 8 a trip each from its own tile (8 tiles a warp, tile k's labels ^ k: no two loads of a trip at one
   address, which the assembler would merge; `//probes:sm100a_check` holds the loop to 8 `LDSM`), and `stmatrix.m8n8.x2.b16`,
   4 warps, every register of every tile held to its layout (the trans load's thread t,
   register i, byte j at the tile's row 4 (t % 4) + j, column t / 4 + 8 i: the PTX ISA's Figure 108, `.trans` reading the
   matrix column-major, four consecutive addresses at one column a register) and to a bijection, warp 0's observed layout
   written; PRMT, bf16x2 add/sub and multiply, the f32 pair to bf16x2 conversion and s32 to
   f32 (each with its conversion back, a labelled pair), EX2 (with its add), RCP and RSQRT, as one warp's dependent chain and 16
   warps' 8 chains, every chain back at its seed (the approximate ones within 1e-6 of their fixed point).
5. CONTENTION AND SUPPLY (`diag_supply.cuh`): four drain warps a CTA reducing into 1,024 rows of 64 f32 channels
   (`red.global.add.v2.f32`), every CTA the same rows from row 0 or from its own start, alone, with a denominator add a row, and
   beside an M128 N128 SS sequence: the cycles to issue and to perform a 128 useful bytes, the sums held after the kernel's
   boundary; THE BULK-ROW REDUCTION beside them (`g5.bulk_red.*`, Blake 2026-12-14), on the same row lists (the same rows,
   footprint, and in-phase and rotated starts), its rows' sums held in TENSOR MEMORY as the carry's are (the bulk reduction
   reduces from shared memory only), so each way is the WHOLE PATH, 4 rows a trip, a trip's fragment one
   `tcgen05.ld.32x32b.x8` used a trip late: tensor memory -> registers -> `red.global.add.v2.f32` (a row a warp instruction) or
   `red.global.add.v4.f32` (PTX: `.v4` `.f32` `.add`, sm_90 and later; a row pair); tensor memory -> registers -> `st.shared` ->
   `fence.proxy.async.shared::cta` -> `cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32` (the copy engine's
   NON-TENSOR bulk reduction, PTX's `.add.f32` to global from shared::cta under a bulk group: one instruction a 256-byte row
   from the warp's first lane, a bulk group a trip, the group before last waited read before its staging rows are written
   again; not the tensor form `cp.reduce.async.bulk.tensor`, whose scatter4 reduction is the assembler's trap); and its halves
   apart, the STAGING alone (tensor memory -> registers -> `st.shared` -> fence) and the BULK REDUCTION alone (from rows staged
   once). Each the cycles to issue and to perform a 128 useful bytes, a drain warp's cycles to issue a row, and the listing's
   instructions a row (the bulk reduction's issue is the assembler's ELECT loop around each instruction, its operands made
   uniform), every count it states held by the build (`sm_100a.declarations.json` bounds each mode's loop's instructions and
   the instructions it times in it exactly); channel c adds c + 1, the sums held after the kernel's boundary, the staged words of the last trip held. The
   new forms (the v4 reduction, the bulk reduction) are isolated; a warmed 16 MiB table of 128- and 64-byte rows gathered by irregular row lists into 64-row slots, two in flight, by
   `tile::gather4` and by `cp.async.cg` (the same destination layout), a consumer warp reading each slot; contiguous 8 and 16 KiB
   tiles of the 1 GiB table (HBM-sourced) by tile-mode TMA at 1 and 2 stages; the producer's overlap: an M128 N128 SS
   projection beside four warps of f32 multiply-adds, a five-step butterfly reduction over the warp carried into the next trip,
   and reciprocal and root steps (and a tensor-memory drain), calibrated as group 2's. A case's `source` says what serves it
   (`l2`, `hbm`); its cycles are L2 or HBM work counted in SM cycles at the lock.
6. THE REGISTER MMA CARRY (`diag_register.cuh`): a warp that expands a small dense tile, contracts it at once by warp MMAs
   (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) and updates a persistent f32 state in tensor memory or reduces its
   output from registers. THE WARP MMA (`g6.rmma.*`): 1, 4, 8 and 12 warps a CTA alone on its SM, one dependent chain, and nine
   independent N8 groups (M16 N72, 36 f32 a thread) sharing one A, each its own B, at one K16 step a group a trip (a fold) and
   two (a readout's K32), five groups (N40) and the f16 control (the card's `tensor` row's instruction) beside: warp MMAs a cycle
   an SM and a warp's cycles a MMA, every fragment its own word of global memory read once (no copy of one register into
   another), the loop its MMAs and its counter alone (the build holds its instructions exactly), every accumulator held. The
   assembler issues a K32 trip as the nine first steps, then the nine second ones (each group's two steps nine apart), the
   order a compiled readout gets; the chain is the dependent form. THE WIDE ROUND TRIP (`g6.tmem.*`): four warps, each its lane
   quarter's 8 stripes of 16 rows x 72 f32 (the two 16-lane halves in four 128-column slabs, disjoint, a rotation of 8 trips, one
   `tcgen05.wait::st` a rotation, after its last store and before any of its stripes is loaded again), moved by
   `tcgen05.ld.sync.aligned.16x256b.x8.b32` and the `.x1` at column + 64 and one `wait::ld`, stored by the matching `tcgen05.st`
   pair: the loads alone (every word folded), the stores alone, the round trip with every word + 1.0, and with a K16 x N72 bf16
   burst (nine MMAs whose C is the loaded words, the `.16x256b` layout being the m16n8 accumulator's: group g's registers 4 g
   to + 3); one live stripe (the loads alone: the next pair addressed by the sum of the last's words, masked by a runtime zero,
   since `wait::ld` is no instruction and nothing else keeps the next pair behind the last's readers) against the next stripe's
   load issued before the current one is consumed (the loads alone and the burst); and THE FIRST USE, a chain of pairs each
   addressed by the last's first use (a word of each load), so a trip is the pair's latency, its one wait and a first dependent
   use; N40 (`.x4` and `.x1` at + 32) beside. The `.x1` is issued first: the assembler keeps tensor-memory loads in order but
   places each as late as its first reader allows, so an `.x1` after the `.x8` issued only once a reader had the `.x8`'s first
   words; ahead of it, both loads are in flight before any reader (held in the listing). Every word of the 512 columns is held
   after the last launch (each stripe's update times its visits, every untouched column and lane its first word), a load's
   sums against the layout's words; cycles a trip of the four warps and bytes a cycle each way. THE COEXISTENCE (`g6.mix.*`):
   one CTA of 512 threads, FOLD warps 0-3 (the N72 round trip with a K16 A in registers, eight value octets of B by
   `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16`, the ninth B bf16 ones, a second K16 burst on the live accumulators where the
   schedule says) and READOUT warps 4-11 (strips of K32 x N72, two A fragments in registers, 18 octets by the same `ldmatrix`,
   each 256 contiguous bytes: no bank conflict, nine f32 groups), each role its own stream, no rendezvous inside the span: an
   epoch of the sparse reference is 32 fold round trips (8 a fold warp), 46 K16 bursts (14 second contributions) and 23 strips,
   the dense control 32 round trips of two bursts and 24 strips, ownership rotated each epoch, 512 epochs. The readout's
   epilogue LOCAL (its 36 words into the thread's totals) or RED (16 `red.global.add.v2.f32` a warp a strip and two mass
   `red.global.add.f32` from the first lane of each four-lane group, which the assembler branches around: its convergence
   region the case's cost; a `fence.acq_rel.gpu` before the readout's end), its rows a CTA's own or every CTA's one (SHARED).
   Each role alone and both together, the same kernel, registers, work and dependencies: the whole span, each role's last warp's
   end, and the whole over max(alone) and over sum(alone), every sample; tensor memory, the rows and masses, or the totals held
   after each. No case of the group claims anything of a kernel's latency.

7. THE INTRA'S REQUEST (`diag_intra.cuh`), every step warp-issued as `g1.warp.*` is (warp 0 whole in the loop, one lane
   `elect.sync` chose once; `//probes:sm100a_check` holds the steps back to back, no loop over the lanes): FOUR i8 ACCUMULATORS
   (`g7.u8.c4.*`, `kind::i8` M128 N32 and N64, SS and TS, steps alternating over four accumulators, 16 to 512 a commit group (past
   64 its chunks of 64);
   the card's `tensor` rows hold one and two: [the probes](../floor/floor.md#the-probes)); THE COMMIT GROUP (`g7.group.*`): WIDE, 16
   `kind::i8` steps M128 N64 SS (two levels of 256 digits, 8 steps into each of two accumulators) then 4 bf16 steps M128 N72 TS
   (K 64); WIDE32, 16 i8 steps M128 N32 then 2 bf16 steps M128 N136 TS; NARROW, 3 i8 steps M128 N64 SS (a step into each of
   three accumulators, its second K half a zero block) then 4 bf16 steps M128 N72 TS; every step its own tiles; 1 and 2 groups
   in flight, each group its own barrier; both kinds, the i8 steps alone and the bf16 steps alone at equal counts; the cycles a
   group and a step, and the issuer's own cycles a group (its counter from a group's first step to its commit); isolated where
   its bf16 steps run (M128 at N72 or N136, which CUTLASS refuses). THE SCORE-TO-WEIGHT FRAGMENT (`g7.fragment.*`): PER LEVEL
   (two `tcgen05.ld.32x32b.x8`, 16 `cvt.rn.f32.s32`, 8 f32 multiplies of the two levels, 16 by two scales, 4
   `cvt.rn.bf16x2.f32`, one `tcgen05.st.32x32b.x4`) and PAIRWISE (the loads, 8 `mul.wide.s32`, 8 `cvt.rn.f32.s64`, the same
   scales, packs and store), on 4, 8 and 16 warps (all four sub-cores), 1 and 2 fragments in flight, alone and beside WIDE (2 in
   flight) in the same kernel; cycles a fragment a warp and weights a cycle an SM; scores whose products are exact, every stored
   bf16 word held. THE DRAIN (`g7.drain.*`): an M128 x 72-column f32 accumulator to its CTA's own contiguous range (128 rows of
   256 bytes and the masses' 512-byte row), the whole path `tcgen05.ld` -> registers -> `st.shared` (lane = row, the rows
   contiguous) -> `fence.proxy.async.shared::cta` -> `cp.reduce.async.bulk ... .add.f32` of 256, 4,096 or 32,768 bytes an
   instruction and one of 512 (two staging buffers), against `red.global.add.v2.f32` and `.v4.f32` from the registers, the
   staging alone and the bulk reduction alone, each alone and beside WIDE; the cycles to issue and to perform a 128 useful
   bytes, the sums held after the kernel's boundary. THE STAGING COPIES (`g7.copy.*`): 1-D bulk copies (`cp.async.bulk`, an
   mbarrier) of 1, 2, 16, 32 and 64 KiB from a warmed 16 MiB table, two slots in flight, a consumer reading a word a slot, and
   16 copies of 1 KiB a slot (the issuing lane's own copies a cycle); 16 KiB copies each the B operands of 8 M128 N64 SS integer
   steps (the slot's barrier waited first, the steps' commit freeing it) against the steps alone; a tile-mode tensor-map copy of
   a 64-row x 128-byte box at a row stride of 512 bytes, swizzle 128B; THE READ BLOCK'S COPY (`g7.copy.read_block.16x2k`,
   isolated): a rank-4 tile-mode tensor map over u8 [tile][16 blocks][64 lines x 16 bytes], no swizzle, a box one block of two
   consecutive tiles (2 KiB: tile t's block, then tile t + 1's), 16 a level from the issuing lane, two levels in flight, every
   landed byte of the last two levels held against the table; bytes a cycle an SM and the issuing lane's cycles a copy.
   THE BF16 GRAM'S EXACTNESS (`g7.bf16_gram.*`, optional): `kind::f16`, bf16 operands holding the integers 0 to 255, 16 K16
   steps into one f32 accumulator, all 255 (every word 16,646,400) and a mixed pattern held bitwise to its integer sum.
   THE SECOND REQUEST (`diag_pipe.cuh` and `diag_score.cuh`, every case isolated): THE TILE PAIR'S PIPELINE (`g7.pipe.*`, nine cases), warp 0
   issuing, warp 1's first lane copying: a tile pair's STAGE (two 1-D bulk copies of its levels' 16 KiB coefficients behind one mbarrier, the
   tile-mode copy of its values, 64 rows x 128 bytes swizzle 128B, behind another; N136 two of them), its GRAM GROUP once the coefficients are
   in (16 `kind::i8` steps M128 N64 K32, 8 into each of two score tiles, A the read block's, EACH LEVEL'S 8 STEPS A COMMIT OF THEIR OWN on a
   barrier each: two commits a tile pair, the stage released by the value group's commit, which the request's "the second releases the stage"
   leaves ambiguous against its rule that a stage is reused after the last group that read it), its VALUE GROUP once the values are in (4 bf16
   steps M128 N72 or N136 TS, B the values and a ones tile), the Gram groups a tile pair ahead; the read block's A in shared memory (`ss`, held as
   the tensor-map copy lands it: a slice's K halves 2 KiB apart, a K-major no-swizzle descriptor of LBO 2,048 and SBO 128) or in tensor memory
   (`ts`, a lane a token, its slice's 32 K bytes in 8 columns in order); the cases: `ts.resident.n72` and `ss.resident.n72` (no copy, one stage
   written once: the controls), `ts.staged.n72.s2.own` (the kernel's form: 2 stages in flight, the copies from each CTA's own 512 KiB region of
   coefficients, bytes 1, with 128 KiB of values rows beside it, of a table of every SM's regions warmed by the warm-up launch), `ts.staged.n72.s3.own`,
   `ts.staged.n72.s2.shared` (every CTA the one region: L2 at its easiest), `ss.staged.n72.s2.own` (a level that did not fit),
   `ts.staged.n136.s2.own` (128 channels), `narrow.ts.staged.s2.own` (three 16-digit levels, a step and a commit a level, a step into each of three
   score tiles, the second K half zero, one 3 KiB copy of the three steps' digit halves, LBO 3,072) and `ts.staged.n72.s2.own.beside_fragment`
   (the scale fragment, per level, 8 warps, 2 in flight, on the other sub-cores); cycles a tile pair, the issuer's own and the copy lane's, the
   bytes copied and the operand bytes read a cycle; every score word (a level's digits of the read block, B 1), every accumulator and weight word and
   every landed byte of the read block and the last stage held. THE SHAPES OF `tcgen05.cp` (`g7.tcgen05_cp.shape.*`, u8 data, each isolated): the six shapes the assembler accepts
   (`128x256b`, `4x256b`, `128x128b`, `64x128b.warpx2::02_13`, `64x128b.warpx2::01_23`, `32x128b.warpx4`, SASS `UTCCP.T.S` with `.4dp256bit`, `.128dp128bit`, `.2x64dp128bit_lw02_lw13`,
   `.2x64dp128bit_lw01_lw23`, `.4x32dp128bit`) copy a tagged 4 KiB source (K-major, no swizzle, LBO 2,048, SBO 128) into an unwritten tensor memory: the lanes written, the source row
   and half each lane holds and the lanes holding one row (a multicast shape replicates), every readback word the sentinel or a tag of the source and the source held. THE ROUTE'S WORDS
   (`g7.route.tcgen05_cp.*`) are held lane by lane and slice by slice against the words the resident form's fill writes (`cp_wrong_by_lane`, `_by_slice`, `_by_word_of_slice`, the first
   wrong word, and for one CTA the wrong words told apart: never written, another lane's word and its lane shift, this lane's other column and its shift, neither). THE READ BLOCK'S WAY IN (`g7.route.*`): `tcgen05.cp.cta_group::1.128x256b` from the
   shared read block (the SS step's own layout), 16 slices, ALONE (warp 2's elected lane, one commit and wait a read block) and BESIDE the kernel's
   TS pipeline, issued by the pipeline's own issuing lane between a value group and the next Gram (every tile pair, `.every1`, and once every 32,
   `.every32`: the request does not say how often a read block starts), the tensor-memory columns zero before it, the cycles of its 16 issues summed
   (what the tensor core's queue holds the lane for), the pipeline's own cycles a tile pair reported (`cycles_per_tile_pair`, the issuer's own beside
   it) with `pipeline_without_the_route` naming the pipeline run without it; and the rank-4 tensor-map copy, 32 a term, 16 a level behind one
   barrier, two levels in flight, alone and beside the SS pipeline `ss.staged.n72.s2.own`; cycles a read block and an instruction and bytes a
   cycle; each route's CHECK a Gram stepped from what it wrote against a K-varying B, every word against the host's sums, so a tensor-memory
   layout other than the one the TS step reads, or a copy that lands bytes elsewhere, differs. THE DRAIN'S BINDING
   (`g7.drain.w<W>.c<C>.<part>.<where>`, `diag_pipe.cuh`'s drain roles): the M128 x 72 f32 accumulator (its own columns, a static `drain_value`
   tile after the pipeline's) drained by W = 4, 8 and 12 warps (one lane quarter a warp, the extra warps sharing a quarter's units of C columns) at
   C = 8, 16 and 32 columns a `tcgen05.ld.32x32b` (each unit's load issued before the reductions of the unit before it, the mass column one x8 load
   and one `red.global.add.f32`) into the CTA's own contiguous rows by `red.global.add.v4.f32`: the WHOLE, the LOADS ALONE (the registers folded)
   and the REDUCTIONS ALONE (from registers set once), alone and beside the kernel's TS staged N72 pipeline `ts.staged.n72.s2.own` (the loads-alone
   and reductions-alone forms beside it are sweeps, run after the core cases); the same beside the pipeline and the scale fragment is listed
   (`g7.drain.beside_ts_fragment`): the pipeline's 360 tensor-memory columns, the fragment's 96 and the accumulator's 72 are 528 of 512. THE
   ORDER (`g7.drain.row_first.n72|n136.<part>.<where>`, 4 warps, C 32): ROW FIRST, every load of a thread's row (64 channels and the 8 mass columns:
   72 fp32, or 128 channels: 136) issued, one wait (the accumulator released there), then its reductions, the cycles from the first load issued to
   the wait's return summed (`cycles_first_load_to_wait_return`); the 136-column accumulator runs alone, the pipeline's tensor memory holding no
   second 136 columns beside it; THE SMs DRAINING (`g7.drain.w4.c32.whole.alone.sm8`): one SM in eight draining and the others idle against every SM
   (the whole, 4 warps, C 32, alone); cycles to perform a 128 useful bytes an SM, a drain warp's cycles a row, the pass's cycles and the device's
   reduced bytes a nanosecond over the draining SMs; the sums held (each unit's passes by its warp, the last launch's: the rows are cleared before
   every launch, an idle SM's range stays zero). THE SCORE LOOP (`g7.score.{pair,level}.a{1,2}.{bare,fragment,chain}`, `diag_score.cuh`): case 1's
   `ts.resident.n72` pipeline with the scale warps' loads in the loop: eight scale warps, two a lane quarter, each its 32 lanes x 32 columns of a tile,
   one `tcgen05.ld.32x32b.x32` when a level's commit arrives on its barrier, waited, then its first lane arrives on the tile's FREE barrier (8
   arrivals), the issuer waiting a tile's FREE barrier before the first step of the next Gram into it (that step does not accumulate); COMMIT `pair`
   (one commit after both levels' 16 steps, both tiles loaded after it) or `level` (a commit after each level's 8, a tile loaded as soon as its
   level commits), the Grams 1 or 2 tile pairs ahead of the value groups (a ring of four weight barriers keeps a barrier's phases apart), AFTER the
   loads `bare` (the words summed), `fragment` (the per-level score-to-weight arithmetic of both tiles' words to its four `tcgen05.st.32x32b.x4` of
   the weights) or `chain` (and the value group waits those weights, a barrier the scale warps arrive on after the store); a level's digits all
   hold a_L(l) and B is 1, so a tile word is 256 a_L(l) and a weight a_0 a_1 / 2^(l % 4 + 1), the weight set written with those words before the
   span so a value group reads the same words before, during and after a store; cycles a tile pair, the issuer's cycles waiting on the FREE barriers,
   the cycles from a level's last step issued to a scale warp's wait on its commit returning, from a load's issue to its wait's return and, `chain`,
   from the weights' store to the value group's first step; every score word, the weight set, the accumulator and every scale thread's sum of its
   loaded words held.
   THE INTRA'S THIRD REQUEST: THE RING'S DEPTH (`g7.pipe.ts.staged.n72.s{4,5}.own`, `g7.pipe.narrow.ts.staged.s{4,8}.own`): the coefficients and the values separate rings of one depth (a stage's
   coefficients released at the commit of its tile pair's last Gram level, its values at the value group's, the Grams a tile pair ahead), the read block not in shared memory at 4 stages and more (A is in
   tensor memory); 6 stages (251,904 bytes) do not fit a CTA's 227 KiB and are listed; each staged case reports the issuer's cycles a tile pair waiting on a stage's coefficients and on its values and the
   copy lane's waiting on a released stage; `.coef_map` at 4 stages: a tile pair's two levels' coefficients as one tile-mode tensor-map copy of 32 KiB. A COPY'S LATENCY AND THE ENGINE'S SERVICE
   (`g7.copy.latency.*`, `g7.copy.service.*.n{1,2,4,8,16}`): `cp.async.bulk` of 2, 8, 16 and 32 KiB and the tile-mode copy of 8 KiB from the warmed table, the latency one copy at a time (issue to a
   waiting warp's return), the service with N copies in flight each on a slot of its own (cycles a copy, bytes a cycle an SM; counts whose slots pass 200 KiB listed), every slot's last copy held word
   for word (the tensor-map copy at its swizzled place).
   THE SCORE LOOP, EVERY LATENCY A SERIES (`g7.score.pass.{serial,rotated}.w{8,16}.a{1,2}.{fragment,chain.sets{1,2}}`, `score_pass`): the loop on the level commit with its per-launch
   series (the issuer's cycles a tile pair waiting a FREE barrier, a level's last step issued to a scale warp's wait on its commit returning, a load's issue to its wait's return, the arithmetic
   alone, `chain`: the weights' store to the value group's first step and the scale warps' cycles waiting a free weight set), `serial` (load, wait, arithmetic, store) or `rotated` (two register
   sets: a level's load issued into the set not in use as its commit arrives, the level before's arithmetic running from the other, the wait only where the words are first used; the sets alternate by
   tile pair), on 8 scale warps and, rotated, on 16 (four a lane quarter, 16 columns each), `chain` with one weight set and with two, Grams one tile pair ahead (rotated at 8 warps also two ahead); every
   score word, the weight set (each of two) and every scale thread's sum held. THE TILE PAIR WHOLE (`g7.whole.score.{serial,rotated}.sets2.a{1,2}`, `diag_whole.cuh`): the 4-stage pipeline of
   `g7.pipe.ts.staged.n72.s4.own` with the scale warps on it (the Gram into a tile waits its FREE barrier, the value group waits the stored weights, two weight sets), every wait series of the ring and
   of the loop. THE READ BLOCK THROUGH REGISTERS (`g7.rb.regs.*`, `diag_whole.cuh`): four warps, a lane quarter each, a thread loading its token's line of a K32 slice's two 16-digit blocks (two
   16-byte `ld.global`) and the warp storing them with one `tcgen05.st.32x32b.x8` at the slice's columns, 4 slices a trip with a trip's loads issued before its stores, 16 slices a read block (64
   KiB), `alone` and `beside_ts_s4` (beside the 4-stage pipeline) with no hint, `.cg` and `.ca`; THE KERNEL'S FORM (`kernel_form.{loaded,in_place}`: the drain warps hold the next block in registers, their loads starting
   at the second to last tile pair's Gram and their stores at the last Gram's commit, 8 tile pairs a block, the block loaded or already in place) reporting the cycles from the last Gram commit to the next
   block's first Gram step; THE DEGRADED FORM (`slices{1,9}_every_pair.beside_ts_s4`: 1 and 9 slices brought again every tile pair ahead of the steps that read them); a TS Gram stepped from what the
   route wrote is held against the host's sums by a K-varying B. THE CARD'S ROWS (the intra's case 8) are the card's, [the probes](../floor/floor.md#the-probes): `global.reduce` at `red.global.add.v4.f32`
   (`own`, `spread`), `shared.port` at `cp.async.bulk` and `cp.async.bulk.tensor.tile`, `tmem.access` at `tcgen05.cp` and `handoff` at the tile-mode tensor-map copy of 2 and 8 KiB boxes.

8. AN OBSERVER UNDER LOAD (`diag_observer.cuh`): one CTA an SM of 16 warps, OBSERVER warps 0 to 3 (one a sub-core) and TRAFFIC
   warps 4 to 3 + T (T 4, 8, 12, all four sub-cores), the rest resident; the observers run a fixed count of trips and raise the
   CTA's flag, the traffic runs until it reads it (its own shared load a trip; no observer trip loads a status word), and each
   role's start and end are stamped (the overlap: the traffic's last end after the observers'). OBSERVERS: a dependent
   `shfl.sync.bfly` chain, a conflict-free shared pointer chase, and the pair of `shfl.sync.idx` reading one ready factor into
   two registers with 0, 8 and 24 independent IMAD before its first use; each held to the same instructions under every traffic
   by the build. TRAFFIC, 8 independent accesses a warp a trip: idle and an arithmetic stream (FFMA) as controls; THE MATCHED
   L1-BYPASS CELLS, `cp.async.cg` and `cp.async.ca` of 16 bytes (the build holds the policy each emits: `LDGSTS.E.BYPASS.128`
   against `LDGSTS.E.128`), ADJACENT and SCATTERED over one address set (lane l at element 32 t + l or 32 l + t, the strides
   runtime values: one SASS), on two working sets (`l2`: 512 KiB an SM, beyond its L1, under the L2 across the card; `l1`: one
   16 KiB set a warp, reused), shared landings indexed by trip and lane, a commit group a trip waited the trip after; then the
   4-byte `cp.async.ca`, the 4-byte LDG and `red.global.add.v2.f32` at both spreads, a same-address read and colliding
   reductions; the L1 set and the SHFL.IDX pair at 8 and 12 traffic warps too. THE COPY ENGINE'S GATHER (`gather4.16`): the same
   16-byte elements in the same order by `cp.async.bulk.tensor.2d ... tile::gather4` (the table as rows of 16 bytes), eight
   four-row gathers an access from the traffic warp's first lane, a trip's 4 KiB on one mbarrier, two trips in flight (T 4:
   two 8 KiB trips a warp fit the slots). REMOTE (`.remote`): the 16-byte copies from other SMs alone, every fourth CTA the
   observers' and no traffic warp, the rest the traffic's (T warps an SM), ended by a global count of the observer CTAs. PACED
   (`.paced25`): the traffic's trips spaced by a pace (8 T / 0.025 cycles a warp, so 0.025 warp instructions a cycle an SM,
   below every unpaced scattered cell), the warp asleep for most of the wait; the pace recorded, each warp's smallest spacing
   held to it, its mean spacing a series; the paced arithmetic stream its control. The observer's cycles a dependent step (a
   pair), the traffic's instructions a cycle an SM that carries it and the overlap; every observer lane and its gap chain held
   to the host's warp (an idle control's checks: its observers' own, no traffic check where there is no traffic), every traffic
   lane to its loads of ones, its landed word or its FFMA chains.

   THE REDUCTIONS PACED BY ARITHMETIC AND IN THE DRAIN'S SHAPE (`g8.<observer>.redg.f32x2.*.spin*`, the carry's second request): `red.global.add.v2.f32` adjacent, scattered and
   ROWS8 (a warp instruction's 32 lanes eight groups of 4 adjacent lanes, each group one aligned 32-byte sector, the 8 groups on 8 lines 1,024 bytes apart) paced to 0.005,
   0.01, 0.02 and 0.04 warp instructions a cycle an SM, the pace independent register arithmetic between reductions with the counter read until the reduction's time (never a
   sleep; a warp's reductions no closer than 4 / rate cycles, each warp's smallest spacing held to it), ROWS8 unpaced, and ROWS8 from 8 warps each at an eighth of the SM's rate
   (0.01 and 0.04), STAGGERED (warp w's reductions at phase w / 8 of the period) or all together in the cycle; beside the SHFL.BFLY and LDS-chase observers, the table zeroed before
   every launch and every word of the last launch held (the count of its warp's accesses that reached its element). The `mma.m64n72k16.d32` and `cp.async.cg.16` observers beside
   ROWS8 are not built (the group-8 kernel hosts only the shuffle and shared-load observers).
9. THE PRODUCER'S REQUEST (`diag_producer.cuh`), one CTA an SM of 256 threads (255 registers a thread), every wait bounded. THE
   DRAIN A ROW A LANE (`g9.ld.*`): `tcgen05.ld.sync.aligned.32x32b.xN`, N 16, 32 and 64, independent (a trip's 2 or 4 loads into
   distinct registers, folded by the next trip after its one `wait::ld`, as group 2's burst), on 4 warps (one a lane quarter) and
   8 (two a quarter, on disjoint column halves): bytes a cycle an SM and cycles a warp instruction a warp, every thread's sum held
   to its row's place words; a batch past a thread's registers (x64 at 4, x128 at 2) listed. THE SWEEP (`g9.sweep.*`): 4 warps,
   each its quarter's 32 rows x 256 f32 logits in chunks of x16, x32 and x64, the next chunk's load issued before the current one
   is consumed (one wait a chunk; the assembler places each load about half a chunk later than the source, still ahead of its
   chunk), one `max.f32` a word into a running max (the assembler makes two maxes in a row one FMNMX3) or the max, a sum and a
   scaled sum (FADD, FFMA), each alone and beside an M128 N256 K16 bf16 SS chain into the other 256 columns (warp 4, one lane
   elected once, until the solvers end; the chain alone beside them, `g9.sweep.chain_alone`), and on 8 warps over two tiles: logits
   a cycle an SM, cycles a tile and the chain's steps a cycle, every row's max and sums and the chain's accumulator held; the
   three-instruction sweep at x64 listed (the assembler spills 64 words of its two buffers). THE SUPPLY FROM THE L2
   (`g9.tile.*`): tile-mode tensor-map loads of bf16 rows, 16 KiB (128 rows x 128 bytes), 32 KiB (256 x 128), 64 KiB (128 x 512)
   and 128 KiB (256 x 512), swizzle none and 128B (a 512-byte row at 128B as four 128-byte boxes on one barrier: a swizzled box's
   inner extent is at most its swizzle span, so the single box is listed), 1 and 2 stages (two of 128 KiB listed: past a CTA's
   shared memory), from a 2 MiB table every CTA reads and a 32 MiB table a distinct tile a CTA, both warmed by the warm-up launch;
   a consumer reads a word a lane a tile at its swizzled place: bytes a nanosecond every SM and cycles a ready tile. THE FED STEP
   (`g9.fed.*`, isolated: the 128B-swizzled UMMA descriptor is new to the probes): M128 N256 K16 bf16 SS, A one resident 64 KiB
   tile and B streamed from a 2 MiB table in K-64 stages of 32 KiB, two in flight, the full barrier waited before a stage's four
   steps and their commit freeing it; and AT A REAL HIDDEN WIDTH, A and B both streamed (16 KiB and N x 128 bytes a stage), ring
   depth 2, 3 and 4, K 4,096 a tile (256 steps), 8 tiles a CTA, A from a 512 MiB table (a distinct tile a CTA), B from a 16 MiB
   table every CTA reads or a 512 MiB one past the L2, at N256 and N128: steps a cycle an SM (the static row is the card's
   `tensor m128n256k16 bf16.f32`), cycles a step and the operands' bytes a nanosecond (beside `l2.shared`, `hbm.read` and the
   tile loads alone), every accumulator word of the last tile held (A(r, k) = a(r) u(k), B(r, k) = b(r) v(k), small integers, u
   and v varying between 16-byte chunks so a chunk read at another's place moves the product). THE OUTPUT STORES (`g9.store.*`)
   on 4 and 8 warps, 1 GiB a launch over the card, each CTA its own range of 16 KiB blocks: DIRECT (`st.global.v4.u32`, 16 a warp
   back to back at 1 KiB strides, 512 contiguous bytes each), DIRECT beside 4 FFMA chains (32 FFMA a store: the FFMA kept), LANE (8
   stores a lane contiguous, lanes 512 bytes apart) and STAGED (`st.shared.v4` into the warp's 16 KiB block, the proxy fence, one
   `cp.async.bulk.global.shared::cta.bulk_group` of it, its read waited before the block is staged again; isolated): bytes a
   nanosecond every SM and cycles a store instruction a warp, every stored word (its index xor the launch's salt) held after the
   kernel's boundary. Optional: `.16x64b.xN` (N 16, 32, 64) and `.16x128b.xN` (16, 32), 2 in flight on 4 warps, a warp's sum held
   to its loads' regions (isolated: new shapes). THE FOLLOW-UP (`diag_fed.cuh`, every case isolated): THE PORT ALONE
   (`g9.fed.port.*`: the static M128 N256 chain, A and B resident, beside 32 or 64 KiB tile loads into shared memory it does not
   read, two in flight, until it ends: its steps a cycle and the loads' bytes a cycle); THE STAGE SIZE (`g9.fed.stream.n256.k128.d2.l2`,
   `.k32.d4` and `.d8`: K-128 stages of two 128-byte boxes, K-32 of one 64-byte box at SWIZZLE_64B; the request's one stage-size case is the K-128
   one, the K-32 pair kept as built); `g9.fed.resident.n256.k128.d2` (A resident at hidden 256, B in K-128 stages, kept as built); A WEIGHT STAGE USED
   TWICE (`g9.fed.two_a.n256.d2`: two resident A blocks into two accumulators, N256; `g9.fed.stream_a2.n256.d2.l2`: each streamed K-64 A stage
   for two B column tiles, depth 2; depth 3 is listed: 240 KiB, past a CTA's shared memory); and THE VALUES' STORE (`g9.store.token_staged.w4`:
   128 tokens x 128 bytes staged token-major into a 16 KiB block, one bulk store). THE CTA PAIR'S STEP (`diag_pair.cuh`, every case isolated): the
   `tcgen05.mma.cta_group::2` M256 N256 K16 bf16 SS step, one thread of the even CTA issuing, each CTA its own 128 rows of A and ITS
   HALF OF B's columns (B fetched once a pair, no multicast). THE LAYOUT (`g9.pair.layout.own_half`, `.full_b_in_cta0`): one step, A a lane's tag, B tagged (1 + n % 32),
   each CTA's shared memory holding only its half (the other half a sentinel) or a full B in CTA 0 alone, every cell of D held
   against the two readings (each CTA's own half from its own shared memory; the issuing CTA's alone) and the result stating which
   reading each CTA's D proves for each column half: the step's descriptors are CTA-relative offsets (the instruction names no CTA),
   so the placement is the one the cases observe, never assumed. THE FED PAIR (`g9.pair.stream.d{2,3,4}.{b16m,b512m}.{a32m,a512m}`):
   both streamed in K-64 stages (A 16 KiB, B's half 16 KiB), B from the 16 MiB or the 512 MiB table, A from a warmed 32 MiB table or the
   512 MiB one, K 4,096 a tile; A resident (`g9.pair.resident.d{2,3}`, hidden 256); and `g9.pair.stream.d4.beside_sweep`,
   `g9.pair.resident.d3.beside_sweep` beside 8 solver warps a CTA sweeping the other 256 columns (the three-instruction sweep at x32):
   pair steps a cycle an SM in the card's unit (a pair's step counted over its two SMs, against `tensor m256n256k16`), bytes a
   nanosecond through the L2 and from HBM. Each CTA's own full barrier takes its loads and the odd CTA's relay arrives on the even
   CTA's peer barrier; the step's commit is multicast to both CTAs' empty barriers. THE TS FED STEP (`g9.ts.cp.d{2,4}.a32m`, `diag_regsupply.cuh`, kept
   as built: the request's first wave asks no TS step): A from tensor memory, loaded by the tile-mode copy into shared memory and moved by
   `tcgen05.cp.cta_group::1.128x256b` (one a K16 step, by the issuer) into a ring (32 columns a stage), from a warmed 32 MiB table; B by tile-mode
   loads from the 16 MiB table at the same depth. THE SS FED STEP BY `cp.async.cg` (`g9.cpa.w4.d{2,3,4}`, `g9.cpa.resident.d{2,3}`): A and B
   streamed by 16-byte per-thread copies into the 128B-swizzled layout by 4 supply warps, each thread committing its stage's copies as a `cp.async`
   group, waiting the group `depth - 1` old, fencing the async proxy and arriving on the stage's one barrier (a count of every supply thread); A
   resident, only B by `cp.async.cg`. A 16-WIDE ROW (`g9.rows16.{ffma,ex2}.{alone,beside_chain}` and `.w4`, `diag_rows16.cuh`): 8 warps (`.w4`: 4, one a lane quarter, 16 rows each) over a 128 x 256 f32 tile as
   sixteen 16-column rows a lane, a row one `tcgen05.ld.32x32b.x16` (the next row's load in flight), the max (a fused FMNMX3 chain), one
   `rsqrt.approx` and one `rcp.approx` of an exact 4, 16 FFMA (or 16 `ex2.approx`, the softmax row), the bytes packed and one 16-byte
   `st.global`; rows a cycle an SM and cycles a tile, alone and beside the M128 N256 chain; the packed bytes held (the EX2 form within
   one). THE HAND-OFF TO REGISTERS (`g9.handoff.w{96,128,160,200}` and `.w4`, `diag_regload.cuh`): a finished 128 x 512 f32 group of tensor memory loaded whole into
   8 solver warps' registers (two a lane quarter; `.w4`: 4 warps, one a lane quarter), a thread W words of its token's rows by W / 16 independent `tcgen05.ld.32x32b.x16` issued back to
   back, one wait, every word then used once (an FMNMX3 tree a row of 16 and one 16-byte store); the cycles from the first load issued to the last
   word landed, the cycles a hand-off and the loaded bytes a cycle, and the listing's registers and local bytes a thread (`spills`: a nonzero local
   size), every stored byte and every thread's checksum of its rows' maxes held; none of W = 96, 128, 160 and 200 spills in the listing (`//probes:sm100a_check` holds no local memory in any); W = 200 is twelve x16 loads and one x8 (its tail row an 8-byte store).
   Every accumulator word of the last tile, every sweep checksum and every stored word held.

   THE PRODUCER'S THIRD REQUEST: `g9.fed.two_a_stream.n{256,192}.k{64,96}.d*.a{32m,512m}.b{16m,512m}` (two token blocks a CTA both streamed: a stage two A tiles and one B tile, steps for both
   blocks into two accumulators, K-64 stages at depth 2 and 3 and K-96 (three 64-byte boxes) at depth 2 where K-128's 256 KiB does not fit, N 192 being the widest two-block group 8 warps take whole),
   `g9.fed.stream.n256.k64.d{2,3,4}.a32m.b16m`, `g9.fed.resident.n256.k64.d{3,4}` and `g9.ts.cp.d4.a512m` (A's source apart from its path).
   TWO N224 ACCUMULATORS (`g9.ts.cp.two_n224.b{4,6}.a32m`, `diag_regsupply.cuh`): the TS fed step with two accumulators alternating by token tile (448 columns), A by tile-mode load into a
   two-stage staging and `tcgen05.cp` into a ring of two K-64 stages in tensor memory (64 columns), B (224 rows, 28 KiB a stage) in a shared ring of 4 and 6 stages, A from the warmed 32 MiB table, K 4,096
   a tile; both accumulators' last tiles held word for word. THE WHOLE KERNEL'S TRAFFIC (`g9.traffic.b{4,6}.sw{4,8}.r{3000,5000}`, `diag_traffic.cuh`): the one-block form (M128 N224 TS, every tile into the
   first accumulator) beside 4 and 8 solver warps running `g9.sweep.three.n32` over the other accumulator's columns and issuing `g9.store.direct` stores at 3,000 and 5,000 bytes a nanosecond over the card
   (each warp's unit due at the span's start plus its index times the unit's period); three groups of launches in a case (the form alone, the solvers and stores alone, all together) so each rate is read
   against its value alone; the form's last tile, every solver thread's checksum of its row and every stored word held. These cases run once more UNLOCKED (`:b200_producer_unlocked`, `clock_mhz = 0`), each reporting the card's own SM clock.

10. THE CLUSTER EXCHANGE (`diag_cluster*.cuh`, the primitives `cluster.cuh`'s: `mapa`, `getctarank`, `st.shared::cluster`, `st.async`,
   `cp.async.bulk.shared::cluster.shared::cta`, the remote `mbarrier.arrive` and the cluster fences; the carry's request for the cluster
   that exchanges its image), CTAs of 16 warps in clusters of 2, 4, 8 and 16 (16 by `cudaFuncAttributeNonPortableClusterSizeAllowed`;
   where the runtime or the occupancy API refuses a cluster size the case's line is that refusal and its message, `refused`), as
   many whole clusters as the card places, every case isolated. THE PRIMITIVES (`g10.prim.*`): each store form of 512-byte slots into every
   peer, every landed word held, `getctarank(mapa(a, r)) = r` and `mapa(a + 8, r) - mapa(a, r) = 8` (the barrier arrays the kernels
   index by a trip) held. `fence.release.cluster` compiles to MEMBAR.ALL.GPU, a plain peer store to a generic ST. A WARP'S STORES INTO ITS
   PEERS' SHARED MEMORY ALONE (`g10.push.*`, `diag_cluster.cuh`): a CTA's landing area is two images of 73,728 bytes (the trip's parity), cut
   into C slots, one a sender; a trip is a piece of 73,728 / C bytes to each peer, every lane's `v4.b32` words (`cx_word`: two bf16 of 1, 2, 4
   or 8) set once in registers; the instruction's RUN (r16 to r512: r16 a 144-byte pitch, the others two runs apart, `pitch_bytes`, the
   request giving r16's alone), its DESTINATIONS (the runs divided among 1, 2 or 4 peers: r512 is one run and takes one) and its
   SCHEDULE (`ordered`: round r to the d ring positions after the sender, a receiver d senders at a time at d > 1; `converge`: round r every
   sender to the receivers r to r + d - 1; `spread`: each instruction's destinations the next peers in turn) come from a plan (`cx_plan`) the
   host holds a bijection of (every unit of every piece once, counted) and the kernel reads as one shared load and one add an instruction; the
   plain store signals by a `fence.release.cluster` and a remote arrive on the receiver's barrier of the trip (a barrier a trip), `st.async`
   by the receiver's `arrive.expect_tx` of the trip's bytes; a shape whose piece is not a whole number of the run's tiles (the cluster of 16's
   4,608 bytes at r32 to r128) is listed with that reason; the cases: every run, 1 destination, `ordered`, 4 warps, each store, each cluster;
   every destinations and schedule at r64 and r512, 4 warps, clusters 8 and 16; the warps axis (1 and 8) at r64 and r512, `ordered`,
   clusters 2, 8 and 16; the per-peer link (rank 0 to each of the 7 and 15 peers, r512, 4 warps, the others idle); each: bytes a cycle an SM sent
   and landed, a sending warp's cycles an instruction (the difference between the stores is the `st.async` over the plain store), cycles a trip
   (the launch's span over its trips), every landed word of both images held; `g10.piece.*` the latency of one 512-byte piece (half a round trip
   of 64 between ranks 0 and 1); `g10.hand.*` the hand-offs alone (a remote arrive's rate by 1 and 16 warps and its latency by peer, the fences' rate,
   the receiver's `arrive.expect_tx` and wait with the bytes landed and landing later). WHAT THE PUSH TAKES FROM ITS SENDER (`g10.obs.*`): group 8's
   observers (BFLY, the LDS chase, the three SHFL.IDX pairs) on warps 0 to 3 and the carry's three (a warp's 8 `cp.async.cg` 16-byte landings from the
   L2 a trip, the wait a trip later, the last trip's after the one before has landed (the trips write the same slots, which no order of groups settles); `tcgen05.st.16x256b` of a fragment; warp 0's 32-step groups M64 N72 K16, A in tensor memory), alone and beside
   case 1's push (clusters 16, 8, 2; r512 d1, r64 d2, r16 d1; each store) by 1 and 4 pushing warps from warp 4 (the observers' sub-cores shared, the
   observers' cycles a step by warp), UNPACED and PACED: a case first runs its push alone, unpaced, takes its own rate (the request's "case 1's
   rate for that form" is unmeasured until a run, and a case reads no other case's line) and paces the pushing warps, by a ticket and the SM's counter,
   to one instruction every P = 512 bytes over 0.25, 0.5, 0.75 and 1 of that rate (the unpaced rate of the same pushing warp count; each paced run reports its rate over the unpaced one); the observers' cycles a step alone and beside, the push's bytes a cycle
   alone and beside (up to the trip the push was at when the observers ended: `observers_ended_before_push`), a pushing warp's cycles an instruction;
   every observer lane, word and accumulator and every landed word held. WHAT ARRIVING STORES TAKE FROM THEIR RECEIVER (`g10.recv.*`): rank 0 of the
   cluster sends nothing and runs the LDS chase, the `cp.async.cg` landings, its own `st.shared.v4` of a piece (its eighth of an image) a trip, or warp
   0's steps with B a resident slab (the arrival never writes it) or the slab at slot 1 of the image of the trip (the steps begin once the first trip's bytes have landed, the rest landing while they run), alone, with
   its 7 (15) peers pushing to it at r512 and r64 (4 warps each, each store) and with one peer; the receiver's cycles a step, bytes a cycle, the bytes a cycle
   landed alone and beside; every landed word and accumulator word held. THE OTHER CARRIERS (`g10.bulk.*`): the staged piece pushed as
   `cp.async.bulk.shared::cluster.shared::cta` of 2,304, 4,608 and 9,216 bytes, one lane a warp issuing, completing on the receiver's barrier (the
   form the receiver can wait on) or the sender's own (where the sender learns of it and the receiver does not: the receiver's side is the cluster's
   barrier after), alone, beside the observers and into the receiver's activities; `g10.global.*`, no cluster, every SM: the image stored as 16 pieces of
   4,608 bytes (`cp.async.bulk.global.shared::cta`, or `st.global.v4.b32` from registers) into a region of every SM's image rewritten every trip,
   published by a release add, and a trip's 8 pieces of 9,216 bytes of the 8 next CTAs loaded by `cp.async.bulk.shared::cta.global`: bytes a cycle each way
   and the device's bytes a nanosecond (the region's lines leaving the L2 is the profiled pass's to show). THE ROLLING EXCHANGE (`g10.roll.*`,
   `diag_cluster_roll.cuh`): the carry's window on one SM and its cluster: 8 blocks of 64 lanes x 72 f32 columns (the M64 steps' low and high lane halves
   of the lane quarters), four capture warps each a block pair a step (nine `tcgen05.ld.32x32b.x8` of 72 columns, the lane a leaf, packed to bf16,
   nine 16-byte stores a leaf to the reader of its line: lane maps `g4`, `g2`, `g1`: 4, 2 and 1 K-neighbouring leaves of 4, 8 and 16 lines a 16-lane
   half), the fold (10 steps M64 N72 K16, A ones, +160, into each block once its load has completed), the read group (32 steps into two partial blocks, B
   the image's slabs MN-major, each slab's sender's barrier waited), IN PLACE (a sender stores into a reader only after the reader's read group of the trip
   before has committed: the reader's credit, a remote arrive) or in TWO IMAGES, the control a cluster of one (every store local), at clusters 16 (8
   clusters), 8 (16 clusters) and 4 and 2 (every whole cluster), 8 windows; the whole, capture alone, fold alone, read alone, one slow CTA (rank 0 at 20
   fold steps) and all at 20, then THE FOLD PHASE WITH AND WITHOUT THE PUSH (`fold_push`, capture and fold with the push's stores on and no read, and `fold_nopush`, the same with the
   captured rows converted and discarded, each also at 20 fold steps, a 4,096-token window's fold, the image unchanged): a trip's fold phase (the issue of its first fold step to
   the completion of its last fold commit, and the moment every sender's landing at the CTA was complete, a trip at a time) and the push's added time as their difference
   (`push_added_to_fold_phase_cycles`, `read_and_push_added_to_fold_phase_cycles`); a CTA that reads nothing waits every landing of every trip before its span ends (a `st.async` is
   complete for its sender at the receiver's barrier alone); a group whose image or fold words are wrong says where (by reader, sender, chunk, lane quarter and half, block, and the
   window the wrong words equal); cycles a trip (the launch's span over its trips), the bytes a cycle pushed, the fold's issue and the read's cycles a step, the
   issuer's cycles waiting on landings, a capture warp's cycles a block pair split into load, convert, store issue and blocked time; every image word of every
   reader against the state its senders captured, every fold block and every partial word its known sum. What the request leaves open and the case fixed:
   a credit is returned once a trip after the whole read group (not a slab group), a block pair's stores wait the credits of the readers they reach,
   and the capture's loads are the lane-a-leaf `32x32b` form. THE IMAGE'S LAYOUT (`g10.image.layout.mn_major`): one M64 N72 K16 step with B MN-major,
   A one-hot, every element tagged: the byte each element was read from against the design's (256 per 8 channels, 16 per leaf), the elements that differ
   listed (the first result of the request). THE GRID (`g10.grid.*`): clusters of 8 x 1 x 1 (16 and 18 clusters), 16 x 1 x 1 and 4 x 4 x 1 with the opt-in (8
   and 9) and 16 x 1 x 1 without it, CTAs of 16 warps and 160 KiB: whether it launches (the message where not), whether every CTA was resident at once (each
   counts itself into a global word and waits for the rest, bounded), `cudaOccupancyMaxPotentialClusterSize` without and with the opt-in,
   `cudaOccupancyMaxActiveClusters`, and the `%smid` of the first CTAs. HOW MANY CLUSTERS FIT (`g10.occupancy.c{2,4,8,16}`): the carry's CTA (16 warps, 160 KiB, all 512 columns of tensor memory allocated) at each cluster size,
   the occupancy API's answer and the CTAs resident at once in a grid of that many clusters plus one (each spins 100 ms of the global timer and records the count of CTAs
   started when it ended: the earliest finisher saw the first wave), no timed launch. THE PUSH IN PAIRS (`g10.push.c{2,4,8,16}.async.pair.d1.ordered.w{4,8}`): the design's lane map, a warp's 32
   lanes two halves of 16, lane i of each half two neighbouring leaves, so an instruction writes 16 aligned 32-byte sectors, each on a line of its own at a pitch of 288 bytes (the
   request's 2,336 bytes does not divide a cluster's piece; any pitch past a 128-byte line is the same case), beside `r16`, `r32` and `r512` at the same clusters and warps (`r32` at a
   cluster of 16 does not tile and is listed with its reason) and beside the SHFL.BFLY and LDS-chase observers (`g10.obs.*.c{16,8,4,2}.pair.d1.async`). THE ROLLING EXCHANGE AT A
   4,096-TOKEN WINDOW (`g10.roll.w4096.g{4,2,1}.c{8,16}.in_place.async`): the fold at 10 and at 20 steps a block (twice the fold steps; the image unchanged; the kernel's fold has no value gather,
   so none is doubled), the whole and the fold with and without the push; and A CLUSTER LAUNCH THAT EXCHANGES NOTHING (`g10.roll.launch.g1.{no_cluster,c8,c16}.in_place`): the control (every store local)
   as 128 CTAs of no cluster and in the clusters of 8 and 16 the card places, cycles a trip of each. THE ROWS8 REDUCTIONS BESIDE THE MMA AND CP.ASYNC OBSERVERS (`g10.red.rows8.{unpaced,paced0p01}.obs.{mma.m64n72k16.d32,cp.async.cg.16}.c8`,
   `diag_cluster_red.cuh`): the push kernel hosts the `mma.m64n72k16.d32` and `cp.async.cg.16` observers, so the rows8 `red.global.add.v2.f32` role (4 warps, the 8 lane groups' sectors 1,024 bytes apart, a window
   of 16 sets of 8 KiB a warp) runs there, nothing pushed, the observer alone and beside the reductions, unpaced and at 0.01 warp instructions a cycle an SM by independent register arithmetic, every word of the
   windows and a paced warp's least spacing held. THE PUSH AND THE REDUCTIONS TOGETHER (`g10.red.b4.obs.{shfl.bfly,lds.chase}.c8`): on one SM of a cluster of 8 the push in pairs (4 warps, ordered, `st.async`) at 0.75
   of its unpaced rate and the 4 rows8 warps at 0.01 together with the observers on the rest, against each traffic alone and the observers alone. TWO PENDING GRIDS (`g10.pdl.two_grids.c8`): 32 clusters of 8
   (each CTA a 200 microsecond spin of the global timer) and, on the same stream with programmatic dependent launch (the long CTAs releasing it at their entry), 4,096 short CTAs (20 microseconds, no cluster), each
   CTA's start and end on the device timer: the start of each cluster, the SMs the short CTAs held at each cluster's start and the time each later wave's cluster waited past the end of the cluster whose SMs it took. TENSOR STEPS AND REDUCTIONS AT PARTIAL RATES (`g10.mix.*`): warp 0's M64 N72 K16
   steps (A in tensor memory, B a slab) in groups of 32 at 30%, 50% and 100% of their own rate (a group every 1 / f of the flat-out group's cycles) beside
   warps 4 to 7 reducing from tensor memory, `red.global.add.v2.f32` of 256-byte rows and a `red.global.add.f32` mass a row, 32, 64, 128 or 256 rows a
   12,000-cycle period or flat out, each row added by 4 or 32 CTAs, for 8 periods: alone, together, and with the push (r64, 4 warps, clusters 8 and 16, each
   store); cycles a step, cycles to issue and to perform a 128 useful bytes; every accumulator word, every channel's and the mass's sums held exactly.

### What is omitted

The hand-off's items not implemented, each a line of the manifest and of the result (`omitted`): the matrix moves against a
known single-step skew (`g4.move.skew`, "if time permits"), and the optional mixed issue, a PRMT/LOP3 plus packed bf16 sequence
and a shuffle and f32 reduction plus reciprocal sequence at one against two warps a scheduler (`g4.mixed_issue.*`). Of the
intra's request: four i8 accumulators at N128 (`g7.u8.c4.m128.n128.*`: four N128 s32 accumulators fill tensor memory's 512
columns, and a TS step's A needs 8 more; the card's rows hold N128 at one and two) 
and the `tcgen05.cp` decompression forms (`.b8x16.b6x16_p32`, `.b4x16_p64`: the assembler accepts them, the probes' data is u8). Of the observer's: the S2R
observer (`g8.s2r.tid`: the assembler reads `%tid.x` once before the loop, so no S2R is in the trip), the counters of the four
REDG's source lifetime (`g8.redg_lifetime`: PTX names no physical register, so a second burst's reuse of the first's sources is
the assembler's choice, held by no check here). Of the producer's: the batches past a thread's registers (`g9.ld.32x32b.x64.b4.*`,
`g9.ld.32x32b.x128`, `g9.ld.16x128b.x64`), the three-instruction sweep at x64 (`g9.sweep.three.n64`: the assembler spills), the
single 512-byte box at 128B and two 128 KiB stages (`g9.tile.64k.sw128`, `g9.tile.128k.sw128`, `g9.tile.128k.s2`), the optional
whole fragment (`g9.fragment.whole`: wanted only if the rest leave the per-logit price uncertain), the stream with a stage of A used
twice at depth 3 (`g9.fed.stream_a2.n256.d3.l2`: 240 KiB, past a CTA's shared memory). THE PRODUCER'S ITEM 9, one A slab for a whole depth-4 head (`g9.second_wave.a_slab`), is listed: it is built only if the hand-off holds without a spill, which only the hand-off's run names; the
beside-sweep forms of the pair, `g9.pair.*.beside_sweep`, and `g9.traffic.*` are the traffic cases that exist. The intra's drain beside the pipeline and the scale fragment (`g7.drain.beside_ts_fragment`) does not fit tensor memory. The counters the requests ask (group 8's tag requests, wavefronts, sectors and samples; group 9's
DRAM bytes during the stores) are the profiled pass's ([below](#the-profiled-pass)). The request's card rows (its items 1, 2 and 4) are the card's
`issue.kind` and `issue.placed` measures ([the probes](../floor/floor.md#the-probes)), not cases; `HADD2` and `HMUL2` alone are no
measure: the assembler compiles every second `add.f16x2` and `mul.f16x2` to HFMA2 in every form tried.

### The profiled pass

THE COUNTERS ARE A SESSION OF THEIR OWN, never beside the timed runs (the profiler replays a launch once a pass of its metrics and
perturbs its timing): `//probes/record:b200_profile` (`probe_profile`, `bazel/private/recording.bzl`) names a set of the cases (its
`cases`, beside the target), and the runner's PROFILED PASS (`diagnose.py --phase profile`) runs each in a run of the run layer of
its own ([the run layer](../../guides/run-layer.md#the-runner)): `warpline run --profile SPEC -o DIR/<case> -- <probe> --diagnose
DIR/<case>/case.jsonl COMMIT --profiled CASE`, the probe's `--profiled` the case's warm-up and then one launch inside the profiler's
region (`cudaProfilerStart`, `cudaProfilerStop`), its checks whole; the profiler the pinned one (`@nsight_compute`, the run's
`CUDA_HOME`), its specs the target's (`profile`: `SourceCounters`, `SchedulerStats` and `WarpStateStats`, the box's lock kept,
`clock-control=none`, and the caches as the warm-up left them, `cache-control=none`; the launch's L2 sectors from L1TEX by
operation and their hit rate, L1's hit rate, DRAM bytes read and written, shared wavefronts, the scheduler's active, eligible and
issued warps and its cycles with none eligible). A run that fails costs its case alone (its state's `how`), and none starts after
one that did not start or could not be reaped, as the other phases' processes; the summary is `diagnostics.json` (phase `profile`),
and the sample carries every run's directory. `--read-profile DIR` reads it (`read_profile`, warpline's readers of the exports):
each case's line judged, its launch's and its scheduler's counters, its stall samples by reason, each TRAFFIC PC's row (a global
access, an asynchronous, bulk or tensor copy, a reduction: executed warp instructions, lanes, L1 tag requests and their count a warp
instruction, shared and excess wavefronts, the theoretical L2 sectors of its global accesses, their ideal and excess) and the
observers' samples by reason; nothing judged but the line. The set: the observer's four matched cells (both observers), its idle and
arithmetic controls, the gather, the other SMs' copies and the paced cells, the 4-byte copy, load and reduction; the producer's direct,
lane and token-major stores (the DRAM bytes read during the stores) and the fed steps the port decides; the intra's SS and TS
pipeline. The router places it on a box that grants the profiler's counters (`gpu_counters`). `//probes/record:test_diagnose`
rehearses the pass on a stand-in run layer and its reader on a saved export of the pinned profiler's form
(`probes/record/fixtures/profiled`), and holds every case it names to the manifest.

### The session

THE RUNNER (`probes/record/diagnose.py`) runs a card's cases on the card at one locked SM clock, as a device action
(`probe_diagnostics`, `bazel/private/recording.bzl`): the PASS (`--phase check`: every case `--quick`, the isolated cases first,
each a process of its own, `check-isolated.jsonl`, then the rest group by group, `check-g<g>.jsonl`), then the RUN (`--phase
full`: the core cases of every group, then the sweeps, then the optional ones, one process a tier and group, an isolated case
a process of its own, `<tier>-g<g>.jsonl`). A probe process's standard input is empty and its output goes to a file of the
runner's, read at an offset of its own (`child_output.py`), never the action's own streams. A process that dies or passes
its timeout costs only the case it was running: its line says how (`how`: `crashed`, `timed out`), and the cases after it
run in a new process; a process that has not begun its first case (its `case` line) 120 seconds after it started has not
reached the card (one an earlier process wedged), and a process killed at its timeout and still alive 30 seconds later (a
CUDA process the driver holds: the card wedged) is left: either way no process is started after it, its case written `not
started` or `unkillable` and every case left `skipped`; a process that fails after its last case's line is named in the
summary (`process_failures`); a case the pass lost (its line's `how`) is not run again, its line saying so; past the
runner's deadline (the action's timeout less 300 seconds) the cases left are written `skipped`. Nothing is dropped and
nothing judged: `diagnostics.json` sums up what the run did (each case's file and how it was lost where it was, the cases no
line names, the failed processes), and the runner exits 0 with it (no manifest: a summary that says so). A session of some groups alone takes
`--groups G...` (the pass and the run of those groups' cases; its summary names them). `--read DIR...`
judges and prints, the directories in any order, a case's full-run line over its pass line but never a lost line (`how`,
no series) over an observation (the pass's kept, the full run's loss named beside it):
group 1's cycles a step by width and depth, a
thread's issue and the warp's, with R = 2 c(halves) / c(full) at the same N and its spread, M128's two chains and Full 8
columns wider beside, the issuer's floor X at the depth (the least of its one- and two-chain N8 cases) and its share of R (2 X /
c(full), R flagged ISSUE-BOUND past 0.8), every number of VALID FULL-RUN LINES ALONE: a cell whose line is invalid, the
pass's (`--quick`, kept where the full run lost the case) or throttled is `-` and why (`i`, `q`, `t`), and R and its spread
are printed only where Halves and Full both are taken; then every case's series, validity, checks and flags, and the
reader's own, of the taken lines alone: `issue-bound` (a step's cycles below 1.5 X, every case but the floor's own),
`unsaturated` (a deeper commit group of the same shape at least 5% faster a step, or the deepest still 5% faster than the one
before it), and group 5's clock.

THE B200's SESSION is one box (`//probes/record:b200`'s locks, `:b200_check` and `:b200_diagnostics`, groups 1 to 6, all of the box affinity
`b200`, [the router](https://github.com/fsla-org/fsla-devtools/blob/master/docs/specs/router/router.md#affinity)), each needing
the card (`card_b200`: a measurement of one card names it, [GPU routing](https://github.com/fsla-org/fsla-devtools/blob/master/docs/specs/router/gpu-routing.md#gpu-routing)),
in TWO COMMANDS IN ORDER, THE CARD FIRST (Blake, 2026-12-14): the card's 8 locks and their stores, then the pass, the run
(behind the pass: its input the pass's directory) and their stores, each diagnostic at 1500 MHz. The second command depends on
nothing of the first, so a diagnostic that wedges the card costs no lock and a lock that fails costs no diagnostic. ONE
FAILED ACTION COSTS ONLY ITSELF: EACH LOCK IS ITS OWN SAMPLE AND STORE (`b200_<mhz>.sample` and `.store`, the lock's table
stored at the lock's own label `@warpline//probes/record:b200_<mhz>`, `probe_recordings`' `stored`), so a lock that fails costs
its own store and no other lock's, and the card's writer reads the locks that are stored ([the probes](../floor/floor.md#the-probes));
the pass and the run each their own (`:b200_check.store`, `:b200_diagnostics.store`, at their own labels), so a run that
fails costs only itself, and a pass that fails costs the run as well, which reads the pass's directory.

RAW DATA IS NEVER BLOCKED BY JUDGING IT (Blake, 2026-12-14): each lock's recording and the runner end within their deadlines
with their raw output written and exit 0 whatever they measured (a lock's recording its table, its lost facts and measures
named, [the probes](../floor/floor.md#the-probes); the runner its lines and summary), and the stores take whatever was
written (a lock whose table holds no row named `empty`); only the card's writer and the reader judge. WHAT A FAILED ACTION
LEAVES: on the box an action runs as the first process of a PID namespace of its own (its sandbox), and it ends only when
every process in it has, so a probe process the driver holds (killed, and still alive 30 seconds later: the card wedged)
keeps its action running to its step timeout whatever the runner writes, where the action FAILS, as one does whose box is
lost or whose start passes its margin. A failed action leaves NO OUTPUT: Bazel returns and caches nothing of it, and nothing
that depends on it runs (its own store; the run behind a failed pass), while `--keep_going` keeps every other action going.
An action that passed is in the remote cache: where a command ends before its stores have run (the desk lost, an interrupt),
building again the stores of the actions that passed, and never of one whose action failed (that would run it again on a
box), takes each from the cache, starts no box, and stores it. THE SESSION'S WORST CASE is its actions' timeouts: 1500 (1950
MHz, every fact) + 7 x 900 (the lower locks, the clocked facts alone) = 7,800 s, then 900 (the pass) + 1500 (the run) =
2,400 s: 10,200 s, 2.83 h, about $9.4 at $3.3/h and $10.2 with the box's start. The second command follows the first
whatever it ended with (`;`, never `&&`), within the box's idle hold:

    bazel build --gpu_work --keep_going //probes/record:b200_{0900,1050,1200,1350,1500,1650,1800,1950}.store --define=probe_commit=$(git rev-parse HEAD); \
    bazel build --gpu_work --keep_going //probes/record:b200_check.store //probes/record:b200_diagnostics.store --define=probe_commit=$(git rev-parse HEAD)
    bazel run //probes/record:diagnose -- --read <records>/warpline/probes/record/b200_check/<run>/b200_check <records>/warpline/probes/record/b200_diagnostics/<run>/b200_diagnostics

THE B200's REGISTER-MMA SESSION is group 6 alone (`:b200_register_check` and `:b200_register_diagnostics`, `groups = [6]`), on
the same box (affinity `b200`, `card_b200`) at the same lock (1500 MHz), its pass and its run each their own sample and store,
depending on no lock and no other diagnostic; its worst case is its timeouts, 600 + 900 = 1,500 s, 0.42 h, about $1.4 at
$3.3/h before the box's start:

    bazel build --gpu_work --keep_going //probes/record:b200_register_check.store //probes/record:b200_register_diagnostics.store --define=probe_commit=$(git rev-parse HEAD)
    bazel run //probes/record:diagnose -- --read <records>/warpline/probes/record/b200_register_check/<run>/b200_register_check <records>/warpline/probes/record/b200_register_diagnostics/<run>/b200_register_diagnostics

THE B200's INTRA, OBSERVER AND PRODUCER SESSION is groups 7 and 8 (`:b200_intra_check` and `:b200_intra_diagnostics`, `groups =
[7, 8]`) and group 9 (`:b200_producer_check` and `:b200_producer_diagnostics`, `groups = [9]`), on the same box (affinity `b200`,
`card_b200`) at the same lock (1500 MHz), after the card's 8 locks (the first command above, which records the card's rows: the
u8 `tensor` rows swept to 1,024 steps a group, the bf16 rows to 64 (128 where still rising; M64 and M128 at N72 with B
MN-major among them and the carry's steps), the integer-to-float and the solve's
float, packed-half, special-function and ballot `issue.kind` and `issue.placed` measures, the mixed half-and-float kinds to their
chains' limit and the slow class together), each pass and run its own sample and store, depending on no lock and no other
diagnostic (a failed producer action costs no intra one, and the reverse); then, last, THE PROFILED PASS (`:b200_profile` and its
store, [the profiled pass](#the-profiled-pass)), a third command, so the profiler perturbs no timed run and a profiler that fails
costs no diagnostic. THE NEW WORST CASE is the locks' 7,800 s, then their timeouts, 1200 + 2150 (the intra's pass and run) and 700 +
1350 (the producer's) = 5,400 s, then the profiled pass's 1,800 s: 15,000 s, 4.17 h, about $13.8 at $3.3/h before the box's start (THE PRODUCER TRAFFIC UNLOCKED, `:b200_producer_unlocked`, a fourth command: the 8 cases of the whole kernel's traffic once at the card's own clock behind no pass, 300 s; THE CLUSTER-EXCHANGE SESSION, group 10 alone, `:b200_cluster_check` and `:b200_cluster_diagnostics`, `groups = [10]`, behind it as a fifth command: 3,000 + 6,000 = 9,000 s for its 520 cases of their own processes, then THE CLUSTER EXCHANGE AT THREE LOCKS (`:b200_cluster_clock_{1050,1500,1800}`, the carry's part C, a sixth command: the four cases whose bytes a cycle say whether the peer path is bound in cycles, each lock its own run, sample and store behind no pass, 900 s each, 2,700 s), which makes the session's worst case 27,000 s, 7.5 h, about $24.8 at $3.3/h):

    bazel build --gpu_work --keep_going //probes/record:b200_{0900,1050,1200,1350,1500,1650,1800,1950}.store --define=probe_commit=$(git rev-parse HEAD); \
    bazel build --gpu_work --keep_going //probes/record:b200_intra_check.store //probes/record:b200_intra_diagnostics.store //probes/record:b200_producer_check.store //probes/record:b200_producer_diagnostics.store --define=probe_commit=$(git rev-parse HEAD); \
    bazel build --gpu_work --keep_going //probes/record:b200_profile.store --define=probe_commit=$(git rev-parse HEAD)
    bazel run //probes/record:diagnose -- --read <records>/warpline/probes/record/b200_intra_check/<run>/b200_intra_check <records>/warpline/probes/record/b200_intra_diagnostics/<run>/b200_intra_diagnostics
    bazel run //probes/record:diagnose -- --read <records>/warpline/probes/record/b200_producer_check/<run>/b200_producer_check <records>/warpline/probes/record/b200_producer_diagnostics/<run>/b200_producer_diagnostics
    bazel run //probes/record:diagnose -- --read-profile <records>/warpline/probes/record/b200_profile/<run>/b200_profile

THE PRODUCER TRAFFIC'S COMMAND, fourth (one run, unlocked, behind no pass):

    bazel build --gpu_work --keep_going //probes/record:b200_producer_unlocked.store --define=probe_commit=$(git rev-parse HEAD)
    bazel run //probes/record:diagnose -- --read <records>/warpline/probes/record/b200_producer_unlocked/<run>/b200_producer_unlocked

THE CLUSTER-EXCHANGE SESSION'S COMMANDS, fifth and sixth (the pass and the run, then the three locks, `;` between, each its own run behind no pass):

    bazel build --gpu_work --keep_going //probes/record:b200_cluster_check.store //probes/record:b200_cluster_diagnostics.store --define=probe_commit=$(git rev-parse HEAD); \
    bazel build --gpu_work --keep_going //probes/record:b200_cluster_clock_{1050,1500,1800}.store --define=probe_commit=$(git rev-parse HEAD)
    bazel run //probes/record:diagnose -- --read <records>/warpline/probes/record/b200_cluster_check/<run>/b200_cluster_check <records>/warpline/probes/record/b200_cluster_diagnostics/<run>/b200_cluster_diagnostics
    bazel run //probes/record:diagnose -- --read <records>/warpline/probes/record/b200_cluster_clock_{1050,1500,1800}/<run>/b200_cluster_clock_{1050,1500,1800}

A LOCK IS A TARGET OF ITS OWN, not a case axis: a case is a measurement at the session's lock (the runner's `--cases` names the cases a target runs alone, the target's `clock_mhz` the clock the device
action locks the SM at), as the card's 8 locks are one target each, so a lock that fails costs only itself and a case's identifier names the same measurement at every lock. A target with
`clock_mhz = 0` names no `gpu_clock_lock` and runs UNLOCKED: its cases run at the card's own clock, which each case's `clock` member reports (NVML's SM clock over its timed launches, and the
counter's), `locked_mhz` 0.

`//probes:sm100a_check` holds every diagnostic kernel to the SASS rules, its own declarations in
`probes/common/sm_100a.declarations.json` (its stamps, the dealloc's calls, a single issuer's joins); `//probes/record:test_diagnose`
holds the manifest (every case once, every group's core, the hand-off's widths run at the same N, the restricted widths isolated
beside their neighbour, the issuer's floor, every omission with its reason) and rehearses the runner on a stand-in probe and
the reader on `probes/record/fixtures/diagnostics.jsonl` (groups 7, 8 and 9 among its lines), and the profiled pass on a stand-in run
layer and a saved export, no GPU.

## Why

Blake (2026-12-13), "Ok" to: implement at the desk every probe of the B200 hand-off, then one B200 allocation runs the full card
recording and every diagnostic. The hand-off asks: "Prefer keeping diagnostic rows in a separate result artifact when the card
schema would conflate them"; "For the diagnostics, one common stable clock with repeated samples is sufficient. Record its actual
value"; "execute a short correctness pass over every new mode first, then collect core results and longer sweeps"; "Do not silently
discard failed checks, write invalid rates to the card or launch another box".

Blake (2026-12-13), on the reviews of this suite: where a library and the ISA disagree, the PTX ISA decides: M128 at N8, N40 and
N72 is legal (Table 48), so it runs as real cases, each in its own process and early in the correctness pass, R at N40 and N72
against Full at the same N; the issuer's floor is measured beside the comparison and the rows near it flagged, the warp's issue
tried without the per-step wrapper; a failed row at the card's one SM lock keeps its table and stops nothing, and every wait of
the card's tensor and bulk kernels is bounded; every hand-off item left out is listed.

Blake (2026-12-14), on the second reviews: a hang must never cost a lock (every wait bounded by the global timer, its give-up
sticky, a row stopped at its first, the recording under a deadline that always leaves its table); "im confused, why do we
block on writing any raw data, vs processing that data": every action ends with its raw output written and the store takes
what completed; "why would the data extractor be determining validity and not the writer": the probe and the diagnostics
record observations, the card's writer and the reader judge them.

Blake (2026-12-14), on the carry's output adds reducing 256-byte rows into scattered rows: "sure we can have a diangnostic
for it", the bulk reduction beside the per-thread ones; "so the issue is that they only support the reduction from smem not
tmem": the whole path from tensor memory each way, the staging's cost apart.

Blake (2026-12-14), "Ok" to: the card first: the session runs the card's 8 locks first, then the correctness pass and the
diagnostics, so a diagnostic that wedges the GPU cannot cost the card. And to the card model as a need (fsla-devtools'): a
measurement that must run on one card names it (`card_b200`), never its architecture beside it.

Blake (2026-12-14), on the fourth reviews (an action on the box ends only when every process of its sandbox has, so a probe
process the driver holds fails it whatever the runner writes): raw data is never blocked by judging it, the stores take what
completed, and the card first, so a diagnostic cannot cost the card: one failed action costs only itself (a store a lock, the
pass's and the run's their own) and the diagnostics depend on no lock (the session two commands in order).

Blake (2026-12-15), evaluating a register-MMA form of the carry (a warp expands a small dense tile, contracts it at once by bf16
warp MMAs and updates its f32 state in tensor memory or reduces its output from registers): the B200's register probes, the
warp MMA's bf16 rate and dependence, the wide tensor-memory round trip and the fold and the readout on one SM with and without
the global reductions, in one session of their own; diagnostics of the card, which claim nothing of FSLA's latency.

Blake (2026-12-17), on the Blackwell intra's design ("also include" its measurement request): the integer step's saturated rate as
card rows, the warp-issued commit group, the score-to-weight fragment, the drain as one contiguous bulk reduction and the staging
copies beside the integer steps as diagnostics, in one B200 session after the card's locks. And (a second request the same day): an
observer warp's dependent shuffle and shared load beside its neighbours' copies, loads and reductions, its first priority the
matched L1-bypass cells (`.cg` against `.ca` at 16 bytes, adjacent against scattered over one address set, two working sets),
recorded in the same session; what the runner cannot measure (a profiler's counters) listed, never substituted.

Blake (2026-12-17), on the Blackwell producer's design (its measurement request "ready", the B200 recording held for it): the solve's
fp32, packed-half, special-function and ballot kinds and the solver warps' placements as card rows (the kernel's floor prices its
instruction stream with them), the drain a row a lane, the supply from the L2 and the step it feeds (at a real hidden width both
operands streamed) and the output stores as diagnostics, in the held B200 session after the card's locks; a form the assembler
refuses or rewrites listed with why, never substituted.

Blake (2026-12-17), after the session ("have an agent fix those things for the next time we do a full run"): the card's refused
rows swept on to their plateau or a resource's limit; an idle control whose checks compare the observers' own results; the
diagnostics' counters as a profiled pass of the run layer, a session of its own; the observer's cells at matched rates (a paced
stream); the intra's read block's copy built. And ("Ok"): the observer's two more traffic types, the copy engine's gather on the
observer's SM and the scattered copies from other SMs alone. And the producer's follow-up (what binds the fed step, its small-hidden
forms, a weight stage used twice, the weights multicast to a pair, the values' store staged token-major, the slow class together as
card measures) and the intra's second request (the tile pair's pipeline SS against TS with its staging, the read block's routes into
tensor and shared memory, the N64 integer row swept deeper), every case built or listed with its reason.
