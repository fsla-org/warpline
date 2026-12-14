---
id: probes/diagnostics
spec: A card's diagnostics are cases of explicit identifiers, run at one locked SM clock with every sample kept and every check exact, written as a result of their own beside the card and never into it, in one session on the card's recording box.
applies-to:
  - "probes/common/diagnose.cuh"
  - "probes/common/diag_tensor.cuh"
  - "probes/common/diag_tmem.cuh"
  - "probes/common/diag_moves.cuh"
  - "probes/common/diag_supply.cuh"
  - "probes/sm100a.cu"
  - "probes/record/diagnose.py"
  - "bazel/private/recording.bzl"
---
## What

### A case

A DIAGNOSTIC is a measurement of a card that is no rate of the card: a schedule's cost, a mixed test, a transfer's layout, a
contention. Each is a CASE: an identifier unique in the program (`g1.m64.halves.n72.d8`), its group (1 to 5), its tier (`core`,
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
clocks](clocks.md#light-load)); a role's stamp is its counter's, scaled by its CTA's nanoseconds a count. Initialization and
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
   (1 + n % 8) x (1 + (n / 8) % 4) at its row n (distinct across any 32 columns) is checked whole, so a permutation of lanes, a
   column moved within its 8 or a block of 8 columns moved within 32, or B read at the wrong rows, is seen; then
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
   alternating), loads dependent (each address reads the sum so far) and an independent burst (one wait), and the `.32x32b.x8`
   independent burst as the control, on 4 and 16 warps, 4, 8 and 16 instructions a trip (the card's `tmem.access` loads are the
   dependent form: a latency's rate, these bursts the bandwidth). Every word is tagged with its place or
   its writer and read back through `.32x32b`, held to PTX Figure 189 as read here (thread t's words 0 and 1 at lane t / 4,
   columns 2 (t % 4) and + 1; words 2 and 3 eight lanes below), the layout observed written beside. THE OVERLAP: an M64 N72 TS
   issuer, four store warps and four load warps, from one start to one end, no role waiting on another; each role alone at a base
   work, its work then scaled so its time alone matches the issuer's (the calibration, in the case), then each alone and every
   combination: each combination's whole span and each role's end, over max(alone) and over sum(alone). The issuer is warp 0
   whole, one lane elected once (the warp's issue of group 1), so no per-step election issues from the sub-core the store, load
   and math warps 4, 8 and 12 share. THE DEPENDENT HAND-OFF:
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
   same 256 labelled bytes and `stmatrix.m8n8.x2.b16`, 4 warps, every register held to its layout (the trans load's thread t,
   register i, byte j at the tile's row 4 (t % 4) + j, column t / 4 + 8 i: the PTX ISA's Figure 108, `.trans` reading the
   matrix column-major, four consecutive addresses at one column a register) and to a bijection, warp 0's observed layout
   written; PRMT, bf16x2 add/sub and multiply, the f32 pair to bf16x2 conversion and s32 to
   f32 (each with its conversion back, a labelled pair), EX2 (with its add), RCP and RSQRT, as one warp's dependent chain and 16
   warps' 8 chains, every chain back at its seed (the approximate ones within 1e-6 of their fixed point).
5. CONTENTION AND SUPPLY (`diag_supply.cuh`): four drain warps a CTA reducing into 1,024 rows of 64 f32 channels
   (`red.global.add.v2.f32`), every CTA the same rows from row 0 or from its own start, alone, with a denominator add a row, and
   beside an M128 N128 SS sequence: the cycles to issue and to perform a 128 useful bytes, the sums held after the kernel's
   boundary; a warmed 16 MiB table of 128- and 64-byte rows gathered by irregular row lists into 64-row slots, two in flight, by
   `tile::gather4` and by `cp.async.cg` (the same destination layout), a consumer warp reading each slot; contiguous 8 and 16 KiB
   tiles of the 1 GiB table (HBM-sourced) by tile-mode TMA at 1 and 2 stages; the producer's overlap: an M128 N128 SS
   projection beside four warps of f32 multiply-adds, a five-step butterfly reduction over the warp carried into the next trip,
   and reciprocal and root steps (and a tensor-memory drain), calibrated as group 2's. A case's `source` says what serves it
   (`l2`, `hbm`); its cycles are L2 or HBM work counted in SM cycles at the lock.

### What is omitted

The hand-off's items not implemented, each a line of the manifest and of the result (`omitted`): the matrix moves against a
known single-step skew (`g4.move.skew`, "if time permits"), and the optional mixed issue, a PRMT/LOP3 plus packed bf16 sequence
and a shuffle and f32 reduction plus reciprocal sequence at one against two warps a scheduler (`g4.mixed_issue.*`).

### The session

THE RUNNER (`probes/record/diagnose.py`) runs a card's cases on the card at one locked SM clock, as a device action
(`probe_diagnostics`, `bazel/private/recording.bzl`): the PASS (`--phase check`: every case `--quick`, the isolated cases first,
each a process of its own, `check-isolated.jsonl`, then the rest group by group, `check-g<g>.jsonl`), then the RUN (`--phase
full`: the core cases of every group, then the sweeps, then the optional ones, one process a tier and group, an isolated case
a process of its own, `<tier>-g<g>.jsonl`). A process that dies or passes its timeout costs only the case it was running:
its line says how (`how`: `crashed`, `timed out`), and the cases after it run in a new process; a process that fails after
its last case's line is named in the summary (`process_failures`); a case the pass lost is not run again, its line saying so;
past the runner's deadline (the action's timeout less 300 seconds) the cases left are written `skipped`. Nothing is dropped
and nothing judged: `diagnostics.json` sums up what the run did (each case's file and how it was lost where it was, the
cases no line names, the failed processes), and the runner always exits 0 with it (no manifest: a summary that says so), so
the actions behind it on the box still run. `--read DIR...` judges and prints: group 1's cycles a step by width and depth, a
thread's issue and the warp's, with R = 2 c(halves) / c(full) at the same N and its spread, M128's two chains and Full 8
columns wider beside, the issuer's floor X at the depth (the least of its one- and two-chain N8 cases) and its share of R (2 X /
c(full), R flagged ISSUE-BOUND past 0.8); then every case's series, validity, checks and flags, and the reader's own:
`issue-bound` (a step's cycles below 1.5 X, every case but the floor's own), `unsaturated` (a deeper commit group of the same
shape at least 5% faster a step, or the deepest still 5% faster than the one before it) and group 5's clock.

THE B200's SESSION is one box (`//probes/record:b200_check`, `:b200_diagnostics` and the card's `:b200`, all of the box affinity
`b200`, [the router](https://github.com/fsla-org/fsla-devtools/blob/master/docs/specs/router/router.md#affinity)): the pass, the run
behind it (its input the pass's directory), the card's 8 locks behind the run (their input its directory: an order, unread),
each diagnostic at 1500 MHz; `:b200_diagnostics.sample` and `.store` store the pass and the run together at the label
`@warpline//probes/record:b200_diagnostics`, beside the card's own sample. RAW DATA IS NEVER BLOCKED BY JUDGING IT (Blake,
2026-12-14): every action ends within its deadline with its raw output written and exits 0 whatever it measured (a lock's
recording its table, its lost facts named, [the probes](../floor/floor.md#the-probes); the runner its lines and summary), and
the stores take whatever was written (`b200.sample` every lock's table, a lock whose table holds no row named `empty`); only
the card's writer and the reader judge. Bazel runs no action whose input failed, so an action that fails anyway (the box
lost) holds back what depends on it (the locks behind a failed diagnostics action, `b200.sample` behind a failed lock);
`--keep_going` keeps every other branch going (the diagnostics' store beside the locks), and a lock that passed is in the
remote cache, so building `b200.store` again takes it as it is. THE SESSION'S WORST CASE is its actions' timeouts: 900
(the pass) + 1500 (the run) + 1500 (1950 MHz, every fact) + 7 x 900 (the lower locks, the clocked facts alone) = 10,200 s,
2.83 h, about $9.4 at $3.3/h and $10.2 with the box's start.

    bazel build --gpu_work --keep_going //probes/record:b200.store //probes/record:b200_diagnostics.store --define=probe_commit=$(git rev-parse HEAD)
    bazel run //probes/record:diagnose -- --read <records>/warpline/probes/record/b200_diagnostics/<run>/b200_*

`//probes:sm100a_check` holds every diagnostic kernel to the SASS rules, its own declarations in
`probes/common/sm_100a.declarations.json` (its stamps, the dealloc's calls, a single issuer's joins); `//probes/record:test_diagnose`
holds the manifest (every case once, every group's core, the hand-off's widths run at the same N, the restricted widths isolated
beside their neighbour, the issuer's floor, every omission with its reason) and rehearses the runner on a stand-in probe and
the reader on `probes/record/fixtures/diagnostics.jsonl`, no GPU.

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
