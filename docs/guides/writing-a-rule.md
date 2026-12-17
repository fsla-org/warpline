# Writing a rule

A rule is one module in `warpline/checker/rules/` that defines `RULE`, plus its fixtures. The registry
(`rules/__init__.py`) finds every module that defines `RULE`; nothing else is edited.

```python
from ..model import Kernel
from ..rule import Finding, Fixture, Rule

def check(kernel: Kernel) -> list[Finding]:
    ...                                   # read the model, never text

RULE = Rule(
    name="my_rule",                       # what a declaration names
    statement="one line: what it flags",
    check=check,
    refusal="what is wrong, in a sentence",
    fix="what to change",
    fixtures=(Fixture("fires", 2), Fixture("quiet", 0)),
)
```

<a id="every-finding-at-its-source-line"></a>

A `Finding` is `(where, count, what, line)`: an address (or `kernel`, or the place a rule names), how many sites or units it
stands for, the instance in a line, and its source line. A rule's count on a kernel is the sum of its findings' counts; that is
what a declaration allows. EVERY FINDING AT ITS SOURCE LINE: a rule sites a finding at an instruction's address and leaves
`line` empty; one pass after the rules run (`manifest.sited`) gives each finding whose `where` is an address its instruction's
line (`Kernel.source_line`: `file:line`, then ` inlined at file:line` for code inlined into its caller, the inline chain's next
frame, where the listing carries the inline frames), where the listing with source-line marks is given (`--lines`,
`warpline_check(lines = ...)`). A finding with no line keeps its `where` alone, and a refusal says so (`at 0x0020 (no source
line) x128: ...`); one with both prints both (`at tile.cuh:88 [0x0420] x1: ...`). A rule sets `line` itself only for a site
that has no address (`region_marks`' empty marker). A declaration matches the line by default
([a site](declaring.md#a-site)).

## Fixtures

Each fixture is a directory `tests/checker/fixtures/rules/<rule>/<fixture>/` of a small kernel's tool texts, named as
the readers' fixtures are: `kernel.sass` (`cuobjdump -sass`), `kernel.cfg.dot` (`nvdisasm -bbcfg -poff`), `kernel.res`
(`cuobjdump -res-usage`) and `kernel.names` (`c++filt`). `Fixture(name, count)` is the count the rule must report: a
rule needs at least two fixtures, one where it fires and one where it must not (`Rule` refuses otherwise; a bound rule that measures every kernel, such as `function_size`, has two of different figures).
`tests/checker/test_rules.py` runs every registered rule on every fixture it declares and checks that no fixture
directory is undeclared, so writing the module and its fixtures adds the rule's tests.

## Step kinds and the rules that read them

A tensor step is `async` (Hopper's `HGMMA`, `IGMMA`, `QGMMA`, `BGMMA`: committed in groups and waited on), `sync`
(`mma.sync`, SASS `HMMA`, `IMMA`, `DMMA`: issued by a warp from registers, with no commit group and no wait) or `mbarrier`
(Blackwell's `tcgen05.mma`, SASS `UTCHMMA` and its kinds: issued by one thread, completed by a commit to a barrier), its
architecture's instruction table saying which; see [the model](../specs/checker/model.md#step-kinds). A rule reads opcodes
through the instruction's table (`ins.isa`: its steps, its async wait, its classes), never by naming an architecture's opcodes
itself. Each rule that reads steps reads the kinds its statement names:

| reads | rules | why |
|---|---|---|
| `async` only | `step_rolled`, `wait_after_issue`, `store_unfenced`, `step_port`, `step_serialized`, `accumulator_moved`, `wait_all_with_work` | they are about commit groups and waits (`step_rolled`, `wait_after_issue`, `step_serialized`, `wait_all_with_work`), the async proxy's view of shared memory (`store_unfenced`), the descriptors a warpgroup reads through the shared port, 4 warps (`step_port`), and the accumulator registers an async step names as its destination (`accumulator_moved`): a sync step has none of these |
| every kind a warp issues (`async`, `sync`) | `step_branches`, `step_predicated`, `step_conversion`, `step_global`, `step_gap`, `step_work`, `step_density` | they are about what surrounds a step in the thread's instruction stream (a branch, a predicate, the conversion unit, a global access, the run between steps, the work and the instructions per step), which an `HMMA` suffers as an `HGMMA` does; a `UTCHMMA` is issued by one elected thread under a branch by design, so none of them reads it (`kernel.warp_steps`) |

A rule's fixtures under `tests/checker/fixtures/rules/` are async kernels; the sync kinds are shown on the toolkit's own output,
`examples/checker/mma.cu` (`sm_80`, the `mma` fixtures, read by `tests/checker/test_mma.py`), and the `mbarrier` kind on
`examples/checker/tcgen05.cu` (`sm_100a`, the `tcgen05` fixtures, read by `tests/checker/test_tcgen05.py`).

## The stage-1 rules

| rule | flags | count | fixtures |
|---|---|---|---|
| `step_rolled` | a tensor step in a natural loop (the innermost around it) with no tensor wait in the loop's blocks: such steps run at about half a straight block's rate | the loop's steps, a finding a loop | `rolled` 4, `nested` 2; quiet: `straight`, `outer_wait` |
| `wait_after_issue` | a `WARPGROUP.DEPBAR.LE gsb0, 0x0` straight after its group's last step with no work of substance (memory access, copy, barrier arrival) between, within one basic block | 1 a wait | `bare_wait` 1; quiet: `work_between`, `partial_wait` |
| `stack_memory` | any stack frame in the resource report | the stack bytes; the detail names the `LDL`/`STL` instructions | `spill` 128; quiet: `no_stack` |

## The stage-3 rules

Static rules over the model, one module each, each with fixtures where it fires and where it must not. Two kinds: a COUNT
rule (undeclared means zero, as in the table above) and a BOUND rule (`Rule(bound=True)`), whose count is a figure the rule
reports (bytes, instructions): with no declaration the figure is printed (`figures of a bound rule, with no bound
declared`) and never refused; a declaration's `allow` is the project's bound, and a figure above it is refused. A count rule may be a figure on some architectures only
(`Rule(figure_on=("sm_100",))`, named as `Kernel.architecture` names them: the binary's architecture chooses, never a kernel's name).

| rule | flags | count | fixtures |
|---|---|---|---|
| `loop_convergence` | `BSSY`, `BSYNC` or `BRA.DIV` inside a natural loop; a `BSSY`'s finding names WHAT CONTROLS ITS REGION, each divergent branch the region holds and the instruction its predicate is made from ([what made a value](#what-made-a-value)): `BSSY at 0x0020 in the loop headed at 0x0020, controlled by @P0 BRA at 0x0040 on S2R at 0x0010` | 1 an instruction | `in_loop` 2; quiet: `outside_loop`, `stub_return` |
| `load_in_trip` | a global load whose value an instruction reads that the same trip of an innermost loop reaches from it: forward over the loop's blocks a converged warp executes, never across the back edge (a `.64`/`.128` load writes a run of registers; a write of one ends that path). A read that precedes the load (the next trip's) and a read only in a cold fallback block (`BRA.DIV`'s, past a `BRA.CONV`, under `@!PT`) are not counted, and are not reported either: a finding carries no notes | 1 a load | `read_in_trip` 1, `wide_pair` 1, `cold_and_hot_reader` 1; quiet: `a_stage_ahead`, `outside_loop`, `cold_reader` |
| `tensor_load_in_trip` | a tensor-memory load (`LDTM`) whose value an instruction reads that the same trip of an innermost loop reaches from it, as `load_in_trip` reads "the same trip"; a load writes a run (four registers a `16dp256bit` column, two a `16dp128bit`, one otherwise, times its `.xN`), a write of one ends that path. The assembler may schedule a reader of an early load between a burst's later loads, so a burst whose registers are read only in the next trip keeps every load in flight; a loop that means a load read in its trip (a dependent round trip, a dump) declares it | 1 a load | `read_in_trip` 1, `wide_reader` 1; quiet: `a_trip_late` |
| <a id="load_behind_load"></a>`load_behind_load` | a global load issued after its trip has already waited for another global load's value, with an address that depends on no load: along the trip of each loop that holds a global load and no inner loop that does (a loop inside it that loads nothing is part of its body), a register is derived once a load of the trip, or an instruction that read a derived register, wrote it; the trip has waited once an instruction read one; a later load whose address reads none is counted. A chain (an address derived from a load) is not, nor is any load issued before the first read | 1 a load | `split` 1; `together` 0 |
| `store_reload` | a shared load of the operand a store of the same trip wrote, with no write of the address registers between; "the same trip" is reachability from the store inside the loop without the back edge, over blocks a converged warp executes (as `load_in_trip`) | 1 a store | `reload` 1; quiet: `other_address`, `base_rewritten`, `outside_loop`, `cold_reload` |
| `store_unfenced` | in a kernel with tensor steps, a barrier arrival (`SYNCS.ARRIVE`) that a shared store reaches with no `FENCE.VIEW.ASYNC` on the path (a forward flow over the graph: the next trip of a loop counts) | 1 an arrival | `arrive_after_store` 1, `loop_carried` 1; quiet: `fenced`, `no_steps` |
| `clock_read` | a read of the SM's cycle counter (`SR_CLOCKLO`, `SR_CLOCKHI`) or of the global timer (`SR_GLOBALTIMERLO`, `SR_GLOBALTIMERHI`): a stamp left in a build that ships, or an instrument nobody declared; a finding a clock, its `where` the clock's name (`cycle counter`, `global timer`), so a declaration sited `at` one allows that clock alone and a stamped variant's declarations, under `"strict": true`, refuse a kernel that does not read both | 1 a read | `stamped` 3, `cycle_only` 1; quiet: `quiet` |
| `clock_uniform` | a cycle-counter reading moved into a uniform register (`S2UR`) and summed there (`UIADD3`), until the register is next written | 1 a sum | `summed` 1; quiet: `overwritten`, `vector_sum` |
| `convergence_call` | a `CALL` into a convergence subroutine (a body of 8 instructions or fewer that syncs the warp, runs one collective and returns) in a block a converged warp reaches; a call behind a `BRA.CONV`, in a `BRA.DIV` fallback or in dead code is cold, and a call into a longer slow path is no subroutine | 1 a call | `hot_call` 1; quiet: `guarded_conv`, `guarded_div`, `slow_path` |
| `step_predicated` | a tensor step under a predicate (`@P0 HGMMA`), not `@!PT` dead code | 1 a step | `predicated` 1; quiet: `plain`, `dead` |
| `step_branches` | a `BSSY` or a forward conditional `BRA` inside an innermost loop that holds steps; not the conditional back edge, the `BRA.DIV`/`BRA.CONV` guards, or the exit laid out as the loop's latch (a forward exit after the last step followed only by register copies and the unconditional back edge): `model.loop_branches`, the count a loop's `branches` figure holds ([the manifest](../specs/checker/manifest.md#a-kernels-figures)) | 1 a branch | `in_step` 2; quiet: `latch_exit`, `straight_body` |
| `step_conversion` | `F2I`, `I2F`, `F2F` or `MUFU` inside an innermost loop that holds steps | 1 an instruction | `in_loop` 2; quiet: `outside_loop`, `fma_form` |
| `step_global` | a global access (`LDG`, `STG`, `RED`, `ATOMG`, a bulk copy out) inside an innermost loop that holds steps, other than a staging copy in (`LDGSTS`, `UBLKCP.S.G`, `UTMALDG`) | 1 an instruction | `in_loop` 2; quiet: `staged`, `outside_loop` |
| `function_size` (bound) | the instructions of a function as the model holds them: the listing up to the graph's last instruction and the bodies the graph does not hold, padding (the self-branch and `NOP`s the toolkit appends) excluded; `@!PT` code stays, it is code the function has | instructions | `small` 4, `padded` 4, `large` 11 (a bound rule that measures every kernel has no quiet fixture: quiet is a kernel under its declared bound) |
| <a id="loop_held"></a>`loop_held` (bound) | the most vector registers live at the top of any natural loop of a function ([liveness](../specs/checker/model.md#register-liveness) at the header's entry); the finding names that loop's header, the count and the three places that made the most of the held values: source lines where the listing with source-line marks is given (`--lines`), instruction addresses where not. A function with no loop has no finding. Every loop counts, a barrier's retry loop included: what it holds across the wait is held. Uniform registers are not counted | registers | `few` 8, `many` 30; quiet: `none` |
| `step_port` (bound) | the bytes a step puts through the shared-memory port: its operands (A is m x k and B is k x n at the input type's size; B alone where A is in registers) and its region's shared loads and stores (4 warps), over the largest region | bytes a step | `operands_only` 2,560, `loop_with_loads` 5,120, `a_in_registers` 512; quiet: `no_steps` |
| `step_work` (bound) | the instructions a thread executes for a step in its region, each class (`Instruction.klass`) rounded up a step and summed; the finding names the classes | instructions a step | `loop` 5, `unrolled_pair` 4; quiet: `no_steps` |
| `step_density` (bound) | the kernel's static instructions (dead ones left out) over its tensor steps (the empty group is no step), rounded up | instructions a step | `sparse` 12, `dense` 4; quiet: `no_steps` |
| `step_gap` (bound) | the longest run of instructions without a step in an innermost loop that holds steps: between two steps of a trip, or around the back edge | instructions | `gapped` 5, `dense_steps` 4; quiet: `no_steps` |

`loop_held`'s fixtures are `examples/checker/held_few.cu`, `held_many.cu` and `held_none.cu` (`sm_90a`, compiled with `--generate-line-info`): a
loop of a run-time trip count that sums an array, with two or twenty-four loaded words formed before it and stored after it, and a
kernel with no loop. They hold `kernel.lines` beside the usual files (`kernel.lines`), and `//tests/checker/fixtures:built` lays them from the build (`kernel_outputs(lines = True)`); `held_check` in
`examples/checker/` is the same kernel through `warpline_check(lines = ...)`. The loop's own work is one running sum, so the figure
is what the loop *holds*: the registers it never reads, listed by the lines that made them. `warpline held` prints the same by group
([the command](checking.md#what-a-loop-holds)).

A STEP REGION (`kernel.regions`, steps of either kind) is what a step's cost is read over: an innermost natural loop that holds steps (all the
instructions of its blocks that a converged warp reaches; a loop inside it that holds no step is part of its body), or, for
a step outside such a loop, the instructions of its own basic block after the previous step through it. The loops of
the rules above are natural loops, never the span a backward branch closes: a `try_wait` stub that returns into the body
closes no loop, and a block laid out inside a loop's address range but outside the loop is not in it.

Each of the stage-3 rules is also shown on the toolkit's own output: `examples/checker/stages.cu` (one small kernel a shape,
`sm_90a`) and `examples/checker/collectives.cu` (`sm_80`), laid out as the `stages` and
`collectives` fixtures, and read by `tests/checker/test_stage3.py` ([the model](../specs/checker/model.md#the-example-kernels-and-their-saved-outputs)).
Where the toolkit (13.5) did not produce a shape that fires a rule, the example shows the rule quiet on the real output and the
fixtures under `tests/checker/fixtures/rules/` show it firing: a hot `convergence_call` (every outlined collective the
toolkit emitted was guarded), a predicated step (the toolkit branches around a guarded step) and a `clock_uniform` sum (it
reads the counter into a uniform register for a warp reduction, and sums it in the vector datapath).

"The same trip" and "between" in the rules over a loop's trip: `load_in_trip` and `store_reload` read control flow (reachable from
the instruction inside the loop, not across the back edge, cold blocks not entered). `store_unfenced` is a forward flow over the
whole graph, a correctness property over every path, a cold one included. `wait_after_issue` scans one basic block backwards, no
address order across blocks. The `step_*` rules read `kernel.regions`, which leave cold blocks out. `step_rolled` asks only whether
the loop's blocks hold a wait (membership, no order). On the toolkit's output for a stage-ahead load in a loop with a guarded
collective (13.5, `sm_80`/`sm_90a`, small kernels) the fallbacks the toolkit emitted held no read of the loaded register, so the
cold-reader shape is shown by the synthetic fixtures `cold_reader`, `cold_and_hot_reader` and `cold_reload` only.

## The step-pattern rules

Three rules over the async steps (`HGMMA`, `IGMMA`, `QGMMA`, `BGMMA`) of an `sm_90a` kernel, one module each, read from the
listing's `WARPGROUP.ARRIVE`, steps and `WARPGROUP.DEPBAR.LE gsb0, N` waits. They share `rules/_accumulators.py`: the registers a
step accumulates into (the first operand, N/2 consecutive registers for an `m64nNk16` step with a 32-bit accumulator, N/4 with a
16-bit one; none for the null group or a step whose opcode names no shape or accumulator type) and the registers an instruction
touches (the model's reads and writes, every operand widened by the instruction's width: 4 for `.128`, 2 for `.64`, `.WIDE`
and the double-precision operations, so a wide store or a double is not read as touching one register).

| rule | flags | count | fixtures |
|---|---|---|---|
| `step_serialized` | a run of 4 steps or more (same innermost loop, in address order, no unconditional branch, `EXIT` or `RET` between) in which at most one step in eight lacks its own `DEPBAR` 0 before the next step: the toolkit serialized the run, with or without its `C7511`/`C7514`/`C7520` notice. The finding names the run's length and its waits' addresses | 1 a run | `serialized` 2, `mixed_shapes` 1; quiet: `fenced` |
| `accumulator_moved` | an instruction that is not a step that writes a register of a step's destination between two steps of the chain (a step wrote it before, and a step reads it as its accumulator input after, with no other write between: a forward and a backward flow over the graph, the back edge included; a step that starts a fresh accumulation, `RZ, !UPT` as its input, reads none, so registers reused for an epilogue's packing are no move) or between a step and its wait (any wait ends that), and that reads a register of some step's destination: a copy or an update of an accumulator. A write that reads none (a zeroing) or whose registers are no step's destination is not counted | 1 an instruction; one finding a basic block that holds them | `mixed_shapes` 64; quiet: `serialized`, `fenced` |
| `wait_all_with_work` | a `DEPBAR` 0 after which no instruction up to the next step reads or writes a register of the newest group (the steps back to the previous commit or wait), on any path, while a path holds work of substance (as `wait_after_issue`: loads, stores, atomics, copies, barriers, arrivals): a wait for fewer groups would let that work overlap | 1 a wait | `wait_all_work` 1; quiet: `wait_all_reads`, `serialized` |

The fixtures are the toolkit's own output (`examples/checker/serialized.cu`, `fenced.cu`, `mixed_shapes.cu`, `wait_all_work.cu`,
`wait_all_reads.cu`, 13.5, `sm_90a`), laid out under `tests/checker/fixtures/rules/<rule>/<kernel>/` by
`//tests/checker/fixtures:built`:

- `serialized.cu`: eight groups of eight loop-carried accumulator registers flow into two blocks of eight steps behind a
  branch each thread decides for itself, the `wgmma.fence` before the branch. ptxas reports `C7519` (`C7520` under 13.0) and issues a wait for every
  group after each step (16 steps, 16 waits). `fenced.cu` puts the `wgmma.fence` inside each block and an operand fence (an empty
  `asm volatile("" : "+f"(d[j][i]) ...)` over every accumulator register) before the branch and after each block's wait: one wait a
  block. On 13.0 the operand fence alone does not stop the serialization (tried: it still serializes; not tried again under 13.5); the `wgmma.fence` in the
  block does. A branch every thread of the warpgroup takes alike (`flags[i]`) did not serialize in any variant tried.
- `mixed_shapes.cu`: thirty-two accumulator registers; one block runs four `m64n16k16` steps into groups of eight, the other one
  `m64n64k16` into all thirty-two, the first block naming each pair of its group's registers swapped. The toolkit copies the
  accumulators at the switch (64 instructions in the block that issues the `m64n64k16`, `C7511`). With the groups named in order
  it emits no copy, so the rule stays quiet there.
- `wait_all_work.cu`, `wait_all_reads.cu`: four steps, a wait for every group, a barrier and shared loads and stores, four more
  steps. In the first the work is of unrelated words; in the second it adds the first accumulator. Global loads and stores after
  the wait are hoisted above it by ptxas, even `volatile` ones, so the fixtures use shared-memory work behind a barrier, which the
  toolkit leaves where it is.

What these rules cannot decide, and so say nothing about:

- `step_serialized` reads the listing in address order. It does not know which waits the source wrote: a kernel that waits
  after every step on purpose (a reduction that needs each result) is a run too, and is declared with its reason.
- `accumulator_moved` cannot tell the toolkit's copy from the program's own update (`d[0] += f` between steps is `FADD R24, R24, R3`:
  `stages.cu`'s `loop_join` shows it, 1), and sees a register only by name: a step whose destination it cannot read (no shape
  or accumulator type) starts no chain. The "between a step and its wait" view ends at any wait, a partial one included, so an
  update of registers a partial wait does not yet cover is missed there (it is still reported when a later step reaches the
  register).
- `wait_all_with_work` does not decide a wait whose group it cannot read (no step behind it before a join of several predecessors, or a
  step with no shape or accumulator type), a path that reaches a `CALL`, `JMP`, `BRX` or `RET` (the callee or target is unseen), and
  any wait on whose path an instruction touches the group, including a wide access (conservatively widened) and the path out of a
  loop that stores the accumulators: that wait is needed, so it is quiet. It does not know whether the work could have been
  moved by the toolkit; it asks only whether a wait for fewer groups would have let it overlap.

## Compiler expansions

Seven rules flag every place a one-line operation of the source became a hidden sequence, anywhere in a kernel (cold code
included, `@!PT` dead code not), one finding an operation, refused unless the project opts it in. They share
`warpline/checker/rules/_expansions.py`, which finds each expansion by the signature the toolkit's output gives it (13.5:
read off its `sm_90a` output of the fixtures below, the 64-bit multiply also off its `sm_80` output of the probes): a SLOW-PATH CALL (a `CALL` that is no convergence subroutine) is one expansion with the convergence
region around it (its `BSSY` to the `BSYNC` it names) and the body it calls, its kind the first its instructions show;
everything else is found inline, outside those.

| rule | flags | the signature | the fix it names |
|---|---|---|---|
| `expansion_integer_division` | an integer division or modulo by a runtime value | `I2F.RP` (32-bit, unsigned or signed): the reciprocal estimate, then `MUFU.RCP`, `F2I`, `IMAD.HI` and the corrections | a power-of-two divisor (a shift and a mask), or a precomputed inverse: multiply-high and a shift |
| `expansion_wide_integer` | a 64-bit integer division or multiply | a slow-path call whose body holds `I2F.U64.RP` or `I2F.S64.RP` (its 32-bit fast path inline is the same expansion); an `IMAD.WIDE` or `UIMAD.WIDE` of two words (registers or a constant's) and its CROSS PRODUCT (64 by 64, or 32 by 64), found by dataflow: a plain `IMAD` of the value one factor holds there (the same definitions reach both) and the high word of the other factor's value (a word its own definition made with the low one: a 64-bit load, a sign, an add's carry; a constant's next word at an 8-byte offset), whose sum and the wide multiply's high result word meet through adds and moves; registers side by side made apart, or a multiply near it, are no cross product | 32-bit indices and sizes, or a precomputed inverse |
| `expansion_float_division` | an IEEE-exact float or double division | a slow-path call with `FCHK` (a float's division check), or `MUFU.RCP64H` (a double's) | a precomputed reciprocal and a multiply, or `__fdividef` where its accuracy allows |
| `expansion_float_sqrt` | an IEEE-exact square root, float or double | a slow-path call with `MUFU.RSQ` or `MUFU.RSQ64H` | `sqrt.approx.f32`, or `rsqrtf`, where the accuracy allows |
| `expansion_float_reciprocal` | an IEEE-exact reciprocal | a slow-path call with `MUFU.RCP` and no `FCHK` | `rcp.approx.f32` where the accuracy allows, or the reciprocal made once outside the loop |
| `expansion_transcendental` | a precise sine, cosine, tangent, exponential, power or logarithm | its range reduction: a multiply by 2/pi; a round-to-integer `FFMA.RM` by 12582913; an add of -0x3f2aaaab to the bits | the fast intrinsic where its accuracy allows (`__sinf`, `__expf`, `__logf`: one `MUFU`) |
| `expansion_slow_call` | a call into an outlined body no other kind names (a `__noinline__` function, an unknown slow path) | a slow-path call whose instructions show none of the above | inline it, or remove the operation that needs it |

A finding's `where` is the expansion's address and its `line` its source line, `file:line`, where the listing with source-line
marks is given (`--lines`, `warpline_check(lines = ...)`); its text names the expansion, its address and what showed it. A project
OPTS ONE IN with a declaration of the rule at the kernel, the line and its reason ([declaring](declaring.md#a-site)):

```json
{"kernel": "^my::tile<", "rule": "expansion_integer_division", "at": "tile\\.cuh:212$", "allow": 1,
 "reason": "the tail's one division by the cell's width, once a CTA, outside the loop"}
```

with no `at` for the whole function. THE CLEAN FORMS are flagged by none: a shift or a mask (a power-of-two divisor),
`IMAD.HI` and a shift (`__umulhi`: a precomputed inverse), a 32-bit by 32-bit `IMAD.WIDE` (a 32-bit index's address, the
element size or a runtime stride, its pair read as a pointer), and the fast intrinsics (`MUFU.RCP`, `MUFU.SQRT`, `MUFU.EX2`, `MUFU.LG2`, `MUFU.SIN` with
no slow path behind them: `__fdividef`, `sqrt.approx`, `rcp.approx`, `__expf`, `__logf`, `__sinf`).

The fixtures are the toolkit's own output: `examples/checker/expansions/<kernel>.cu` (`sm_90a`, with line information), laid out
under `tests/checker/fixtures/rules/expansion_*/<kernel>/` by `//tests/checker/fixtures:built`:
`int_division` (a division and a modulo, 2), `wide_integer` (a 64-bit division and multiply, 2), `float_division`,
`double_division` (a division and a root on doubles), `float_sqrt`, `float_reciprocal`, `transcendental` (a sine, an
exponential and a logarithm, 3) and `slow_call` (a `__noinline__` function) fire; `int_clean`, `wide_clean` and `float_clean`
hold the clean forms. Two saved listings beside them, `expansion_wide_integer/page_base` and `level_pitches` (reduced from an
`sm_100a` kernel), hold 32-by-32 wide multiplies whose pairs are pointers, each with a multiply of a factor's register and the
register beside the other factor that is no cross product (another value, or a word made apart): neither fires. `tests/checker/test_expansions.py` holds each expansion found by its own rule alone at its line, refused
undeclared, passing when declared at its site and only there, and the clean forms flagged by no rule.

WHAT THEY DO NOT SEE: an expansion whose signature the toolkit spells otherwise (another release, a form these kernels do not
show: a double's transcendental, `tanhf`, `erff`), which is unflagged until its signature is added; and whether an expansion is
in a hot loop (each is flagged wherever it is: the declaration's reason says why it may stay).

## The kernel's regions: `region_marks`

<a id="region_marks"></a>

A kernel's REGIONS are the `@region NAME` markers of the sources its line info names ([the breakdown](run-layer.md#the-breakdown-the-profilers-samples-in-the-kernels-regions)),
the regions a profile's samples are summed by. `region_marks` holds the markers to the code: EVERY INSTRUCTION IS IN A REGION and
EVERY MARKER HOLDS AN INSTRUCTION. An instruction is in the region of the innermost line of its inline chain a marker holds
(`regions.placing`, the breakdown's own placing: an atom inlined from a file no marker names is its caller's region). It reads the
model's `frames` (the listing, `--lines`) and `marked` (the markers, read under `--source-root`, `warpline_check(sources = ...)`);
without sources it reads nothing and finds nothing. Regions do not overlap by construction (a marker runs to the next).

| finding | `where` | count |
|---|---|---|
| instructions no region holds, a finding their own innermost line | the first one's address; its `line` that line (none for those with no line) | the instructions there |
| a marker that holds no instruction of the kernel | `kernel`; its `line` the marker's `file:line` | 1 |
| sources that mark no region at all | `kernel` | every instruction of the kernel |

A refusal undeclared (a count rule, its default 0); a project opts a finding in where it is, sited `at` its line. The fixtures are
the toolkit's own output, `examples/checker/regions/marked.cu` (a helper's lines the region `load`, the kernel's `store`: quiet) and
`gaps.cu` (the kernel's lines after an `@region end`, 14 instructions on four lines, and a marker over a helper the kernel never
calls: 15), saved under `tests/checker/fixtures/rules/region_marks/<kernel>/` with a copy of the source in `kernel.sources/` (a
fixture's `<stem>.sources/` is its sources' root), laid out by `//tests/checker/fixtures:built`; `//examples/checker:regions_check`
is `gaps` checked in the build (`warpline_check(lines = ..., sources = ...)`), its findings declared at their sites.

## The loop rules

<a id="the-loop-rules"></a>

Three rules over what a natural loop does every trip that a value held, a predicate or a register would do once. The loop is a
natural loop that is no barrier's retry (`Loop.spin`); an instruction in a block a converged warp never runs (`Block.cold`) or
under `@!PT` is not counted. Each finding is sited at its instruction's address, and at its line where the listing is given.

| rule | flags | count | fixtures |
|---|---|---|---|
| `shared_window_in_loop` (a figure on `sm_100a`) | a read of the CTA's shared-memory window, `S2R` or `S2UR` of `SR_CgaCtaId`, `SR_SWINHI` or `SR_SWINLO`, inside a loop: the toolkit re-forming a generic-to-shared conversion's base, a generic pointer's difference with a shared array, or a barrier's 32-bit shared address each trip, a value constant for the CTA; the finding names the trip's instructions that re-form the base from the read (`S2UR UR38, SR_CgaCtaId` then `UMOV UR36, 0x400`, `UIADD3 UR36, ..., 0x28c0`, `ULEA UR36, UR38, UR36, 0x18`). A read in a barrier's retry loop that holds nothing but the retry and the address's forming (the reads, moves and `LEA`s) is not counted. A count on `sm_90a`, where the toolkit holds the window and a re-form is the measured cost (a trip 289 to 276 us); a figure on `sm_100a`, where the re-form is the toolkit's normal output (161 reads in 131 of the 443 probe kernels) and its cost is unmeasured: reported, refused only above a declared bound. A measurement of the re-form's cost on a B200 reopens that | 1 a read | `window_in_loop` 2, `window_in_loop_sm100a` 2; quiet: `window_hoisted`, `retry`, `cold` |
| `branch_around_access` | a forward conditional branch inside a loop whose skipped instructions are exactly one store, reduction or atomic that writes no register (`STS`, `STG`, `ST`, `RED`, `REDG`, an atomic into `RZ`), `NOP`s aside; the finding names the convergence region (`BSSY` ... `BSYNC`) around it where there is one, and for a global reduction (`RED`, `REDG`) the fix: the reduction unguarded, a dead lane's address aliased to a live row's (one the warp already adds to) and its value an exact zero, the data checked that the zero add changes nothing. A branch every thread takes alike is counted: it still costs the branch | 1 a guarded access, sited at the branch | `red_predicated` 1, `red_predicated_sm100a` 1; quiet: `store_predicated` |
| `constant_reload_in_loop` (bound) | a load of the kernel-parameter bank at a fixed offset (`LDC`, `LDCU`, `ULDC` of `c[0x0][imm]`) inside a loop: a parameter loaded again each trip. A figure, because the toolkit does it on purpose to free a register; an operand that names the bank (`c[0x0][0x0]` in an `IMAD`) is no load | loads, a finding each | `param_reload` 1; `param_held` 0 |

The fixtures are the toolkit's own output (13.5, `sm_90a`, with line information): `examples/checker/loops/<kernel>.cu`, laid out
under `tests/checker/fixtures/rules/<rule>/<kernel>/` by `//tests/checker/fixtures:built`, the predicated reduction and the window's reads also built for
`sm_100a` (`red_predicated_sm100a`, `window_in_loop_sm100a`); `shared_window_in_loop`'s `retry` and `cold` are saved listings (a window read in a try-wait's
retry, and one in a `BRA.DIV` fallback beside one under `@!PT`). `tests/checker/test_loop_rules.py` holds what each finding names
at its line and the loops' `branches` figure.

- `window_in_loop.cu` reads generic pointers to shared memory from a table and subtracts the array's base each trip, seventy
  uniform values live across the loop: the toolkit reads `SR_CgaCtaId` and `SR_SWINHI` in the loop (2). With fewer values live it
  holds the window in a uniform register before the loop and the rule is quiet; `window_hoisted.cu` makes the array's 32-bit
  shared address once (held through a warp shuffle) and subtracts it from each pointer's 32-bit address: the window is read once,
  outside the loop. A generic pointer's own 32-bit shared address is its low word (13.5, `sm_90a`): the conversion alone reads
  no window.
- `red_predicated.cu` is inline PTX's `@p red.global.add.f32` in a loop, the predicate each thread's own. ptxas (13.5) does not
  predicate the `REDG`: it wraps it in `BSSY`, `@!P0 BRA` over the `REDG` alone, `BSYNC` (`sm_100a`: a `NOP` before the
  `BSYNC`), the same on `sm_90a` and on `sm_100a`, scalar and `.v2` alike; `atomicAdd` with its result unused under an `if` the
  same. `tests/checker/test_toolkit.py` holds that shape on both, so a toolkit that predicates it is seen.
  `store_predicated.cu`, a store in C++ under the same condition, is predicated (`@P0 STG`): no branch.
- `param_reload.cu` holds forty floats across a loop under `__maxnreg__(48)`: the toolkit loads the parameter `b` in the loop
  (`LDC.64 R22, c[0x0][0x218]`, 1). Without the limit, with as many floats held, it still loads it at the loop's head; with
  four floats held (`param_held.cu`) every parameter is loaded once, before the loop.

WHAT THEY DO NOT DECIDE: whether holding the value would spill (a site where it would is declared at its line with that reason);
whether a guarded store must not happen (a guard the program needs is declared); a ring's constants read from shared memory each
trip (`constant_reload_in_loop`'s shared half: whether another warp writes the words is not in the code).

## The lowering figures

<a id="the-lowering-figures"></a>

Fourteen bound rules over patterns the assembler emits for a PTX form it cannot lower better, each a FIGURE: reported, and refused only
above a declared bound, never undeclared, until the pattern's cost is priced against a profile's counters. Each finding's text names
the CAUSE and the rule's `fix` the FIX. They share `warpline/checker/rules/_lowering.py`: a lowering figure's sites are grouped BY
REGION, one finding for each innermost natural loop that holds sites (a barrier's retry loop is no region: its sites are its
parent's) sited at the first site's address, and one for the sites outside every loop, its count the region's sites or, for a figure
of cycles, the sum of its sites' weights; code a converged warp never runs and `@!PT` code hold no site.

| rule | flags | count | fixtures |
|---|---|---|---|
| `address_unfused` | a 64-bit address formed in parts: `IMAD.WIDE[.U32] Rd, Ra, Rb, RZ` whose low word an add with a carry-out (`IADD3 Rd, P0, ...`) adds to a base and whose high word the carry's add (`IMAD.X`, `IADD3.X`) completes, or `LEA Rd, P0, Ra, Rbase, s` and `LEA.HI.X` over a 32-bit index (its high word `RZ`, or `.SX32`) or over the pair of such a wide multiply with no addend; the uniform forms alike | sites, a finding a region | `address_parts` 3, `address_wide_index` 2; `address_fused` 0, `address_wide_scaled` 0 |
| `uniform_waterfall` | a value the assembler could not prove warp-uniform where it may be uniform by design: each WATERFALL, a loop closed by `BRA.U.ANY` (its `R2UR` takes one distinct value of a per-thread register at a time for an instruction that needs a uniform operand), and each convergence region whose divergent branch is taken on a barrier reduction's result or a register several definitions reach; the finding names the instruction that controls it | 1 a waterfall or a region, a finding each | `reduced_ticket` 2; `voted_ticket` 0 |
| `uniform_moves` | the `UMOV`s each innermost loop that holds one executes a trip; the text adds the most uniform registers held across one of its instructions (`flow.pressure`) | `UMOV`s, a finding a loop | `issue_predicated` 23, `issue_one_guard` 9 |
| `copy_zero_fill` | an asynchronous copy with a per-thread source size (`LDGSTS....ZFILL`); the text names the instructions before it in its block under its own guard (the size's arithmetic) | sites, a finding a region | `copy_size_guarded` 1; `copy_size_select` 0 |
| `scoreboard_shared` | a wait in a loop on a scoreboard barrier ([the scoreboard flow](#the-scoreboard-flow)) that also drains loads it does not read: SHARED, it needs an outstanding setter (a result it reads or overwrites, or a source operand a setter still reads that it overwrites) and another setter's result, issued after one of those, it does not need; DRAIN, the loop's head drain, it needs no outstanding setter (or only its own issue of the trip before) and a load of the previous trip, carried round the back edge, is outstanding | sites, a finding a loop | `three_banks` 1, `banks_skippable` 2, `banks_spin` 1; `two_banks` 0, `banks_one_block` 0 |
| `load_write_after_write` | a variable-latency load that waits on a barrier where another outstanding load writes a register it writes and does not read; the text names every other setter the wait drains with it | sites, a finding a region | `reload_predicated` 1; `reload_after_exit` 0 |
| `test_branch_stall` | a conditional branch in a loop whose instruction just before it in its block writes the predicate it is taken on (a compare, a vote) with a stall of 9 cycles or more (`STALL`): the test's latency spent with nothing to issue | the tests' stall cycles, a finding a loop | `test_at_branch` 48, `test_early` 26; `banks_one_block` 0 |
| `tmem_load_waits` | a tensor-memory load (`LDTM`) that waits on a barrier an outstanding `LDTM` set: the `tcgen05.wait::ld` between two groups, which is no instruction but this wait; the text says whether it overwrites registers of that group | sites, a finding a region | `tmem_two_waits` 1; `tmem_one_wait` 0 |
| `tensor_election_in_loop` | an `ELECT` in a loop that issues a tensor command (a step of kind `mbarrier`, `UTCHMMA` and its kinds, or its commit `UTCBAR`), or one a `BRA.U.ANY` branches back to: the ELECTION LOOP a command issued under a per-thread predicate gets (`@P5 ELECT P4`, the command, `@P4 PLOP3 P5`, `PLOP3 P4`, `@P5 BRA.U.ANY` back), with its SET-UP in the straight-line code before it (each `VOTEU.ANY` and `PLOP3` of its guard and elected predicate, followed back); the text gives each loop's and set-up's stall cycles (`Kernel.controls`); a site's region is the loop around its election loop | the elections' instructions (loop trip and set-up), a finding a region | `elect_in_loop` 39; `elect_at_entry` 0 |
| `back_edge_transfers` | a run of four or more TRANSFERS (`model.transfer`) ending at a branch back to a loop's header, walked back through its block, one other instruction between two of them allowed: a value copied round the loop | transfers, a finding a loop | `carried_copy` 8; `carried_banks` 0 |
| `zero_in_loop` | a zero in a loop (`CS2R Rd, SRZ`, a pair; `IMAD.MOV.U32 Rd, RZ, RZ, RZ`, `MOV Rd, RZ`, `UMOV URd, URZ`) whose registers no FEASIBLE path reads before an unpredicated write: along a path every predicate an unpredicated compare made, its operands unchanged, takes one value, so two tests of one condition agree, a predicated write kills where its guard holds and a predicated exit ends the paths it takes; a test of any other predicate goes both ways | zeros, a finding a region | `zero_before_fetch` 2; `zero_needed` 0 |
| `paired_scale` | a two-word float reduction (`REDG.E.ADD.F32x2`, `RED`) whose two data registers are each made by one scalar `FMUL` (the only definition that reaches it), the two sharing a factor (a register with one definition reaching both, or a constant): two multiplies where one `FMUL2` scales the pair; two factors, a word no multiply made, a scalar reduction are none | sites, a finding a region | `scale_pairs` 4; `scale_rows` 0, `scale_packed` 0 |
| `copy_predicate_rebuilt` | an asynchronous copy (`LDGSTS`) whose predicate operand one compare of a register with zero made (`ISETP.NE.U32.AND P3, PT, R4, RZ, PT`), read by nothing else, its register made by a `SEL` (the selects behind it named): a predicate rebuilt from a selected source size | sites, a finding a region | `copy_size_nested` 4; `copy_ignore_source` 0 |
| `reduction_ftz` | a reduction or atomic of 32-bit floats into memory with `.FTZ` (`REDG.E.ADD.F32.FTZ`, `...F32x2.FTZ`, `ATOMG...F32.FTZ`; `RED`, `ATOM`, `ATOMS`): subnormals flushed where the arithmetic before it kept them | sites, a finding a region | `scale_pairs` 4; `scale_rows` 0, `scale_packed` 0 |

A parameter loaded in a loop and the shared window's base re-formed in a loop are the [loop rules](#the-loop-rules)'
`constant_reload_in_loop` and `shared_window_in_loop` (on `sm_100a` both figures): `LDCU UR23, c[0x0][0x720]` in a strip's loop, and
`S2UR UR38, SR_CgaCtaId; UMOV UR36, 0x400; UIADD3 UR36, ..., 0x28c0; ULEA UR36, UR38, UR36, 0x18` each trip, are their sites.

<a id="transfers"></a>

TRANSFERS (`model.transfer`): an instruction that moves a value between registers, or sets one to a constant or zero, and does no
arithmetic, whatever unit issues it: `MOV`, `UMOV`, `R2UR`, `P2R`, `R2P`, the integer multiply-add written as a move
(`IMAD.MOV.U32 Rd, RZ, RZ, Rs`, `IMAD.U32 Rd, RZ, RZ, URs`, any `IMAD` whose two factors are `RZ`) and `CS2R Rd, SRZ`. They are no
class of the instruction tables (an `IMAD.MOV` is issued as an `IMAD` is, and a loop's `class/` figures count it so); a comparison of
loops or listings counts them apart from integer work: `sass-diff` names them `transfer` in its opcode deltas and counts them in a
function's totals and a matched loop's line ([the command](commands.md#the-checkers-sass-diff)), and `back_edge_transfers` reads them.

<a id="the-scoreboard-flow"></a>

THE SCOREBOARD FLOW (`warpline/checker/rules/_scoreboards.py`), what the four scoreboard figures read: a listing's encoding words
(`cuobjdump -sass` prints them; `Kernel.controls`, each instruction's `wr`, the barrier its RESULT sets, and `rd`, the barrier the
READ of its source operands sets, released once they are read, beside its wait mask) and a forward flow over the graph, the back
edges carried, of each barrier's outstanding setters of both kinds; a wait on a barrier clears them all (a barrier is a counter: it
drains every setter, wanted or not). A WAITER NEEDS a result setter that writes a register it reads or writes, and an operand setter
that reads a register it writes (a write after read: `MOV R4, R10` waiting `SB0` while an `LDG.E R6, [R4.64]` still reads its
address). A setter inside a loop still outstanding at the loop's header was issued in the previous trip. A tensor-memory access's
registers are its run (`LDTM.x8 R12` writes R12..R19, `LDTM.16dp256bit.x8` 32 registers), which the operands do not say. The
examples below print an instruction's control as `B<mask>:R<rd>:W<wr>:S<stall>` (`B5-321-` waits on SB5, SB3, SB2 and SB1; 7 is no
barrier).

<a id="what-made-a-value"></a>

WHAT MADE A VALUE (`_lowering.origin`), what `uniform_waterfall` and `loop_convergence` name: the definitions that reach a vector
register or predicate an instruction reads (`flow.reaching_before`, predicates included: `model.predicate_defs`), followed back through
the instructions that made them, a uniform register not followed (it is provably uniform), to a ROOT: `reduction`, a barrier
reduction's result (`B2R.RESULT`); `merged`, a register several definitions reach (a loop-carried value, or one PTX register reused for
two values); `data`, a load, a lane's special register or a shuffle; `made`, an instruction that reads nothing further (a vote, a
constant), named only where no other root is. A region counts in `uniform_waterfall` where a root is `reduction` or `merged`; one on
per-thread data alone is a divergent branch by design.

THE SIGNATURES, each with its cause, its fix and the forms that show it (the pinned toolkit, 13.5, `sm_100a`):

- `address_unfused`. CAUSE: PTX's `mad.wide.u32 d, a, b, c`, which the assembler does not fuse with its addend even when `c` is a
  64-bit register, 64-bit values built from two 32-bit halves at each use (`mov.b64 d, {lo, hi}`), whose base is no register
  pair, and a wide product shifted before its add (`shl.b64` of a row offset by an element's size: a C++ `base + row * stride` on a
  `T*` whose index is 64-bit). FIX: each 64-bit quantity in one `.reg .b64`, an address formed as `mul.wide.u32` by the stride in
  bytes (made once, before the loop) then `add.s64`.

      Bad   mad.wide.u32 %pa, %a, %s, %base;          ->  IMAD.WIDE.U32 R4, R4, R9, RZ ; IADD3 R4, P1, PT, R4, UR8, RZ ; IADD3.X R5, ...
            mad.wide.u32 %pc, %lane, 4, %base;        ->  LEA R2, P0, R0, UR8, 0x2 ; LEA.HI.X R3, R0, UR9, RZ, 0x2, P0
            mul.wide.u32 %t, %a, %s; shl.b64 %t, %t, 1; add.s64 %pa, %base, %t;  ->  IMAD.WIDE.U32 R4, R4, R13, RZ ;
                                                       LEA R8, P1, R4, R10, 0x1 ; LEA.HI.X R9, R4, R11, R5, 0x1, P1
                                                       (the C++ port's writer: 0x101e0 IMAD.WIDE.U32 R2, R2, UR6, RZ; 0x10200 LEA;
                                                       0x10230 LEA.HI.X R5, R2, R35, R3, 0x1, P5, fourteen a strip)
      Good  mul.wide.u32 %pa, %a, %s; add.s64 %pa, %pa, %base;  ->  IMAD.WIDE.U32 R2, R2, R11, R6
            shl.b32 %s2, %s, 1 (once); mul.wide.u32 %t, %a, %s2; add.s64 %pa, %base, %t;  ->  IMAD.WIDE.U32 R2, R3, UR5, R6

- `uniform_waterfall`. CAUSE: a barrier reduction's result (`bar.red.or.pred`) is the same for every thread but the assembler does not
  take it as uniform, so a loop whose back edge it decides makes every loop-carried value per-thread (a ring slot, hence the barrier
  address an `ARRIVES.LDGSTSBAR` needs uniform: the waterfall), and one PTX register reused for a per-lane value on one path and a
  uniform one on another is one variable with mixed definitions. FIX: `vote.sync.any.pred` on the reduction's result before a branch
  or a loop-carried value reads it, and one PTX register a value.

      Bad   bar.red.or.pred %again, ...; @%again bra.uni TICKET;  ->  B2R.RESULT RZ, P1 ... @P0 R2UR P4, UR5, R52 ; @!P4 ARRIVES... ;
                                                                       @P0 BRA.U.ANY ... inside BSSY.RECONVERGENT ... BSYNC
      Good  bar.red.or.pred %again, ...; vote.sync.any.pred %again, %again, 0xffffffff;  ->  B2R.RESULT ; VOTE.ANY P1, P1 ;
                                                                       ARRIVES.LDGSTSBAR.64.ARVCNT [UR5+0x8]

- `uniform_moves`. CAUSE: many uniform tuples live at once (a tensor step's descriptor pairs and disable-mask quads held across a
  burst), or a predicated `tcgen05.mma` whose operand pair is rebuilt under each command's predicate. FIX: hold fewer uniform values
  and form a tuple at its use, keep a tuple the loop reads unchanged in one opaque vector (a mask quad loaded with
  `ld.shared.v4.b32`), and issue a burst's commands under one guard where their predicates allow.

      Bad   @%p tcgen05.mma ... (each command its own setp)    ->  @UP3 UMOV UR38, 0x0 ; @UP3 UMOV UR39, 0x4130490 ; ... 23 a trip
      Good  the eight commands under one guard                 ->  9 a trip

- `copy_zero_fill`. CAUSE: the copy's size selected under the copy's own guard (`@p selp.u32 n, 16, 0, q`): where the guard is
  false the register keeps its old value, so the size is no select of two constants. FIX: the select unguarded, the guard on the
  copy alone.

      Bad   @%issue selp.u32 %size, 16, 0, %live; @%issue cp.async... 16, %size;  ->  @!P0 IADD3 ; @!P0 ISETP ; @!P0 LOP3 ;
                                                                       @!P0 IADD3 ; @!P0 IMAD.X ; @!P0 LDGSTS.E.BYPASS.128.ZFILL
      Good  selp.u32 %size, 16, 0, %live; @%issue cp.async... 16, %size;          ->  @!P0 LDGSTS.E.BYPASS.128 [R7], ..., !P1

- `scoreboard_shared`. CAUSE: the assembler assigns the six barriers by the loop's BLOCK STRUCTURE. In a loop of one basic block it
  gives two load groups two barriers and lets one stay in flight across the back edge; as soon as the loop has internal control flow
  (a branch around a reader, a barrier's try-wait spin loop) it puts every load whose result is read in another block on one barrier
  (SB5) and drains that barrier at the loop's head, where a path that skips a reader leaves a load outstanding round the back edge.
  Register names, the order of the loads in a half and the number in flight do not change it; with more groups in flight than it
  keeps apart, a single block shares a barrier too. FIX: carry the prefetch on an asynchronous copy tracked by an mbarrier or a copy
  group (`cp.async` with `cp.async.wait_group`, which waits on `SB0` with `DEPBAR.LE SB0, n`, the one partial wait the ISA has; a
  tensor-map copy), which takes no warp scoreboard; or make the loop body one basic block; or order the loads and their readers so
  the drain falls where it is free (a bank's first reader before the next bank's loads are issued).

      Bad   loop with a spin loop before each bank's reader     ->  both banks' LDG.E W5; 0x6940 LOP3.LUT R4, R3 B5-321- (needs R3
                                                                   of bank 0, drains bank 1's loads issued 18-34 positions before);
                                                                   head 0x5860 BRA.U UP0 B5-321- (drains what a skipped reader left)
            banks_skippable: each reader behind a uniform branch ->  0x0110 LDG.E R12 B5-----:R1:W5 drains 0x01c0, the reload of the trip
                                                                   before; 0x0200 LOP3.LUT R4, R12 B5----0 waits for 0x01c0 too
      Good  the bank's scalars in the copy group, read from shared memory after cp.async.wait_group 1  ->  no SB5 in the loop; head
                                                                   B--321-
            banks_one_block: the same loop as one basic block    ->  0x0100 LDG.E R6 W2, 0x0180 LDG.E R3 W5; 0x0110 waits B5----- (bank
                                                                   b only), 0x01f0 B---2-- (bank a only); no head drain

- `load_write_after_write`. CAUSE: one register written by two loads with nothing between that waits for the first, most often a
  load predicated off on the path that leaves a loop (a continuation's last trip, `@!P0 LDG`, no reader after it) into the register a
  load after the loop writes again, or a loop's scratch reusing another group's register: the assembler cannot know the predicated
  load issued nothing, and the later load waits for it, draining every other load of the barrier with it. FIX: the load into its own
  register, one no load still in flight writes, and no load predicated off on a loop's exit path (branch out before the load).

      Bad   a continuation loop reloading the next bank's register  ->  0xd520 LDG.E.U8 R66 B5-----:R1:W5 waits for 0xc4d0 @!P0 LDG.E.U8
                                                                   R66 (the continuation's last trip, predicated off) and drains the
                                                                   scale load 0xd4c0 issued 5 positions before
            reload_predicated                                    ->  0x0120 LDG.E R7 B5----- waits for 0x01b0 @!P1 LDG.E R7
      Good  the continuation in registers of its own (reload_after_exit: its load after its exit test)  ->  no wait to write

- `test_branch_stall`. CAUSE: a test written right before its branch: the assembler spaces it from the branch by its full latency
  with nothing else to issue (S09 a uniform test, S13 a per-lane test or a vote, then the branch's S05); one predicate register
  reused for several tests also keeps it from making a later test uniform. FIX: each test formed a block early, among earlier work, in
  a predicate register of its own, so the branch issues on a value already made; a barrier probe's vote has no earlier value: issue
  the probe earlier or paired with another, so its result is ready at its branch.

      Bad   setp.ne p0,A,0; @p0 bra X1; ... setp.eq p0,C,0; @p0 bra X2  ->  0x0180 ISETP.EQ.U32.AND P0 S13; 0x0190 @P0 BRA S05;
                                                                   0x0200 UISETP.NE.U32.AND UP0 S09; 0x0210 BRA.U S05 (test_at_branch)
      Good  setp.ne p0,A,0; setp.eq p1,C,0; setp.ne p2,D,0; then the branches  ->  UISETP S02, S02, S01 among the work;
                                                                   0x01a0 BRA.U !UP1 S05 (test_early)

- `tmem_load_waits`. CAUSE: a group of tensor-memory loads waited on (`tcgen05.wait::ld`) before the next group is issued, to reuse
  its registers. The wait is no instruction: the assembler marks the group's last `LDTM` with a barrier and puts the wait on the next
  instruction after it, the next group's `LDTM` where it hoists that one above the first group's readers, so the second group is not
  issued until the first has landed; it renames the registers and keeps the wait. FIX: the groups one wait serves issued together,
  each into registers of its own, then one `tcgen05.wait::ld` before their first reader.

      Bad   4 x tcgen05.ld.x8; wait::ld; 4 x x8 + x1; wait::ld (one register set)  ->  0x48f0 LDTM.x8 R36 W1; 0x4910 LDTM.x8 R28
                                                                   B----1-:W1, a wait two positions after it, four a window
      Good  8 x x8 + x1 into registers of their own; one wait::ld  ->  the LDTMs back to back (tmem_one_wait: 0x00a0 W0, 0x00b0 W1,
                                                                   no LDTM waits on another)

- `tensor_election_in_loop`. CAUSE: the issuer's predicate made from a per-thread value the assembler cannot prove one lane holds
  (`threadIdx.x % 32 == 0`, `%tid.x & 31`), or an integer the command's inline PTX tests: it elects one lane of those the predicate
  holds, issues, retires it and goes round again, an election loop a command on a single issuer's serial path. FIX: elect once at
  the role's entry (`elect.sync` into a predicate the role keeps) and issue each command under it and its own test.

      Bad   setp.eq.u32 %issuer, %tid.x & 31, 0; @%p0 tcgen05.mma ... (each command)  ->  @P3 ELECT P5, URZ, PT ; @UP1 UTCHMMA ... ;
                                                       @P5 PLOP3.LUT P3 ; PLOP3.LUT P5 ; @P3 BRA.U.ANY back: S01+S12+S02+S11+S05 a
                                                       trip, behind VOTEU.ANY x2 and a PLOP3 (elect_in_loop: five loops, 39; the C++
                                                       port's issuer 0x94c0-0x9500, eleven loops, the same 31 cycles each)
      Good  elect.sync _|%issuer, 0xffffffff; (once, at entry)  ->  ELECT P0 at 0x0030, outside the loop; @UP0 UTCHMMA under a
                                                       VOTEU.ANY each, UTCBAR unguarded (elect_at_entry)

- `back_edge_transfers`. CAUSE: a value carried from one trip to the next in the registers the next trip reads (`current = next`
  after `next` is fetched for the trip after): one set of registers cannot be both, so the assembler copies the set at the back
  edge. FIX: two banks, the loop unrolled by two so each half fetches into the bank the other half reads.

      Bad   ld next; sum current; mov current, next (eight words)  ->  0x01d0..0x0240 IMAD.MOV.U32 / MOV x8, then BRA back (carried_copy;
                                                       the C++ port's reader 0xe4b0-0xe5a0, 14 transfers before 0xe5b0 BRA 0xb8f0)
      Good  ld b; sum a; ld a; sum b (unrolled by two)  ->  no transfer before the back edge (carried_banks)

- `zero_in_loop`. CAUSE: a value cleared before the branch that fills it (`T next{}; if (!last) next = fetch();`) and read only past a
  later test of the same condition: the assembler does not see that the two tests agree and keeps the zeroes on the path that
  fetches. FIX: no zero where every path that reads the value writes it first (`T next;`), or the fetch and its use under one test.

      Bad   mov %x0..3, 0; @!more bra C; ld %x; C: ...; @!more bra DONE; mov %c, %x  ->  CS2R R8, SRZ ; CS2R R10, SRZ ; @!P0 LDG.E.128 R8 ;
                                                       @P0 EXIT ; MOV R4, R8 (zero_before_fetch; the C++ port's reader 0xbf20-0xbfa0:
                                                       CS2R R22, R64, R66, IMAD.MOV R68, UMOV UR22, UR23, each overwritten or unread on
                                                       every path past UISETP.GT.U32.AND UP0, UPT, UR18, UR19 tested twice)
      Good  the fetch partial, a lane's own test  ->  the zeroes are what the lanes that do not load copy (zero_needed; the port's
                                                       CS2R R70, R72, kept for a partial fetch, are no site)

- `paired_scale`. CAUSE: each word scaled by its own scalar `mul.rn.f32` (a C++ `a * s` a word), which the assembler does not pair
  even when both feed one two-word reduction. FIX: the pair scaled by one `mul.rn.f32x2` of the pair and the factor twice.

      Bad   mul.rn.f32 %b0, %a0, %s; mul.rn.f32 %b1, %a1, %s; red.global.add.v2.f32 [%p], {%b0, %b1}  ->  FMUL R8, R12, R8 ; FMUL R9,
                                                       R12, R9 ; REDG.E.ADD.F32x2... R8 (scale_pairs: four; the C++ port's readout from
                                                       0xdb30, FMUL R52, R103, R52 ..., thirty pairs)
      Good  mov.b64 %ss, {%s, %s}; mov.b64 %x, {%a0, %a1}; mul.rn.f32x2 %x, %x, %ss  ->  FMUL2 R8, R8.F32x2.HI_LO, R12.F32 (scale_packed)

- `copy_predicate_rebuilt`. CAUSE: a copy's source size selected twice (a helper that takes a size handed one already selected):
  the assembler cannot fold two selects into the copy's predicate, so it keeps the size and compares it with zero for each copy.
  FIX: the copy's predicate passed as its ignore-source operand, the tests combined where it is made.

      Bad   selp.u32 %full, 0, 16, %oob; selp.u32 %s0, %full, 0, %c0; cp.async... 16, %s0  ->  SEL R0, RZ, 0x10, P4 ; SEL R2, R0, RZ,
                                                       P0 ; ISETP.NE.U32.AND P6, PT, R2, RZ, PT ; LDGSTS ..., P6 (copy_size_nested; the
                                                       C++ port's writer 0x10160-0x101c0, sixteen copies)
      Good  setp.ge.or.u32 %q0, 0, %chunks, %oob; cp.async.cg.shared.global [%d], [%g], 16, %q0  ->  ISETP.GE.U32.OR P3 ; LDGSTS ..., !P3
                                                       (copy_ignore_source)

- `reduction_ftz`. CAUSE: PTX's `red.add.f32` (and `.v2.f32`, `atom.add.f32`) flushes subnormals unless it says `.noftz` (PTX ISA
  9.4), unlike `add.f32` and `mul.f32`. FIX: `.noftz`.

      Bad   red.global.add.v2.f32 [%p], {%b0, %b1}  ->  REDG.E.ADD.F32x2.FTZ.RN.STRONG.GPU (scale_pairs; the C++ port's readout, 32)
      Good  red.global.add.noftz.v2.f32 [%p], {%b0, %b1}  ->  REDG.E.ADD.F32x2.RN.STRONG.GPU (scale_packed, scale_rows)

The fixtures are the toolkit's own output of PTX: `examples/checker/lowering/<kernel>.ptx` (`sm_100a`; `kernel_outputs` takes a `.ptx`
as it takes a `.cu`, nvcc handing it to the assembler as written), laid out under `tests/checker/fixtures/rules/<rule>/<kernel>/` by
`//tests/checker/fixtures:built`; `banks_*` and `test_*` are the assembler probes of the scoreboard and branch-test causes, their
addresses as the assembler places them; `elect_*`, `carried_*`, `zero_*`, `scale_*`, `copy_size_nested`, `copy_ignore_source` and
`address_wide_*` reduce the forms the C++ port of a carry kernel showed (the Bad listings above name its addresses) to a kernel each. `uniform_waterfall`'s two are listings cut by hand from the assembler's output of a ring's ticket
loop (13.5, `sm_100a`, no encoding words): `reduced_ticket`, the reduction's result deciding the back edge (one waterfall, one region
controlled by `B2R.RESULT`), and `voted_ticket`, the same voted. `tests/checker/test_lowering.py` holds what each finding names.

WHAT THEY DO NOT DECIDE: whether a site is in a hot path (each is a figure a region; the profile prices it), whether a value is
uniform by design (a `merged` root is a loop-carried value as often as a reused register: the finding names it, the author knows),
whether a zero-filled copy's size is truly partial (a tail of a row needs the arithmetic), a scoreboard wait's cost (a newer
group that completes first costs nothing; a head drain where the trip's last reader drained the barrier is free; a predicated-off
load may release its barrier at once), and whether a test could be formed earlier (a barrier probe's vote cannot). The flow is over
every path, so a site may wait only on some. A barrier's retry loop the model reads as a spin loop (`Loop.spin`) holds no region of
its own; a retry written with an inline vote (`VOTE.ALL` after the try-wait) is a loop of its own, so its vote's stall is a
`test_branch_stall` finding of its own. A listing without encoding words (`cuobjdump -sass` prints them; one cut by hand does not)
has no site of the four scoreboard figures. An election loop's cost is a trip's, its trips a phase the lanes its predicate holds
(one, by design); `zero_in_loop` follows only compares the path can name (a vote, or a predicate several definitions reach, may go
either way, so a zero it needs is never called unread) and gives up on a zero whose paths it cannot settle (`_STATES`); `paired_scale`
and `reduction_ftz` do not know whether a subnormal ever reaches the reduction.

## Facts of the pinned toolkit

`tests/checker/test_toolkit.py` reads the toolkit's own output for forms a rule or a kernel's author relies on, and states what it
emits, so a toolkit that fixes or changes one is seen: inline PTX's predicated reduction branched around (above), and the
tensor-map bulk reduction in the four-row scatter mode (`examples/checker/toolkit/scatter4_reduce.cu`,
`cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile::scatter4`, `sm_100a`), which ptxas accepts and compiles to the
plain scatter store, `UTMASTG.2D.SCATTER4`: the rows overwritten where an addition (`UTMAREDG`) was asked, with no message.

## Rules over a profile and over a build's notices

A rule that needs a profiler's counters is a `ProfileRule` in `PROFILE_RULE`, with fixtures of the profiler's CSV
exports: [rules backed by the profiler](../specs/checker/profile.md). The toolkit's build messages are not rules but rows of a
ledger: [the notice ledger](../specs/checker/notices.md). Both are judged by the same declarations.
