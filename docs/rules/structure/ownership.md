---
id: structure/ownership
rule: warpline owns everything that reads or judges compiled code or a profile; a job that is another repository's moves to its owner.
applies-to:
  - "warpline/**"
  - "bazel/**"
  - "probes/**"
enforced-by: review: whether a job is warpline's is a reading, not a pattern (fsla's //:ratchet_ownership holds fsla's code that runs or parses a disassembler or a profiler to a shrinking baseline)
---
The ownership rule is stated once, in fsla-devtools' page docs/rules/structure/ownership.md: who owns what, and the four consequences (a job in the wrong repository moves to its owner; a wrapper goes and its policy moves to the owner; nothing hand-kept that can be derived; one path). In this repository:

- warpline holds the SASS model and rules, the static and run manifests and their checkers, floors and bounds, sessions and overlap, regions and the stamp recorder: whatever reads or judges compiled code or a profile, for every repository;
- a job another repository does about compiled code or a profile moves here, even where warpline lacks it today;
- does this already exist in fsla-devtools? If it does, use it.

## Good

A kernel's floor bound is checked by a warpline rule; the kernel's repository only declares the bound.

## Bad

A repository's own script that runs a disassembler on its kernels and applies a threshold of its own.
