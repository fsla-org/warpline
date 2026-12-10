---
id: build/bazel
rule: Every BUILD.bazel, .bzl, .bazelrc and MODULE.bazel of warpline follows the accepted Bazel rules, stated once in fsla-devtools' docs/rules/build/.
applies-to:
  - "BUILD.bazel"
  - "**/BUILD.bazel"
  - "*.bzl"
  - "**/*.bzl"
  - ".bazelrc"
  - "MODULE.bazel"
enforced-by: review: whether a target is one module, a declaration sits beside its target or a macro hides what it should not is a reading; the gate's //toolchain:checks.starlark_layout, //toolchain:checks.hermetic and //docs:aggregates hold the layout, the hermetic and the no-aggregate parts
---
The rules are stated once, in fsla-devtools' pages under docs/rules/build/, which hold each rule's Good and Bad examples and are the one statement if the two ever differ. The accepted rules, word for word:

1. Every directory of buildable files is a package with its own BUILD file; no BUILD file names files in a subdirectory.
2. A target is one module, one source file or one test file, with its direct dependencies only.
3. A run selects targets by tag and package; no target exists only to group others.
4. A package's own tests live in its `tests/` subfolder, with a BUILD file of its own; tests that cross packages stay in the top-level `tests/`.
5. A declaration is an argument of the target it is about, in that target's BUILD file.
6. Nothing is hand-kept that the build can derive; a value computed from the build's inputs uses the build's own selection of them.
7. Every action declares every input and uses no network, no host tool and no host path; an opt-out is declared with its reason.
8. Tools come from pinned toolchains or declared tool targets, never from `PATH`.
9. A target states what it needs (an architecture, a GPU capability), never where it runs.
10. A measurement or report is an action with declared outputs, and anything not a pure function of its inputs is marked out of the cache.
11. A generated file is a build output; one that must be committed is a test plus an update target.
12. Every test states its tier tag and its `size`; `manual` is only for what must stay out of wildcards, with a specific tag saying why.
13. `.bazelrc` holds named configurations and names no machine; a user's overrides are imported last.
14. Repository rules and module extensions fetch by digest, compile nothing on the host and are reproducible.
15. Many similar targets come from one macro call, each generated target named `<name>.<parameter>` and selectable alone; the fan-out is inside the macro, never a comprehension at the top level of a BUILD file.
16. Every macro is a SYMBOLIC macro (`macro(implementation = ..., attrs = {...})`, Bazel 8 and later; the repositories are on 9.3): typed attributes, every target it creates named its `name` or `name` plus a `.`, `_` or `-` suffix, helper targets private unless exported, no `glob()` and no reading of the package inside it (inputs are passed at the call). Existing legacy macros (a `def` that calls rules) are converted. Where the naming rule forces a generated target's label to change, it changes: the renaming is accepted.
17. Visibility is private by default; `//visibility:public` is only for a package's declared exports (what another repository or another package tree is meant to load).
18. A real rule, not a `genrule`, wherever an action runs a tool with its own inputs and outputs; a `genrule` that stays is a one-line transformation of declared files with its binaries in `tools`.
19. Configuration is typed build settings, never `--define`; transitions are few and only at top-level targets.

In warpline they govern every package of the tree: each directory of buildable files has its own BUILD.bazel, the recorder, the checker and the facts are packages of their own, the public labels (`//:checker`, `//:recorder`, `//:shared`, `//:facts`, `//:cli`, ...) are declared exports of the root package, the macros of `bazel/private/` are symbolic macros, and every test carries its tier tag (`unit` or `integration`) and its size.

## Good

```
warpline_py_test(name = "test_facts", tier = "unit", size = "small", srcs = ["test_facts.py"], deps = ["//warpline/facts"])
```

## Bad

```
[py_test(name = "t_" + f, srcs = [f]) for f in glob(["**/test_*.py"])]
```
