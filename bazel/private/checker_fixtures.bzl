"""THE CHECKER'S TEST FIXTURES THAT THE GRAPH BUILDS (`checker_fixtures`): the example kernels' tool outputs, laid out as the tests read them."""

#: the kernels the three step rules (`step_serialized`, `accumulator_moved`, `wait_all_with_work`) are shown on, each with the rules whose
#: fixture directory (`tests/checker/fixtures/rules/<rule>/<kernel>/`) holds its saved outputs
_STEP_RULE_KERNELS = {
    "serialized": ["step_serialized", "accumulator_moved", "wait_all_with_work"],
    "fenced": ["step_serialized", "accumulator_moved"],
    "mixed_shapes": ["step_serialized", "accumulator_moved"],
    "wait_all_work": ["wait_all_with_work"],
    "wait_all_reads": ["wait_all_with_work"],
}

#: the kernels the rule `load_behind_load` is shown on (`examples/checker/<kernel>.cu`), each with its fixture directory under
#: `tests/checker/fixtures/rules/load_behind_load/`
_LOAD_KERNELS = {
    "loads_together": "together",
    "loads_split": "split",
}

#: the kernels the rule `loop_held` is shown on (`examples/checker/<kernel>.cu`, compiled with line information), each with its fixture
#: directory under `tests/checker/fixtures/rules/loop_held/`
_HELD_KERNELS = {
    "held_few": "few",
    "held_many": "many",
    "held_none": "none",
}

#: the kernels the rule `region_marks` is shown on (`examples/checker/regions/<fixture>.cu`, compiled with line information), each
#: with its fixture directory under `tests/checker/fixtures/rules/region_marks/` and a copy of its source in `kernel.sources/`
_REGION_KERNELS = ["marked", "gaps"]

#: the kernels the compiler-expansion rules (`expansion_*`) are shown on (`examples/checker/expansions/<kernel>.cu`, compiled with line
#: information), each with the rules whose fixture directory (`tests/checker/fixtures/rules/<rule>/<kernel>/`) holds its saved outputs
_EXPANSION_KERNELS = {
    "int_division": ["expansion_integer_division"],
    "int_clean": ["expansion_integer_division"],
    "wide_integer": ["expansion_wide_integer"],
    "wide_clean": ["expansion_wide_integer"],
    "float_division": ["expansion_float_division", "expansion_slow_call"],
    "double_division": ["expansion_float_division", "expansion_float_sqrt"],
    "float_sqrt": ["expansion_float_sqrt"],
    "float_reciprocal": ["expansion_float_reciprocal"],
    "transcendental": ["expansion_transcendental"],
    "float_clean": ["expansion_float_division", "expansion_float_sqrt", "expansion_float_reciprocal", "expansion_transcendental"],
    "slow_call": ["expansion_slow_call"],
}

def _fixture_copies():
    """The saved tool outputs of the compiled example kernels, by the folder each is laid out in: `{folder: [(built file, name)]}`."""
    out = {}
    base = "tests/checker/fixtures/"

    def add(folder, built, name):
        out.setdefault(base + folder, []).append((built, name))

    for kernel, fixture, exts in [
        ("steps", "example", ["sass", "cfg.dot", "res", "names", "ptxas"]),
        ("stages", "stages", ["sass", "cfg.dot", "res", "names", "ptxas"]),
        ("collectives", "collectives", ["sass", "cfg.dot", "res", "names"]),
        ("mma", "mma", ["sass", "cfg.dot", "res", "names"]),
    ]:
        for ext in exts:
            add(fixture, "//examples/checker:%s.%s" % (kernel, ext), "kernel." + ext)
    for kernel, rules in _STEP_RULE_KERNELS.items():
        for rule in rules:
            for ext in ["sass", "cfg.dot", "res", "names"]:
                add("rules/%s/%s" % (rule, kernel), "//examples/checker:%s.%s" % (kernel, ext), "kernel." + ext)
    for kernel, fixture in _HELD_KERNELS.items():
        for ext in ["sass", "cfg.dot", "res", "names", "lines"]:
            add("rules/loop_held/" + fixture, "//examples/checker:%s.%s" % (kernel, ext), "kernel." + ext)
    for kernel in _REGION_KERNELS:
        for ext in ["sass", "cfg.dot", "res", "names", "lines"]:
            add("rules/region_marks/" + kernel, "//examples/checker:regions_%s.%s" % (kernel, ext), "kernel." + ext)
        add("rules/region_marks/%s/kernel.sources" % kernel, "//examples/checker:regions/%s.cu" % kernel, kernel + ".cu")
    for kernel, fixture in _LOAD_KERNELS.items():
        for ext in ["sass", "cfg.dot", "res", "names"]:
            add("rules/load_behind_load/" + fixture, "//examples/checker:%s.%s" % (kernel, ext), "kernel." + ext)
    for kernel, rules in _EXPANSION_KERNELS.items():
        for rule in rules:
            for ext in ["sass", "cfg.dot", "res", "names", "lines"]:
                add("rules/%s/%s" % (rule, kernel), "//examples/checker:expansion_%s.%s" % (kernel, ext), "kernel." + ext)
    for ext in ["sass", "cfg.dot", "res", "names", "ptxas", "lines", "life", "inline"]:
        add("ranges", "//examples/checker:ranges." + ext, "kernel." + ext)
    add("notices", "//examples/checker:bound.ptxas", "bound.log")
    return out

def checker_fixtures():
    """The saved tool outputs of the compiled example kernels, built, and the filegroup `checker_fixtures_built` of them: each
    kernel's disassembly, graph, resources, names, build messages and line listing is the build's own output (`examples/checker/`,
    on the pinned toolkit), laid out where the checker's tests read their fixtures (`tests/checker/fixtures/<folder>/`)."""
    folders = _fixture_copies()
    for folder, files in folders.items():
        native.genrule(
            name = "fixtures_" + folder[len("tests/checker/fixtures/"):].replace("/", "_"),
            srcs = [built for built, _ in files],
            outs = [folder + "/" + name for _, name in files],
            cmd = "; ".join(["cp $(location %s) $(location %s)" % (built, folder + "/" + name) for built, name in files]),
        )
    native.filegroup(
        name = "checker_fixtures_built",
        srcs = [":fixtures_" + folder[len("tests/checker/fixtures/"):].replace("/", "_") for folder in folders],
    )
