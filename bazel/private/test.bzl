"""WARPLINE'S OWN TESTS, tagged and sized by construction (docs/rules/build/bazel.md, rule 12): `warpline_py_test` is a Python test whose
tier tag (`unit`: one module read alone; `integration`: a test across packages or on build outputs) and `size` the caller
states, and `warpline_py_tests` one such test a file, each `<name>.<file's stem>` and selectable alone."""

load("@rules_python//python:defs.bzl", "py_test")

TIERS = ["unit", "integration"]

def _warpline_py_test_impl(name, visibility, tier, size, srcs, main, args, data, deps, imports, tags, timeout, env):
    py_test(
        name = name,
        srcs = srcs,
        main = main or srcs[0],
        args = args,
        data = data,
        deps = deps,
        imports = imports,
        size = size,
        tags = tags + [tier],
        timeout = timeout or None,
        env = env,
        visibility = visibility,
    )

warpline_py_test = macro(
    implementation = _warpline_py_test_impl,
    attrs = {
        "tier": attr.string(mandatory = True, values = TIERS, configurable = False, doc = "the tier tag the test carries"),
        "size": attr.string(mandatory = True, values = ["small", "medium", "large", "enormous"], configurable = False),
        "srcs": attr.label_list(mandatory = True, allow_files = [".py"], configurable = False),
        "main": attr.label(allow_single_file = [".py"], configurable = False),
        "args": attr.string_list(configurable = False),
        "data": attr.label_list(allow_files = True, configurable = False),
        "deps": attr.label_list(configurable = False),
        "imports": attr.string_list(configurable = False),
        "tags": attr.string_list(configurable = False),
        "timeout": attr.string(configurable = False),
        "env": attr.string_dict(configurable = False),
    },
)

def _warpline_py_tests_impl(name, visibility, tier, size, tests, srcs, data, deps, imports, tags):
    for test in tests:
        py_test(
            name = "%s.%s" % (name, test.name.rsplit("/", 1)[-1].removesuffix(".py")),
            srcs = [test] + srcs,
            main = test,
            data = data,
            deps = deps,
            imports = imports,
            size = size,
            tags = tags + [tier],
            visibility = visibility,
        )

warpline_py_tests = macro(
    implementation = _warpline_py_tests_impl,
    attrs = {
        "tier": attr.string(mandatory = True, values = TIERS, configurable = False),
        "size": attr.string(mandatory = True, values = ["small", "medium", "large", "enormous"], configurable = False),
        "tests": attr.label_list(mandatory = True, allow_files = [".py"], configurable = False, doc = "the test files, one test each"),
        "srcs": attr.label_list(allow_files = [".py"], configurable = False, doc = "the files every test beside its own"),
        "data": attr.label_list(allow_files = True, configurable = False),
        "deps": attr.label_list(configurable = False),
        "imports": attr.string_list(configurable = False),
        "tags": attr.string_list(configurable = False),
    },
)
