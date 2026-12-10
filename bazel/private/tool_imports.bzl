"""A TOOL'S DECLARED INPUTS READ ALONE: what a tool run as an action imports must be among the files the action declares, so a
tool's imports are held against a tree of exactly those files (`tests/test_tool_imports.py`).

`runfiles_files`: the files of a target and of its runfiles (every module its dependencies carry, their data) as the target's own
files, which is what a rule that takes files by label (`instrument`'s `data`) lays out in its tree: a Python library's own files
are its sources alone, so a tool that lists a library by label sees none of the modules the library depends on.

`tool_imports_test`: the test of one tool: `inputs` are the labels the tool's action declares, `modules` what the tool imports (its
entry, the modules its command assembles, those it imports inside a function), each imported in a tree holding only the files of
`inputs`."""

load(":test.bzl", "warpline_py_test")

def _runfiles_files_impl(ctx):
    files = []
    for tool in ctx.attr.tools:
        files.append(tool[DefaultInfo].files)
        files.append(tool[DefaultInfo].default_runfiles.files)
    return [DefaultInfo(files = depset(transitive = files))]

runfiles_files = rule(
    implementation = _runfiles_files_impl,
    doc = "the files of its `tools` and of their runfiles, as its own files",
    attrs = {"tools": attr.label_list(mandatory = True, doc = "the targets whose files and runfiles it holds")},
)

def _tool_imports_test_impl(name, visibility, inputs, modules, script):
    warpline_py_test(
        name = name,
        size = "small",
        srcs = [script],
        args = ["--module=%s" % module for module in modules] + ["--"] + ["$(rootpaths %s)" % label for label in inputs],
        data = inputs,
        main = script,
        tier = "integration",
        visibility = visibility,
    )

tool_imports_test = macro(
    implementation = _tool_imports_test_impl,
    doc = "the imports of a tool run as an action, each imported in a tree of the action's declared inputs alone",
    attrs = {
        "inputs": attr.label_list(mandatory = True, configurable = False, doc = "the labels the tool's action declares as inputs"),
        "modules": attr.string_list(mandatory = True, configurable = False, doc = "the modules the tool imports, each imported"),
        "script": attr.label(mandatory = True, allow_single_file = [".py"], configurable = False, doc = "the test's file"),
    },
)
