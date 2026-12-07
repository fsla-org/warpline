"""A DIRECTORY OF COMPILED UNITS, as a rule that learns its units when the build runs makes one (a kernel's arms compiled by dynamic
actions): the example's stand-in copies given units into a directory, so `warpline_check`'s `binary_directories` has one to read
(`//examples/checker:directory_check`)."""

def _units_directory_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    ctx.actions.run_shell(
        inputs = ctx.files.srcs,
        outputs = [out],
        arguments = [out.path] + [f.path for f in ctx.files.srcs],
        command = 'set -euo pipefail; out="$1"; shift; mkdir -p "$out"; cp "$@" "$out"/',
        mnemonic = "UnitsDirectory",
    )
    return [DefaultInfo(files = depset([out]))]

units_directory = rule(
    implementation = _units_directory_impl,
    attrs = {"srcs": attr.label_list(allow_files = True, mandatory = True)},
    doc = "The given files copied into one directory, the target's single output.",
)
