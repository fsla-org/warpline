"""`warpline_sass`: ONE KERNEL ARM'S INSTRUCTIONS as a build output (`<name>.sass.txt`), read from a line listing alone
(`warpline lines --lines LISTING --kernel REGEX`, docs/guides/checking.md): the arm the regex names, its instructions in address
order grouped by the sources' `@region` markers, each with its innermost source line, the cold ones marked, the listing's encodings,
marks and padding left out. A consumer declares one target an arm (or an arm and a region) and reads the text like any other source.
The listing is `warpline_listing`'s (`<name>.lines`); the demangler is the workspace's toolkit's, never the machine's."""

def _toolkit_root(files):
    """The root of the toolkit whose files these are: the directory above its `bin/cuobjdump`."""
    for file in files:
        if file.path.endswith("/bin/cuobjdump"):
            return file.path[:-len("/bin/cuobjdump")]
    fail("warpline_sass: the toolkit has no bin/cuobjdump")

def _sass_impl(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".sass.txt")
    args = ctx.actions.args()
    args.add("lines")
    args.add("--lines", ctx.file.listing)
    args.add("--kernel", ctx.attr.kernel)
    args.add("--toolkit", _toolkit_root(ctx.files.toolkit))
    args.add("--source-root", ".")
    if ctx.attr.region:
        args.add("--region", ctx.attr.region)
    if ctx.attr.frames:
        args.add("--frames")
    ctx.actions.run_shell(
        command = 'set -euo pipefail; cli="$1"; out="$2"; shift 2; "$cli" "$@" > "$out"',
        arguments = [ctx.executable._warpline_cli.path, out.path, args],
        inputs = depset([ctx.file.listing] + ctx.files.sources, transitive = [depset(ctx.files.toolkit)]),
        tools = [ctx.executable._warpline_cli],
        outputs = [out],
        mnemonic = "WarplineSass",
        progress_message = "warpline sass %{label}",
    )
    return [DefaultInfo(files = depset([out]))]

warpline_sass = rule(
    implementation = _sass_impl,
    attrs = {
        "listing": attr.label(mandatory = True, allow_single_file = True, doc = "the line listing (`warpline_listing`'s `<name>.lines`)"),
        "kernel": attr.string(mandatory = True, doc = "a regex searched in the listing's functions' demangled and mangled names; it must name exactly one (a kernel arm)"),
        "region": attr.string(doc = "the one `@region` printed (or `other`); default: every region"),
        "frames": attr.bool(default = False, doc = "each instruction's whole inline chain, not its innermost source line alone"),
        "sources": attr.label_list(allow_files = True, doc = "the sources the listing names: their `@region` markers are the kernel's regions (read under the working directory)"),
        "toolkit": attr.label(mandatory = True, allow_files = True, cfg = "exec", doc = "the workspace's CUDA toolkit's files, whose `bin/` holds `cu++filt`"),
        "_warpline_cli": attr.label(default = Label("//:checker_cli"), executable = True, cfg = "exec"),
    },
    doc = "One kernel arm's instructions by region with their source lines (`<name>.sass.txt`), from a line listing alone.",
)
