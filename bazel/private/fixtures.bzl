"""THE CHECKER'S TEST FIXTURES THAT THE GRAPH BUILDS (`checker_fixtures`): the example kernels' tool outputs (`kernel_outputs`), laid out
as the tests read them, `<folder>/kernel.<extension>` of the fixtures' package (`tests/checker/fixtures/`), beside the saved ones."""

def _checker_fixtures_impl(ctx):
    outs = []
    for kernel, folders in ctx.attr.folders.items():
        name = kernel.label.name
        built = {f.basename: f for f in kernel[DefaultInfo].files.to_list()}
        exts = ctx.attr.exts[kernel].split(" ")
        for folder in folders.split(" "):
            for ext in exts:
                src = built.get("%s.%s" % (name, ext))
                if src == None:
                    fail("%s: %s has no output %s.%s" % (ctx.label, kernel.label, name, ext))
                out = ctx.actions.declare_file("%s/kernel.%s" % (folder, ext))
                ctx.actions.symlink(output = out, target_file = src)
                outs.append(out)
    for src, dest in ctx.attr.copies.items():
        out = ctx.actions.declare_file(dest)
        ctx.actions.symlink(output = out, target_file = src.files.to_list()[0])
        outs.append(out)
    return [DefaultInfo(files = depset(outs))]

checker_fixtures = rule(
    implementation = _checker_fixtures_impl,
    doc = "The example kernels' tool outputs laid out as `<folder>/kernel.<ext>`, and files copied to paths of this package.",
    attrs = {
        "folders": attr.label_keyed_string_dict(mandatory = True, doc = "each `kernel_outputs` target to the fixture folders (space separated) it is laid out in, under this package: `rules/<rule>/<kernel>`"),
        "exts": attr.label_keyed_string_dict(mandatory = True, doc = "each kernel to the outputs (space separated: `sass cfg.dot res names`, ...) laid out"),
        "copies": attr.label_keyed_string_dict(allow_files = True, doc = "files copied: each to its path under this package"),
    },
)
