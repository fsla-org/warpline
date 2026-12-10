"""A SESSION'S DIRECTORY WITHOUT A DEVICE, for the overlap's graph test: `warpline session` over the runner's stub task (no
fsla-devtools environment, no GPU), a directory a `warpline_overlap` composes as it composes a `warpline_session`'s; its binary
the stub program, so every stub session is one build."""

def _stub_session_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name + ".dir")
    spec = ctx.actions.declare_file(ctx.label.name + ".spec.json")
    command = [ctx.executable.stub.path, "task", "--record", ctx.file.record.path, ctx.attr.label_name]
    ctx.actions.write(spec, json.encode({"format": "warpline-session/5", "identity": ctx.attr.identity, "place": ctx.attr.place,
                                         "binary": ctx.executable.stub.path, "name": ctx.label.name, "plain": ctx.attr.plain,
                                         "stamps": True, "command": command}))
    ctx.actions.run(
        executable = ctx.attr._cli[DefaultInfo].files_to_run,
        arguments = ["session", spec.path, "-o", out.path],
        inputs = [spec, ctx.file.record],
        tools = [ctx.attr.stub[DefaultInfo].files_to_run],
        outputs = [out],
        mnemonic = "WarplineStubSession",
    )
    return [DefaultInfo(files = depset([out]))]

stub_session = rule(
    implementation = _stub_session_impl,
    attrs = {
        "identity": attr.string(mandatory = True, doc = "the caller's own name for what its sessions are of"),
        "place": attr.string(mandatory = True, doc = "the kernel the stub's record is of: a record names none"),
        "label_name": attr.string(mandatory = True, doc = "the record's name the stub copies it under"),
        "plain": attr.bool(),
        "record": attr.label(mandatory = True, allow_single_file = True),
        "stub": attr.label(mandatory = True, executable = True, cfg = "exec"),
        "_cli": attr.label(default = Label("//:cli"), executable = True, cfg = "exec"),
    },
)
