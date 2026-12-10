"""THE FLOOR ON A CARD'S RECORDED RUNS (`warpline_floor_fixtures`): one test a device whose runs `tests/floor/record.py` kept under
`fixtures/<device>/`, at the device's shipped facts: `<name>.<device>`."""

load("@rules_python//python:defs.bzl", "py_test")

def _warpline_floor_fixtures_impl(name, visibility, devices, cards, script, work, deps, data, size, tags):
    for device, card in zip(devices, cards):
        py_test(
            name = "%s.%s" % (name, device),
            srcs = [script],
            main = script,
            args = ["tests/floor/fixtures/" + device, "$(rootpath %s)" % card, "$(rootpaths %s)" % work],
            data = data + [card, work],
            deps = deps,
            size = size,
            tags = tags + ["unit"],
            visibility = visibility,
        )

warpline_floor_fixtures = macro(
    implementation = _warpline_floor_fixtures_impl,
    attrs = {
        "devices": attr.string_list(mandatory = True, configurable = False, doc = "the devices whose runs are kept, each a folder of the fixtures"),
        "cards": attr.label_list(mandatory = True, allow_files = True, configurable = False, doc = "each device's shipped facts file, in the devices' order"),
        "script": attr.label(mandatory = True, allow_single_file = [".py"], configurable = False, doc = "the test"),
        "work": attr.label(mandatory = True, configurable = False, doc = "every kernel's work declaration"),
        "deps": attr.label_list(configurable = False),
        "data": attr.label_list(allow_files = True, configurable = False, doc = "the recorded runs"),
        "size": attr.string(mandatory = True, values = ["small", "medium", "large", "enormous"], configurable = False),
        "tags": attr.string_list(configurable = False),
    },
)
