package(default_visibility = ["//visibility:public"])

#: `ncu` at the root as the archive lays it out: the profiler `warpline run --profile` runs (`--toolkit` this root)
exports_files(["ncu"])

#: what a profiled session runs with: the launcher at the root, the 64-bit target directory it starts (its binary, the injection
#: and counter libraries) and the section and rule files `ncu` reads beside it; never the GUI (`host/`), the docs, the samples
#: or the other platforms' targets
filegroup(
    name = "profiler",
    srcs = ["ncu"] + glob(["target/linux-desktop-glibc_2_11_3-x64/**", "sections/**"]),
)
