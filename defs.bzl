"""WARPLINE'S BUILD RULES AND MACROS, re-exported: the one file a workspace loads them from. Each family is a file of its own
under `bazel/private/`; this file defines nothing.

- the checker (`warpline_check_test`, `warpline_check`, `warpline_check_actions`, `warpline_compare_test`,
  `WARPLINE_CHECK_ATTRS`): `bazel/private/checker.bzl`
- the floor's bound as a build action (`warpline_floor_bound`), and a kernel's time (a timing session's output) against its
  work function's floor (`warpline_floor_test`) and against a session's run's floor (`warpline_run_floor_test`) as tests:
  `bazel/private/floor.bzl`
- a card's generated facts header for the pricing primitive (`warpline_card_header`): `bazel/private/pricing.bzl`
- an architecture's probe program and the CUDA toolchain it is built with (`warpline_rates_probe`, `warpline_cuda_toolchain`):
  `bazel/private/probe.bzl`
- a session (one build under one setting of the instruments, on fsla-devtools' harness: `warpline_session`) and an overlap of
  sessions into one view (`warpline_overlap`): `bazel/private/session.bzl`
- a built library's line listing and SASS (`warpline_listing`): `bazel/private/listing.bzl`; one kernel arm's instructions by region
  with their source lines, read from that listing (`warpline_sass`): `bazel/private/sass.bzl`

    load("@warpline//:defs.bzl", "warpline_check_test")
"""

load(
    "//bazel/private:checker.bzl",
    _WARPLINE_CHECK_ATTRS = "WARPLINE_CHECK_ATTRS",
    _warpline_check = "warpline_check",
    _warpline_check_actions = "warpline_check_actions",
    _warpline_check_test = "warpline_check_test",
    _warpline_compare_test = "warpline_compare_test",
)
load(
    "//bazel/private:floor.bzl",
    _warpline_floor_bound = "warpline_floor_bound",
    _warpline_floor_test = "warpline_floor_test",
    _warpline_run_floor_test = "warpline_run_floor_test",
)
load("//bazel/private:listing.bzl", _warpline_listing = "warpline_listing")
load("//bazel/private:sass.bzl", _warpline_sass = "warpline_sass")
load("//bazel/private:pricing.bzl", _warpline_card_header = "warpline_card_header")
load("//bazel/private:session.bzl", _warpline_overlap = "warpline_overlap", _warpline_session = "warpline_session")
load(
    "//bazel/private:probe.bzl",
    _warpline_cuda_toolchain = "warpline_cuda_toolchain",
    _warpline_rates_probe = "warpline_rates_probe",
)

WARPLINE_CHECK_ATTRS = _WARPLINE_CHECK_ATTRS
warpline_check = _warpline_check
warpline_check_actions = _warpline_check_actions
warpline_check_test = _warpline_check_test
warpline_compare_test = _warpline_compare_test
warpline_floor_bound = _warpline_floor_bound
warpline_floor_test = _warpline_floor_test
warpline_run_floor_test = _warpline_run_floor_test
warpline_card_header = _warpline_card_header
warpline_listing = _warpline_listing
warpline_sass = _warpline_sass
warpline_cuda_toolchain = _warpline_cuda_toolchain
warpline_rates_probe = _warpline_rates_probe
warpline_session = _warpline_session
warpline_overlap = _warpline_overlap
