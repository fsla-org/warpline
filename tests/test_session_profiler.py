"""A PROFILED SESSION'S PROFILER (`warpline_session`, bazel/private/session.bzl): a session declared with no `ncu` has, among its
inputs in the graph, the pinned Nsight Compute of warpline's own repository -- the repository MODULE.bazel declares as
`@nsight_compute` -- and no other."""
import sys
import unittest
from pathlib import Path

INPUTS = Path(sys.argv.pop(1)).read_text().split()


class SessionProfiler(unittest.TestCase):
    def test_a_profiled_session_with_no_ncu_resolves_the_profiler_and_its_files_from_warplines_repository(self):
        self.assertTrue(any(i.endswith("//tests:profiled_example") for i in INPUTS))
        profiler = sorted(i for i in INPUTS if "nsight_compute" in i)
        self.assertEqual([i.rpartition("//")[2] for i in profiler], [":ncu", ":profiler"])
        #: one repository, the module's own (declared by `use_repo_rule`), never a consumer's or fsla-devtools' extension's
        self.assertEqual(len({i.rpartition("//")[0] for i in profiler}), 1)
        self.assertNotIn("environment", profiler[0])


if __name__ == "__main__":
    unittest.main()
