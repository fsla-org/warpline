"""A KERNEL'S STORED TIME (`bazel/stored_time.py`, `warpline_floor_test`): a stored session's one member's median GPU time and the
clock it ran at, and its refusals; the records directory found among the handed files. The store's reader is fsla-devtools',
run where the workspace's environment holds it, never here."""
import unittest
from pathlib import Path

import stored_time


def session(samples, members=None, clock=None):
    return {"run": "r1", "members": members if members is not None else [{"id": 0, "owner": "//k:time", "status": "ok"}],
            "samples": samples, "clock": clock if clock is not None else {"before": 1.9, "after": 2.1}}


class StoredTime(unittest.TestCase):
    def test_the_median_gpu_time_and_the_mean_clock(self):
        got = stored_time.time_of(session([{"member": 0, "ms": 1.0, "gpu_ms": 0.002}, {"member": 0, "ms": 1.0, "gpu_ms": 0.004},
                                           {"member": 0, "ms": 1.0, "gpu_ms": 0.003}]), "@ws//k:time")
        self.assertEqual(got, {"ns": 3000.0, "clock_ghz": 2.0, "run": "r1", "member": "//k:time"})
        #: a session from before the one stopwatch: its replayed launch's time
        self.assertEqual(stored_time.time_of(session([{"member": 0, "ms": 0.005}]), "@ws//k:time")["ns"], 5000.0)

    def test_refusals(self):
        for bad, said in ((session([], members=[]), "timed 0 members"),
                          (session([], members=[{"id": 0, "owner": "o", "status": "failed", "error": "e"}]), "failed: e"),
                          (session([{"member": 0, "ms": 1.0, "gpu_ms": None}]), "traced nothing"),
                          (session([{"member": 0, "ms": 1.0}], clock={}), "read no clock"),
                          (session([]), "holds no samples")):
            with self.assertRaises(SystemExit) as e:
                stored_time.time_of(bad, "@ws//k:time")
            self.assertIn(said, str(e.exception))

    def test_the_records_directory_of_the_handed_files(self):
        files = [Path("external/data+/records/ws/k/time/r1.json"), Path("external/data+/records/ws/k/time/r1/session.json")]
        self.assertEqual(stored_time.records_root(files), Path("external/data+/records"))
        self.assertIsNone(stored_time.records_root([]))


if __name__ == "__main__":
    unittest.main()
