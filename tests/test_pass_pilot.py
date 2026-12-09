import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import run_pass_pilot as pilot


class PassPilotTests(unittest.TestCase):
    def test_control_precedes_pipelines_that_may_generate_the_same_object(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pipelines.json"
            path.write_text(json.dumps({
                "variant": "default<O2>,function(instcombine)",
                "opt-O2": "default<O2>",
            }), encoding="utf-8")
            self.assertEqual(list(pilot.load_candidates(path)),
                             ["opt-O2", "variant", "clang-O2", "clang-O3"])

    @patch.object(pilot, "run_command")
    def test_output_verification_rejects_non_finite_arrays(self, run):
        run.return_value = (subprocess.CompletedProcess([], 0, b"0.100\n", b"0.00 -nan\n"), 0.1)
        with self.assertRaisesRegex(ValueError, "finite PolyBench"):
            pilot.output_digest(Path("example"), timeout=1)

    @patch.object(pilot, "kernel_time", return_value=0.05)
    def test_equivalent_candidates_use_control_samples_without_duplicate_measurements(self, timer):
        args = SimpleNamespace(seed=42, timeout=1, runs=3, preset="SMALL_DATASET")
        summaries = {
            "opt-O2": {"status": "pass", "timed_as": "opt-O2"},
            "variant": {"status": "pass", "timed_as": "opt-O2"},
        }
        rows = pilot.measure(args, "example", {"opt-O2": Path("control")}, summaries)
        self.assertEqual(timer.call_count, 4)  # One warm-up and three measurements.
        self.assertEqual(len(rows), 3)
        self.assertEqual(summaries["variant"]["median_runtime_s"], 0.05)
        self.assertEqual(summaries["variant"]["speedup_vs_opt_O2"], 1.0)

    @patch.object(pilot, "kernel_time", side_effect=(0.05, 0.05, RuntimeError("timeout")))
    def test_incomplete_candidate_does_not_get_a_runtime_summary(self, timer):
        args = SimpleNamespace(seed=42, timeout=1, runs=2, preset="SMALL_DATASET")
        summaries = {"opt-O2": {"status": "pass", "timed_as": "opt-O2"}}
        pilot.measure(args, "example", {"opt-O2": Path("control")}, summaries)
        self.assertEqual(summaries["opt-O2"]["status"], "timing_failed")
        self.assertNotIn("median_runtime_s", summaries["opt-O2"])


if __name__ == "__main__":
    unittest.main()
