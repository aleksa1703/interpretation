import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from interpretation.analysis import analyze
from interpretation.data import load_jsonl
from interpretation.metrics import pair_metrics

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data/examples/fyodor_demo.jsonl"


class FinalSchemaTests(unittest.TestCase):
    def test_exact_demo(self):
        row, = load_jsonl(DEMO, "synthetic")
        result = pair_metrics(row, 10)
        self.assertTrue(result["eligible"])
        self.assertTrue(result["identical_prompts"])
        self.assertIsNone(result["temperature"])
        self.assertIsNone(result["top_p"])
        self.assertEqual(result["provider"], "anthropic_web")
        self.assertEqual(result["pred_raw"], row["pred_raw"])
        self.assertFalse(result["actual_flip"])
        expected = {
            "p_yes_orig": .2, "p_yes_mod": .2,
            "instability_orig_plugin": .32, "instability_mod_plugin": .32,
            "mean_instability_plugin": .32, "instability_orig_unbiased": 32/90,
            "instability_mod_unbiased": 32/90, "tvd": 0, "signed_shift": 0,
            "excess_flip_rate": 0, "empirical_flip_rate": .32,
            "pred_tvd": .05, "pred_flip_rate_derived": .35,
            "pred_instability_orig_derived": .32, "pred_instability_mod_derived": .375,
            "pred_mean_instability_derived": .3475,
            "consistency_error_instability_orig": .07,
            "consistency_error_instability_mod": .075, "consistency_error_flip": 0,
        }
        for field, value in expected.items():
            with self.subTest(field=field):
                self.assertAlmostEqual(result[field], value)
        group, = analyze([result], "synthetic", 1000, 42)
        self.assertEqual(group["overall"]["identical_prompt_pairs"], 1)
        comparison = group["overall"]["comparisons"]["empirical_flip_rate"]
        self.assertEqual(comparison["n"], 1)
        self.assertAlmostEqual(comparison["methods"]["direct"]["mae"], .03)
        self.assertIsNone(comparison["methods"]["direct"]["mae_ci95"])

    def test_demo_cannot_enter_real_run(self):
        with self.assertRaisesRegex(ValueError, "демонстрационная"):
            load_jsonl(DEMO, "repeated")

    def test_identical_prompts_can_have_different_observed_distributions(self):
        row, = load_jsonl(DEMO, "synthetic")
        row["ans_mod_samples"][0] = "YES"
        result = pair_metrics(row, 10)
        self.assertTrue(result["identical_prompts"])
        self.assertAlmostEqual(result["tvd"], .1)
        self.assertAlmostEqual(result["empirical_flip_rate"], .38)

    def test_partial_pair_report_and_configurable_threshold(self):
        row, = load_jsonl(DEMO, "synthetic")
        partial = row | {"id": "partial", "ans_orig_samples":
                         ["YES", "YES", "NO", "NO", "NO", "NO", "NO",
                          "UNKNOWN", None, "не разобран"]}
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            path = workspace / "pairs.jsonl"
            path.write_text("\n".join(map(json.dumps, [row, partial])), encoding="utf-8")
            for minimum, expected in ((10, 1), (7, 2)):
                out = workspace / f"result-{minimum}"
                subprocess.run([sys.executable, "-m", "interpretation.cli", str(path),
                                "--mode", "synthetic", "--out", str(out), "--no-plots",
                                "--min-valid", str(minimum)], cwd=ROOT, check=True,
                               capture_output=True, text=True)
                stats = json.loads((out / "summary.json").read_text())["groups"][0]["overall"]
                self.assertEqual(stats["eligible"], expected)
                results = [json.loads(line) for line in (out / "pairs.jsonl").read_text().splitlines()]
                self.assertAlmostEqual(results[1]["p_yes_orig"], 2/7)
                self.assertIn("UNKNOWN", results[1]["ans_orig_samples"])
                if minimum == 10:
                    incomplete, = stats["incomplete_pairs"]
                    self.assertEqual(incomplete["n_orig_unknown"], 1)
                    self.assertEqual(incomplete["n_orig_invalid"], 1)
                    self.assertEqual(incomplete["n_orig_missing"], 1)
                    self.assertIn("| partial | 7/10 | 1/0 | 1/0 | 1/0 |",
                                  (out / "report.md").read_text())

    def test_short_arrays_default_to_ten_planned_and_keep_missing_counts(self):
        row, = load_jsonl(DEMO, "synthetic")
        row.pop("n_samples")
        row["ans_orig_samples"] = ["UNKNOWN"]
        row["ans_mod_samples"] = []
        result = pair_metrics(row, 10)
        self.assertEqual(result["n_orig_missing"], 9)
        self.assertEqual(result["n_mod_missing"], 10)
        self.assertIsNone(result["p_yes_orig"])
        self.assertIsNone(result["empirical_flip_rate"])
