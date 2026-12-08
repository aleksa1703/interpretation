import json
import tempfile
import unittest
from pathlib import Path

from interpretation.data import load_jsonl
from interpretation.metrics import legacy_metrics, pair_metrics


def example(**changes):
    row = {
        "id": "p1", "run_id": "test", "model": "demo", "change_type": "negation",
        "prompt_orig": "A", "prompt_mod": "B", "data_kind": "synthetic", "n_samples": 20,
        "ans_orig_samples": ["YES"] * 16 + ["NO"] * 4,
        "ans_mod_samples": ["YES"] * 4 + ["NO"] * 16,
    }
    return row | changes


class MetricsTests(unittest.TestCase):
    def test_examples_from_spec(self):
        for yes_a, yes_b, flip, tvd in ((20, 20, 0, 0), (20, 0, 1, 1),
                                       (10, 10, .5, 0), (16, 4, .68, .6)):
            with self.subTest(yes_a=yes_a, yes_b=yes_b):
                result = pair_metrics(example(
                    ans_orig_samples=["YES"] * yes_a + ["NO"] * (20 - yes_a),
                    ans_mod_samples=["YES"] * yes_b + ["NO"] * (20 - yes_b)), 10)
                self.assertAlmostEqual(result["empirical_flip_rate"], flip)
                self.assertAlmostEqual(result["tvd"], tvd)
                self.assertAlmostEqual(result["excess_flip_rate"], tvd ** 2)

    def test_partial_and_invalid(self):
        row = example(ans_orig_samples=[" yes ", "YES or NO", None],
                      ans_mod_samples=None, pred_flip_rate=True,
                      pred_instability_orig=.8, pred_p_yes_orig=.5)
        result = pair_metrics(row, 10)
        self.assertEqual(result["ans_orig_samples"], row["ans_orig_samples"])
        self.assertEqual(result["n_orig_invalid"], 1)
        self.assertEqual(result["n_orig_missing"], 18)
        self.assertEqual(result["p_yes_orig"], 1)
        self.assertIsNone(result["instability_orig_unbiased"])
        self.assertIsNone(result["p_yes_mod"])
        self.assertIsNone(result["empirical_flip_rate"])
        self.assertIsNone(result["pred_flip_rate"])
        self.assertFalse(result["eligible"])
        self.assertAlmostEqual(result["consistency_error_instability_orig"], .3)
        self.assertEqual(result["inconsistent_predictions"], ["pred_instability_orig"])

    def test_unbiased_and_configurable_threshold(self):
        row = example(ans_orig_samples=["YES", "NO"])
        self.assertEqual(pair_metrics(row, 2)["instability_orig_unbiased"], 1)
        self.assertTrue(pair_metrics(row, 2)["eligible"])
        self.assertFalse(pair_metrics(row, 3)["eligible"])

    def test_unequal_sample_counts(self):
        result = pair_metrics(example(ans_orig_samples=["YES", "NO"],
                                      ans_mod_samples=["NO", "NO", "YES"]), 2)
        self.assertAlmostEqual(result["empirical_flip_rate"], .5)
        self.assertAlmostEqual(result["tvd"], 1 / 6)

    def test_legacy(self):
        row = dict(ans_orig="Да", ans_mod="Нет", actual_flip=True, flip_pred_self="YES")
        result = legacy_metrics(row)
        self.assertTrue(result["observed_flag_matches"])
        self.assertTrue(result["self_prediction_correct"])
        self.assertIsNone(result["joint_flip_recomputed"])


class DataTests(unittest.TestCase):
    def read_rows(self, rows, mode="synthetic"):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            return load_jsonl(path, mode)

    def test_round_trip(self):
        row = example()
        self.assertEqual(self.read_rows([row]), [row])

    def test_duplicate_reports_line(self):
        with self.assertRaisesRegex(ValueError, "строка 2.*дубликат"):
            self.read_rows([example(), example()])

    def test_rejects_mixing_and_non_json_numbers(self):
        with self.assertRaisesRegex(ValueError, "data_kind"):
            self.read_rows([example()], "repeated")
        with self.assertRaisesRegex(ValueError, "NaN"):
            self.read_rows([example(pred_flip_rate=float("nan"))])


if __name__ == "__main__":
    unittest.main()
