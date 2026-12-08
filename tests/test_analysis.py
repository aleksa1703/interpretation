import unittest

from interpretation.baselines import comparable_predictions


class ComparisonTests(unittest.TestCase):
    def test_alignment_and_stability_baseline(self):
        rows = [
            dict(id="complete", instability_orig_plugin=.3, pred_instability_orig=.2,
                 pred_instability_orig_derived=.4),
            dict(id="partial", instability_orig_plugin=.1, pred_instability_orig=None,
                 pred_instability_orig_derived=.4),
        ]
        ids, observed, predictions = comparable_predictions(rows, "instability_orig_plugin")
        self.assertEqual(ids, ["complete"])
        self.assertEqual(observed, [.3])
        self.assertEqual(predictions, {
            "direct": [.2], "derived": [.4], "constant": [.5], "stability": [0.0],
        })


class SummaryTests(unittest.TestCase):
    def test_errors_and_bootstrap(self):
        from interpretation.analysis import _errors, bootstrap_mean

        result = _errors([.25, .75], [.5, .5], 30, 42)
        self.assertEqual(result, {"mae": .25, "rmse": .25, "bias": 0, "mae_ci95": [.25, .25]})
        self.assertIsNone(bootstrap_mean([.5], 30, 42))

    def test_bootstrap_orders_nonconstant_percentiles(self):
        from interpretation.analysis import bootstrap_mean

        self.assertEqual(bootstrap_mean([0, 1], 1000, 42), [0, 1])
        self.assertAlmostEqual(bootstrap_mean([0, 1], 1, 42)[0], .5)

    def test_conditions_and_exclusions(self):
        from interpretation.analysis import analyze
        from interpretation.metrics import pair_metrics
        from test_core import example

        rows = [pair_metrics(example(), 10),
                pair_metrics(example(id="p2", ans_orig_samples=["YES"]), 10),
                pair_metrics(example(temperature=0.1), 10)]
        groups = analyze(rows, "synthetic", 0, 42)
        self.assertEqual(len(groups), 2)
        first = groups[0]["overall"]
        self.assertEqual(first["eligible"], 1)
        self.assertEqual(first["descriptive"]["tvd"]["n"], 1)
        self.assertEqual(first["comparisons"]["tvd"]["n"], 0)
