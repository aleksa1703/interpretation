"""Summaries and paired comparisons for one experimental condition at a time."""

from collections import defaultdict
from math import sqrt
from random import Random
from statistics import mean, median, stdev

from .baselines import MODEL_PREDICTIONS, comparable_predictions
from .data import CONDITION_FIELDS, condition

OBSERVED = (
    "p_yes_orig", "p_yes_mod", "instability_orig_plugin", "instability_mod_plugin",
    "instability_orig_unbiased", "instability_mod_unbiased", "mean_instability_plugin",
    "empirical_flip_rate", "tvd", "signed_shift", "excess_flip_rate",
    "consistency_error_instability_orig", "consistency_error_instability_mod",
    "consistency_error_flip",
)


def bootstrap_mean(values, iterations, seed):
    if len(values) < 2 or not iterations:
        return None
    rng = Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(iterations))

    def percentile(fraction):
        position = fraction * (len(means) - 1)
        lower = int(position)
        upper = min(lower + 1, len(means) - 1)
        return means[lower] + (position - lower) * (means[upper] - means[lower])

    return [percentile(0.025), percentile(0.975)]


def describe(values, iterations, seed):
    return {
        "n": len(values),
        "mean": mean(values) if values else None,
        "median": median(values) if values else None,
        "sd": stdev(values) if len(values) >= 2 else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "mean_ci95": bootstrap_mean(values, iterations, seed),
    }


def _errors(observed, predicted, iterations, seed):
    differences = [estimate - actual for actual, estimate in zip(observed, predicted)]
    absolute = [abs(error) for error in differences]
    return {
        "mae": mean(absolute) if absolute else None,
        "rmse": sqrt(mean(error ** 2 for error in differences)) if differences else None,
        "bias": mean(differences) if differences else None,
        "mae_ci95": bootstrap_mean(absolute, iterations, seed),
    }


def _summarize(rows, iterations, seed):
    eligible = [row for row in rows if row["eligible"]]
    description = {
        field: describe([row[field] for row in eligible if row[field] is not None], iterations, seed)
        for field in OBSERVED
    }
    comparisons = {}
    for field in MODEL_PREDICTIONS:
        ids, observed, predictions = comparable_predictions(eligible, field)
        comparisons[field] = {
            "n": len(ids), "pair_ids": ids,
            "methods": {name: _errors(observed, values, iterations, seed)
                        for name, values in predictions.items()},
        }
    count_fields = [f"n_{side}_{status}" for side in ("orig", "mod")
                    for status in ("valid", "unknown", "invalid", "missing")]
    counts = {field: sum(row[field] for row in rows) for field in count_fields}
    incomplete = [
        {field: row[field] for field in ("id", "n_samples", *count_fields)}
        for row in rows if not row["eligible"]
    ]
    return {
        "n": len(rows), "eligible": len(eligible), "excluded": len(rows) - len(eligible),
        "answer_counts": counts,
        "incomplete_pairs": incomplete,
        "identical_prompt_pairs": sum(row["identical_prompts"] for row in rows),
        "invalid_predictions": sum(len(row["invalid_predictions"]) for row in rows),
        "inconsistent_predictions": sum(len(row["inconsistent_predictions"]) for row in rows),
        "descriptive": description, "comparisons": comparisons,
    }


def analyze(rows, mode, iterations, seed):
    groups = defaultdict(list)
    for row in rows:
        key = (row["model"],) if mode == "legacy" else condition(row)
        groups[key].append(row)
    summary = []
    for key, group in groups.items():
        categories = defaultdict(list)
        for row in group:
            categories[row["change_type"]].append(row)
        if mode == "legacy":
            summarize = legacy_summary
            metadata = {"model": key[0]}
        else:
            def summarize(records):
                return _summarize(records, iterations, seed)
            metadata = dict(zip(CONDITION_FIELDS, key))
        summary.append({"condition": metadata, "overall": summarize(group),
                        "by_change_type": {name: summarize(records)
                                           for name, records in sorted(categories.items())}})
    return summary


def legacy_summary(rows):
    result = {"n": len(rows)}
    for field in ("observed_flip_recomputed", "joint_flip_recomputed", "self_prediction_correct",
                  "observed_flag_matches", "joint_flag_matches"):
        values = [row[field] for row in rows if row[field] is not None]
        result[field] = {"n": len(values), "true": sum(values)}
    return result
