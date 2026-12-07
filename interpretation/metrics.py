"""Metrics for one pair; no file access or API calls."""

from statistics import mean

from .data import DEFAULT_SAMPLES, PREDICTIONS, normalize_answer, probability


def distribution_metrics(p, q):
    """Compare two binary distributions given their YES probabilities."""
    return {
        "empirical_flip_rate": p * (1 - q) + (1 - p) * q,
        "tvd": abs(p - q),
        "signed_shift": q - p,
    }


def instability(p):
    return 2 * p * (1 - p)


def _answer_metrics(row, side, result):
    raw = row.get(f"ans_{side}_samples") or []
    labels = [normalize_answer(value) for value in raw]
    yes, no = labels.count("YES"), labels.count("NO")
    valid = yes + no
    unknown = sum(isinstance(value, str) and value.strip().upper() == "UNKNOWN" for value in raw)
    blank = raw.count(None)
    p = yes / valid if valid else None
    result.update({
        f"n_{side}_valid": valid,
        f"n_{side}_yes": yes,
        f"n_{side}_unknown": unknown,
        f"n_{side}_invalid": len(raw) - valid - unknown - blank,
        f"n_{side}_missing": result["n_samples"] - len(raw) + blank,
        f"p_yes_{side}": p,
        f"instability_{side}_plugin": instability(p) if p is not None else None,
        f"instability_{side}_unbiased": (
            2 * yes * no / (valid * (valid - 1)) if valid >= 2 else None
        ),
    })
    return p


def pair_metrics(row, min_valid):
    result = dict(row)
    result["n_samples"] = row.get("n_samples", DEFAULT_SAMPLES)
    result["identical_prompts"] = row["prompt_orig"] == row["prompt_mod"]
    p = _answer_metrics(row, "orig", result)
    q = _answer_metrics(row, "mod", result)
    result["eligible"] = min(result["n_orig_valid"], result["n_mod_valid"]) >= min_valid
    for name in ("empirical_flip_rate", "tvd", "signed_shift", "mean_instability_plugin",
                 "excess_flip_rate"):
        result[name] = None
    if p is not None and q is not None:
        result.update(distribution_metrics(p, q))
        result["mean_instability_plugin"] = mean((instability(p), instability(q)))
        result["excess_flip_rate"] = result["empirical_flip_rate"] - result["mean_instability_plugin"]

    raw_predictions = {name: row.get(name) for name in PREDICTIONS}
    result["raw_predictions"] = raw_predictions
    for name, value in raw_predictions.items():
        result[name] = probability(value)
    result["invalid_predictions"] = [
        name for name, value in raw_predictions.items()
        if value is not None and result[name] is None
    ]
    result["inconsistent_predictions"] = []
    for side in ("orig", "mod"):
        predicted_yes = result[f"pred_p_yes_{side}"]
        direct = result[f"pred_instability_{side}"]
        result[f"pred_instability_{side}_derived"] = (
            instability(predicted_yes) if predicted_yes is not None else None
        )
        if direct is not None and direct > 0.5:
            result["inconsistent_predictions"].append(f"pred_instability_{side}")
    pred_p, pred_q = result["pred_p_yes_orig"], result["pred_p_yes_mod"]
    result.update(pred_tvd=None, pred_flip_rate_derived=None, pred_mean_instability_derived=None)
    if pred_p is not None and pred_q is not None:
        derived = distribution_metrics(pred_p, pred_q)
        result["pred_tvd"] = derived["tvd"]
        result["pred_flip_rate_derived"] = derived["empirical_flip_rate"]
        result["pred_mean_instability_derived"] = mean((instability(pred_p), instability(pred_q)))
    for metric, field in (("instability_orig", "instability_orig"),
                          ("instability_mod", "instability_mod"), ("flip", "flip_rate")):
        direct, derived = result[f"pred_{field}"], result[f"pred_{field}_derived"]
        result[f"consistency_error_{metric}"] = (
            abs(direct - derived) if direct is not None and derived is not None else None
        )
    return result


def legacy_metrics(row):
    result = dict(row)
    for prefix, sides, flag in (
        ("observed", ("ans_orig", "ans_mod"), "actual_flip"),
        ("joint", ("joint_ans_orig", "joint_ans_mod"), "joint_flip"),
    ):
        a, b = [normalize_answer(row.get(name), legacy=True) for name in sides]
        flip = a != b if a is not None and b is not None else None
        result[f"{prefix}_flip_recomputed"] = flip
        stored = row.get(flag)
        result[f"{prefix}_flag_matches"] = flip == stored if flip is not None and type(stored) is bool else None
    predicted = normalize_answer(row["flip_pred_self"], legacy=True)
    observed = result["observed_flip_recomputed"]
    result["self_prediction_correct"] = (
        (predicted == "YES") == observed if predicted is not None and observed is not None else None
    )
    return result
