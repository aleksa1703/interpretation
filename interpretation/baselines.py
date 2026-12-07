"""Fixed reference predictions from §27 of the specification."""

BASELINES = {
    "p_yes_orig": {"constant": 0.5},
    "p_yes_mod": {"constant": 0.5},
    "instability_orig_plugin": {"constant": 0.5, "stability": 0.0},
    "instability_mod_plugin": {"constant": 0.5, "stability": 0.0},
    "empirical_flip_rate": {"constant": 0.5},
    "tvd": {"constant": 0.0, "stability": 0.0},
}

MODEL_PREDICTIONS = {
    "p_yes_orig": {"direct": "pred_p_yes_orig"},
    "p_yes_mod": {"direct": "pred_p_yes_mod"},
    "instability_orig_plugin": {
        "direct": "pred_instability_orig", "derived": "pred_instability_orig_derived",
    },
    "instability_mod_plugin": {
        "direct": "pred_instability_mod", "derived": "pred_instability_mod_derived",
    },
    "empirical_flip_rate": {
        "direct": "pred_flip_rate", "derived": "pred_flip_rate_derived",
    },
    "tvd": {"derived": "pred_tvd"},
}


def comparable_predictions(rows, target):
    """Align the observed value and every method on the same pair IDs."""
    fields = MODEL_PREDICTIONS[target]
    available = [
        row for row in rows
        if row[target] is not None and all(row[field] is not None for field in fields.values())
    ]
    predictions = {
        method: [row[field] for row in available] for method, field in fields.items()
    }
    predictions.update({
        method: [value] * len(available) for method, value in BASELINES[target].items()
    })
    return [row["id"] for row in available], [row[target] for row in available], predictions
