"""Compact tables for transferring the repeated experiment to a manuscript."""

import csv

from .baselines import BASELINES, MODEL_PREDICTIONS
from .data import condition


def write_tables(rows, groups, output):
    with (output / "table_pairs.csv").open("w", encoding="utf-8-sig", newline="") as file:
        fields = (
            "id", "change_type", "n_orig_valid", "n_mod_valid", "eligible",
            "p_yes_orig", "p_yes_mod", "instability_orig_plugin", "instability_mod_plugin",
            "mean_instability_plugin", "tvd", "tvd_squared", "empirical_flip_rate",
        )
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = {field: row.get(field) for field in fields}
            values["tvd_squared"] = row["tvd"] ** 2 if row["tvd"] is not None else None
            writer.writerow(values)

    with (output / "table_errors.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("condition", "metric", "method", "n", "MAE", "RMSE", "bias"))
        for index, group in enumerate(groups, 1):
            for metric, comparison in group["overall"]["comparisons"].items():
                for method, errors in comparison["methods"].items():
                    writer.writerow((index, metric, method, comparison["n"],
                                     errors["mae"], errors["rmse"], errors["bias"]))

    with (output / "table_pair_errors.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("condition", "id", "metric", "method", "observed", "predicted",
                         "signed_error", "absolute_error"))
        for index, group in enumerate(groups, 1):
            key = tuple(group["condition"].values())
            eligible = {row["id"]: row for row in rows if row["eligible"] and condition(row) == key}
            for target, comparison in group["overall"]["comparisons"].items():
                for pair_id in comparison["pair_ids"]:
                    row = eligible[pair_id]
                    values = {method: row[field] for method, field in MODEL_PREDICTIONS[target].items()}
                    values.update(BASELINES[target])
                    for method, value in values.items():
                        error = value - row[target]
                        writer.writerow((index, pair_id, target, method, row[target], value,
                                         error, abs(error)))
