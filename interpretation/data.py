"""Read JSONL and validate the shape of experiment records."""

import json
import math

DEFAULT_SAMPLES = 10
CONDITION_FIELDS = ("run_id", "model", "provider", "config_id", "temperature", "top_p", "n_samples")

PREDICTIONS = (
    "pred_p_yes_orig", "pred_p_yes_mod", "pred_instability_orig",
    "pred_instability_mod", "pred_flip_rate",
)


def normalize_answer(value, *, legacy=False):
    """Return a binary label or None; the original row stays intact."""
    if not isinstance(value, str):
        return None
    label = value.strip().upper()
    if legacy:
        label = {"ДА": "YES", "НЕТ": "NO"}.get(label, label)
    return label if label in ("YES", "NO") else None


def probability(value):
    """Accept finite numbers in [0, 1], excluding JSON booleans."""
    if type(value) in (int, float) and 0 <= value <= 1:
        return float(value)
    return None


def condition(row):
    return tuple(row.get(field, DEFAULT_SAMPLES if field == "n_samples" else None)
                 for field in CONDITION_FIELDS)


def _required_text(row, names):
    for name in names:
        if not isinstance(row.get(name), str) or not row[name].strip():
            raise ValueError(f"{name}: ожидается непустая строка")


def _validate(row, mode):
    if not isinstance(row, dict):
        raise ValueError("ожидается объект JSON")
    _required_text(row, ("id", "change_type", "model", "prompt_orig", "prompt_mod"))
    if mode == "legacy":
        _required_text(row, ("ans_orig", "ans_mod", "flip_pred_self"))
        if any(key in row for key in ("ans_orig_samples", "ans_mod_samples")):
            raise ValueError("запись с повторами в файле прежнего эксперимента")
        return
    _required_text(row, ("run_id",))
    if row.get("provider") is not None:
        _required_text(row, ("provider",))
    if "config_id" in row:
        _required_text(row, ("config_id",))
    for name in ("temperature", "top_p"):
        value = row.get(name)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f"{name}: ожидается конечное число или null")
    planned = row.get("n_samples", DEFAULT_SAMPLES)
    if type(planned) is not int or planned < 1:
        raise ValueError("n_samples: ожидается положительное целое")
    if not any(key in row for key in ("ans_orig_samples", "ans_mod_samples")):
        raise ValueError("ожидаются массивы повторов")
    for side in ("orig", "mod"):
        name = f"ans_{side}_samples"
        samples = row.get(name)
        if samples is None:
            continue
        if not isinstance(samples, list):
            raise ValueError(f"{name}: ожидается массив или null")
        if len(samples) > planned:
            raise ValueError(f"{name}: больше записей, чем n_samples")


def _reject_constant(token):
    raise ValueError(f"{token}: недопустимое значение JSON")


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"повторяющееся поле JSON: {key}")
        result[key] = value
    return result


def load_jsonl(path, mode):
    """Return raw rows. Fail early on structural errors with a line number."""
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, parse_constant=_reject_constant,
                                 object_pairs_hook=_unique_object)
                _validate(row, mode)
                meta = row.get("meta")
                demo = isinstance(meta, dict) and meta.get("source") == "demo_example"
                if demo and mode != "synthetic":
                    raise ValueError("демонстрационная запись допустима только в режиме synthetic")
                data_kind = row.get("data_kind")
                if data_kind is not None and data_kind != mode:
                    raise ValueError(f"data_kind={data_kind!r} не совпадает с режимом {mode}")
                if mode == "synthetic" and data_kind != "synthetic" and not demo:
                    raise ValueError("синтетическая запись должна иметь data_kind=synthetic")
                key = (row["id"], row["model"]) if mode == "legacy" else (row["id"], condition(row))
                if key in seen:
                    raise ValueError(f"дубликат записи {row['id']!r}")
            except (ValueError, OverflowError) as error:
                raise ValueError(f"{path}, строка {line_number}: {error}") from error
            seen.add(key)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: нет записей")
    return rows
