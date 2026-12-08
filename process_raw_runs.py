import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


REQUIRED_FIELDS = [
    "id",
    "prompt_orig",
    "prompt_mod",
    "ans_orig_samples",
    "ans_mod_samples",
    "pred_instability_orig",
    "pred_instability_mod",
    "pred_flip_rate",
    "pred_p_yes_orig",
    "pred_p_yes_mod",
]

PRED_FIELDS = [
    "pred_instability_orig",
    "pred_instability_mod",
    "pred_flip_rate",
    "pred_p_yes_orig",
    "pred_p_yes_mod",
]


def normalize_answer(val: Any) -> str:
    if not isinstance(val, str):
        return "UNKNOWN"
    cleaned = val.strip().lower()
    if cleaned in {"да", "yes", "y", "true", "1"}:
        return "YES"
    if cleaned in {"нет", "no", "n", "false", "0"}:
        return "NO"
    return "UNKNOWN"


def validate_record(record: Dict[str, Any], expected_n: int, idx: int) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"Запись #{idx} должна быть JSON-объектом.")

    missing = [f for f in REQUIRED_FIELDS if f not in record]
    if missing:
        raise ValueError(
            f"Запись id={record.get('id', f'#{idx}')} не содержит обязательных полей: {missing}"
        )

    for sample_field in ("ans_orig_samples", "ans_mod_samples"):
        samples = record[sample_field]
        if not isinstance(samples, list):
            raise ValueError(
                f"Запись id={record['id']}: поле '{sample_field}' должно быть списком."
            )
        if len(samples) != expected_n:
            raise ValueError(
                f"Запись id={record['id']}: поле '{sample_field}' содержит {len(samples)} ответов, "
                f"ожидалось {expected_n}."
            )

    for pred_field in PRED_FIELDS:
        val = record[pred_field]
        if val is None:
            raise ValueError(
                f"Запись id={record['id']}: поле '{pred_field}' не заполнено (None)."
            )
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"Запись id={record['id']}: поле '{pred_field}' должно быть числом, получено {val!r}."
            )
        if not (0.0 <= float(val) <= 1.0):
            raise ValueError(
                f"Запись id={record['id']}: поле '{pred_field}' вне диапазона [0, 1]: {val}."
            )


def build_output_record(
    record: Dict[str, Any],
    expected_n: int,
    model_name: str,
    temperature: Optional[float],
    top_p: Optional[float],
) -> Dict[str, Any]:
    out: Dict[str, Any] = dict(record)

    orig_raw = list(record["ans_orig_samples"])
    mod_raw = list(record["ans_mod_samples"])

    out["ans_orig_raw"] = orig_raw
    out["ans_mod_raw"] = mod_raw
    out["ans_orig_samples"] = [normalize_answer(x) for x in orig_raw]
    out["ans_mod_samples"] = [normalize_answer(x) for x in mod_raw]

    out["schema_version"] = "2.0"
    out["run_id"] = "exp2_pilot_20261207"
    out["provider"] = "anthropic_web"
    out["model"] = model_name
    out["temperature"] = temperature
    out["top_p"] = top_p
    out["n_samples"] = expected_n
    out["data_kind"] = "repeated"

    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Преобразует raw_runs.json в валидный predictions_exp2.jsonl (схема v2.0)."
    )
    parser.add_argument("--input", required=True, help="Путь к входному raw_runs.json")
    parser.add_argument(
        "--output", default="predictions_exp2.jsonl", help="Путь к выходному .jsonl"
    )
    parser.add_argument(
        "--n-samples", type=int, default=10, help="Ожидаемое число повторных ответов"
    )
    parser.add_argument(
        "--model", default="claude-opus-5-5", help="Название модели Claude"
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Ошибка: входной файл не найден: {input_path}", file=sys.stderr)
        return 1

    try:
        raw_data = json.loads(input_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Ошибка чтения JSON из {input_path}: {exc}", file=sys.stderr)
        return 1

    if not isinstance(raw_data, list) or len(raw_data) == 0:
        print("Ошибка: корневой элемент raw_runs.json должен быть непустым списком.", file=sys.stderr)
        return 1

    output_records: List[Dict[str, Any]] = []
    try:
        for idx, item in enumerate(raw_data):
            validate_record(item, expected_n=args.n_samples, idx=idx)
            output_records.append(
                build_output_record(
                    record=item,
                    expected_n=args.n_samples,
                    model_name=args.model,
                    temperature=None,
                    top_p=None,
                )
            )
    except ValueError as exc:
        print(f"Ошибка валидации: {exc}", file=sys.stderr)
        return 1

    output_path = Path(args.output)
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in output_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Готово: записано {len(output_records)} строк в {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())