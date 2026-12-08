"""One offline command to reproduce tables, summaries, and figures."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .analysis import analyze
from .data import load_jsonl
from .metrics import legacy_metrics, pair_metrics


def _write_tables(output, rows, summary):
    def json_value(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    with (output / "pairs.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json_value(row) + "\n")

    # JSONL preserves nested structure. CSV provides the scalar columns for spreadsheets.
    fields = list(dict.fromkeys(key for row in rows for key, value in row.items()
                                if not isinstance(value, (list, dict))))
    with (output / "pairs.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: value for key, value in row.items()
                             if not isinstance(value, (list, dict))})
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _number(value):
    return "—" if value is None else f"{value:.4f}"


def _report(output, summary, plots):
    mode = summary["mode"]
    titles = {"legacy": "Прежний пилот", "synthetic": "СИНТЕТИЧЕСКИЕ ДАННЫЕ",
              "repeated": "Анализ повторных генераций"}
    lines = [f"# {titles[mode]}", "", f"Входной файл **{summary['input']}**.",
             f"SHA-256 входа `{summary['input_sha256']}`.", ""]
    if mode != "legacy":
        lines += [
            f"Порог включения — {summary['min_valid']} валидных ответов на каждый промпт.",
            f"Бутстреп по парам — {summary['bootstrap_iterations']} повторов, seed {summary['seed']}.",
            "Интервалы описательные. В пилоте из 6–8 пар оценки чувствительны к отдельным примерам.",
            "Во всех методах одной строки сравнения использованы одни и те же пары.", "",
        ]
    for index, group in enumerate(summary["groups"], 1):
        lines += [f"## Условие {index}", "",
                  ", ".join(f"{key} = {value if value is not None else 'не указано'}"
                            for key, value in group["condition"].items()), ""]
        stats = group["overall"]
        if mode == "legacy":
            for label, field in (
                ("Разные отдельные ответы", "observed_flip_recomputed"),
                ("Разные совместные ответы", "joint_flip_recomputed"),
                ("Совпадение бинарного самопрогноза с пересчитанным флагом", "self_prediction_correct"),
                ("Совпадение сохранённого actual_flip с пересчётом", "observed_flag_matches"),
                ("Совпадение сохранённого joint_flip с пересчётом", "joint_flag_matches"),
            ):
                count = stats[field]
                lines.append(f"- {label} — {count['true']} из {count['n']}.")
            lines.append("")
            continue
        lines += [
            f"Пар в сводке — {stats['eligible']} из {stats['n']}. Ниже порога — {stats['excluded']}.",
            "",
            f"Пар с дословно одинаковыми промптами — {stats['identical_prompt_pairs']}.",
            "",
            "| Ответы | Валидные | UNKNOWN | Другие невалидные | Отсутствующие слоты |",
            "|---|---:|---:|---:|---:|",
        ]
        for side, label in (("orig", "Исходный"), ("mod", "Изменённый")):
            counts = stats["answer_counts"]
            lines.append(f"| {label} | {counts[f'n_{side}_valid']} | "
                         f"{counts[f'n_{side}_unknown']} | {counts[f'n_{side}_invalid']} | "
                         f"{counts[f'n_{side}_missing']} |")
        if stats["incomplete_pairs"]:
            lines += ["", "### Пары ниже порога", "",
                      "| Пара | Валидные orig/mod | UNKNOWN orig/mod | Другие невалидные orig/mod | Пропуски orig/mod |",
                      "|---|---:|---:|---:|---:|"]
            for row in stats["incomplete_pairs"]:
                pair_id = row["id"].replace("|", r"\|").replace("\n", " ")
                cells = [f"{row[f'n_orig_{status}']}/{row[f'n_mod_{status}']}"
                         for status in ("valid", "unknown", "invalid", "missing")]
                lines.append("| " + " | ".join([pair_id, *cells]) + " |")
        lines += ["", f"Невалидных прогнозов — {stats['invalid_predictions']}. "
                  f"Прямых прогнозов нестабильности выше 0,5 — {stats['inconsistent_predictions']}.",
                  "", "| Метрика | n | Среднее | Медиана | SD | 95% ДИ среднего |",
                  "|---|---:|---:|---:|---:|---|"]
        for metric, item in stats["descriptive"].items():
            ci = item["mean_ci95"]
            interval = "—" if ci is None else " – ".join(map(_number, ci))
            lines.append(f"| {metric} | {item['n']} | {_number(item['mean'])} | "
                         f"{_number(item['median'])} | {_number(item['sd'])} | {interval} |")
        lines += ["", "| Метрика | Метод | n | MAE | RMSE | Bias |",
                  "|---|---|---:|---:|---:|---:|"]
        for metric, comparison in stats["comparisons"].items():
            for method, errors in comparison["methods"].items():
                lines.append(f"| {metric} | {method} | {comparison['n']} | "
                             f"{_number(errors['mae'])} | {_number(errors['rmse'])} | "
                             f"{_number(errors['bias'])} |")
        lines += ["", "| Тип изменения | Пар в сводке | Средний FLIP-RATE | Средний TVD |",
                  "|---|---:|---:|---:|"]
        for name, category in group["by_change_type"].items():
            metrics = category["descriptive"]
            safe_name = name.replace("|", r"\|").replace("\n", " ")
            lines.append(f"| {safe_name} | {category['eligible']}/{category['n']} | "
                         f"{_number(metrics['empirical_flip_rate']['mean'])} | "
                         f"{_number(metrics['tvd']['mean'])} |")
        lines.append("")
        folder = f"condition_{index:02d}"
        if folder in plots:
            for name in sorted((output / folder).glob("*.pdf")):
                lines.append(f"- [{name.stem}]({folder}/{name.name})")
            lines.append("")
    lines.append("Детали по группам и состав сравниваемых пар сохранены в [summary.json](summary.json).")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="входной JSONL")
    parser.add_argument("--mode", choices=("repeated", "legacy", "synthetic"), required=True)
    parser.add_argument("--out", type=Path, required=True, help="новый каталог результатов")
    parser.add_argument("--min-valid", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=1000, help="0 отключает интервалы")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true", help="работать без Matplotlib")
    args = parser.parse_args()
    if args.min_valid < 1 or args.bootstrap < 0:
        parser.error("--min-valid должен быть >= 1, --bootstrap должен быть >= 0")
    try:
        raw = load_jsonl(args.input, args.mode)
        rows = [legacy_metrics(row) if args.mode == "legacy" else pair_metrics(row, args.min_valid)
                for row in raw]
        groups = analyze(rows, args.mode, args.bootstrap, args.seed)
        summary = {
            "mode": args.mode, "input": args.input.name,
            "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "min_valid": args.min_valid, "bootstrap_iterations": args.bootstrap,
            "seed": args.seed, "groups": groups,
        }
        args.out.mkdir(parents=True, exist_ok=False)
        _write_tables(args.out, rows, summary)
        if args.mode == "repeated":
            from .publication import write_tables
            write_tables(rows, groups, args.out)
        plots = []
        if not args.no_plots and args.mode != "legacy":
            from .plots import render_plots
            plots = render_plots(rows, groups, args.out, args.mode)
        _report(args.out, summary, plots)
    except ImportError as error:
        parser.exit(1, f"Для графиков нужен Matplotlib. Используйте --no-plots или установите "
                       f"зависимости из README. Подробности: {error}\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print(f"Обработано записей: {len(rows)}. Результаты: {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
