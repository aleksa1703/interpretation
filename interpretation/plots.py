"""Static presentation and publication figures, exported as PNG and PDF."""

from collections import defaultdict

from .baselines import MODEL_PREDICTIONS, comparable_predictions
from .data import condition

LABELS = {
    "p_yes_orig": "P(YES), исходный",
    "p_yes_mod": "P(YES), изменённый",
    "instability_orig_plugin": "Нестабильность, исходный",
    "instability_mod_plugin": "Нестабильность, изменённый",
    "empirical_flip_rate": "FLIP-RATE",
    "tvd": "TVD",
}
METHODS = {
    "direct": ("Прямой", "#17658B"),
    "derived": ("Вычисляемый", "#C4511B"),
    "constant": ("Constant", "#636363"),
    "stability": ("Stability", "#35785B"),
}


def _save(plt, figure, destination, name, mode):
    if mode == "synthetic":
        title = figure.get_suptitle()
        label = "СИНТЕТИЧЕСКИЕ ДАННЫЕ"
        figure.suptitle(f"{title} · {label}" if title else label, fontsize=11)
    for extension in ("png", "pdf"):
        figure.savefig(destination / f"{name}.{extension}", dpi=300,
                       metadata={"CreationDate": None} if extension == "pdf" else None)
    plt.close(figure)


def _categories(plt, group, destination, mode):
    categories = [(name, stats) for name, stats in group["by_change_type"].items()
                  if stats["eligible"]]
    fig, axis = plt.subplots(figsize=(9, max(3, len(categories) * .55 + 1.5)),
                            layout="constrained")
    y = list(range(len(categories)))
    for offset, field, label, color in (
        (-.16, "mean_instability_plugin", "Средняя нестабильность", "#17658B"),
        (.16, "tvd", "TVD", "#C4511B"),
    ):
        axis.barh([i + offset for i in y], [stats["descriptive"][field]["mean"]
                                          for _, stats in categories], .28,
                  label=label, color=color)
    axis.set(yticks=y, yticklabels=[f"{name} (n={stats['eligible']})" for name, stats in categories],
             xlim=(0, 1), xlabel="Среднее по парам", title="Нестабильность и TVD по типам изменений")
    axis.legend(loc="lower right")
    _save(plt, fig, destination, "01_categories", mode)


def _decomposition(plt, rows, destination, mode):
    fig, axis = plt.subplots(figsize=(max(8, min(18, len(rows) * .36)), 4.5),
                            layout="constrained")
    x = list(range(len(rows)))
    instability = [row["mean_instability_plugin"] for row in rows]
    axis.bar(x, instability, label="Средняя нестабильность", color="#17658B")
    axis.bar(x, [row["tvd"] ** 2 for row in rows], bottom=instability,
             label="TVD²", color="#C4511B")
    axis.set(ylim=(0, 1), xlabel="Экспериментальная пара", ylabel="FLIP-RATE",
             title=f"Разложение FLIP-RATE (n={len(rows)})")
    if len(rows) <= 30:
        axis.set_xticks(x, [row["id"] for row in rows], rotation=60, ha="right")
    axis.legend()
    _save(plt, fig, destination, "02_decomposition", mode)


def _prediction_panels(plt, rows, comparison, destination, mode):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    errors, error_axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for field, axis, error_axis in zip(MODEL_PREDICTIONS, axes.flat, error_axes.flat):
        ids, observed, predictions = comparable_predictions(rows, field)
        axis.plot([0, 1], [0, 1], "--", color="#888888", linewidth=1)
        title = f"{LABELS[field]} (n={len(ids)})"
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Наблюдение",
                 ylabel="Прогноз", title=title, aspect="equal")
        error_axis.set(title=title, ylabel="MAE", ylim=(0, 1))
        if not ids:
            for panel in (axis, error_axis):
                panel.text(.5, .5, "Нет общих валидных пар", ha="center", transform=panel.transAxes)
            continue
        for method in MODEL_PREDICTIONS[field]:
            label, color = METHODS[method]
            marker = "o" if method == "direct" else "^"
            axis.scatter(observed, predictions[method], label=label, color=color,
                         marker=marker, alpha=.8, edgecolors="white", linewidths=.5)
        axis.legend(loc="upper left", fontsize=8)
        for index, (method, stats) in enumerate(comparison[field]["methods"].items()):
            label, color = METHODS[method]
            error_axis.bar(index, stats["mae"], color=color, width=.65)
            if stats["mae_ci95"] is not None:
                low, high = stats["mae_ci95"]
                error_axis.vlines(index, low, high, color="#242424", linewidth=1.5)
            error_axis.text(index, min(.94, stats["mae"] + .035), f"{stats['mae']:.2f}",
                            ha="center", fontsize=8)
        error_axis.set_xticks(range(len(predictions)), [METHODS[m][0] for m in predictions],
                              rotation=20, ha="right")
    fig.suptitle("Наблюдаемые и предсказанные значения")
    errors.suptitle("Ошибки прогнозирования и базовые прогнозы")
    _save(plt, fig, destination, "03_observed_vs_predicted", mode)
    _save(plt, errors, destination, "04_prediction_errors", mode)


def render_plots(rows, groups, output, mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_condition = defaultdict(list)
    for row in rows:
        if row["eligible"]:
            by_condition[condition(row)].append(row)
    rendered = []
    for index, group in enumerate(groups, 1):
        key = tuple(group["condition"].values())
        eligible = by_condition[key]
        if not eligible:
            continue
        destination = output / f"condition_{index:02d}"
        destination.mkdir()
        _categories(plt, group, destination, mode)
        _decomposition(plt, eligible, destination, mode)
        _prediction_panels(plt, eligible, group["overall"]["comparisons"], destination, mode)
        if mode == "repeated":
            _pair_profiles(plt, eligible, destination, mode)
            _consistency(plt, eligible, destination, mode)
        rendered.append(destination.name)
    return rendered


def _pair_profiles(plt, rows, destination, mode):
    """Show observations and available predictions on the same pair axis."""
    profiles = (
        ("05_flip_by_pair", "FLIP-RATE по парам", ("empirical_flip_rate",)),
        ("06_instability_by_pair", "Нестабильность по парам",
         ("instability_orig_plugin", "instability_mod_plugin")),
        ("07_tvd_by_pair", "TVD по парам", ("tvd",)),
    )
    x = list(range(len(rows)))
    for filename, title, metrics in profiles:
        fig, panels = plt.subplots(1, len(metrics), squeeze=False,
                                   figsize=(max(8, len(rows) * .55) * len(metrics), 4.5),
                                   layout="constrained")
        for axis, field in zip(panels[0], metrics):
            series = {"Наблюдение": (field, "#232323", "o")}
            for method, name in MODEL_PREDICTIONS[field].items():
                label, color = METHODS[method]
                series[label] = (name, color, "^" if method == "direct" else "s")
            offsets = [(index - (len(series) - 1) / 2) * .17 for index in range(len(series))]
            for offset, (label, (name, color, marker)) in zip(offsets, series.items()):
                points = [(index + offset, row[name]) for index, row in enumerate(rows)
                          if row[name] is not None]
                if points:
                    axis.scatter(*zip(*points), label=f"{label} (n={len(points)})",
                                 color=color, marker=marker, s=56)
            axis.set(xticks=x, xticklabels=[row["id"] for row in rows],
                     ylabel="Вероятность" if field != "tvd" else "TVD",
                     ylim=(-.04, 1.04), title=LABELS[field])
            axis.tick_params(axis="x", labelrotation=35 if len(rows) > 8 else 0)
            axis.grid(axis="y", alpha=.2)
            axis.legend(loc="upper center", bbox_to_anchor=(.5, -.11), ncol=len(series))
        fig.suptitle(title)
        _save(plt, fig, destination, filename, mode)


def _consistency(plt, rows, destination, mode):
    fig, axis = plt.subplots(figsize=(max(8, len(rows) * .65), 4.5), layout="constrained")
    fields = (
        ("consistency_error_instability_orig", "Нестабильность исходного", "#17658B", "o"),
        ("consistency_error_instability_mod", "Нестабильность изменённого", "#C4511B", "^"),
        ("consistency_error_flip", "FLIP-RATE", "#35785B", "s"),
    )
    for offset, (field, label, color, marker) in zip((-.17, 0, .17), fields):
        points = [(i + offset, row[field]) for i, row in enumerate(rows) if row[field] is not None]
        if points:
            axis.scatter(*zip(*points), label=f"{label} (n={len(points)})", color=color, marker=marker)
    axis.set(xticks=range(len(rows)), xticklabels=[row["id"] for row in rows],
             ylabel="|Прямой − производный прогноз|", title="Согласованность самопрогнозов")
    axis.set_ylim(bottom=-.0002)
    if axis.collections:
        axis.legend()
    axis.grid(axis="y", alpha=.2)
    _save(plt, fig, destination, "08_consistency", mode)
