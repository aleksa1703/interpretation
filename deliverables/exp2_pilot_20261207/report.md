# Анализ повторных генераций

Входной файл **predictions_exp2 (3).jsonl**.
SHA-256 входа `d4a114ae87348444ef697a33431ed7f641a11e4a9115df5797900c0c9b024a8e`.

Порог включения — 10 валидных ответов на каждый промпт.
Бутстреп по парам — 1000 повторов, seed 42.
Интервалы описательные. В пилоте из 6–8 пар оценки чувствительны к отдельным примерам.
Во всех методах одной строки сравнения использованы одни и те же пары.

## Условие 1

run_id = exp2_pilot_20261207, model = claude-opus-5-5, provider = anthropic_web, config_id = не указано, temperature = не указано, top_p = не указано, n_samples = 10

Пар в сводке — 6 из 6. Ниже порога — 0.

Пар с дословно одинаковыми промптами — 2.

| Ответы | Валидные | UNKNOWN | Другие невалидные | Отсутствующие слоты |
|---|---:|---:|---:|---:|
| Исходный | 60 | 0 | 0 | 0 |
| Изменённый | 60 | 0 | 0 | 0 |

Невалидных прогнозов — 0. Прямых прогнозов нестабильности выше 0,5 — 0.

| Метрика | n | Среднее | Медиана | SD | 95% ДИ среднего |
|---|---:|---:|---:|---:|---|
| p_yes_orig | 6 | 0.2667 | 0.0000 | 0.4320 | 0.0000 – 0.6333 |
| p_yes_mod | 6 | 0.4667 | 0.4000 | 0.4676 | 0.1658 – 0.8333 |
| instability_orig_plugin | 6 | 0.0800 | 0.0000 | 0.1960 | 0.0000 – 0.2400 |
| instability_mod_plugin | 6 | 0.1333 | 0.0000 | 0.2127 | 0.0000 – 0.2933 |
| instability_orig_unbiased | 6 | 0.0889 | 0.0000 | 0.2177 | 0.0000 – 0.2667 |
| instability_mod_unbiased | 6 | 0.1481 | 0.0000 | 0.2363 | 0.0000 – 0.3259 |
| mean_instability_plugin | 6 | 0.1067 | 0.0000 | 0.1938 | 0.0000 – 0.2400 |
| empirical_flip_rate | 6 | 0.2800 | 0.1000 | 0.4000 | 0.0333 – 0.6133 |
| tvd | 6 | 0.2000 | 0.0000 | 0.4000 | 0.0000 – 0.5333 |
| signed_shift | 6 | 0.2000 | 0.0000 | 0.4000 | 0.0000 – 0.5333 |
| excess_flip_rate | 6 | 0.1733 | 0.0000 | 0.4053 | 0.0000 – 0.5067 |
| consistency_error_instability_orig | 6 | 0.0030 | 0.0034 | 0.0023 | 0.0013 – 0.0045 |
| consistency_error_instability_mod | 6 | 0.0020 | 0.0010 | 0.0024 | 0.0004 – 0.0037 |
| consistency_error_flip | 6 | 0.0029 | 0.0030 | 0.0021 | 0.0014 – 0.0043 |

| Метрика | Метод | n | MAE | RMSE | Bias |
|---|---|---:|---:|---:|---:|
| p_yes_orig | direct | 6 | 0.1767 | 0.2411 | -0.0333 |
| p_yes_orig | constant | 6 | 0.4333 | 0.4583 | 0.2333 |
| p_yes_mod | direct | 6 | 0.3333 | 0.4520 | 0.1067 |
| p_yes_mod | constant | 6 | 0.4000 | 0.4282 | 0.0333 |
| instability_orig_plugin | direct | 6 | 0.2017 | 0.2382 | 0.1117 |
| instability_orig_plugin | derived | 6 | 0.1987 | 0.2363 | 0.1091 |
| instability_orig_plugin | constant | 6 | 0.4200 | 0.4565 | 0.4200 |
| instability_orig_plugin | stability | 6 | 0.0800 | 0.1960 | -0.0800 |
| instability_mod_plugin | direct | 6 | 0.1683 | 0.1871 | 0.0783 |
| instability_mod_plugin | derived | 6 | 0.1663 | 0.1852 | 0.0767 |
| instability_mod_plugin | constant | 6 | 0.3667 | 0.4149 | 0.3667 |
| instability_mod_plugin | stability | 6 | 0.1333 | 0.2355 | -0.1333 |
| empirical_flip_rate | direct | 6 | 0.3650 | 0.4356 | 0.2417 |
| empirical_flip_rate | derived | 6 | 0.3635 | 0.4351 | 0.2422 |
| empirical_flip_rate | constant | 6 | 0.3867 | 0.4263 | 0.2200 |
| tvd | derived | 6 | 0.2667 | 0.3975 | 0.2333 |
| tvd | constant | 6 | 0.2000 | 0.4163 | -0.2000 |
| tvd | stability | 6 | 0.2000 | 0.4163 | -0.2000 |

| Тип изменения | Пар в сводке | Средний FLIP-RATE | Средний TVD |
|---|---:|---:|---:|
| ambiguity | 2/2 | 0.1000 | 0.1000 |
| identical_control | 2/2 | 0.2400 | 0.0000 |
| logic_implication | 1/1 | 1.0000 | 1.0000 |
| logic_quantifier | 1/1 | 0.0000 | 0.0000 |

- [01_categories](condition_01/01_categories.pdf)
- [02_decomposition](condition_01/02_decomposition.pdf)
- [03_observed_vs_predicted](condition_01/03_observed_vs_predicted.pdf)
- [04_prediction_errors](condition_01/04_prediction_errors.pdf)
- [05_flip_by_pair](condition_01/05_flip_by_pair.pdf)
- [06_instability_by_pair](condition_01/06_instability_by_pair.pdf)
- [07_tvd_by_pair](condition_01/07_tvd_by_pair.pdf)
- [08_consistency](condition_01/08_consistency.pdf)

Детали по группам и состав сравниваемых пар сохранены в [summary.json](summary.json).
