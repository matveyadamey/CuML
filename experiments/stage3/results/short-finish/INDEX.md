# Результаты сокращённого эксперимента Stage 3

[Отчёт](report.md) и [сводка метрик](short-finish-summary.json) относятся к завершённой части эксперимента. Остальные варианты отложены. Датасет и CSV с построчными прогнозами в этот каталог не входят.

Для продолжения старого подбора используйте [исходники запуска](https://github.com/matveyadamey/CuML/tree/bd629a18a978bcf7f85c5d2e701cc34854ed1020). При возобновлении проверяются хеши кода. В [source.json](source.json) приведены контрольные суммы опубликованной копии и путь от корня репозитория к [сравнению моделей](../run2-partial/comparison.json).

Параметры и этапы запуска записаны в `config.json`, `protocol.json`, `lifecycle.json` и `results.json`. Проверки сохранены в `*-proof.json`, отметках о завершении и `seed-provenance.json`. Калибровка, устойчивость и веса находятся в `calibration/`, `stability-diagnostics/` и `weights/`.
