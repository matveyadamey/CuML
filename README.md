# Прогноз движения акций банковского сектора Мосбиржи

Проект по машинному обучению, Центральный университет, 3-й семестр.

[Презентация к защите](presentation.pptx) · [Итоговый ноутбук](notebooks/stepan/CuML_Stage4_Ensembles_Final.ipynb) · [Открыть в Colab](https://colab.research.google.com/github/matveyadamey/CuML/blob/release/stage4-ensembles/notebooks/stepan/CuML_Stage4_Ensembles_Final.ipynb) · [Метрики всех ансамблей](notebooks/stepan/CuML_Stage4_Ensembles_Metrics.csv)

После закрытия каждой часовой свечи оцениваем вероятность, что акция банка будет стоить дороже к концу следующего торгового дня или к последним торгам следующей календарной недели. Если цена не изменилась, относим наблюдение к классу «нет роста».

## Результаты

На каждом горизонте сравнили восемь ансамблей. Они различаются базовой моделью (CatBoost или логистическая регрессия), сглаживанием прогнозов и использованием данных Polymarket. Для каждого горизонта выбрали ансамбль с наибольшим средним ROC-AUC по четырём квартальным блокам 2025 года. Последний блок закончился 28 ноября в 15:00 МСК.

**На годовом тесте оба выбранных ансамбля в среднем теряли деньги на сделке.** Тест длился с 28.11.2025 15:00 до 28.11.2026 15:00 МСК. В этот период базовые модели обновлялись по расписанию, а веса стэкинга и пороги оставались прежними.

| Горизонт | Ансамбль | ROC-AUC валидации, среднее по кварталам | ROC-AUC всей валидации | ROC-AUC теста | CEM теста | Сделки |
|---|---|---:|---:|---:|---:|---:|
| День | `1d_cb` | 0,5685 | 0,5668 | 0,5048 | −3,54 | 3 298 |
| Неделя | `1w_lr_ts` | 0,5317 | 0,4472 | 0,4661 | −117,91 | 30 095 |

CEM — средняя прибыль на сделку. На входе и выходе учтены комиссия и проскальзывание по 5 базисных пунктов каждое. Позиции могут пересекаться, поэтому по CEM нельзя судить о доходности портфеля.

Из всех 16 ансамблей только недельный CatBoost со сглаживанием и Polymarket (`1w_cb_ts__short`) показал положительный CEM: +16,00 за сделку при 12 800 сделках. Этот результат заметили уже на тесте. У всех 16 ансамблей 95%-й доверительный интервал ROC-AUC включает 0,5.

[![От часовых свечей до оценки ансамблей на годовом тесте](docs/stage4-pipeline.png)](docs/stage4-pipeline.svg)

- [Методика и сравнение этапов](docs/STAGE4.md): состав ансамблей, расписание обновлений и разница между квартальным и общим ROC-AUC.
- [SHAP, LIME и разбор ошибок](https://github.com/matveyadamey/CuML/blob/feat/stage3-model-selection/notebooks/stepan/stage3_shap_lime_1d.ipynb): дневные Elastic Net и LightGBM на одних и тех же 63 698 наблюдениях валидации Stage 3.
- [Таблицы результатов](experiments/stage4/INDEX.md): качество по месяцам и тикерам, калибровка и парные сравнения с Polymarket. [Сравнение версий в CSV](experiments/stage4/implementation_comparison.csv).

## Запуск Stage 4

Чтобы построить отчёт, откройте итоговый ноутбук в Colab и выберите «Среда выполнения → Выполнить все». Данные отчёта и веса метамоделей встроены. [Скачать ноутбук, таблицы и веса](notebooks/stepan/CuML_Stage4_Ensembles_Final.zip).

Для полного эксперимента нужны машина и виртуальная среда, авторизованные для обучения Stage 4. Команды PowerShell выполняйте из корня репозитория.

1. В ветке `release/stage4-ensembles` скачайте [снимок MOEX](https://drive.google.com/file/d/1fe0y-_rO9INamcEAKvGpjKrx1K7sKdfD/view?usp=sharing) и [архив Polymarket v1.1](https://github.com/matveyadamey/CuML/releases/download/polymarket-v1.1/CuML_PM_1_1_verified.zip). В примере они сохранены как `Data/DatasetLocal/stage4/moex.parquet` и `Data/DatasetLocal/stage4/CuML_PM_1_1_verified.zip`. Контрольные суммы указаны в [`configs/stage4.json`](configs/stage4.json).
2. Установите [зависимости](requirements.txt) и подготовьте данные. `prepare_release_inputs` проверит контрольные суммы и извлечёт `pm_bank_features.parquet` без целевых переменных. Укажите новый каталог для результата.

   ```powershell
   $Python = (Get-Command python -CommandType Application).Source  # активированная среда
   & $Python -m pip install -r requirements.txt
   $Moex = 'Data/DatasetLocal/stage4/moex.parquet'
   $PmZip = 'Data/DatasetLocal/stage4/CuML_PM_1_1_verified.zip'
   $Inputs = 'artifacts/stage4-inputs'
   & $Python -c "import sys; from src.stage4.inputs import prepare_release_inputs; print(prepare_release_inputs(*sys.argv[1:]))" $Moex $PmZip $Inputs
   ```

3. Сохраните результаты тестов в формате JUnit. Выполняйте команды по порядку, переходя к следующей только после успешного завершения предыдущей. Для всего эксперимента используйте один новый `run-id`, одну конфигурацию и одни и те же данные.

   ```powershell
   $RunId = 'stage4-repro'
   $Out = 'artifacts/stage4-runs'
   $JUnit = 'artifacts/stage4-junit.xml'
   $Stage4 = @('scripts/run_stage4.py', '--config', 'configs/stage4.json',
               '--data', $Moex, '--pm', "$Inputs/pm_bank_features.parquet",
               '--output', $Out, '--run-id', $RunId, '--junit', $JUnit)

   & $Python -m pytest tests -k "stage4 or expanded_features or labels or profit or metrics" --junitxml $JUnit
   & $Python @Stage4 audit
   & $Python @Stage4 smoke
   & $Python @Stage4 profile
   ```

4. После `profile` подтвердите бюджет подбора параметров. В `$Out/$RunId/hpo_authorization.json` укажите `"full_hpo": true`, в `profile_sha256` запишите SHA-256 файла `profile_manifest.json`, а `member_trials` и `meta_trials` возьмите из конфигурации. Затем получите прогнозы базовых моделей, подберите метамодели и зафиксируйте выбор:

   ```powershell
   & $Python @Stage4 hpo-members --authorize-hpo
   & $Python @Stage4 replay-members --authorize-hpo
   & $Python @Stage4 hpo-meta --authorize-hpo
   & $Python @Stage4 lock --authorize-hpo
   ```

   Результат валидации — `$Out/$RunId/selection_scores.json`; зафиксированный выбор — `locked_manifest.json` в том же каталоге.

5. После `lock` запустите годовой тест:

   ```powershell
   & $Python @Stage4 test --allow-test
   ```

   Сводные метрики появятся в `test_manifest.json`, прогнозы и метрики отдельных ансамблей — в `test/<ансамбль>/`. Используйте `--resume` только для продолжения прерванного запуска с тем же `run-id`. Завершённый тест повторно не запускается.

## Данные и первые эксперименты

В [снимке MOEX](Data/Data%20description.md) 402 297 строк и 122 столбца. После объединения тикеров TCSG и T осталось 11 рядов акций. Индексы IMOEX и MOEXFN нужны для расчёта признаков и торгового календаря. [Данные Polymarket](Data/Polymarket/README.md) подключаются отдельно.

Время наблюдения — конец часа (`begin + 1 час`), даже если последняя сделка прошла раньше. [Разметка](src/labels.py) хранит время, когда стал известен результат. Если к моменту обучения ещё нет цены закрытия на нужном горизонте, строка в обучение не попадает.

- [Исходный CatBoost](notebooks/stepan/baseline_report.ipynb) обучали на истории до 2023 года, валидацию проводили на 2023–2024 годах. В [сравнении вариантов](experiments/baseline-val/README.md) лучший CEM на обоих горизонтах дал набор `base+eda` с ограничением выбросов. По Brier и log loss CatBoost уступил константе — доле роста в обучающей выборке.
- [Каталог признаков](docs/features/README.md), [запуск исходного CatBoost](docs/BASELINE_RUN.md), [журнал экспериментов](experiments/README.md) и [гипотезы команды](IDEAS.md).

## Роли в команде

- **Степан:** сбор и обновление данных, парсер Polymarket, новости и отчётность, сборка базового эксперимента.
- **Михаил:** базовые модели, LightGBM и CatBoost, абляция признаков, расписание обновлений, метрики и валидация.
- **Матвей:** RP-GCN, сравнение с бустингом, статистический и ML-поиск аномалий, онлайн-обучение CatBoost.
- **Руслан:** начальное обучение CatBoost, общие метрики, калибровка вероятностей, SHAP, анализ по периодам и отчёт.

Код финального эксперимента: [модули Stage 4](src/stage4/INDEX.md) и [параметры запуска](configs/INDEX.md).
