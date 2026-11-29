# Проверки интеграции

- test_labels.py - календарь, созревание меток, границы периода и признаки.
- test_eda_features.py - причинность и короткие истории EDA без обучения.
- test_metrics.py, test_profit.py - вероятностные метрики и CEM без обучения.
- test_models.py, test_validation.py, test_anomalies.py, test_pipeline_training.py - модельные проверки с fit, только удалённый `pytest --allow-training`.
- test_scheduler.py - строгий ход времени и границы расписания без обучения.
- test_dataset_preparation.py, test_pipeline_preflight.py - экспорт меток, строгая граница train и закрывающая свеча на границе отчёта без обучения.

Обычный pytest пропускает модельные тесты. Публикуемая версия вместе с Data/tests проверена удалённо: 260 passed, 1 skipped (необязательный LightGBM). На основном ноутбуке обучение запрещено.
