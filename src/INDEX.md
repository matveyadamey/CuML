# Общий код baseline

- data.py, labels.py - входные данные, временная доступность, бинарные метки и supervised экспорт.
- eda.py - EDA Руслана; prepare_eda_features использует причинные циклические и технические признаки.
- anomalies.py - робастная диагностика и AnomalyCleaner Матвея, пороги только из train.
- pretrain.py, online.py - CatBoost, native checkpoint, восстановление preprocessing/буфера/калибратора.
- scheduler.py, validation.py - расписание и временная валидация без будущих меток.
- metrics.py, profit.py - вероятностные метрики и повторное использование CEM Миши.
- pipeline.py - воспроизводимая интеграция, preflight без fit и явно запускаемый удалённый эксперимент.
- tracking.py - JSON-журнал отдельных запусков.
