# Stage3 artifacts

- [`README.md`](README.md) — sealed CLI workflows, remote-only fit gates, replay instructions and known limitations.
- [`core.json`](core.json) — locked core fixed comparison configuration; runtime authorization is disabled until a verified remote identity is supplied.
- [`families.json`](families.json) — family registry and train-only search declarations.

Study outputs are created only at new explicit paths; datasets and predictions are not stored in this registry directory. Do not copy fixture output here or label it as model-quality evidence. A genuine study root contains its own config/protocol/source/lifecycle/results manifests and immutable cohort/prediction/model artifacts. Replay outputs belong in a separate new report directory.

Current evidence: canonical no-fit preflight and explicitly selected pure acceptance tests only. Remote hardware/build compatibility and all learned/native fits, HPO, temporal search, finalist choice and quality conclusions remain unverified/unrun. Notebook `notebooks/stepan/stage3_model_selection.ipynb` consumes real study artifacts when available and intentionally contains no fixture results.
- [IDEA_STATUS.md](IDEA_STATUS.md): статус каждой из 44 идей - измерено / частично / отложено / вне объёма с числами.
