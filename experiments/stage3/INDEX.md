# Stage3 artifacts

- [`README.md`](README.md) — sealed CLI workflows, remote-only fit gates, replay instructions and known limitations.
- [`core.json`](core.json) — locked core fixed comparison configuration; runtime authorization is disabled until a verified remote identity is supplied.
- [`families.json`](families.json) — family registry and train-only search declarations.

Study outputs are created only at new explicit paths; datasets and predictions are not stored in this registry directory. Do not copy fixture output here or label it as model-quality evidence. A genuine study root contains its own config/protocol/source/lifecycle/results manifests and immutable cohort/prediction/model artifacts. Replay outputs belong in a separate new report directory.

Current evidence: measured remote GPU run - baseline with saved weights, 231+ comparison cases (trees, ablations, MI/mRMR/SHAP selection, statistical, graph, stat-feature, linear arms), replay with cohort verification and validation winners in `results/run2-partial/`. HPO and remaining temporal variants are still running; see IDEA_STATUS.md for per-idea status. Notebook `notebooks/stepan/stage3_model_selection.ipynb` consumes real study artifacts.
- [IDEA_STATUS.md](IDEA_STATUS.md): статус каждой из 44 идей - измерено / частично / отложено / вне объёма с числами.
