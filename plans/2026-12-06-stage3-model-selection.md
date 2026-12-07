# Stage3 Model Selection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or controller-assigned bounded workers. Director-approved phases1-3 source implementation and explicitly selected local no-fit tests are authorized; dependencies, remote fits, commits and pushes remain director-gated.

## Спека

### Problem Statement

Пользователь хочет реально сравнить модели разных классов, обработку/признаки/отбор/HPO, выбрать сильнейшую по validation, сохранить веса и получить выполненный notebook с таблицей метрик относительно воспроизведённого baseline и выводами, что помогло/не помогло. Старый IDEAS в original checkout имеет6 пунктов, актуальный main44; scope не равен буквальному выполнению44.

### Solution и зафиксированное согласие

2026-12-06 пользователь согласился на рекомендованный **core checkpoint**, ROC-AUC как primary и несколько метрик на одних predictions/строках, постоянно включённый ноутбук без общего time limit. Core: линейные/time-series regression, GBDT, статистические модели, **настоящий RP-GCN и embedding hybrid**; причинные feature generation+MI/mRMR/SHAP+ablation, anomalies/regularization/calibration; refit/append/temporal ensembles. Каждый согласованный класс/вариант получает реальный результат или явный failed run; невозможность не заменяется fake fallback и не считается отрицательным результатом.

Исключены: новые исторические корпуса Polymarket/news/numericIFRS, RL, capital/portfolio/dynamic-exit simulator, новые forecasting tasks/hour/multitask/distribution. Эти идеи остаются out-of-scope, не заявляются tested. Экономическая оценка здесь только фиксированные независимые сделки, не портфель.

Baseline reference is `experiments/baseline-val/manifest.json:173-191`:300trees/depth6/LR.05/Logloss/seed42/GPU/thread4;threshold.6/maxshares100/confidence/shorttrue/zerocosts/maxnotionalnull. Historical featuremanifest lists88base+38EDA, old matureval67258(1d)/66241(1w) and67431allvalrows are descriptive evidence, not guaranteed newcohort counts. Same-config rerun uses current mature-label/features/label_weights protocol and must log code/version differences; it is the **new consistent-protocol baseline**, not a promise to reproduce old metrics bit-for-bit. Old published metrics remain separately labelled historical reference.

### User Stories

1. Как участник команды, хочу одинаковый cohort/baseline для всех классов, чтобы прирост не был следствием иных строк.
2. Как исследователь, хочу full-strength fits и train-only HPO по ROC-AUC для каждого согласованного класса, а не выдать smoke за исследование.
3. Как исследователь, хочу измерить линейные, boosting, statistical и graph/hybrid модели, чтобы не выбрать заранее любимый класс.
4. Как исследователь, хочу причинные признаки и train-only отбор, чтобы не улучшать score утечкой.
5. Как исследователь, хочу ablation с реальными результатами каждого core вмешательства, включая неудачные.
6. Как пользователь вероятностей, хочу raw/Platt/isotonic и AP/Brier/logloss/accuracy на тех же saved predictions.
7. Как исследователь, хочу честные frozen/refit/append/recency/dyadic/stack comparisons, стоимость обучения и устойчивость по seed/периоду/тикеру.
8. Как участник команды, хочу checkpoint каждого семейства с preprocessing/schema/code/data hash и reload equality.
9. Как проверяющий, хочу выполненный notebook с таблицами, chosen settings и conclusions, читающий artifacts, а не обучающий скрыто.
10. Как владелец ноутбука, хочу training только на физическом remote с guard и безопасной загрузкой CPU/GPU, без изменений старых runs/dataset.

### Implementation Decisions

- Высокий пользовательский seam: один study runner сохраняет **единую prediction table** каждого case и manifest; metrics/selection/report/replay читают её без повторного predict для каждой метрики. Согласие пользователя «одно и то же тестирование, разные метрики» принимается как одобрение этого seam.
- Новый isolated branch основан на fetched main b44b9d39c120b74592714930a404f258ffb1a80c. Предыдущие опубликованные commits17d8315/52c5306 deliberately replayed без конфликтов в8c91af2/ef790ab. Original и prior worktrees не меняются. Baseline APIs сохраняются, новый stage3 runner не превращает baseline в универсальный framework.
- Pinned frozen input72cab430f29f84957faeec038c6138891a07eb30b11443437608cc7c74269534, исходные402297x122. Alias filename не доказывает SHA.1d/1w, все11stocks, индексы только context; существующий ticker/label contract и label_weights сохраняются для всех сопоставимых fits.
- Train до2023; inner shared **3 expanding folds [2017,2019),[2019,2021),[2021,2023)**. Начальное обучение использует mature history с2011 до начала fold. Каждый boundary общий по timestamps всех тикеров; target_known_at<=cutoff и observation_time<cutoff. Selection val[2023,2025), уже reused и не untouched. Test observation_time>=2025 не читается для обучения/отбора/EDA/выбора.
- Cohort lock до первого fit: общий валидный target/mature-at2025 cohort; сохраняются ticker/begin/observation_time/known_at/target/prices и IDs. Graph windows NEVER cross train/validation/test or scored-inner-fold boundaries (IDEAS2:22): exclude first max256 observed bars per ticker in EACH scored inner fold and outer validation before any family fit. Statistical feature burn-in1000 observed bars may use known past train context where causal; this does not relax graph partition isolation. Common coverage is the predeclared intersection, never post-hoc successful predictions; persist exclusion reasons/counts and separate full-baseline coverage. Model failure on a locked row is an error, not a silent drop.
- Pure price baseline -> +peer/spreads -> +macro -> +existing technical, keep/winsorized. Missing flags и past-only imputer/scaler fit на каждом training fold, never val; no bfill. Price/target columns не обрезаются. Train/inference одно состояние, continue сохраняет initial cleaner/scale или делает full refit при смене состояния.
- Model classes: regularized logistic (L1/L2/ElasticNet и temporal-smooth arm), linear lagged/time-series regression на существующую1d/1w return с train-only probability calibration; CatBoost; LightGBM; статистические ARIMA/SARIMA/SARIMAX и exponential-smoothing baseline, отображающие forecast return в направление/вероятность на train-only mapping; actual past-window RP-GCN binary vs weighted recurrence adjacency и frozen OOF graph embedding->boosting hybrid. Regression forecast используется для существующих1d/1w, не новая target task. XGBoost допустим как дополнительный GBDT arm только после core, не вместо отсутствующего класса.
- Graph design bounded: windows64/128/256, normalized past-only return state, delay1/2/4, recurrence distance quantile.1/.2/.3, binary/weighted adjacency;2 graph-convolution layers mean pooling и classification head, embedding размер16/32/64. Новые library calls/dependencies и GPU compatibility сверяются Context7 до кода. Hybrid uses ONE encoder fitted on an earlier mature-train representation segment, frozen for later mature-train boost/OOF records and validation. Never concatenate independently trained fold latent bases and infer with a new encoder. Persist encoder cutoff, identity/hash and embedding schema; reload-test actual embedding+boost predictions. Standalone GCN may fit full mature train. Within-inner-train representation+boost is legitimate but is not called OOF.
- Statistical features только causal prefix; ARMA/SARIMAX/GARCH/STL/EMA/derivative modules проверяются prefix-invariance до использования. Полные train fittedvalues с будущим не допускаются. Standalone stat models и stat-as-features измеряются отдельно.
- Feature selection: all/no-selection, group ablation, MI topK32/64/128/256, mRMR sameK, SHAP sameK; выборK внутри train folds. Numeric engineered pool EMA5/7/30/200+lags/returns/accelerations/volatility/calendar/peer/macro interactions, dedup constants/correlated duplicates на train. Цель ~1000 candidates при достаточной distinctness, exact generated/selected counts фиксируются, не дублировать ради числа. MI null:100 deterministic day-block permutations внутриticker, preserving grouped daily outcomes; lead/lag/drift MI diagnostics train-only. SHAP sampling/seed фиксируются, не объяснять выбор с val labels.
- HPO по pooled inner-fold ROC-AUC, same locked inner coverage per arm, single-class/undefined fold explicit error, не победитель. TPE seed42, persisted trial ledger/SQLite и failed states. Stage1:20 trials/семейство/horizon, stat orders ограничены small p/q0..3,d0..1,season observed bar/day counts from train, graph choices выше; trees25..2000/depth2..8/LR.01...2, linear C.001..1000/penalties. Scheduler/window HPO отдельно12configs, не полный cross-product с family/feature pool. После measurable improvements top2/class получают20 further trials; best of every class проходит final full train fit, а overall top3 - seeds42/1729/2026. Seed stability не выбирается по лучшему seed на val; report mean/spread и primary seed42. Неограниченная длительность разрешает завершить этапы, не бессмысленный бесконечный search.
- Calibration/meta fitted на train OOF **earlier prediction records with matured labels only**; OOF generation purged; calibration block2019-2021, audit block2021-2023, then finalized train-OOF calibrator applied val. При выборе raw/Platt/isotonic использовать inner audit ROC/Brier/logloss, not outerval training. OOF stacking/error-correlation and meta-label gate обучаются на временно честных predictions. Сохранить proof boundaries.
- Temporal arms на лучшем представительном linear/GBDT и agreed finalists: frozen, monthly/weekly full refit, daily append where model supports genuine continuation, recency weight1/2/3 lastweek overlast2months, dyadic1/2/4/8/16/32/64weeks mean vs logisticstack, resetmonthly vs noreset, bounded corrector alternative without dropping first booster trees. Odd/evenweeks и3of5day diversity - отдельные matched ablation arms, not shared base protocol. Для класса без native append нет fake append alias: full refit собственный arm, corrective ensemble требует genuine implementation/measurement.
- Winner: maximum finite **val ROC-AUC** на locked rows primaryseed42, tolerance1e-6 tie -> lower inner-CV-selected model complexity then stable registry order. Raw/calibrated variants отдельны, calibration не fitting на val. Не обещать улучшение baseline. Record AP (step average precision, not trapezoid), Brier/logloss/accuracy/ECE and CEM+ntrades/notional on same IDs. Delta+day-block bootstrap95% interval1000replicates; без необоснованных significance claims.
- CEM fixed threshold.6/maxshares100/confidence sizing/allowshorttrue; gross scenario0bps and declared commission/slippage scenarios(5+5),(10+10)bps per side as sensitivities, not economic champion. Confidence diagnostic thresholds.5/.55/.6/.65/.7, fixed/proportional sizing and confidence-magnitude plot; no capital/dynamic exits.
- Artifacts unique nooverwrite, lifecycle initializes before config/data, attempted/performed/fitcounts truthful on partial fail. Native model/state formats per family plus JSON schema, exact features/transforms/calibrators, cutoff/events/row IDs/dataSHA/configSHA/source bundle hash/seeds. No untrusted pickle; safe dependency-native formats verified in implementation docs. Same-input predictions after reload equality within declared numeric tolerance,1e-12 CPU and1e-6 neuralGPU; graph/hybrid reload both embedding and tabular estimator states.
- Resource control after verified hardware: one heavy GPU fit concurrently, independent CPU stat/linear/feature jobs parallel within explicit total-core/RAM budget derived from actual inventory, reserve OS/I/O capacity; cap nested BLAS/OpenMP threads per worker so jobs do not oversubscribe. Device eligibility requires documented supported API/build and observed driver/runtime; do not presume LightGBM Windows GPU support, record actual CPU when required instead of claiming GPU. Pin train-fold feature caches and common row masks to data/config/source hashes and reuse across compatible trials; lazy/vectorized RP minibatches, never preallocate every dense adjacency for all windows. Exact absolute remote interpreter+venv+hostname guard, fresh snapshots/module-source check, no local fits even tiny, no dataset uploads/mutations, no old runs overwritten. Fastworker owns SSH recovery/inventory; no duplicated diagnosis here.

### Testing Decisions

Highest seam is study CLI -> immutable prediction artifact -> replay metrics/report. Tests compare real saved outputs, cohort IDs, timestamp behavior and reloads, not implementation strings or mocked scores. Existing walkforward/search/logging tests are prior art. No tests run in this preparation: upstream suite contains fits; all fit/integration tests run remote after plan approval. No-fit tests only explicit selected functions in asserted local venv.

### Out of Scope

New Polymarket/news/numericIFRS corpora; actual RL agent; capital/multi-open-position simulator and dynamic exits; newhour/multitask/distribution targets; main/oldbranch mutations; scraping/credentials; claiming smoke or historical invalidCV as new quality; literal completion of excluded44ideas. Previous archivalweights remain evidence, not current checkpoints.

## Global Constraints

- Current permission: director-approved phased source implementation1-3 and explicitly selected local no-fit tests. No dependency installs, remote fits, commits or pushes until director coordinates verified remote execution.
- Training only authorized SSH laptop, exact assertedvenv/hostname; primary never fit. No secrets read or data writes.
- Every core arm actual evaluation; failed run != measured didn'thelp. No narrowed scope without owner decision.
- Pinned72cab SHA, mature labels, train-only selection/calibration/meta, untouched-by-selection test2025+, same val cohort/predictions.
- Existing team logging schema1 reused; current baseline untouched. New folders INDEX, plans underplans, namedgitadd only after later authorization.

## Review Focus

1. Sparse/new ticker/late-start history: fixed cohort cannot silently change by model; fold/val exclusion reasons prefit, no imputed future windows.
2. Week labels crossing boundary and duplicated same-day targets: correct purge, weights and day-block null/bootstrap; changing cross-ticker input order cannot leak.
3. Statistical/graph future-prefix perturbation: earlier features/predictions unchanged; no centered STL/smoother/training-embedding leakage.
4. Partial native fit, undefined trial, missing artifact or reload discrepancy: honest failed lifecycle, retained partial outputs, no fabricated fallback/winner.
5. OOF selection/calibration and many-seed variants: no val-fit/posthoc cohort or bestseed cherry-pick; every metric consumes same saved predictions exactlyonce.

## Exact file map and interfaces

Reuse existing src/data.py,labels.py,features.py,anomalies.py,pretrain.py,online.py,scheduler.py,validation.py,tracking.py,profit.py,metrics.py contracts. Add focused stage3 files, not replace old modules:

| Files | Interface/responsibility |
|---|---|
|`src/study.py`|`preflight(config:dict,data_path:Path)->dict`;`run(config:dict,data_path:Path,output_dir:Path,*,runs_dir:Path)->Path`;cohort/folds/registry orchestration +persisted prediction/selection|
|`src/study_features.py`|`fit_transformer(train:DataFrame,spec:dict,horizon:str)->FittedFeatures`;`.transform(frame)->DataFrame`;`.save(path)`/`load_features(path)`;causal generation/selection/trainingstate|
|`src/study_models.py`|`fit_model(family:str,train:DataFrame,features:list[str],horizon:str,params:dict,output:Path)->FittedModel`;`.predict_proba(frame)->ndarray`;`.save(path)`/`load_model(path)`;linear/CB/LGBM/stat adapters|
|`src/rp_gcn.py`|`fit_graph(train,features,horizon,params,output)->GraphModel`;causal windows/binaryweightedgraph/embedding +safe native persistence;`.embed(frame)`and`.predict_proba(frame)`|
|`src/study_report.py`|`evaluate_predictions(path:Path,policies:list[dict])->dict`;`build_report(study_dir:Path,output_dir:Path)->Path`;no fitting;winner table/artifact summaries|
|`scripts/run_study.py`|`preflight`default,explicit`--train`;`replay`metrics/report fromsavedpredictions;`--config --data --output --runs-dir --horizon --threads` noargabbreviations|
|`experiments/stage3/INDEX.md`,`core.json`,`families.json`|lockedprotocol/arms/searchspaces/resource settings;no dataset or false outcomes|
|`tests/test_study_protocol.py`,`test_study_features.py`,`test_study_models.py`,`test_rp_gcn.py`,`test_study_report.py`|observable acceptance/regression cases below;remote-fit guard|
|`notebooks/stepan/stage3_model_selection.ipynb`|executed report importing study_report, no copied training engine|
|`experiments/stage3/README.md`,`README.md`,`requirements.txt`|actualcommands/results/limitations and onlyapprovedused dependencies|

## Фаза1: Protocol, fixed cohort and replay seam

Consumes existing labels/data/metrics/tracking; produces sharedmanifest/cohort/folds/studyCLI used by all later phases.

- [ ] RED `test_same_cohort_for_missing_graph_history`: one ticker starts late, prefit selectedIDs identical acrossfamilies and saved exclusion counts literal expected; attempting model-specificdrop raises.
- [ ] RED `test_week_crosscut_labels_never_fit`, `test_test_rows_not_loaded_for_selection`: future targets/test marker must not enter train or selection transforms.
- [ ] RED `test_replay_uses_one_prediction_artifact`: metrics/replayed table use exactly same IDs/probabilities; replay succeeds with model files unavailable and never callsfit/predict.
- [ ] Explicit nofitpytest for phase1 guardedvenv expectedRED; implement src/study.py+script/preset contracts; no fake fit implementations. GREEN exact tests; fit seams await phase2.
- [ ] Nativebaseline reproduction remote only after fullimplementation authorized: saved oldconfig300/d6/.05 +constants and currentmain baseline2000/d3/CV as separatelynamed references, both lockedsamecohort; fullbaselinepopulation extra column not mixed.

## Фаза2: Causal features and selectors

Consumes fixed innerfolds/cohort; produces FittedFeatures state reusable by everyfamily.

- [ ] RED `test_future_prefix_perturbation_preserves_earlier_features`, `test_imputer_cleaner_selector_fit_only_mature_train`, `test_continue_transform_stays_initial` with nonconstantprice/outlier/future perturbation fixtures.
- [ ] RED `test_mi_null_permutation_keeps_ticker_day_blocks`, `test_mrmr_avoids_duplicate_feature` independentlyconstructed duplicated features; `test_shap_selector_does_not_consume_val_labels` observable selectedstate unaffected byval-label perturbation.
- [ ] Implement time/technical/lag/stat pool and no-selection/MI/mRMR/SHAP; obtain docs for chosen APIs first, don't duplicate oldfeatureconvention. Fitselectors inside each trainingfold, persist exactcolumnorder/state.
- [ ] GREEN nofit invariants; remote selector/stat real fits pass causalprefix tests before research sweeps. Exactgenerated/selectedcounts inmanifest.

## Фаза3: Different model classes and safe reload

Consumes same featurestate/splits; produces FittedModel and probability outputs onlockedcohort.

- [ ] RED real remote tests parameterized logistic/time-serieslinear/CB/LGBM/ARIMA/SARIMA/SARIMAX/ES/RPGCN/embeddinghybrid: nontrivialfit, native save/load, prediction equality, sameIDs.
- [ ] RED `test_graph_windows_never_cross_future`, `test_binary_weighted_graph_are_real_distinct_arms`, `test_hybrid_embeds_with_oof_provenance`, `test_stat_forecast_probability_mapping_fits_train_only`.
- [ ] Implement src/study_models.py+rp_gcn.py, explicit missingness/categorical handling and mature weighting, statisticalprobabilitymapping, actualgraphmessagepassing (no tabular stand-in). Nativeformats no untrustedpickle.
- [ ] GREEN tests remotely after verifiedsource snapshot. Tinyfit tests prove mechanics only, not quality; research fullfits phase6 mandatory.

## Фаза4: Calibration, regularization, temporal/ensemble ablations

Consumes honest OOFrecords/models; reuse OnlineModel/DyadicEnsemble where contracts fit. Extend focused study modules, do not silently reinterpret legacyalgorithm.

- [ ] RED `test_calibration_and_meta_have_earlier_mature_records_only`, `test_smooth_penalty_groups_ticker_time_not_concatboundaries`, `test_recency_weight_combines_with_labelweights`, `test_reset_discards_corrections_not_early_boostertrees`.
- [ ] RED `test_dyadic_member_and_meta_update_after_label_matures`, `test_failed_append_not_relabelled_refit`, `test_saved_probabilities_reproduce_cost_scenarios`.
- [ ] Implement raw/Platt/isotonic;L1/L2/ElasticNet/smooth arm;refit/append/recency/dyadicmean+stack/reset/boundedcorrection anddaydiversity arms fromapprovedscope. Eachsamecohort, namedtrajectory/runtime; target1d/1wonly.
- [ ] GREEN remote realfits+reload eachstatefulfamily, no mocks replacing models. Existingbaseline tests remain green.

## Фаза5: Persistent HPO, selection and failure journaling

Consumes all real family/feature/temporal arms, produces fulltrial ledger+winners.

- [ ] RED `test_undefined_auc_never_wins`, `test_every_trial_has_fold_rows_duration_error`, `test_partial_fit_failure_retains_true_trainingperformed`, `test_unique_outputs_parallelwriters`, `test_seed_selection_not_best_val_seed`.
- [ ] Implement explicit stagedbudgets/spaces above with oneROCobjective/fixedinnercoverage;save successfulandfailedtrialDB,features+preprocessing+effectiveparams+trainingevents/runhash;don'treuse historicalscores.
- [ ] GREEN nofit lifecycle/selection tests then remote successful+failedtrial consumers. Runners explicitprotocol/resources, no ever-growingfullCartesian sweep.

## Фаза6: Full agreed study and model choice

- [ ] Runtime prerequisitefastworker restoresSSH; independentlyverifyphysicalhost/absolutevenv/source paths+dataSHA/hardware;installapproved deps onlyisolatedvenv. New snapshots/roots only. No fit until director execution authorization.
- [ ] Run data/protocolpreflight and fail-fast causal/reload integration suite; actual CPU/GPU smoke on supported builds plus measured pilot memory/latency/resource caps before HPO. Then full research baseline+all agreed family fits+20trialstage1/selectedstage2/temporal12configs+featureablation;validate convergence/effectiveiterations and finalist seeds, never promote tiny smoke/pilot scores as quality results.
- [ ] Fill armledger eachcorevariant withactualmetrics+trial/foldprovenance;failedarm repaired or explicitlydirector-reviewed blocker, never unobserved "didn'thelp".
- [ ] Choose overallchampion peragreedROC-AUC tie rule oncommonval;report everyfamily and seedstability, sharedsavedprediction secondarymetrics/CEMcostscenarios. Save finalist and per-family representativeweights+state, reloadpredictionequality onactualdata.
- [ ] Produce paired day-block uncertainty/regime/liquidity/sharetypeslices/SHAPconfidence diagnostics. Test2025+ remainsunreadforselection.

## Фаза7: Executed notebook, report and publication gate

- [ ] RED `test_report_metrics_match_saved_predictions`, `test_no_fake_missing_arm_metric`, `test_winner_and_config_match_artifact`, `test_saved_family_model_replays_without_refit`.
- [ ] Implement report+executednotebook withmodelcomparisonmetric table, chosenmodel/settings/features, baselineΔ, helped/didn'thelp evidence, runtime/coverage/calibration/anomaly/SHAP/MI summaries andexcluded44ledger. Notebookreadsartifacts ratherthantraining hiddenin cells.
- [ ] GREEN replaytests and execute notebookremote withactual artifacts; saved outputs/no exceptions, fullremotepytests. Allchangedcallsites/tests/docsupdated, no copiedfullpredictiondata/dataset/secrets.
- [ ] Fresh staticcode/spec review. Fiximportantfindings RED/GREEN;maincontroller checks observedresults then authorizesnamedcommits/push NEWfeatureonly; current preparation doesnotauthorize publication.

## 44-idea traceability and approved checkpoint boundary

`IDEAS.md` is unchanged. I=in-scope measurement/infrastructure, P=partial approved diagnostic not whole originalidea, O=owner-approved exclusion.

|#|Disposition / phase|
|---|---|
|1|I price/peer/macro matchedablation+SHAP ph2/6|
|2|I actualRP-GCN binary/weighted and embeddinghybrid ph3/6; partition-local windows, common max256 warm-up prefit; one frozen earlier-train encoder identity for hybrid|
|3|O newPolymarketcorpus; nofake availabilitytest|
|4|O newhistoricalnews/numericIFRS; existingverifiedmacroonly|
|5|I raw/Platt/isotonic curves/Brier/confidence ph4/6|
|6|I z/IF overlap/errors,market/liquidity/sharetypes,SHAP ph2/6|
|7|I dyadic suffix mean/meta ph4/6|
|8|I linear/statistical/ES/GBDT/regularization comparisons ph3/4/6|
|9|I fixedconfidence thresholdsdiagnostic ph6|
|10|I fixedindependenttradeCEM andcurves ph1/7|
|11|P fixed/proportional sizingdiagnostic; no portfoliocapital ph4/6|
|12|O dynamicexit/holduntilflip simulator|
|13|O capital/multi-position simulator|
|14|P fixedbpscostsensitivity; fullrealtradingexcluded|
|15|I frozen/refit/append/dyadic trajectories ph4/6|
|16|I genuineappend/boundedcorrector onexistingtasks ph4|
|17|I recencyweight1/2/3 distinctfromlabelweights ph4|
|18|I monthlyreset/refit controls ph4|
|19|I boundedcorrectors/no earlytree deletion ph4|
|20|I heterogeneousOOFmean/meta plusGCNhybrid ph3/4; hybrid never mixes unaligned independently trained fold latent bases|
|21|I odd/evenweeks,3of5days diagnostic ablation ph4/6|
|22|I L1/L2/ElasticNet/temporal smoothness ph3/4|
|23|I causalpastdecomposition ph2|
|24|I EMA/derivative causalfeatures ph2|
|25|I standalone stat vs statfeatures vs ensemble ph2/3/6|
|26|I engineeredpool (~1000 distinctcandidates),selectors ph2|
|27|O newdistribution/interval forecasttask|
|28|O newmulti-task/magnitude/confidenceforecasttasks|
|29|I OOFmeta-label reliabilitygate onexistingdirection ph4|
|30|I confidencemagnitude diagnostics, no newtargetfit ph6|
|31|O actualRLagent/environment; QfeatureisnotRLtest|
|32|P mature-profit drift diagnostics only; no feedbackprofitfeature model required incheckpoint|
|33|I maturewalkforward/rolling-expanding ph1/4|
|34|P sharedhistoryevaluation/replay+savedmodel inference; liveonlineparserexcluded|
|35|P separate1d/1w;hour/multitaskexcluded|
|36|I stagedwindow/frequency/recencyHPO ph4/5|
|37|I reuseScheduler ph4|
|38|I modeladaptersforapprovedclasses ph3|
|39|I trainloss vsprimaryROC+secondarymetrics ph1/5|
|40|I safeweights/state/schema/hashes/reload ph3/7|
|41|I identicalfit/predictpreprocessing ph2/3|
|42|I orderedmatchedablationledger ph6|
|43|I sharedmodules+executednotebook+versionedartifacts ph7|
|44|I MI/mRMR/SHAP comparison,blocknull/leak/leadlag/drift; O conditionalnewsourcevalue (3/4excluded);RPdelaydiagnostic trainonly ph2/3/6|

## Preparation outcome / unresolved operational gates

Preparation completed on isolated branch b44b9d3+8c91af2/ef790ab; director subsequently approved SSH-independent phases1-5 source work. Source implementation, pure tests and canonical filtered preflight now exist; no learned fit, dependency install, SSH operation, commit or push was performed by this worker. Actual learned/native acceptance and full research remain unrun pending verified remote runtime. Exact environment-specific commands and proof logs are retained outside Git in the controller's implementation ledger; only repository-relative consumer instructions are publication inputs. Historical preparation-only permission wording above does not supersede explicit later authorization.

### Approved causal corrections and execution rulings

- Ruling: graph windows are partition-local, including each scored inner fold; common max256 warm-up is locked for ALL families before fitting — IDEAS2:22 forbids cross-partition windows even if chronological — cost is reduced explicitly reported common coverage; full baseline coverage stays separate.
- Ruling: hybrid representation is a single earlier-train fitted, frozen encoder — fold-specific latent coordinates are not aligned and cannot be pooled as tabular columns — cost is less boosting/representation training data; persist cutoff/hash/schema and verify actual reload.
- Phases1-3 source/no-fit execution authorized on 2026-12-06; operational fit/dependency/publication gates unchanged. XGBoost is an additional measured arm after CatBoost/LightGBM when official dependencies are available. Idea32 remains mature-profit drift diagnostic only.

### Offline execution status (2026-12-06)

- Protocol is now `stage3-partition-local-cold64-v2`: common eligibility additionally requires64 completed observed ticker-days, alongside1000 preceding bars and partition-local256bar graph warm-up. Statistical arms are fixed parameters plus causal same-family cold initialization/state updates, not falsely labelled fully frozen. All11 assets remain eligible under the same predeclared rules; no post-fit cohort drops.
- Ph1 offline seam observed: original6 protocol RED assertions followed by pure GREEN; canonical entire CLI preflight succeeded, SHA pinned,239045pre2025 stock rows, maximum loaded observation2024-12-31, zero application test rows. Common val63698/62681 and full baseline67258/66241 are explicit separate coverage. Actual baseline model fits remain unrun.
- Ph2 source: immutable feature states, group/technical/EMA/lag/one-sided trend+past-slot seasonal decomposition, bounded train-day MI/mRMR/null/lead-lag/drift and SHAP diagnostics, causal parameter-prefix stat-as-boost features plus matched training-row comparator, persisted source/data/fold/spec feature caches. Pure invariants observed; learned selector/stat/anomaly/SHAP fits and research ablations remain unrun.
- Ph3 source: logisticL1/L2/ElasticNet/smooth, existing-horizon Ridge-return with earlier held-out mapper, CB/LGBM/XGB, real ARIMA/SARIMA/SARIMAX/ES, lazy endpoint-batched binary/weighted RP-GCN and earlier-frozen-basis graph hybrid, safe JSON/native manifests/reload paths. Fixed-parameter statistical inference and pure graph checks observed;12-family real fit/reload suite is authored in `tests/test_study_native.py` and explicitly NOT RUN locally.
- Ph4 source: train-OOF Platt/isotonic/raw audits; heterogeneous mean/stack/reliability gate; Scheduler trajectories frozen/refit/nativeCBappend/recency/dyadicmean+stack/correctors/reset/day-diversity; saved member/cleaner/meta/corrector trajectory checkpoint loader. Correctors use current complete ensemble negative gradient; capacity triggers full base refit, never old-correction truncation. Pure chronology/state checks observed; stateful actual fits/replay remain unrun.
- Ph5 source: SQLite fold/trial ledger, sequential20trial train-only family TPE; measured-improvement top2/class continuation via `search --resume --stage2`; separate12configuration temporal search; source/data/config guarded resume; selected family finalfits and primaryseed42 ranking, top3 seeds42/1729/2026, audit-selected calibrators. Pure lifecycle/ranking/journal checks observed; actual interrupted/failed/successful fitting consumers and complete search remain unrun.
- Verification observed: owned production files syntax compiled; explicitly selected no-fit study tests56passed10.59s; actual CLI badJSON `--train` exits1 failed/config and unauthorized runtime exits1 failed/guard with zero fit operations. Final remote-test file syntax checked separately after creation. No whole pytest suite was run because existing tests fit models.
- Checkboxes above remain unchecked where they bundle source with remote learned acceptance; this is source/offline handoff, NOT completed phases1-5 research or approved merge/publication.

### Runtime repair and CEM reporting operational update (2026-12-07)

- Старый remote HPO `search3-s_linear` использовал snapshot `memlight2`: L1/liblinear, `max_iter=5000`, полный fold 117322 × 1236, одно CPU-ядро при простаивающем GPU. Остановлена только старая задача; её artifacts сохранены. Новый запуск использует существующий `memlight4`/SGD source и явный вариант `logistic-regularized-sgd`, не смешивая optimizer/source identity со старым поиском.
- Измеренный full-fold SGD benchmark: **59.032 s, 86 итераций**. Первые полные трёхфолдовые trials отдельных `search4-s_linear-1d`/`search4-s_linear-1w`: **154.282 s / 133.141 s**, без ошибок. Это свидетельства исполнения, не завершённый HPO или новая quality/champion оценка.
- Lightstat завершён: **24/24 кейса, 8478 внутренних fit-операций, 0 ошибок**. Tree HPO stage1 завершён: **360 fit-операций, 0 ошибок**; stage2 и outer validation выбранных конфигураций ещё не завершены.
- Replay/source notebook обязаны показывать validation CEM, CEM baseline и **абсолютную** Δ CEM по тому же горизонту и exact policy/издержкам; inner folds не сравниваются с validation baseline. Неопределённый CEM/отсутствующий baseline не заменяется нулём. Процентная Δ не применяется, включая отрицательный baseline. CEM означает среднюю денежную прибыль на независимую сделку, не портфельную доходность. ROC-AUC остаётся согласованным primary objective, пока пользователь его явно не изменит.
- Полный исходно согласованный Stage3 scope **не завершён**: продолжение HPO/outer validation, temporal variants, seed stability и остальные исследовательские gates остаются открытыми; они не являются owner-approved exclusions. Исторический executed notebook `linear5` не подтверждает новые CEM baseline/Δ колонки; source notebook обновляется без фабрикации outputs.

## Explicit owner-approved short finish (2026-12-07)

The user has now explicitly approved the following bounded finish because of the deadline. This approval supersedes earlier statements that unfinished original-scope work had not been owner-deferred; it does not retroactively label unfinished experiments as completed or unsuccessful. No further scope question is required.

### Four separately required acceptance gates

1. **Selected-HPO same-cohort final validation:** select only fully completed, successful trials using their honest train-only inner-fold ROC-AUC; preserve trial/source/config provenance and reuse their saved inner-fold predictions. Final-fit only the needed selected CatBoost/LightGBM/XGBoost and regularized-SGD configurations on mature pre-2023 training, then score locked 2023–2024 validation. Retain all 11 stocks and horizons 1d/1w; locked eligible validation counts are 63698/62681. Test 2025+ is not read.
2. **Mandatory economic comparison:** for every reported raw/calibrated candidate, show CEM, absolute Δ CEM versus the same-horizon global baseline under the exact same policy, trades and normalized notional/turnover metrics, at 0+0, 5+5 and 10+10 bps per side. Keep matched statistical-feature comparator deltas separate. ROC-AUC remains primary; distinguish its leader from an economic candidate and disclose tradeoffs. No threshold tuning on validation.
3. **Finalist stability:** evaluate primary seed 42 and seeds 1729/2026 for the unique per-horizon ROC winner and, only when different, an economic candidate. Never select the luckiest seed or assume determinism from a solver label. Period/ticker slices and paired day-block uncertainty use saved common-cohort predictions rather than new training. Record actual solver, effective settings, failures and fit counts.
4. **Honest calibration and CEM:** reuse saved honest OOF records with mature train-only fit/audit boundaries to fit scalar Platt and isotonic calibrators; do not fit calibrators on validation. Compare raw/Platt/isotonic probability metrics and economic CEM under the unchanged fixed policy, allowing trade counts to change. Save calibrators, preprocessing and candidate provenance and verify actual final-weight/calibrator reload reproduces predictions.

### Delivery and execution constraints

- Consolidate existing saved baseline/incumbent/L2/stat-feature evidence with selected HPO final validation; execute the consolidated notebook/report against actual final artifacts, not historical linear-only outputs. No notebook training loop or fabricated output.
- Freeze/process control is owned by the fast worker. Consume its `short-finish-selection.json` and freeze report without stopping or relaunching processes here.
- Use an immutable fresh source snapshot, existing shared data and verified physical remote host/absolute venv guards; no local training, dependency installs or secrets. Inspect existing finalization before execution: do not blindly run a command that retrains all folds/seeds/classes.
- Record architecture, exact candidate/trial provenance, concrete fit count and all four acceptance results in external `short-finish-implementation-report.md`. Add TDD coverage only for new behavior, preserving existing production APIs/patterns.
- Final feature-branch publication follows director review; no commit/push before that gate, no force/main/merge. A bounded finish is not completion of the original full research matrix.

### Explicit owner-approved deferrals

Deferred from this finish: stage2; additional graph/stat/smooth/ridge HPO; SARIMA/SARIMAX statistical features; refit/append/recency/dyadic/stack/odd-even/reset/corrector trajectories; and full sequential ablation. Preserve existing artifacts and report these as **deferred by the user's current explicit approval**, not as failed experiments, negative evidence, or silently completed work.

### Accepted bounded design refinements

- Include **all existing fixed-run validation metrics** as descriptive competitors, not only the earlier 16-case CEM sample; reuse their saved artifacts. Primary selection remains seed 42 and common-cohort ROC-AUC. If retained, a distinct 5+5 bps CEM counterpart is descriptive, not a guaranteed economic/portfolio champion; disclose trade counts and `enough_trades`.
- Calibrate **only the unique raw finalists** (per-horizon ROC winner plus distinct descriptive economic counterpart): at most four base configurations. Existing scalar Platt/isotonic fit+audit then final-fit requires four lightweight scalar fits per base configuration, **at most 16 scalar calibration fits**, not calibration of all descriptive competitors. Raw transformation is not a fit.
- Candidate final fitting is at most eight selected HPO base fits before exact compatible persisted-config reuse; finalist extra seeds require at most four to eight further base fits. Reuse compatible persisted preprocessing/models where demonstrated, not by assumption. Keep original trial source/config identity alongside explicit parameter-transfer provenance into the fresh snapshot; never rewrite identity to pretend compatibility.
- Preserve already verified actual CPU/GPU eligibility, device, precision and objective settings. No additional HPO, ensembles, generic framework, process stopping or arbitrary optimization-setting change belongs in this implementation.

### Short-finish acceptance observed

- All four reduced-scope gates passed on actual remote artifacts: **8 selected final base fits + 8 additional seed fits + 16 scalar calibration fits; 0 new OOF fits**. All 11 stocks, validation 63698/62681, and zero materialized 2025+ rows were verified before final fitting; original trial identities and reused OOF paths remain explicit.
- Raw primaryseed42 ROC winners: daily selected regularized-SGD trial15 **0.559841305045283**, weekly existing `cb-no-causal-decomposition` **0.5478986205624747**. Their raw CEM at5+5 is17.105876712699718/94.27464778793889. Smooth counterparts remain descriptive with fewer trades, not portfolio champions.
- Train-audit map selection remains separate: daily SGD Platt, daily smooth raw, weekly CatBoost isotonic, weekly smooth isotonic. Several selected calibrated variants have zero fixed-policy trades; undefined CEM/absolute delta remains null. No threshold retuning or calibrator fit on validation occurred.
- An explicit separate **post-run** audit verified80 raw seed-provenance records with no unknown/mismatched stochastic seeds; it is bound to summary/portable weights. One daily-smooth isotonic composed reload differed1.8205437157803317e-12 from CSV-based replay; actual copied native model→unchanged map validation predictions and dependent metrics were recomputed without refit, changing neither train-audit choice nor raw model selection. Final composed checks all meet1e-12 (maximum3.0175861809311755e-13).
- `experiments/stage3/results/short-finish/` contains final report/summary, all-cost CEM deltas, cached period/ticker diagnostics with **200** paired bootstrap replicates, per-case provenance, native/composed reload proof and portable11-model ZIP/manifest. The 200 replicates are bounded descriptive uncertainty, not the original1000-replicate procedure or significance proof.
- Actual consolidated notebook executed12 cells/6 code cells/0 errors in7.17s. All six cached source cells also ran under the asserted local no-fit interpreter using the repository-relative artifacts, with all100 original remote CSV paths absent. No prediction CSV or dataset was copied into Git.
- This completes only the explicitly owner-approved short finish. The listed original-scope deferrals remain deferred; publication awaits director review, with no new commit/push performed by this workstream.
