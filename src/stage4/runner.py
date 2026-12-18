"""Stage4 v2: individual members, immutable OOF and a static polynomial stack.

Every fit requires authorization. Selection physically reads only obs < B;
only the authoritative locked holdout reader can read B..E. Fixture smoke never
opens the supplied official input paths.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

B = '2025-11-28T15:00:00'
E = '2026-11-28T15:00:00'
MODES = ('audit', 'smoke', 'profile', 'hpo-members', 'replay-members', 'hpo-meta', 'lock', 'test')


class RunnerError(RuntimeError):
    pass


def _notice(event, **fields):
    print(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'event':event,**fields},
                     ensure_ascii=False,default=str),flush=True)


@dataclass(frozen=True)
class Member:
    member_id: str
    arm_id: str
    group: str
    horizon: str
    family: str
    temporal_smooth: bool
    frequency: int
    unit: str


def _hash(value):
    from .gates import canonical_hash
    return canonical_hash(value)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _json(path, value, *, canonical=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    if canonical:
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                             allow_nan=False, default=str).encode()
        with temporary.open('wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    else:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False, default=str)
            stream.flush()
            os.fsync(stream.fileno())
    os.replace(temporary, path)
    return str(path)


def load_config(path):
    config = _read(path)
    from .gates import ARM_IDS, _ensemble_roster
    if config.get('version') != 'stage4-v2' or tuple(config.get('arms', ())) != tuple(ARM_IDS):
        raise RunnerError('configuration must declare v2 and the authoritative exact sixteen ARM_IDS')
    if config['seed'] != 42 or config['protocol']['B'] != B or config['protocol']['E'] != E:
        raise RunnerError('seed42 and pinned published B/E are immutable')
    if config['protocol']['known_at_rule'] != '<':
        raise RunnerError('strict known_at<T is mandatory')
    if _ensemble_roster({**config['protocol'], 'groups': config['groups']}) is None:
        raise RunnerError('the final pipeline requires the frozen ensemble-only policy')
    if config['trading_policy']['threshold'] != config['protocol']['evaluation']['trade_confidence']:
        raise RunnerError('trading policy differs from the frozen threshold')
    expected = {'plain': {'1d': [1,2,4,8,16,32,64], '1w': [1,2,4,8,16,32,64]},
                'pm': {'1d': [1,2,4,8,16,32,64], '1w': [1,2,4,8,16]}}
    for group in expected:
        if config['groups'][group]['frequencies'] != expected[group]:
            raise RunnerError('frequency coverage changed without protocol approval')
    return config


def build_members(config):
    members = []
    excluded = set(config['protocol']['evaluation']['excluded'])
    for arm in config['arms']:
        base = arm.removesuffix('__short')
        bits = base.split('_')
        group = 'pm' if arm.endswith('__short') else 'plain'
        horizon, family = bits[:2]
        unit = 'w' if horizon == '1d' else 'mo'
        for frequency in config['groups'][group]['frequencies'][horizon]:
            name = f'{arm}__{frequency}{unit}'
            if name not in excluded:
                members.append(Member(name, arm, group, horizon, family,
                                      base.endswith('_ts'), int(frequency), unit))
    return tuple(members)


def meta_folds(config, group):
    # The same last four quarterly validation blocks for every arm/group.
    starts = ['2025-01-01', '2025-04-01', '2025-07-01', '2025-10-01']
    ends = starts[1:] + [config['protocol']['B']]
    return [{'train_end': lo, 'validation_end': hi, 'fold': lo} for lo, hi in zip(starts, ends)]


def member_params(config, member, overrides=None, fixture=False):
    result = {**config['member_defaults'], **(overrides or {}), 'family': member.family}
    result['gamma'] = float(result.get('gamma', .1)) if member.temporal_smooth else 0.
    if fixture:
        result.update(pretrain_steps=8, update_steps=3, pretrain_trees=2, update_trees=1,
                      depth=3, anchor_size=32)
    return result


def _source_bundle(root, config, data, pm, run_id):
    repo = Path(__file__).resolve().parents[2]
    paths = sorted([*repo.joinpath('src').rglob('*.py'), *repo.joinpath('Data/Parser').glob('*.py'),
                    *repo.joinpath('Data/Parser').glob('*.json'), repo / 'scripts/run_stage4.py',
                    repo / 'configs/stage4.json', repo / 'requirements.txt'])
    files = {p.relative_to(repo).as_posix(): sha256_file(p) for p in paths}
    manifest = {'schema_version': 2, 'run_id': run_id, 'source_hash': _hash(files),
        'source_files': files, 'config_hash': _hash(config), 'config': config,
        'data_path': str(data), 'data_hash': config['data']['sha256'],
        'pm_path': str(pm), 'pm_hash': config['data']['pm_sha256'],
        'versions': {p: importlib.metadata.version(p) for p in ('numpy','pandas','pyarrow','catboost','scikit-learn','optuna')}}
    path = root / 'manifest.json'
    if path.exists():
        old = _read(path)
        for key in ('source_hash','config_hash','data_hash','pm_hash','run_id'):
            if old[key] != manifest[key]:
                raise RunnerError(f'run identity changed: {key}; choose a new run-id')
    else:
        _json(path, manifest)
    return manifest


def _load_features(config, data, pm):
    from .data_features import load_or_build_features
    return load_or_build_features(data, config['data']['cache_dir'],
        expected_sha256=config['data']['sha256'], until=B, pm_path=pm,
        pm_sha256=config['data']['pm_sha256'], feature_groups=('expanded',),
        forecast_options=None, rl_options=None, runtime=config['runtime'])


def _protocol(config, audit):
    result = dict(config['protocol'])
    result['groups'] = {g: {'T0': str(config['groups'][g]['T0']) + 'T00:00:00',
        'S': str(config['groups'][g]['S']) + 'T00:00:00',
        'frequencies': config['groups'][g]['frequencies']} for g in ('plain','pm')}
    result['cohort_hashes'] = audit['cohort_hashes']
    return result


def _gate(root, config, mode, authorization=None, fixture=False):
    from .gates import assert_ready_for_fit
    from .runtime import require_remote
    require_remote(config['runtime'])
    if fixture:
        assert_ready_for_fit(None, evidence=None, stage='fixture', real_data=False)
        return None
    audit = _read(root / 'data_audit.json')
    report = _read(root / 'risk_report.json')
    evidence = _read(root / 'evidence.json')['by_risk']
    protocol = _protocol(config, audit)
    assert_ready_for_fit(report, evidence=evidence, audit=audit, protocol=protocol,
                         stage=mode, real_data=True, authorization=authorization)
    return {'audit': audit, 'report': report, 'evidence': evidence, 'protocol': protocol}


def require_authorization(config, root, *, requested):
    if not requested:
        raise RunnerError('full HPO requires explicit --authorize-hpo after measured profile and a separate budget decision')
    path = root / config['hpo']['authorization_file']
    profile = root / 'profile_manifest.json'
    if not path.is_file() or not profile.is_file():
        raise RunnerError('measured profile and separate HPO authorization are required')
    permission = _read(path)
    if permission.get('full_hpo') is not True or permission.get('profile_sha256') != sha256_file(profile):
        raise RunnerError('authorization is not bound to the measured profile')
    if permission.get('member_trials') != config['hpo']['member_trials'] or permission.get('meta_trials') != config['hpo']['meta_trials']:
        raise RunnerError('authorized study budgets differ from configuration')
    permission['budget_hash'] = _hash({k:v for k,v in permission.items() if k != 'budget_hash'})
    return permission


def _columns(metadata, group):
    return [c for c in dict.fromkeys(metadata['feature_columns']) if group == 'pm' or not c.startswith('pm_')]


def _compact_replay_rows(consumer, raw_columns, *, horizon=None):
    """Own only the immutable raw columns and causal known-at for replay."""
    source = consumer
    if 'known_at' not in source.columns:
        if horizon is None or f'target_known_at_{horizon}' not in source.columns:
            raise RunnerError('compact replay rows require causal known_at or target_known_at_<horizon>')
        source = consumer.copy(deep=False)
        source['known_at'] = source[f'target_known_at_{horizon}']
    fields = list(dict.fromkeys([
        'row_id', 'ticker', 'begin', 'observation_time', 'known_at', *raw_columns
    ]))
    missing = [name for name in fields if name not in source.columns]
    if missing:
        raise RunnerError(f'compact replay rows missing required columns: {missing}')
    replay = source.loc[:, fields].copy()
    replay.attrs.update(consumer.attrs)
    return replay


def _prepare(frame, metadata, config, member, root, resources, *, extended=False):
    """One sorted mmap per group/horizon/family; teachers shared, learners not."""
    import numpy as np
    import pandas as pd
    from .data_features import Preprocessor, horizon_frame
    from .teachers import TeacherPair, fit_teachers, cached_augment
    from .resources import estimate_fit_ram_gib
    group = config['groups'][member.group]
    columns = _columns(metadata, member.group)
    identity = {'source': config['_source_hash'], 'data': config['data']['sha256'],
        'pm': config['data']['pm_sha256'], 'group': member.group, 'horizon': member.horizon,
        'T0': group['T0'], 'S': group['S'], 'columns': columns, 'teacher': config['teacher']}
    base = root / 'prepared' / _hash(identity)
    base.mkdir(parents=True, exist_ok=True)
    teacher_path = base / 'teacher'
    if teacher_path.exists():
        pair = TeacherPair.load(teacher_path)
    elif extended:
        raise RunnerError('test cannot fit missing frozen teacher')
    else:
        params = dict(config['teacher'])
        params.update(min_rows=1000 if member.group == 'plain' else 256,
                      min_days=180 if member.group == 'plain' else 60)
        start = group['teacher_start'] or str(frame.observation_time.min())
        _notice('fit_teachers_start',group=member.group,horizon=member.horizon,rows=len(frame),cutoff=group['T0'])
        teacher_mask = (
            frame.observation_time.ge(pd.Timestamp(start))
            & frame.observation_time.lt(pd.Timestamp(group['T0']))
            & frame[f'target_known_at_{member.horizon}'].lt(pd.Timestamp(group['T0']))
            & frame[f'target_status_{member.horizon}'].eq('OK')
            & frame[f'target_dir_{member.horizon}'].isin([0, 1])
        )
        teacher_rows = int(teacher_mask.sum())
        estimate = estimate_fit_ram_gib(
            source_rows=len(frame), source_columns=len(frame.columns),
            train_rows=teacher_rows, design_columns=len(columns))
        with resources.lease(threads=int(params['cb'].get('thread_count', 2)), ram_gib=estimate):
            pair = fit_teachers(frame, columns, horizon=member.horizon, teacher_start=start,
                pretrain_start=group['T0'], params=params, runtime=config['runtime'], output=teacher_path)
        _notice('fit_teachers_end',group=member.group,horizon=member.horizon,rows=pair.metadata['rows'])
    lo = int(frame.observation_time.searchsorted(pd.Timestamp(group['T0'])))
    consumer = frame.iloc[lo:]
    transform_path = base / f'{member.family}-transform.json'
    matrix = base / f'{member.family}-{"test" if extended else "dev"}.npy'
    proof = matrix.with_suffix('.json')
    transform = Preprocessor.load(transform_path) if transform_path.exists() else None
    if extended and transform is None:
        raise RunnerError('test cannot fit missing member preprocessing')
    identity['row_hash'] = _hash(consumer.row_id.tolist())
    identity['teacher'] = pair.metadata['identity']
    if matrix.exists():
        if transform is None:
            raise RunnerError('cached design has no frozen preprocessing')
        identity['transform'] = transform.metadata
        info = _read(proof)
        if info['identity'] != identity or info['sha256'] != sha256_file(matrix):
            raise RunnerError('frozen feature matrix identity mismatch')
        # A valid design is enough: never materialize its wide SHAP table again.
    else:
        augmented=None
        if transform is None:
            augmented, shap = cached_augment(pair, consumer, member.family, root / 'shap-cache',
                dataset_hash=config['data']['sha256'], fold_id=f'{member.group}-{member.horizon}')
            names = columns + list(shap['feature_columns'])
            transform = Preprocessor.fit(augmented, names, cutoff=group['S'], horizon=member.horizon,
                                         scale=member.family == 'lr')
            transform.save(transform_path)
        identity['transform'] = transform.metadata
        temp = matrix.with_suffix('.partial.npy')
        design = np.lib.format.open_memmap(temp, mode='w+', dtype='float64',
                                           shape=(len(consumer), len(transform.feature_names)))
        for offset in range(0, len(consumer), 4096):
            block = augmented.iloc[offset:offset+4096] if augmented is not None else pair.augment(
                consumer.iloc[offset:offset+4096], member.family)
            design[offset:offset+len(block)] = transform.transform(block)
        design.flush()
        del design,augmented
        os.replace(temp, matrix)
        _json(proof, {'identity': identity, 'sha256': sha256_file(matrix)})
    X = np.load(matrix, mmap_mode='r', allow_pickle=False)
    if extended:
        from .holdout import test_horizon_frame
        narrow = test_horizon_frame(consumer, member.horizon, E)
    else:
        narrow = horizon_frame(consumer, member.horizon, B)
    fields = ['row_id','ticker','begin','observation_time','target','known_at','target_known_at',
              'entry_price','exit_price','eligible',f'target_dir_{member.horizon}',
              f'target_known_at_{member.horizon}',f'target_status_{member.horizon}']
    narrow = narrow[[c for c in dict.fromkeys(fields) if c in narrow]].reset_index(drop=True)
    narrow.attrs.update(consumer.attrs)
    replay_rows = _compact_replay_rows(consumer, columns, horizon=member.horizon)
    trajectory = {'pretrain_start':group['T0'], 'pretrain_end':group['S'], 'score_start':group['S'],
        'end':E if extended else B, 'split':'test' if extended else 'walkforward',
        'feature_names':transform.feature_names,'raw_feature_names':columns,
        'preprocessor_path':str(transform_path),'teacher_path':str(teacher_path),
        'teacher_version':pair.metadata['identity'],'min_update_rows':200,
        'design_sha256':_read(proof)['sha256']}
    del consumer
    return narrow, X, trajectory, replay_rows


def _run_member(prepared, config, member, output, resources, params, *, resume_from=None, trial=False):
    import numpy as np
    import pandas as pd
    import psutil
    from .online import run_member, load_state
    frame, X, trajectory, raw = prepared
    trajectory = dict(trajectory)
    if resume_from:
        trajectory['resume_from'] = str(resume_from)
    if trial:
        trajectory['persistence'] = 'trial'
    start = time.perf_counter()
    cpu = time.process_time()
    result = run_member(frame, X, horizon=member.horizon, group=member.group, arm=member.arm_id,
        frequency=member.frequency, trajectory=trajectory, params=params,
        runtime=config['runtime'], resources=resources, output=output)
    if result.empty or not (output / 'final_state.json').is_file():
        raise RunnerError(f'member produced no saved trajectory: {member.member_id}')
    lower=config['protocol']['B'] if trajectory['split']=='test' else trajectory['pretrain_end']
    expected=frame.loc[frame.observation_time.ge(pd.Timestamp(lower))&frame.observation_time.lt(pd.Timestamp(trajectory['end'])),'row_id']
    if result.row_id.tolist()!=expected.tolist():
        raise RunnerError('member predictions do not cover the complete fixed scored cohort in order')
    state_ref = _read(output / 'final_state.json')
    event_path = Path(state_ref['checkpoint_path'] if trial else result.iloc[-1]['checkpoint_path'])
    saved = load_state(event_path, horizon=member.horizon)
    if trial:
        prediction_files = sorted((event_path / 'predictions').glob('*.parquet'))
        if not prediction_files:
            raise RunnerError('trial final checkpoint has no immutable prediction rows')
        rows = pd.read_parquet(prediction_files[0], columns=['row_id']).head(2)
    else:
        rows = result.loc[result.checkpoint_path.eq(str(event_path))].head(2)
    if rows.empty:
        raise RunnerError('member checkpoint has no rows for raw replay')
    positions = pd.Index(raw.row_id).get_indexer(rows.row_id)
    if (positions < 0).any():
        raise RunnerError('checkpoint replay row is outside the immutable consumer cohort')
    raw_rows = raw.iloc[positions].copy()
    if raw_rows.row_id.tolist() != rows.row_id.tolist():
        raise RunnerError('checkpoint replay row order differs from immutable predictions')
    replay = np.asarray(saved['predict_fn'](raw_rows), dtype=float)
    if not np.isfinite(replay).all() or ((replay < 0) | (replay > 1)).any():
        raise RunnerError('member saved-state replay is not a finite predictor')
    if not trial:
        logged = rows['p_up'] if 'p_up' in rows else rows['p_final']
        if not np.allclose(replay, logged.to_numpy(float), rtol=0, atol=1e-8):
            raise RunnerError('member saved-state replay differs from immutable predictions')
    if trial and len(replay) != len(rows):
        raise RunnerError('trial checkpoint replay row count mismatch')
    memory = psutil.Process().memory_info()
    disk_bytes=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    metrics = {'member_id':member.member_id,'arm_id':member.arm_id,'frequency':member.frequency,
        'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,
        'rss_bytes':memory.rss,'peak_rss_bytes':getattr(memory,'peak_wset',memory.rss),
        'checkpoint_verified':True,'predictions_path':str(output / 'predictions.parquet'),
        'state_path':str(output / 'final_state.json'),'state_hash':sha256_file(output / 'final_state.json'),
        'final_snapshot':str(state_ref['checkpoint_path']),'prediction_snapshot':str(event_path),
        'pretrain_hash':state_ref['training_hash'],'rows':len(result),'disk_bytes':disk_bytes,
        'complete_walkforward':pd.Timestamp(state_ref['covered_until']) == pd.Timestamp(trajectory['end'])}
    return result, metrics


def _member_auc(frame, horizon, cutoff):
    """Only unweighted pooled ROC-AUC, no CEM/bootstrap/slice work per trial."""
    import numpy as np
    import pandas as pd
    from .stacking import _auc
    from .search import pooled_roc_auc
    if frame.empty or frame.row_id.duplicated().any() or not frame.horizon.eq(horizon).all():
        raise RunnerError('member score keys/horizon are invalid')
    observed=pd.to_datetime(frame.observation_time)
    known=pd.to_datetime(frame.target_known_at)
    valid=frame.eligible.astype(bool)&frame.target.isin([0,1])&observed.lt(pd.Timestamp(cutoff))&known.lt(pd.Timestamp(cutoff))
    scored=frame.loc[valid]
    if scored.empty or not np.isfinite(scored.p_up.to_numpy(float)).all() or not scored.p_up.between(0,1).all():
        raise RunnerError('member score cohort has no valid finite probabilities')
    return pooled_roc_auc(_auc(scored.target,scored.p_up))


def _joined(root, members, arm):
    import pandas as pd
    from .stacking import join_oof
    frames = {f'{m.frequency}{m.unit}': pd.read_parquet(root / 'members' / m.member_id / 'best-run/predictions.parquet')
              for m in members if m.arm_id == arm}
    return join_oof(frames)


def _meta_params(config, overrides=None):
    return {**config['meta_defaults'], **(overrides or {})}


def _fit_meta_cv(records, columns, config, group, horizon, params, resources, folds=None):
    from .stacking import cross_validate_meta
    return cross_validate_meta(records, columns, folds or meta_folds(config, group),
        params=params, runtime=config['runtime'], resources=resources, horizon=horizon,
        min_rows=int(params.get('min_rows', 200)))


def _freeze_meta(records, columns, cutoff, params, config, horizon, resources, path):
    from .stacking import fit_meta, save_meta
    keys = ('degree','C','rho','max_iter','tol','min_rows')
    state = fit_meta(records, columns, cutoff, **{k:params[k] for k in keys},
        horizon=horizon, runtime=config['runtime'], resources=resources)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    save_meta(state, path)
    return state


def _fixture(config):
    """Deterministic complete artificial market; no official source is read."""
    import numpy as np
    import pandas as pd
    c = json.loads(json.dumps(config))
    c['protocol'].update(B='2023-10-01', E='2024-02-01')
    for group in ('plain','pm'):
        c['groups'][group].update(T0='2022-10-01',S='2023-01-01',teacher_start='2022-01-01',
            frequencies={'1d':[1,2], '1w':[1,2]})
    c['teacher']['cb']['iterations'] = 2
    c['teacher']['lr']['pretrain_steps'] = 8
    c['teacher'].update(min_rows=40,min_days=30)
    c['meta_defaults'].update(min_rows=8,max_iter=200)
    times = pd.date_range('2022-01-01', '2024-02-01', freq='12h', inclusive='left')
    frames = []
    for j,ticker in enumerate(('SYNTH_A','SYNTH_B')):
        idx = np.arange(len(times))
        target = ((idx+j)%4 >= 2).astype(float)
        value = 100 + .01*idx + np.sin(idx*.31+j)
        f = pd.DataFrame({'ticker':ticker,'begin':times-pd.Timedelta(hours=1),
            'observation_time':times,'close':value,'open':value,'high':value+1,'low':value-1,
            'volume':100.,'return_1h':np.cos(idx*.31+j)*.01,
            'row_id':[f'fixture-{ticker}-{i}' for i in idx]})
        for horizon,days in (('1d',1),('1w',7)):
            f[f'target_dir_{horizon}']=target
            f[f'target_known_at_{horizon}']=times+pd.Timedelta(days=days)
            f[f'target_price_{horizon}']=value+np.where(target,1.,-1.)
            f[f'target_status_{horizon}']='OK'
        frames.append(f)
    frame = pd.concat(frames,ignore_index=True).sort_values(['observation_time','ticker'],kind='stable').reset_index(drop=True)
    # PM structural availability is represented explicitly, not future means.
    for name in ('pm_peace_present','pm_peace_p'):
        frame[name] = 1. if name.endswith('present') else .5+.1*np.sin(np.arange(len(frame))*.1)
    names = ['close','return_1h','pm_peace_present','pm_peace_p']
    metadata = {'feature_columns':names,'frame_attrs':{'base_feature_columns':['close','return_1h']}}
    return c, frame, metadata


def _smoke(root, config, resources):
    import numpy as np
    import pandas as pd
    from .online import run_member, save_ensemble_state
    from .stacking import join_oof, meta_predict, load_meta
    from .gates import assert_ready_for_fit
    assert_ready_for_fit(None, evidence=None, stage='fixture', real_data=False)
    c, frame, metadata = _fixture(config)
    c['_fixture'] = True
    c['_source_hash'] = config['_source_hash']
    members = build_members(c)
    prepared, artifacts = {}, {}
    # Use the same preparation code but explicitly allow the fixture chronology.
    for m in members:
        key=(m.group,m.horizon,m.family)
        if key not in prepared:
            prepared[key]=_prepare_fixture(frame,metadata,c,m,root,resources)
    for m in members:
        p = prepared[(m.group,m.horizon,m.family)]
        train = (p[0],p[1],{**p[2],'end':'2023-10-01'},p[3])
        pred, metric = _run_member(train,c,m,root/'members'/m.member_id/'best-run',resources,
                                  member_params(c,m,fixture=True))
        artifacts[m.member_id]=(pred,metric)
    result={'arms':{},'fixture':True,'official_rows_read':0}
    folds=[{'train_end':'2023-04-01','validation_end':'2023-07-01','fold':'2023-04-01'},
           {'train_end':'2023-07-01','validation_end':'2023-10-01','fold':'2023-07-01'}]
    for arm in c['arms']:
        chosen=[m for m in members if m.arm_id==arm]
        joined=join_oof({f'{m.frequency}{m.unit}':artifacts[m.member_id][0] for m in chosen})
        columns=list(joined.attrs['member_columns'])
        started=time.perf_counter()
        params=_meta_params(c)
        cv=_fit_meta_cv(joined,columns,c,chosen[0].group,chosen[0].horizon,params,resources,folds)
        base=root/'meta'/arm
        base.mkdir(parents=True,exist_ok=True)
        cv['predictions'].to_parquet(base/'cv_predictions.parquet',index=False)
        meta=_freeze_meta(joined,columns,'2023-10-01',params,c,chosen[0].horizon,resources,base/'state_at_B.json')
        lock={'schema_version':2,'fixture':True,'arm':arm,'meta_sha256':sha256_file(base/'state_at_B.json'),
              'members':{m.member_id:artifacts[m.member_id][1]['state_hash'] for m in chosen}}
        lock_path=base/'fixture_lock.json'
        if lock_path.exists() and _read(lock_path)!=lock:
            raise RunnerError('fixture resume changed locked state')
        _json(lock_path,lock)
        continued={}
        snapshots={}
        for m in chosen:
            p=prepared[(m.group,m.horizon,m.family)]
            test=(p[0],p[1],{**p[2],'end':'2024-02-01','split':'test'},p[3])
            path=root/'test'/m.member_id
            prediction,metric=_run_member(test,c,m,path,resources,member_params(c,m,fixture=True),
                resume_from=root/'members'/m.member_id/'best-run/checkpoints')
            continued[f'{m.frequency}{m.unit}']=prediction
            snapshots[f'{m.frequency}{m.unit}']=metric['final_snapshot']
            # Interrupt a separate real trajectory after an atomic event. Then
            # compare its resumed probabilities and ledger with uninterrupted
            # continuation, not merely a completed rerun of the same files.
            class FixtureInterruption(RuntimeError):
                pass
            interrupted_path=root/'interrupted-test'/m.member_id
            marker=interrupted_path/'interruption_observed.json'
            if not marker.exists():
                def interrupt(event_dir):
                    _json(marker,{'event_dir':str(event_dir),'after_atomic_commit':True})
                    raise FixtureInterruption('intentional fixture interruption after committed event')
                trajectory={**test[2],'event_callback':interrupt}
                try:
                    run_member(test[0],test[1],horizon=m.horizon,group=m.group,arm=m.arm_id,
                        frequency=m.frequency,trajectory={**trajectory,
                            'resume_from':str(root/'members'/m.member_id/'best-run/checkpoints')},
                        params=member_params(c,m,fixture=True),runtime=c['runtime'],resources=resources,
                        output=interrupted_path)
                except FixtureInterruption:
                    pass
                else:
                    raise RunnerError('fixture interruption hook did not interrupt a genuine event')
            replay,_=_run_member(test,c,m,interrupted_path,resources,member_params(c,m,fixture=True),
                resume_from=root/'members'/m.member_id/'best-run/checkpoints')
            if prediction.row_id.tolist()!=replay.row_id.tolist() or not np.allclose(
                    prediction.p_up.to_numpy(float),replay.p_up.to_numpy(float),rtol=0,atol=1e-8):
                raise RunnerError('fixture interrupted checkpoint continuation changed predictions')
            normal_state=_read(path/'final_state.json')
            resumed_state=_read(interrupted_path/'final_state.json')
            for field in ('ledger','version','next_due_count','update_counts','covered_until'):
                if normal_state[field]!=resumed_state[field]:
                    raise RunnerError(f'fixture interrupted resume changed {field}')
        test_join=join_oof(continued)
        probability=meta_predict(load_meta(base/'state_at_B.json'),test_join[columns])
        if not np.isfinite(probability).all() or sha256_file(base/'state_at_B.json')!=lock['meta_sha256']:
            raise RunnerError('fixture test altered frozen meta or produced invalid probabilities')
        test_join['p_final']=probability
        test_join.to_parquet(base/'fixture_test_predictions.parquet',index=False)
        save_ensemble_state(base/'fixture_final',member_snapshots=snapshots,meta=meta,
                            arm=arm,horizon=chosen[0].horizon,group=chosen[0].group)
        result['arms'][arm]={'wall_seconds':time.perf_counter()-started,'member_ids':[m.member_id for m in chosen],
            'folds':cv['fold_auc'],'checkpoint_verified':True,'resume_verified':True,
            'frozen_meta_verified':True,'meta_hash':lock['meta_sha256']}
    _release_prepared(prepared)
    return result


def _prepare_fixture(frame,metadata,config,member,root,resources):
    # Source preparation is identical; only the declared synthetic boundary and
    # compact teacher limits differ. No official loader or input hash bypass.
    from .data_features import Preprocessor
    from .teachers import TeacherPair,fit_teachers
    import numpy as np
    group=config['groups'][member.group]
    names=_columns(metadata,member.group)
    base=root/'prepared-fixture'/member.group/member.horizon
    base.mkdir(parents=True,exist_ok=True)
    if (base/'teacher').exists():
        teacher=TeacherPair.load(base/'teacher')
    else:
        with resources.lease(threads=int(config['teacher']['cb'].get('thread_count', 2)),ram_gib=1):
            teacher=fit_teachers(frame,names,horizon=member.horizon,teacher_start=group['teacher_start'],
                pretrain_start=group['T0'],params=config['teacher'],runtime=config['runtime'],output=base/'teacher')
    consumer=frame.loc[frame.observation_time.ge(group['T0'])].reset_index(drop=True)
    augmented=teacher.augment(consumer,member.family)
    augmented_names=names+[n for n in augmented if n.startswith(('shap_cb__','shap_lr__'))]
    path=base/f'{member.family}-transform.json'
    if path.exists():
        transform=Preprocessor.load(path)
    else:
        transform=Preprocessor.fit(augmented,augmented_names,cutoff=group['S'],horizon=member.horizon,
                                   scale=member.family=='lr')
        transform.save(path)
    X=transform.transform(augmented)
    f=consumer[['row_id','ticker','begin','observation_time','close',f'target_dir_{member.horizon}',
                f'target_known_at_{member.horizon}',f'target_status_{member.horizon}',f'target_price_{member.horizon}']].copy()
    f['target']=f[f'target_dir_{member.horizon}'];f['known_at']=f[f'target_known_at_{member.horizon}']
    f['target_known_at']=f['known_at'];f['entry_price']=f.close;f['exit_price']=f[f'target_price_{member.horizon}']
    f['eligible']=True
    trajectory={'pretrain_start':group['T0'],'pretrain_end':group['S'],'end':'2023-10-01',
        'split':'walkforward','feature_names':transform.feature_names,'raw_feature_names':names,
        'teacher_path':str(base/'teacher'),'teacher_version':teacher.metadata['identity'],
        'preprocessor_path':str(path),'min_update_rows':4}
    return f,X,trajectory,consumer


def _release_prepared(prepared):
    """Drop runner-owned wide frames and close immutable design mmaps."""
    for value in tuple(prepared.values()):
        if len(value) < 2:
            continue
        design = value[1]
        mmap = getattr(design, "_mmap", None)
        close = getattr(mmap, "close", None)
        if close is not None:
            close()
    prepared.clear()


def _prepared_all(frame,metadata,config,members,root,resources,extended=False):
    result={}
    for member in members:
        key=(member.group,member.horizon,member.family)
        if key not in result:
            result[key]=_prepare(frame,metadata,config,member,root,resources,extended=extended)
    return result


def _member_stage(mode,frame,metadata,config,members,root,resources):
    from .search import run_search,suggest_params
    if mode=='profile':
        selected=[next(m for m in members if m.group==g and m.family==f and
                  m.horizon=='1d' and m.temporal_smooth and m.frequency==1)
                  for g in ('plain','pm') for f in ('lr','cb')]
    else:
        selected=members
    prepared=_prepared_all(frame,metadata,config,selected,root,resources)
    def execute(member):
        base=root/'members'/member.member_id
        base.mkdir(parents=True,exist_ok=True)
        p=prepared[(member.group,member.horizon,member.family)]
        if mode=='hpo-members':
            def objective(trial):
                params=member_params(config,member,suggest_params(trial,family=member.family,
                                     temporal_smooth=member.temporal_smooth))
                prediction,timing=_run_member(p,config,member,base/'trials'/str(trial.number),
                                              resources,params,trial=True)
                auc=_member_auc(prediction,member.horizon,B)
                trial.set_user_attr('resources',timing)
                return auc
            study=run_search(objective,storage_path=base/'study.sqlite',study_name=member.member_id,
                             n_trials=config['hpo']['member_trials'],seed=42)
            params=member_params(config,member,study.best_params)
            _json(base/'best_params.json',{'params':params,'roc_auc':study.best_value,
                                           'study':asdict(study)})
            return member.member_id,asdict(study)
        params=member_params(config,member)
        if mode=='replay-members':
            params=_read(base/'best_params.json')['params']
        # A profile is a genuine full S..B member, with representative fixed
        # CPU depth/tree defaults; never a shortened trajectory.
        path=base/('profile' if mode=='profile' else 'best-run')
        if mode=='profile':
            _notice('profile_member_start',group=member.group,arm=member.arm_id,frequency=member.frequency,rows=len(p[0]))
        prediction,timing=_run_member(p,config,member,path,resources,params,trial=mode=='profile')
        if mode=='profile':
            _notice('profile_member_end',group=member.group,arm=member.arm_id,frequency=member.frequency,
                    rows=len(prediction),wall_seconds=timing['wall_seconds'])
        timing['roc_auc']=_member_auc(prediction,member.horizon,B)
        if mode=='replay-members':
            _json(base/'state_at_B.json',{'member':asdict(member),'params':params,**timing,
                'pretrain_hash':timing['pretrain_hash'],
                'transform_hash':sha256_file(p[2]['preprocessor_path']),
                'oof_hash':sha256_file(path/'predictions.parquet')})
        return member.member_id,timing
    values=dict(resources.map(execute,selected))
    if mode != 'profile':
        _release_prepared(prepared)
    result={'members':values}
    if mode=='profile':
        # Profile a real static meta trial using causally saved member scores.
        from .stacking import join_oof
        result['meta']={}
        for group in ('plain','pm'):
            candidates=[m for m in selected if m.group==group]
            # Separate architecture meta with two independent frequencies,
            # not LR/CB members mixed into a fictitious ensemble.
            first=candidates[0]
            p=prepared[(first.group,first.horizon,first.family)]
            import pandas as pd
            profile_members={f'1{first.unit}':pd.read_parquet(root/'members'/first.member_id/'profile/predictions.parquet')}
            auxiliary={}
            extra_members=[m for m in members if m.arm_id==first.arm_id and m.frequency!=1]
            def extra_trial(extra_member):
                _notice('profile_member_start',group=extra_member.group,arm=extra_member.arm_id,
                        frequency=extra_member.frequency,rows=len(p[0]),purpose='meta_input')
                extra,timing=_run_member(p,config,extra_member,root/'profile-meta-members'/extra_member.member_id,
                                        resources,member_params(config,extra_member),trial=True)
                _notice('profile_member_end',group=extra_member.group,arm=extra_member.arm_id,
                        frequency=extra_member.frequency,rows=len(extra),wall_seconds=timing['wall_seconds'])
                return extra_member,extra,timing
            for extra_member,extra,timing in resources.map(extra_trial,extra_members):
                profile_members[f'{extra_member.frequency}{extra_member.unit}']=extra
                auxiliary[extra_member.member_id]=timing
            joined=join_oof(profile_members)
            columns=list(joined.attrs['member_columns'])
            start=time.perf_counter()
            _notice('profile_meta_start',group=group,arm=first.arm_id,rows=len(joined),members=len(columns))
            cv=_fit_meta_cv(joined,columns,config,group,first.horizon,_meta_params(config),resources)
            _freeze_meta(joined,columns,B,_meta_params(config),config,first.horizon,resources,
                         root/'profile-meta'/group/'state_at_B.json')
            result['meta'][group]={'wall_seconds':time.perf_counter()-start,'mean_auc':cv['mean_auc'],
                                  'fold_auc':cv['fold_auc'],'member_count':len(columns),
                                  'auxiliary_members':auxiliary}
            _notice('profile_meta_end',group=group,arm=first.arm_id,rows=len(joined),
                    wall_seconds=result['meta'][group]['wall_seconds'])
        _release_prepared(prepared)
        result['resource_measurements']={'peak_rss_bytes':max(v['peak_rss_bytes'] for v in values.values()),
            'disk_bytes':sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
            'scope':'process high-water RSS and actual run directory bytes'}
        result['meta_trial']={'wall_seconds':sum(v['wall_seconds'] for v in result['meta'].values())}
        result['budget_estimate']={'member_tasks':len(members),'member_trials':config['hpo']['member_trials'],
            'meta_tasks':16,'meta_trials':config['hpo']['meta_trials'],
            'measured_member_wall_seconds':[v['wall_seconds'] for v in values.values()],
            'status':'AWAITING_SEPARATE_OWNER_AUTHORIZATION'}
    return result


def _meta_stage(frame,metadata,config,members,root,resources):
    from .search import run_search,suggest_meta_params,pooled_roc_auc
    from .ensemble_metrics import calculate, paired_comparisons
    from .report import validate_meta_fold_rows
    result={'arms':{}}
    scores = {'1d': {}, '1w': {}}
    cohorts, draws, reports = {}, {}, {}
    for arm in config['arms']:
        chosen=next(m for m in members if m.arm_id==arm)
        records = _joined(root, members, arm)
        columns=list(records.attrs['member_columns'])
        base=root/'meta'/arm
        base.mkdir(parents=True,exist_ok=True)
        def objective(trial):
            params=_meta_params(config,suggest_meta_params(trial))
            cv=_fit_meta_cv(records,columns,config,chosen.group,chosen.horizon,params,resources)
            trial.set_user_attr('fold_auc',cv['fold_auc'])
            return pooled_roc_auc(cv['mean_auc'])
        study=run_search(objective,storage_path=base/'study.sqlite',study_name=arm,
                         n_trials=config['hpo']['meta_trials'],seed=42)
        params=_meta_params(config,study.best_params)
        start=time.perf_counter()
        cv=_fit_meta_cv(records,columns,config,chosen.group,chosen.horizon,params,resources)
        prediction = cv['predictions']
        prediction['split'] = 'meta_cv'
        prediction['arm'] = arm
        prediction['group'] = chosen.group
        validate_meta_fold_rows(prediction, config['protocol'])
        horizon = chosen.horizon
        keys = prediction[['row_id', 'fold', 'target', 'entry_price', 'exit_price']].reset_index(drop=True)
        if not cohorts.setdefault(horizon, keys).equals(keys):
            raise RunnerError('validation observations differ across ensembles')
        prediction.to_parquet(base/'cv_predictions.parquet', index=False)
        metrics, draws[arm] = calculate(prediction, arm, 'validation', B, config['trading_policy'])
        reports[arm] = metrics
        if abs(metrics['mean_fold_roc_auc'] - study.best_value) > 1e-12:
            raise RunnerError('selected score changed during meta replay')
        _json(base/'metrics.json', metrics)
        _freeze_meta(records, columns, B, params, config, horizon, resources, base/'state_at_B.json')
        _json(base/'best_params.json', {'params': params, 'mean_auc': study.best_value,
                                        'fold_auc': cv['fold_auc']})
        from .stacking import load_meta
        verified = load_meta(base/'state_at_B.json')
        result['arms'][arm] = {'wall_seconds': time.perf_counter()-start, 'mean_auc': study.best_value,
            'folds': cv['fold_auc'], 'meta_hash': sha256_file(base/'state_at_B.json'),
            'checkpoint_verified': verified.version is not None,
            'cv_predictions': str(base/'cv_predictions.parquet')}
        scores[horizon][arm] = {'roc_auc': study.best_value,
            'cohort_hash': _hash(sorted(zip(keys.row_id.astype(str), keys.fold.astype(str)))),
            'aggregation': 'mean_common_fold_roc_auc'}
    result['comparisons'] = paired_comparisons(reports, draws)
    winners = {h:min(group, key=lambda a: (-group[a]['roc_auc'], a)) for h,group in scores.items()}
    _json(root/'selection_scores.json', {'selection_scores': scores, 'winners_by_horizon': winners,
                                        'winner_tie_rule': 'lexicographic_arm_id'})
    return result


def _lock(config,members,root,gate,identity,authorization,frame,metadata,resources):
    from .gates import lock_run
    selected={}
    for arm in config['arms']:
        states={}
        for m in members:
            if m.arm_id!=arm:
                continue
            base=root/'members'/m.member_id
            state=_read(base/'state_at_B.json')
            states[str(m.frequency)]={'params':state['params'],'pretrain_hash':state['pretrain_hash'],
                'state_at_B_hash':sha256_file(base/'state_at_B.json'),'transform_hash':state['transform_hash'],
                'oof_hash':state['oof_hash'],'state_path':str(base/'state_at_B.json'),
                'resume_from':str(base/'best-run/checkpoints')}
        meta=root/'meta'/arm
        params=_read(meta/'best_params.json')['params']
        group='pm' if arm.endswith('__short') else 'plain'
        horizon=arm.split('_')[0]
        selected[arm]={'members':states,'meta':{'params':params,
            'state_at_B_hash':sha256_file(meta/'state_at_B.json'),
            'pipeline_hash':sha256_file(meta/'state_at_B.json'),'state_path':str(meta/'state_at_B.json')},
            'cohort_hash':gate['audit']['cohort_hashes'][group][horizon]}
    bindings={}
    def bind(role,path):
        path=Path(path).resolve()
        bindings[role]={'path':str(path),'sha256':sha256_file(path)}
    config_path=root/'locked_config.json'
    _json(config_path, identity['config'], canonical=True)
    bind('config', config_path)
    bind('pm', identity['pm_path'])
    bind('profile', root/'profile_manifest.json')
    bind('authorization', root/config['hpo']['authorization_file'])
    for member in members:
        base = root/'members'/member.member_id
        state = _read(base/'state_at_B.json')
        final_state = _read(state['state_path'])
        artifact_prefix = f'{member.arm_id}/{member.frequency}'
        bind(f'member/{artifact_prefix}', base/'state_at_B.json')
        bind(f'member/{artifact_prefix}/native-state', state['state_path'])
        bind(f'oof/{artifact_prefix}', base/'best-run/predictions.parquet')
        lineage = final_state['lineage']
        bind(f'transform/{artifact_prefix}', lineage['preprocessor_path'])
        teacher = Path(lineage['teacher_path'])
        teacher_key = f'teacher/{member.group}/{member.horizon}'
        if teacher_key not in bindings:
            bind(teacher_key, teacher/'teacher.json')
            for path in teacher.rglob('*'):
                if path.is_file():
                    bind(f'{teacher_key}/{path.relative_to(teacher).as_posix()}', path)
    scope = {'members_by_arm': {a: [m.member_id for m in members if m.arm_id == a]
                                for a in config['arms']},
             'excluded': dict.fromkeys(config['protocol']['evaluation']['excluded']), 'test_open': False}
    scope_path = root/'scope.json'
    if scope_path.exists():
        if _read(scope_path) != scope:
            raise RunnerError('ensemble membership has changed')
    else:
        _json(scope_path, scope)
    bind('ensemble_scope', scope_path)
    for arm in config['arms']:
        bind(f'meta/{arm}', root/'meta'/arm/'state_at_B.json')
        bind(f'meta/{arm}/cv', root/'meta'/arm/'cv_predictions.parquet')
    scores=_read(root/'selection_scores.json')
    payload={'schema_version':2,'source_hash':identity['source_hash'],'data_hash':identity['data_hash'],
        'config_hash':identity['config_hash'],'pm_hash':identity['pm_hash'],
        'artifact_bindings':bindings,**scores,
        'protocol':gate['protocol'],'cohort_hashes':gate['audit']['cohort_hashes'],
        'gate_bindings':{'risk_report':_hash(gate['report']),'evidence':_hash(gate['evidence']),
                         'audit':_hash(gate['audit'])},'authorization':authorization,
        'selected_configurations':selected,'selection_policy':{
            'member_objective':'pooled_oof_roc_auc','meta_objective':'mean_temporal_fold_roc_auc',
            'tie_rule':'lowest_completed_trial_number'}}
    if (root/'locked_manifest.json').exists():
        from .gates import load_locked_run
        existing=load_locked_run(root/'locked_manifest.json',source_hash=identity['source_hash'],
                                 data_hash=identity['data_hash'])
        if existing['selected_configurations']!=payload['selected_configurations']:
            raise RunnerError('resume changed immutable selected member/meta states')
    else:
        lock_run(root/'locked_manifest.json',payload)
    return {'locked_manifest':str(root/'locked_manifest.json'),'arms':selected}


def _test(config,members,root,gate,identity,data,pm,resources,resume,allow_test):
    import pandas as pd
    import numpy as np
    from .gates import load_locked_run, release_test_once, check_resume_event
    from .holdout import load_test_continuation
    from .stacking import join_oof,load_meta,meta_predict
    from .online import save_ensemble_state
    from .ensemble_metrics import calculate, paired_comparisons
    lock_path=root/'locked_manifest.json'
    locked=load_locked_run(lock_path,source_hash=identity['source_hash'],data_hash=identity['data_hash'])
    if locked['protocol'] != gate['protocol'] or locked['protocol'].get('evaluation') != config['protocol']['evaluation']:
        raise RunnerError('test requires the same ensemble-only protocol as selection')
    release=root/'test_release.json'
    if release.exists():
        if not resume or not allow_test:
            raise RunnerError('existing test release requires explicit interrupted --resume --allow-test')
        if (root/'test_manifest.json').exists() and _read(root/'test_manifest.json')['status']=='COMPLETED':
            raise RunnerError('one-shot test already completed')
    else:
        release_test_once(release,lock_path,allow_test=allow_test)
    check_resume_event(root/'test-events.jsonl', 'ensemble-only-test',
                       locked['_integrity']['sha256'], kind='test')
    frame,metadata=load_test_continuation(data,root/'test-cache',
        expected_sha256=config['data']['sha256'],selection_path=lock_path,release_path=release,
        risk_report=gate['report'],evidence=gate['evidence'],audit=gate['audit'],protocol=gate['protocol'],
        source_hash=identity['source_hash'],until=E,pm_path=pm,pm_sha256=config['data']['pm_sha256'],
        runtime=config['runtime'],feature_groups=('expanded',),forecast_options=None,rl_options=None)
    frame=frame.sort_values(['observation_time','ticker'],kind='stable').reset_index(drop=True)
    expected = frame.loc[frame.observation_time.ge(pd.Timestamp(B)), 'row_id'].tolist()
    result = {'arms': {}, 'selection_hash': locked['_integrity']['sha256']}
    cohorts, draws = {}, {}
    for arm in config['arms']:
        chosen = [m for m in members if m.arm_id == arm]
        first = chosen[0]
        prepared = _prepare(frame, metadata, config, first, root, resources, extended=True)
        entries = locked['selected_configurations'][arm]
        inputs, snapshots = {}, {}
        try:
            for member in chosen:
                state = entries['members'][str(member.frequency)]
                path = root/'test'/'inputs'/member.member_id
                rows, proof = _run_member(prepared, config, member, path, resources,
                                          state['params'], resume_from=state['resume_from'])
                if rows.row_id.tolist() != expected:
                    raise RunnerError('incomplete test predictions')
                key = f'{member.frequency}{member.unit}'
                inputs[key] = rows
                snapshots[key] = proof['final_snapshot']
        finally:
            _release_prepared({arm: prepared})
        joined = join_oof(inputs)
        columns = joined.attrs['member_columns']
        meta_path = Path(entries['meta']['state_path'])
        meta = load_meta(meta_path)
        if tuple(columns) != meta.columns or meta.fit_cutoff != B:
            raise RunnerError('test inputs do not match frozen stack')
        keys = joined[['row_id', 'eligible', 'target', 'entry_price', 'exit_price']]
        if not cohorts.setdefault(first.horizon, keys).equals(keys):
            raise RunnerError('ensemble test cohorts differ')
        # Internal probabilities and their mean are inputs, not evaluation targets.
        fields = ['row_id','ticker','begin','observation_time','target_known_at','target_status',
                  'eligible','target','entry_price','exit_price','horizon','sample_weight']
        scored = joined[fields].copy()
        scored['p_final'] = meta_predict(meta, joined[columns])
        scored['arm'], scored['group'], scored['split'] = arm, first.group, 'test'
        scored['meta_version'] = meta.version
        scored['update_block'] = joined['member_version__' + next(iter(inputs))]
        for key in ('source_hash','data_hash'):
            scored[key] = locked[key]
        scored['selection_hash'] = locked['_integrity']['sha256']
        base = root/'test'/arm
        base.mkdir(parents=True, exist_ok=True)
        path = base/'predictions.parquet'
        scored.to_parquet(path, index=False)
        final = root/'final'/arm
        save_ensemble_state(final, member_snapshots=snapshots, meta=meta, arm=arm,
                            horizon=first.horizon, group=first.group)
        if sha256_file(meta_path) != entries['meta']['state_at_B_hash'] or sha256_file(final/'meta.json') != sha256_file(meta_path):
            raise RunnerError('test changed frozen meta pipeline')
        from .online import load_state
        saved = load_state(final, horizon=first.horizon)
        times = frame.observation_time
        tail = frame.loc[times.ge(pd.Timestamp(saved['valid_from'])) &
                         times.lt(pd.Timestamp(saved['valid_until']))].tail(3)
        if tail.empty:
            raise RunnerError('no observations in the last ensemble interval')
        replay = saved['predict_fn'](tail)
        logged = scored.set_index('row_id').loc[tail.row_id, 'p_final']
        if not np.allclose(logged, replay, atol=1e-8, rtol=0):
            raise RunnerError('ensemble replay differs from saved predictions')
        metrics, draws[arm] = calculate(scored, arm, 'test', E, config['trading_policy'])
        _json(base/'metrics.json', metrics)
        result['arms'][arm] = {'metrics': metrics, 'meta_hash': sha256_file(meta_path),
                               'frozen_meta_verified': True, 'prediction_path': str(path)}
    result['comparisons'] = paired_comparisons({k:v['metrics'] for k,v in result['arms'].items()}, draws)
    return result


def run_mode(mode,config,data,pm,output,run_id,*,resume=False,junit=None,authorize_hpo=False,allow_test=False):
    from .resources import FitBudget
    from .runtime import require_remote
    if mode not in MODES or not run_id or Path(run_id).name!=run_id:
        raise RunnerError('valid command and single-component run-id required')
    root=Path(output)/run_id
    root.mkdir(parents=True,exist_ok=True)
    prior=root/f'{mode}_manifest.json'
    if prior.exists() and not resume:
        raise RunnerError('this stage already has a manifest; use --resume or a new run-id')
    identity=_source_bundle(root,config,data,pm,run_id)
    config=dict(config);config['_source_hash']=identity['source_hash']
    import psutil
    memory = psutil.virtual_memory()
    resources = FitBudget(cpu_threads=os.cpu_count() or 1, ram_gib=memory.total / 2**30,
                          physical_ram_gib=memory.total / 2**30, os_reserve_gib=memory.total * .1 / 2**30)
    config['runtime'] = {'authorized': True}
    start=time.time_ns()
    if mode=='audit':
        from .audit import production_gate_artifacts
        frame,metadata=_load_features(config,data,pm)
        art=production_gate_artifacts(root,source_path=data,frame=frame,metadata=metadata,config=config,
                                      pm_path=pm,junit_path=junit,mode='audit')
        result={'status':'AUDIT_READY' if art['data_audit'].get('audit_status')=='PASS' else 'BLOCKED',
                'artifacts':{k:str(v) for k,v in art['paths'].items()},'training_performed':False}
    else:
        require_remote(config['runtime'])
        authorization=None
        if mode in ('hpo-members','replay-members','hpo-meta','lock'):
            authorization=require_authorization(config,root,requested=authorize_hpo)
        if mode=='test':
            from .gates import load_locked_run
            verified_lock=load_locked_run(root/'locked_manifest.json',source_hash=identity['source_hash'],
                                          data_hash=identity['data_hash'])
            if verified_lock['config_hash'] != identity['config_hash']:
                raise RunnerError('configuration changed after selection')
            authorization=verified_lock['authorization']
        gate=_gate(root,config,mode,authorization,fixture=mode=='smoke')
        with resources.native_limits():
            if mode=='smoke':
                result=_smoke(root/'fixture',config,resources)
            elif mode=='test':
                result=_test(config,build_members(config),root,gate,identity,data,pm,resources,resume,allow_test)
            elif mode=='lock':
                frame,metadata=_load_features(config,data,pm)
                result=_lock(config,build_members(config),root,gate,identity,authorization,frame,metadata,resources)
            else:
                frame,metadata=_load_features(config,data,pm)
                frame=frame.sort_values(['observation_time','ticker'],kind='stable').reset_index(drop=True)
                members=build_members(config)
                if mode=='hpo-meta':
                    result=_meta_stage(frame,metadata,config,members,root,resources)
                else:
                    result=_member_stage(mode,frame,metadata,config,members,root,resources)
        result['status']='COMPLETED'
    result.update(schema_version=2,mode=mode,run_id=run_id,source_hash=identity['source_hash'],
        config_hash=identity['config_hash'],data_hash=identity['data_hash'],pm_hash=identity['pm_hash'],
        started_at_ns=start,completed_at_ns=time.time_ns(),resources=resources.snapshot())
    path=root/f'{mode}_manifest.json'
    _json(path,result)
    if mode == 'test':
        from .gates import complete_resume_event
        complete_resume_event(root/'test-events.jsonl', 'ensemble-only-test',
                              result['selection_hash'], kind='test')
    if mode in ('smoke','profile','replay-members','hpo-meta'):
        from .evidence import refresh_operational_evidence
        refresh_operational_evidence(root,mode=mode,manifest_path=path,junit_path=junit)
    return result


def build_arg_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=MODES)
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[2]/'configs/stage4.json')
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--pm',type=Path,required=True)
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--output','--out',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--junit',type=Path)
    parser.add_argument('--authorize-hpo',action='store_true')
    parser.add_argument('--allow-test',action='store_true')
    return parser
