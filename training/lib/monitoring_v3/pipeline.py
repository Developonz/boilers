"""Resumable chronological experiments with honest current-version calibration."""
from contextlib import nullcontext
from pathlib import Path
import hashlib
import json
import os
import sys
import traceback
import uuid
import importlib.metadata
import joblib
import numpy as np
import pandas as pd
from .config import load
from .data import load_sources, healthy, read_rules,prepared_sources_valid
from .models import NormalModel, RelatedModel, RelatedKernelModel, RelatedCorrectionModel, AnalogCorrection, MultiTargetModel, balanced_rows, snapshot_model,operating_support,CORRECTION_BASES
from .alarm_scores import sensor_scale, score_views, calibrate_threshold, alarm_stream, evaluate,view_policy
from .progress import Progress
from .artifacts import export_ready, publish_export, record_export,newer_export
from .threads import numerical_threads
from .target_training import initial_targets
from .checkpoint_cache import signatures,checkpoint_compatible,backup_checkpoint,semantic_config
from .threshold_policy import calibration_parts,fit_thresholds,apply_thresholds,signature as threshold_signature,context_features,CONTRACT as THRESHOLD_RUNTIME_CONTRACT
from .partitioning import partition_history
from .journal_policy import background_mask

DETECTOR_NOTEBOOK_CONTRACT=1


def atomic_dump(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    joblib.dump(value, tmp, compress=3)
    os.replace(tmp, path)


def reuse_global_thresholds(state,cfg):
    """Dropping extra policies does not require fitting an existing global one."""
    if 'journal_comparison' not in cfg and 'detector_policy' not in cfg:return None
    from .threshold_policy import options,split_view
    old_cfg=getattr(state['model'],'cfg',{})
    old,new=options(old_cfg),options(cfg)
    if new['methods']!=['global'] or state.get('threshold_policy_signature')!=threshold_signature(old_cfg):return None
    if {k:v for k,v in old.items() if k!='methods'}!={k:v for k,v in new.items() if k!='methods'}:return None
    def keep(snapshot):
        return {**snapshot,'thresholds':{unit:{name:value for name,value in views.items()
            if split_view(name)[0]=='global'} for unit,views in snapshot['thresholds'].items()},
            'adaptive_thresholds':{},'threshold_policy_signature':threshold_signature(cfg)}
    result=keep(state)
    if state.get('frozen') is not None:result['frozen']=keep(state['frozen'])
    return result


def write_update_reports(dest,rows):
    pd.DataFrame(rows).to_json(dest/'updates.json',orient='records',indent=2,force_ascii=False,date_format='iso')
    calibration=[];targets=[];sensor_calibration=[];admission=[];vectors=[]
    for row in rows:
        admission.extend(dict(month=row.get('cutoff'),unit=unit,status=row.get('status'),**values)
            for unit,values in row.get('admission_by_unit',{}).items())
        vectors.extend(dict(month=row.get('cutoff'),**item) for item in row.get('complete_vector_missingness',[]))
        for unit,views in row.get('calibration_by_unit',{}).items():
            for view,budgets in views.items():
                for budget,details in budgets.items():
                    calibration.append({**details,'month':row.get('cutoff'),'unit':unit,'view':view,'budget':budget,
                                        'calibration_start':row.get('calibration_start')})
        for sensor,details in row.get('target_errors',{}).items():
            targets.append(dict(month=row.get('cutoff'),sensor=sensor,accepted=row.get('accepted'),**details))
        sensor_calibration.extend(dict(month=row.get('cutoff'),**d) for d in row.get('calibration_sensor_diagnostics',[]))
    pd.DataFrame(calibration).to_csv(dest/'calibration_diagnostics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(targets).to_csv(dest/'target_update_diagnostics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(sensor_calibration).to_csv(dest/'calibration_sensor_diagnostics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(admission).to_csv(dest/'admission_diagnostics.csv',index=False,encoding='utf-8-sig')
    if vectors:pd.DataFrame(vectors).to_csv(dest/'complete_vector_missingness.csv',index=False,encoding='utf-8-sig')


def dataset(context, variant, horizon, cfg, method=None):
    f = context['features'].copy()
    y = context['cleaned'][context['targets']].copy()
    eligible = context['eligible'].copy()
    if variant=='related' and method in ('AAKR','MSET'):
        columns=[c for c,r in context['roles'].items() if r in ('load','condition','state')]
        f=context['cleaned'][columns].copy()
    elif variant == 'related':
        f=pd.concat([f,y.add_prefix('sensor::')],axis=1)
    elif variant == 'forecast':
        shift = max(1, int(round(pd.Timedelta(hours=horizon)/pd.Timedelta(cfg['step']))))
        f = f.shift(shift)
        lagged={}
        for c in context['targets']:
            lagged[c+'::past_value'] = y[c].shift(shift)
            lagged[c+'::past_delta'] = y[c].diff().shift(shift)
            lagged[c+'::past_held_hours'] = context['changes'][c+'::held_hours'].shift(shift)
        f=pd.concat([f,pd.DataFrame(lagged,index=f.index)],axis=1)
        # A forecast must originate in an observed operating interval.
        eligible &= context['eligible'].shift(shift, fill_value=False)
        eligible &= context['eligible'].rolling(shift+1, min_periods=shift+1).sum().eq(shift+1)
    y = y.where(eligible, np.nan)
    f.attrs['load_column']=context['load']
    return f, y


def align_contexts(contexts, units):
    """A pooled/transfer experiment has a fixed physical schema and declared units."""
    common = set.intersection(*(set(contexts[u]['roles']) for u in units))
    for col in common:
        roles = {contexts[u]['roles'][col] for u in units}
        declared = {contexts[u]['declared_units'].get(col) for u in units} - {'', None}
        if len(roles) != 1 or len(declared) > 1:
            raise ValueError(f'Incompatible physical schema: {col}, roles={roles}, units={declared}')
    out = {}
    for u in units:
        # Frames are read-only here; copy only dictionaries/lists we change.
        c = dict(contexts[u])
        c['roles'] = {k:v for k,v in c['roles'].items() if k in common}
        c['targets'] = [k for k in c['targets'] if k in common]
        if not c['targets']:
            raise ValueError('No shared target sensors')
        base = [k for k,v in contexts[u]['roles'].items() if v in ('load','condition','state') and k not in common]
        drop = [k for k in c['features'] if any(k == b or k.startswith(b+'::') for b in base)]
        c['features'] = c['features'].drop(columns=drop)
        c['features'] = c['features'].reindex(sorted(c['features']), axis=1)
        c['targets'] = sorted(c['targets'])
        out[u] = c
    return out


def experiments(cfg):
    for group, members in cfg['groups'].items():
        for scenario in cfg['scenarios']:
            sources = [[u] for u in members] if scenario in ('local','transfer') else [members]
            for donors in sources:
                targets = donors if scenario == 'local' else [u for u in members if u not in donors] if scenario == 'transfer' else members
                if not targets:
                    continue
                methods=list(dict.fromkeys(m for chosen in cfg['models']
                    for m in (CORRECTION_BASES if chosen=='CatBoostCorrection' else (chosen,))))
                for method in methods:
                    for variant in cfg['feature_sets']:
                        if variant == 'forecast' and method != 'CatBoost':
                            continue
                        if variant == 'related' and method not in ('CatBoost','AAKR','MSET') and method not in CORRECTION_BASES:
                            continue
                        for horizon in (cfg['horizons'] if variant == 'forecast' else [0]):
                            yield dict(group=group, scenario=scenario, sources=donors, recipients=targets,
                                       method=method, variant=variant, horizon=horizon)


def fingerprint(contexts, cutoff, cfg, spec):
    digest = hashlib.sha256(json.dumps(dict(cfg=cfg, spec=spec), sort_keys=True, ensure_ascii=False).encode())
    for p in sorted(Path(__file__).parent.glob('*.py')):
        digest.update(p.read_bytes())
    digest.update((Path(__file__).parent.parent/'kernel_models.py').read_bytes())
    for library in ('numpy','pandas','scipy','scikit-learn','catboost','joblib'):
        digest.update((library+importlib.metadata.version(library)).encode())
    digest.update(Path(cfg['sensor_rules']).read_bytes())
    for u in spec['sources']:
        past = contexts[u]['frame'].loc[lambda d:d.index < cutoff]
        digest.update(u.encode()); digest.update(pd.util.hash_pandas_object(past, index=True).to_numpy().tobytes())
        digest.update(json.dumps(contexts[u]['roles'], sort_keys=True).encode())
        digest.update(json.dumps(contexts[u]['aliases'], sort_keys=True).encode())
        digest.update(json.dumps(contexts[u]['declared_units'], sort_keys=True).encode())
    return digest.hexdigest()


def transfer_preparation(contexts,spec,cfg):
    if spec['scenario']!='transfer':return contexts
    from .data import prepare_unit
    source=contexts[spec['sources'][0]];rules=read_rules(cfg['sensor_rules']);result=dict(contexts)
    for unit in spec['recipients']:
        original=contexts[unit]
        prepared=prepare_unit(original['frame'],original['roles'],unit,cfg,rules,
            threshold=source['threshold'],regime_spec=source['regime_spec'],build_events=False)
        prepared['events']=original['events']
        prepared['threshold_source']='donor:'+source['unit']
        prepared['features']=prepared['features'].reindex(sorted(prepared['features']),axis=1)
        result[unit]={**original,**prepared}
    return result


def _pooled(tables):
    f = pd.concat(tables, names=['unit', 'time']).swaplevel().sort_index(kind='stable')
    f.index.names = ['time','unit']
    loads={d.attrs.get('load_column') for d in tables.values()}-{None}
    if len(loads)==1:f.attrs['load_column']=next(iter(loads))
    f.attrs['condition_columns']=sorted({c for d in tables.values() for c in d.attrs.get('condition_columns',[]) if c in f})
    return f


def update_at(contexts, spec, cutoff, cfg, previous=None, progress=None,recalibrate_only=False):
    tag=f'{spec["method"]} · {"+".join(spec["sources"])} · {pd.Timestamp(cutoff):%Y-%m}'
    phase=lambda text:progress.stage(tag+' · '+text) if progress else nullcontext()
    fparts, yparts,admission = {}, {},{}
    classical=spec['variant']=='related' and spec['method'] in ('AAKR','MSET')
    vector_missingness=[]
    for u in spec['sources']:
        c = contexts[u]
        f, y = dataset(c, spec['variant'], spec['horizon'], cfg,method=spec['method'])
        mask = healthy(c, cutoff, cfg) & y.notna().mean(axis=1).ge(cfg['minimum_coverage'])
        past=c['frame'].index<pd.Timestamp(cutoff)
        required=[name for name,role in c['roles'].items() if role in ('load','condition','state')]
        admission[u]=dict(source_past_rows=int(past.sum()),operating_rows=int((past&c['eligible']).sum()),
            enough_target_rows=int((past&c['eligible']&y.notna().mean(axis=1).ge(cfg['minimum_coverage'])).sum()),
            missing_input_rows=int((past&c['eligible']&c['cleaned'][required].notna().mean(axis=1).lt(cfg['minimum_coverage'])).sum()),
            admitted_normal_rows=int(mask.sum()))
        if classical:
            complete=RelatedKernelModel.complete_vectors(f,y)
            admission[u].update(complete_normal_rows=int((mask&complete).sum()),
                                excluded_incomplete_normal_rows=int((mask&~complete).sum()))
            for kind,values in [('input',RelatedKernelModel._conditions(f)),('target',y)]:
                for sensor,count in values.loc[mask].isna().sum().items():
                    if count:vector_missingness.append(dict(unit=u,sensor=sensor,role=kind,missing_rows=int(count)))
            mask &= complete
        fparts[u], yparts[u] = f.loc[mask], y.loc[mask]
    f, y = _pooled(fparts), _pooled(yparts)
    original_previous=previous
    retracted=set(previous.get('ingested',()))-set(f.index) if previous else set()
    if retracted and not recalibrate_only:previous=None
    def unavailable(audit):
        audit.update(retracted_normal_rows=len(retracted),previous_retained=original_previous is not None)
        if original_previous is not None and ('journal_comparison' in cfg or 'detector_policy' in cfg):
            # This comparison must keep scoring with the last actual model and
            # its calibrated thresholds. Keep the retraction warning visible.
            reason=audit['status']
            audit.update(status='using_previous_model',update_unavailable_reason=reason,
                         using_previous_model=True,accepted=False,new_rows=0)
            retained={**original_previous,'cutoff':pd.Timestamp(cutoff),
                'unsafe_normal':bool(retracted) or original_previous.get('unsafe_normal',False),
                'audit':{**original_previous['audit'],**audit}}
            return retained,audit
        if retracted:
            audit['unavailable_reason']=audit['status'];audit['status']='unsafe_retracted_normal_history'
            retained={**original_previous,'cutoff':pd.Timestamp(cutoff),'unsafe_normal':True,
                'audit':{**original_previous['audit'],**audit}}
            return retained,audit
        return None,audit
    if recalibrate_only and (previous is None or retracted):
        raise ValueError('Нельзя только перекалибровать пороги: отсутствует модель или изменился допуск нормальной истории. Повторите обычный запуск.')
    # Whole timestamps, including every unit at that timestamp, stay in one partition.
    mature_end = pd.Timestamp(cutoff)-pd.Timedelta(days=cfg['admission_delay_days'])
    times = f.index.get_level_values('time')
    small=cfg.get('journal_comparison',cfg.get('detector_policy',{}))
    if small.get('allow_small_samples',False) and previous is None:
        first_normal=times.min() if len(times) else pd.NaT
        earliest=(first_normal+pd.DateOffset(months=small.get('minimum_history_months',1))
                  if pd.notna(first_normal) else pd.NaT)
        if pd.isna(earliest) or pd.Timestamp(cutoff)<earliest:
            return unavailable(dict(status='waiting_for_normal_history_month',cutoff=str(cutoff),
                available_healthy_rows=len(f),first_normal_at=str(first_normal),
                earliest_test_at=str(earliest),admission_by_unit=admission))
    required_train=max(cfg['min_train_rows'],2 if small.get('allow_small_samples') and spec['method'] in CORRECTION_BASES else 1)
    partition_cfg={**cfg,'min_train_rows':required_train} if required_train!=cfg['min_train_rows'] else cfg
    train,val,cal,reserved_cal,reserved_val,partition_audit=partition_history(f,partition_cfg,original_previous)
    if train.sum()<required_train or cal.sum()<cfg['calibration_rows']:
        reason='insufficient_training_data' if train.sum()<required_train else 'insufficient_unseen_calibration'
        if classical:reason='insufficient_complete_training_vectors' if train.sum()<required_train else 'insufficient_complete_calibration_vectors'
        return unavailable(dict(status=reason,cutoff=str(cutoff),**partition_audit,
                         required_train=required_train,required_calibration=cfg['calibration_rows'],
                         complete_vector_missingness=vector_missingness,
                         admission_by_unit=admission))
    cal_start=times[cal].min()
    if previous is None:
        model = (RelatedKernelModel(spec['method'],cfg) if spec['variant']=='related' and spec['method'] in ('AAKR','MSET') else
                 RelatedCorrectionModel(cfg,cfg['related_inputs'],CORRECTION_BASES[spec['method']]) if spec['variant']=='related' and spec['method'] in CORRECTION_BASES else
                 RelatedModel(cfg, cfg['related_inputs']) if spec['variant'] == 'related' else
                 AnalogCorrection(cfg,CORRECTION_BASES[spec['method']]) if spec['method'] in CORRECTION_BASES else
                 MultiTargetModel(spec['method'],cfg) if spec['method'] == 'CatBoostMulti' else NormalModel(spec['method'], cfg))
        with phase(f'первоначальное обучение: {int(train.sum())} строк, {len(y.columns)} целей'):
            model.fit_initial(f.loc[train], y.loc[train])
            reference = model
        ingested = set(f.index[train].tolist())
        audit = dict(status='rebuilt_after_normal_retraction' if retracted else 'initial', accepted=True,
            new_rows=int(train.sum()),retracted_normal_rows=len(retracted))
    else:
        model, reference, ingested = snapshot_model(previous['model']), snapshot_model(previous['reference']), set(previous['ingested'])
        if not recalibrate_only:
            new = train & np.array([key not in ingested for key in f.index])
            nf, ny = f.loc[new], y.loc[new]
            if len(nf) > cfg['update_rows']:
                keep = balanced_rows(nf, cfg['update_rows']); nf, ny = nf.iloc[keep], ny.iloc[keep]
        if recalibrate_only:
            audit=dict(status='thresholds_recalibrated',accepted=False,new_rows=0,previous_retained=True)
        elif not len(nf):
            audit = dict(status='no_new_admitted_rows', accepted=False, new_rows=0)
        elif spec['method'] == 'HistGradientBoosting':
            audit = dict(status='frozen_comparison_baseline', accepted=False, new_rows=0)
        elif model.tree_counts() and all(n+cfg['cb_update_trees']>cfg['cb_max_trees'] for n in model.tree_counts().values()):
            audit = dict(status='tree_capacity_reached',accepted=False,new_rows=0,trees=model.tree_counts())
        elif cfg['validate_candidate'] and val.sum()<cfg['min_sensor_rows']:
            audit=dict(status='insufficient_unseen_validation',accepted=False,new_rows=0,
                       waiting_new_rows=len(nf),required_validation=cfg['min_sensor_rows'],previous_retained=True)
        else:
            vf=vy=None
            if cfg['validate_candidate']:
                # Gate on unseen recent validation AND representation of old operating modes.
                old = reference.memory_f.iloc[balanced_rows(reference.memory_f, min(100, cfg['replay_rows']))]
                old_y = reference.memory_y.reindex(old.index)
                vf, vy = pd.concat([f.loc[val], old]).sort_index(), pd.concat([y.loc[val], old_y]).sort_index()
            label='обновление и проверка кандидата' if cfg['validate_candidate'] else 'обновление без проверки кандидата'
            with phase(f'{label}: {len(nf)} новых строк'):
                model, audit = model.candidate(nf, ny, vf, vy)
            audit.update(status='updated' if audit['accepted'] else 'candidate_rejected', new_rows=len(nf))
            if audit['accepted']:
                ingested.update(nf.index.tolist())
    errors, ref_errors = {}, {}
    parts=calibration_parts(f.loc[cal].index,cfg)
    fit_index=parts.index[parts.eq('fit')]
    with phase('ошибки калибровки · обновляемая модель · вся отложенная история'):
        all_errors=calibration_errors(model,f.loc[cal],y.loc[cal],fit_index=fit_index)
    if reference is model:
        # The initial reference is exactly the newly fitted model, including the
        # measured floor. One prediction suffices; subsequent months are distinct.
        reference=snapshot_model(model)
        all_reference_errors=all_errors.copy(deep=False)
    else:
        with phase('ошибки калибровки · исходная эталонная модель · вся отложенная история'):
            all_reference_errors=calibration_errors(reference,f.loc[cal],y.loc[cal],fit_index=fit_index)
    for u in spec['sources']:
        source=all_errors.index.get_level_values('unit')==u
        e=all_errors.loc[source].droplevel('unit')
        reference_error=all_reference_errors.loc[source].droplevel('unit')
        # Smoothing and episodes explicitly reset at timestamp gaps. Do not
        # allocate every shutdown hour in a potentially many-year sparse history.
        errors[u] = e
        ref_errors[u] = reference_error
    scale = sensor_scale(all_errors.loc[fit_index])
    ref_scale = sensor_scale(all_reference_errors.loc[fit_index])
    rules = read_rules(cfg['sensor_rules'])
    groups = {col:rules.get('sensors', {}).get(col, {}).get('group', '') for col in model.targets}
    event_sensors=[c for c in model.targets if rules.get('sensors',{}).get(c,{}).get('kind') in ('rare','discrete')]
    thresholds = {};adaptive_thresholds={}
    for u, e in errors.items():
        with phase(f'{u} · подбор порогов тревог'):
            changed=pd.DataFrame({c:contexts[u]['changes'][c+'::changed'] for c in event_sensors})
            views, _ = score_views(e, scale, cfg, groups,event_sensors,changed)
            unit_parts=parts.loc[parts.index.get_level_values('unit')==u].droplevel('unit')
            thresholds[u],adaptive_thresholds[u]=fit_thresholds(views,contexts[u],cfg,unit_parts)
    ready=[u for u,t in thresholds.items() if np.isfinite(t['mean::instant'][str(cfg['alarm_budget'])]['threshold'])]
    if not ready:
        return unavailable(dict(status='insufficient_valid_calibration_scores',cutoff=str(cutoff),
            **partition_audit,previous_retained=previous is not None,
            calibration_status={u:t['mean::instant'][str(cfg['alarm_budget'])] for u,t in thresholds.items()}))
    # A recipient without calibration cannot make a pooled source with valid
    # history unusable. Borrowing is explicit and always uses finite donor values.
    for u in thresholds:
        for view in thresholds[u]:
            for budget in cfg['alarm_budgets']:
                key=str(budget)
                if np.isfinite(thresholds[u][view][key]['threshold']):continue
                donors=[thresholds[v][view][key] for v in ready if np.isfinite(thresholds[v][view][key]['threshold'])]
                if donors:thresholds[u][view][key]=dict(threshold=max(d['threshold'] for d in donors),
                    status='borrowed_donor_calibration',hours=sum(d['hours'] for d in donors),donors=ready)
    audit.update(cutoff=str(cutoff), calibration_start=str(cal_start), mature_end=str(mature_end),
                 train_rows=int(train.sum()), validation_rows=int(val.sum()), calibration_rows=int(cal.sum()),
                 inherited_from=str(original_previous['cutoff']) if original_previous else None, trees=model.tree_counts(),
                 incremental_updates=model.updates,**{k:v for k,v in partition_audit.items() if k not in ('train','validation','calibration')},
                 last_train_time=str(max(k[0] for k in ingested)),calibration_ready_units=ready,
                 validation_recent_rows=int(val.sum()),calibration_by_unit=thresholds,admission_by_unit=admission)
    audit['calibration_sensor_diagnostics']=all_errors.attrs.get('calibration_sensor_diagnostics',[])
    audit['threshold_partitions']=parts.value_counts().to_dict()
    if classical:audit['complete_vector_missingness']=vector_missingness
    audit['model_fitted_at']=str(cutoff) if previous is None or audit.get('accepted') else previous['audit'].get('model_fitted_at',str(previous['cutoff']))
    audit['calibration_last_time']=str(times[cal].max())
    weights_revision=(previous.get('weights_revision') if previous is not None and not audit.get('accepted') else None) or uuid.uuid4().hex
    frozen=original_previous.get('frozen') if original_previous else None
    if frozen is not None and pd.Timestamp(frozen['cutoff'])==pd.Timestamp(cutoff) and frozen.get('threshold_policy_signature')!=threshold_signature(cfg):frozen=None
    if frozen is None:
        frozen_model=snapshot_model(model)
        frozen=dict(model=frozen_model,reference=frozen_model,scale=scale.copy(),reference_scale=scale.copy(),
                    cutoff=pd.Timestamp(cutoff),thresholds=thresholds,adaptive_thresholds=adaptive_thresholds,
                    threshold_policy_signature=threshold_signature(cfg),groups=groups,event_sensors=event_sensors,audit=dict(audit))
    return dict(model=model, reference=reference, ingested=ingested, cutoff=pd.Timestamp(cutoff),frozen=frozen,weights_revision=weights_revision,
                reserved_calibration=reserved_cal,reserved_validation=reserved_val,
                scale=scale, reference_scale=ref_scale, thresholds=thresholds,adaptive_thresholds=adaptive_thresholds,
                threshold_policy_signature=threshold_signature(cfg),groups=groups,event_sensors=event_sensors, audit=audit), audit


def calibration_errors(model,features,actual,fit_index=None):
    """An out-of-training measured floor complements explicit instrument scales."""
    if not len(features):return pd.DataFrame(index=features.index,columns=model.targets,dtype=float)
    if isinstance(model,RelatedModel):
        parts=[calibration_errors(m,model._inputs(features,c),actual[[c]],fit_index=fit_index) for c,m in model.members.items()]
        result=pd.concat(parts,axis=1)
        result.attrs['calibration_sensor_diagnostics']=[r for p in parts for r in p.attrs.get('calibration_sensor_diagnostics',[])]
        return result
    if hasattr(model,'floor'):
        model.floor=getattr(model,'engineering_floor',model.floor).copy()
    med,spread=model.expected(features,actual)
    if hasattr(model,'floor'):
        residual=actual.reindex(columns=model.targets).sub(med)
        measured=residual.loc[fit_index].abs().median().to_numpy()/0.67448975 if fit_index is not None else residual.abs().median().to_numpy()/0.67448975
        floor=np.maximum(getattr(model,'engineering_floor',model.floor),np.nan_to_num(measured,nan=0.))
        model.floor=floor
        spread=spread.clip(lower=pd.Series(floor,index=model.targets),axis=1)
    actual=actual.reindex(columns=model.targets)
    error=actual.sub(med)
    result=error.div(spread).replace([np.inf,-np.inf],np.nan)
    diagnostics=[]
    units=features.index.get_level_values('unit').unique() if isinstance(features.index,pd.MultiIndex) else ['']
    centers=pd.Series(getattr(model,'centers',np.full(len(model.targets),np.nan)),index=model.targets)
    for unit in units:
        mask=features.index.get_level_values('unit')==unit if isinstance(features.index,pd.MultiIndex) else np.ones(len(features),bool)
        for sensor in model.targets:
            absolute=float(error.loc[mask,sensor].abs().median())
            baseline=float(actual.loc[mask,sensor].sub(centers[sensor]).abs().median())
            diagnostics.append(dict(unit=unit,sensor=sensor,observed=int(actual.loc[mask,sensor].notna().sum()),
                median_absolute_error=absolute,median_spread=float(spread.loc[mask,sensor].median()),
                constant_baseline_error=baseline,skill_vs_constant=(1-absolute/baseline) if baseline>1e-9 else None,
                status=('no_observations' if not actual.loc[mask,sensor].notna().any() else
                        'no_prediction' if not np.isfinite(absolute) else
                        'weak_predictability' if baseline>1e-9 and absolute>=baseline else 'constant_or_predictable')))
    result.attrs['calibration_sensor_diagnostics']=diagnostics
    return result


def score_context(state, context, spec, cfg, return_expected=False,with_features=True):
    f, y = dataset(context, spec['variant'], spec['horizon'], cfg,method=spec['method'])
    options={'diagnostic_start':context.get('diagnostic_start')} if type(state['model']) is NormalModel else {}
    med,spread=state['model'].expected(f,y,**options)
    inputs=[c for c,r in context['roles'].items() if r in ('load','condition','state')]
    input_coverage=context['cleaned'][inputs].notna().mean(axis=1) if inputs else pd.Series(0.,index=f.index)
    reuse_previous='journal_comparison' in cfg or 'detector_policy' in cfg
    usable=context['eligible']&input_coverage.ge(cfg['minimum_coverage'])&(reuse_previous or not state.get('unsafe_normal',False))
    e = y.reindex(columns=state['model'].targets).sub(med).div(spread).where(usable,np.nan)
    re = (e if state['reference'] is state['model'] else state['reference'].errors(f, y).where(usable, np.nan)) if with_features else None
    rare=state.get('event_sensors',[])
    changed=pd.DataFrame({c:context['changes'][c+'::changed'] for c in rare})
    views, matrices = score_views(e, state['scale'], cfg, state['groups'],rare,changed)
    views,matrices=apply_thresholds(views,matrices,state,context,cfg)
    for view, d in views.items():
        d['eligible'] = context['eligible']
        d['background_eligible'] = background_mask(context,cfg)
        if reuse_previous:
            d['previous_model_used']=bool(state.get('unsafe_normal',False) or state['audit'].get('accepted') is False)
            d['retracted_training_history']=bool(state.get('unsafe_normal',False))
            d['model_fitted_at']=state['audit'].get('model_fitted_at',state['cutoff'])
    if not with_features:
        base=(views,matrices,e,None)
        return base+(med,spread) if return_expected else base
    # Classifiers and alarms see the SAME normalized residual contract.
    from .interpretation import episode_features
    interpretation_features = episode_features(e.div(state['scale'],axis=1).drop(columns=rare), context, cfg,state['groups'])
    for c in rare:
        interpretation_features['event::'+c+'::changed']=changed[c]
        interpretation_features['event::'+c+'::value']=context['cleaned'][c]
    interpretation_features['reference_mean'] = re.div(state['reference_scale'],axis=1).drop(columns=rare).abs().mean(axis=1)
    interpretation_features['adaptive_mean'] = e.div(state['scale'],axis=1).drop(columns=rare).abs().mean(axis=1)
    interpretation_features['reference_gap'] = interpretation_features.reference_mean-interpretation_features.adaptive_mean
    interpretation_features['input_coverage']=input_coverage
    support=operating_support(state['model'],f)
    interpretation_features=pd.concat([interpretation_features,support],axis=1)
    interpretation_features['model_age_days']=(f.index-pd.Timestamp(state['audit'].get('model_fitted_at',state['cutoff']))).total_seconds()/86400
    interpretation_features['calibration_age_days']=(f.index-pd.Timestamp(state['audit'].get('calibration_last_time',state['audit']['mature_end']))).total_seconds()/86400
    base=(views,matrices,e,interpretation_features)
    return base+(med,spread) if return_expected else base


def scoring_context(context, spec, cfg, start, end):
    """Keep only a month and the history required by lags and rolling features.

    Conditions, regimes and quality were already prepared on the full source, so
    their ages/categorical histories are retained rather than restarted here.
    """
    hours=max(cfg['slow_hours']+cfg['smooth_hours'],48.,1.)+spec['horizon']
    left=pd.Timestamp(start)-pd.Timedelta(hours=hours)-pd.Timedelta(cfg['step'])
    take=(context['frame'].index>=left)&(context['frame'].index<pd.Timestamp(end))
    return {key:(value.loc[take] if isinstance(value,(pd.DataFrame,pd.Series)) and
                 value.index.equals(context['frame'].index) else value) for key,value in context.items()}


def score_fingerprint(context, end, model_token,threshold_token=None):
    digest=hashlib.sha256(model_token.encode())
    if 'comparison_exclusions' in context:
        digest.update(b'journal_previous_scoring_v2')
    if threshold_token is not None:digest.update(threshold_token.encode())
    frame=context['frame'].loc[lambda f:f.index<end]
    digest.update(pd.util.hash_pandas_object(frame,index=True).to_numpy().tobytes())
    for key in ('roles','aliases','declared_units'):
        digest.update(json.dumps(context.get(key,{}),sort_keys=True,ensure_ascii=False).encode())
    return digest.hexdigest()


def score_month(state, context, spec, cfg, cutoff, end, with_features=True):
    c=scoring_context(context,spec,cfg,cutoff,end)
    c['diagnostic_start']=pd.Timestamp(cutoff)
    views,_,errors,features,med,spread=score_context(state,c,spec,cfg,return_expected=True,with_features=with_features)
    mask=(errors.index>=cutoff)&(errors.index<end)
    diagnostics=[]
    if hasattr(state['model'],'interval_diagnostics'):
        diagnostics=[dict(month=str(cutoff),model_cutoff=str(state['cutoff']),**row)
                     for row in med.attrs.get('prediction_diagnostics',[])]
    # Physical-unit regression metrics are separate from normalized residuals.
    # Sufficient statistics permit exact aggregation across monthly models.
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    by_sensor={row['sensor']:row for row in diagnostics}
    for sensor in med.columns:
        actual=c['cleaned'][sensor].reindex(med.index).loc[mask]
        predicted=med[sensor].loc[mask]
        valid=errors[sensor].loc[mask].notna()&np.isfinite(actual)&np.isfinite(predicted)
        a,p=actual.loc[valid].astype(float),predicted.loc[valid].astype(float)
        if not len(a):continue
        row=by_sensor.setdefault(sensor,dict(month=str(cutoff),model_cutoff=str(state['cutoff']),sensor=sensor))
        row.update(regression_rows=len(a),mae=float(mean_absolute_error(a,p)),
            rmse=float(np.sqrt(mean_squared_error(a,p))),
            r2=float(r2_score(a,p)) if len(a)>1 and a.nunique()>1 else np.nan,
            absolute_error_sum=float((a-p).abs().sum()),squared_error_sum=float(((a-p)**2).sum()),
            target_sum=float(a.sum()),target_squared_sum=float((a*a).sum()))
    diagnostics=list(by_sensor.values())
    result={}
    for view,scores in views.items():
        scores=scores.loc[mask].copy()
        scores['model_cutoff']=state['cutoff']
        result[view]=scores
    frozen={}
    if state.get('frozen') is not None:
        baseline=state['frozen']
        fv,_,_,_=score_context(baseline,c,spec,cfg,with_features=False)
        for view,frame in fv.items():
            frame=frame.loc[mask].copy();frame['model_cutoff']=baseline['cutoff']
            frozen[view]=frame
    predictions=med.loc[mask].copy();predictions.attrs={}
    return dict(views=result,frozen_views=frozen,errors=errors.loc[mask],predictions=predictions,
                features=features.loc[mask] if features is not None else None,diagnostics=diagnostics)


def run(cfg,live_report=None,interpretation=None,live_options=None,train_classifiers=True,contexts=None):
    """Run detectors; disable the classifier lifecycle explicitly for notebook 02."""
    if not isinstance(train_classifiers,bool):raise ValueError('train_classifiers must be bool')
    cfg=load(overrides=cfg)
    # Large numbers of small BLAS solves can stall with an unrestricted thread
    # pool. Apply the configured limit to the entire numerical lifecycle.
    from .notebook_live import report_scope
    if live_report is None and live_options is not None:
        from .notebook_live import LiveTrainingReport
        live_report=LiveTrainingReport(cfg,live_options)
    try:
        with numerical_threads(cfg['threads']),report_scope(live_report):
            result=_run(cfg,interpretation,train_classifiers=train_classifiers,contexts=contexts)
    except BaseException as exc:
        path=Path(cfg['output'])/'status.csv'
        if path.exists():
            status=pd.read_csv(path)
            waiting=status.status.isin(['running','planned'])
            status['reason']=status.get('reason',pd.Series('',index=status.index)).astype('string')
            status.loc[waiting,'status']='interrupted' if isinstance(exc,KeyboardInterrupt) else 'aborted'
            status.loc[waiting,'reason']=type(exc).__name__+': '+str(exc)
            tmp=path.with_suffix('.csv.tmp');status.to_csv(tmp,index=False,encoding='utf-8-sig');os.replace(tmp,path)
            for name,rows in status.groupby('experiment'):
                dest=path.parent/'experiments'/name
                if dest.is_dir():
                    tmp=dest/'status.json.tmp'
                    tmp.write_text(rows.to_json(orient='records',force_ascii=False,indent=2),encoding='utf-8')
                    os.replace(tmp,dest/'status.json')
        raise
    if live_report is not None:result['live_report']=live_report
    return result


def _run(cfg,interpretation=None,train_classifiers=True,contexts=None):
    root=Path(cfg['output']);root.mkdir(parents=True,exist_ok=True)
    progress=Progress(root)
    from .notebook_live import current_report
    report=current_report();general_view=progress.view
    with progress.stage('проверка зависимостей текущего Python'):
        missing=[]
        for name in ('numpy','pandas','scipy','scikit-learn','catboost','joblib','threadpoolctl','openpyxl','pyarrow','matplotlib'):
            try:
                importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                missing.append(name)
        if missing:
            raise RuntimeError('В текущем ядре '+sys.executable+' отсутствуют пакеты: '+', '.join(missing)+
                               '. Установите зависимости в этом ядре: %pip install -r requirements.txt')
    with progress.stage('загрузка данных и аудит'):
        if prepared_sources_valid(contexts,cfg):
            progress.set_detail('Используются уже подготовленные данные; источники и правила проверены')
        else:
            contexts,_=load_sources(cfg,root/'audit')
        for context in contexts.values():context_features(context,cfg)
    specs=list(experiments(cfg))
    progress.say(f'Запланировано экспериментов: {len(specs)}. Модели сохраняются после каждого месячного среза.')
    summaries,statuses,frozen_summaries,period_summaries=[],[],[],[]
    def experiment_name(spec):
        return '__'.join([spec['group'],spec['scenario'],'+'.join(spec['sources']),spec['method'],spec['variant'],str(spec['horizon'])])
    def write_status(**value):
        name=value['experiment']
        for row in statuses:
            if row['experiment']==name and ('unit' not in value or row['unit']==value['unit']):
                row.update(value)
        path=root/'status.csv';tmp=path.with_suffix('.csv.tmp')
        pd.DataFrame(statuses).to_csv(tmp,index=False,encoding='utf-8-sig');os.replace(tmp,path)
        dest=root/'experiments'/name
        if dest.is_dir():
            tmp=dest/'status.json.tmp'
            tmp.write_text(json.dumps([r for r in statuses if r['experiment']==name],ensure_ascii=False,indent=2,default=str),encoding='utf-8')
            os.replace(tmp,dest/'status.json')
    for spec in specs:
        statuses.extend(dict(experiment=experiment_name(spec),unit=u,status='planned') for u in spec['recipients'])
    if specs:write_status(experiment=experiment_name(specs[0]),status='planned')
    def _experiment(number,spec):
        progress.view=general_view
        name = '__'.join([spec['group'], spec['scenario'], '+'.join(spec['sources']), spec['method'], spec['variant'], str(spec['horizon'])])
        progress.say(f'Эксперимент {number}/{len(specs)}: {name}',experiment=name)
        if any(c in name for c in '<>:"/\\|?*') or '..' in name:
            raise ValueError('Experiment names must be safe path components')
        dest = root/'experiments'/name; dest.mkdir(parents=True, exist_ok=True)
        (dest/'experiment.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
        members = list(dict.fromkeys(spec['sources']+spec['recipients']))
        selected = align_contexts(contexts, members) if spec['scenario'] != 'local' else {u:contexts[u] for u in members}
        selected=transfer_preparation(selected,spec,cfg)
        first = pd.Timestamp(cfg['first_test'])
        # Recipients cannot cause models to be trained beyond donor observation time.
        source_end=(max if spec['scenario']=='pooled' else min)(selected[u]['frame'].index[-1] for u in spec['sources'])
        last = min(max(selected[u]['frame'].index[-1] for u in spec['recipients']),source_end)
        beginning=first
        if cfg['history_policy']['bootstrap']:
            reference=max(selected[u]['preparation_reference_end'] for u in spec['sources'])
            beginning=reference.to_period('M').to_timestamp()
            if beginning<reference:beginning+=pd.offsets.MonthBegin(1)
            beginning=min(first,beginning)
        months = [beginning]+list(pd.date_range(beginning+pd.offsets.MonthBegin(1), last, freq='MS'))
        if report:report.safely('start',name,spec,selected,months,progress)
        progress.say(f'Исторические признаки: с {beginning:%Y-%m-%d}; основной отчёт: с {first:%Y-%m-%d}')
        items=[dict(experiment=name,unit=u,method=spec['method'],variant=spec['variant'],
                    scenario=spec['scenario'],directory=dest/u) for u in spec['recipients']]
        yield dict(kind='init',name=name,spec=spec,items=items,next_cutoff=months[0])
        state = None
        pieces = {u:{} for u in spec['recipients']}
        frozen_pieces={u:{} for u in spec['recipients']}
        error_parts, feature_parts, audit_rows = {u:[] for u in pieces}, {u:[] for u in pieces}, []
        prediction_parts={u:[] for u in pieces}
        prediction_diagnostics={u:[] for u in pieces}
        for month_number,cutoff in enumerate(months,1):
            progress.view=general_view
            if report:report.safely('select_items',items,progress)
            following=months[month_number] if month_number<len(months) else None
            tag=f'{name} · месяц {month_number}/{len(months)} · {cutoff:%Y-%m}'
            with progress.stage(tag+' · проверка сохранённого состояния'):
                token,state_token = signatures(selected, cutoff, cfg, spec)
            path = dest/'checkpoints'/f'{cutoff:%Y-%m-%d}.joblib'
            restored=False;replace_old=False
            if path.exists():
                with progress.stage(tag+' · загрузка checkpoint'):
                    saved = joblib.load(path)
                    if checkpoint_compatible(saved,token,state_token,selected,cutoff,cfg,spec):
                        loaded=saved['state']
                        if loaded.get('threshold_policy_signature')!=threshold_signature(cfg):
                            restricted=reuse_global_thresholds(loaded,cfg)
                            if restricted is not None:
                                loaded=restricted
                                progress.say('Оставлен сохранённый единый порог; дополнительные виды порогов отключены')
                            else:
                                if state is not None and state.get('frozen') is not None:
                                    loaded={**loaded,'frozen':state['frozen']}
                                with progress.stage(tag+' · новая калибровка порогов без обучения регрессора'):
                                    refreshed,recalibration=update_at(selected,spec,cutoff,cfg,loaded,progress,recalibrate_only=True)
                                if refreshed is None:raise ValueError('Не удалось перекалибровать сохранённую модель: '+str(recalibration))
                                loaded=refreshed
                        state=loaded; audit = dict(state['audit'], restored=True)
                        restored=True
                        if saved.get('fingerprint')!=token or saved.get('compatibility')!=state_token or saved['state'].get('threshold_policy_signature')!=threshold_signature(cfg):
                            atomic_dump(dict(fingerprint=token,compatibility=state_token,state=state),path)
                            progress.say('Совместимый checkpoint восстановлен после обновления кода: '+str(path),
                                         status='checkpoint_migrated')
                    else:
                        replace_old=True
                        progress.say('Данные или параметры checkpoint изменились: пересчёт этого среза; '
                                     'старые модели будут сохранены. '+str(path),status='checkpoint_recompute')
            if not restored:
                recovery=initial_targets(dest/'partial'/f'{cutoff:%Y-%m-%d}',token,progress=progress)
                with recovery:
                    new_state, audit = update_at(selected, spec, cutoff, cfg, state,progress)
                if new_state is not None:
                    state = new_state
                    with progress.stage(tag+' · сохранение checkpoint'):
                        if replace_old:backup_checkpoint(path)
                        atomic_dump(dict(fingerprint=token,compatibility=state_token,state=state), path)
            audit=dict(audit)
            audit_rows.append(audit)
            write_status(experiment=name,status='running',cutoff=str(cutoff),model_status=audit['status'])
            progress.say(tag+' · модель: '+audit['status'],status=audit['status'])
            if state is None:
                progress.say('Модель пока не получена: '+json.dumps(audit,ensure_ascii=False,default=str))
                write_update_reports(dest,audit_rows)
                yield dict(kind='month',name=name,spec=spec,items=items,cutoff=cutoff,
                    end=cutoff+pd.offsets.MonthBegin(1),next_cutoff=following,features={},
                    pieces=pieces,selected=selected,number=month_number)
                continue
            if hasattr(state['model'],'related_diagnostics'):
                pd.DataFrame(state['model'].related_diagnostics).to_csv(dest/'related_inputs.csv',index=False,encoding='utf-8-sig')
            if hasattr(state['model'],'target_availability'):
                pd.DataFrame(state['model'].target_availability()).to_csv(dest/'target_availability.csv',index=False,encoding='utf-8-sig')
            end = cutoff+pd.offsets.MonthBegin(1)
            from .importance import write_regressor_importance
            importance_dir=dest/'feature_importance'/f'{cutoff:%Y-%m-%d}'
            older=sorted(p for p in importance_dir.parent.glob('*') if p.is_dir() and p.name<importance_dir.name)
            with progress.stage(tag+' · важность входных признаков'):
                write_regressor_importance(state['model'],importance_dir,token,older[-1] if older else None,weights_token=state.get('weights_revision'))
                import shutil
                for file in importance_dir.glob('feature_importance*.csv'):shutil.copy2(file,dest/file.name)
            for u in spec['recipients']:
                # Truncate inputs before scoring: no accidental future-dependent features.
                c = selected[u]
                from .runtime import export
                history=dest/u/'model_history'/f'{cutoff:%Y-%m}'
                current=dest/u/'model'
                export_token=hashlib.sha256((token+json.dumps({key:c.get(key) for key in
                    ('roles','aliases','declared_units','threshold','regime_spec')},sort_keys=True,ensure_ascii=False,default=str)).encode()).hexdigest()
                with progress.stage(tag+f' · {u} · экспорт модели для дашборда'):
                    if not export_ready(history,export_token):
                        export(state,c,spec,cfg,history,fingerprint=export_token,importance_dir=importance_dir)
                    keep_newer=newer_export(current,state['cutoff'])
                    if not keep_newer and not export_ready(current,export_token):
                        publish_export(history,current)
                    record_export(root,name,u,spec,state,cutoff,current,history)
                progress.say('Готовая модель для дашборда: '+str(current.resolve()),model_dir=str(current.resolve()))
                if not ((c['frame'].index>=cutoff)&(c['frame'].index<end)).any():
                    progress.say(f'{u}: в {cutoff:%Y-%m} нет наблюдений; прогноз пропущен',status='no_month_observations')
                    continue
                cached=dest/'scored'/f'{cutoff:%Y-%m-%d}'/(u+('' if train_classifiers else '.detector')+'.joblib')
                with progress.stage(tag+f' · {u} · оценки месяца и признаки'):
                    score_token=score_fingerprint(c,end,state_token,threshold_signature(cfg))
                    saved=joblib.load(cached) if cached.exists() else None
                    if saved and saved.get('fingerprint')==score_token:
                        month=saved['month']
                        if 'model_token' not in saved:
                            saved.update(model_token=state_token,report_config=semantic_config(cfg))
                            atomic_dump(saved,cached)
                        progress.say('Восстановлены сохранённые оценки месяца: '+str(cached))
                    else:
                        month=score_month(state,c,spec,cfg,cutoff,end,with_features=train_classifiers)
                        atomic_dump(dict(fingerprint=score_token,model_token=state_token,threshold_token=threshold_signature(cfg),
                                         report_config=semantic_config(cfg),month=month),cached)
                prediction_diagnostics[u].extend(month['diagnostics'])
                for view,scores in month['views'].items():
                    pieces[u].setdefault(view, []).append(scores)
                for view,scores in month.get('frozen_views',{}).items():
                    frozen_pieces[u].setdefault(view,[]).append(scores)
                error_parts[u].append(month['errors'])
                if 'predictions' in month:prediction_parts[u].append(month['predictions'])
                if month['features'] is not None:feature_parts[u].append(month['features'])
            write_update_reports(dest,audit_rows)
            progress.say(tag+' · расчёт месяца завершён',status='month_complete')
            from .monthly_risk import month_features
            features=month_features(pieces,feature_parts,selected,spec,beginning,end,cfg,dest) if train_classifiers else {}
            yield dict(kind='month',name=name,spec=spec,items=items,cutoff=cutoff,end=end,
                next_cutoff=following,features=features,pieces=pieces,selected=selected,number=month_number)
        write_update_reports(dest,audit_rows)
        if state is None:
            if report:report.safely('finish',name,spec,progress,available=False)
            write_status(experiment=name,status='insufficient_history'); return
        from .interpretation import write_catalog
        for u in spec['recipients']:
            ud = dest/u; ud.mkdir(exist_ok=True)
            full_index=selected[u]['frame'].index
            full_index=full_index[(full_index>=beginning)&(full_index<months[-1]+pd.offsets.MonthBegin(1))]
            if not len(full_index):
                write_status(experiment=name,unit=u,status='no_recipient_observations_in_period');continue
            if not error_parts[u]:
                write_status(experiment=name,unit=u,status='no_scored_recipient_history',model=str(ud/'model'));continue
            timeline_features = pd.concat(feature_parts[u]).sort_index().reindex(full_index) if train_classifiers else None
            residuals = pd.concat(error_parts[u]).sort_index().reindex(full_index)
            residuals.to_parquet(ud/'prequential_errors.parquet')
            if prediction_parts[u]:
                pd.concat(prediction_parts[u]).sort_index().reindex(full_index).to_parquet(ud/'prequential_predictions.parquet')
            pd.DataFrame(prediction_diagnostics[u]).to_csv(ud/'prediction_diagnostics.csv',index=False,encoding='utf-8-sig')
            with progress.stage(name+f' · {u} · тревоги, метрики и отчёты'):
                timelines = {}
                for view, parts in pieces[u].items():
                    data = pd.concat(parts).sort_index().reindex(full_index)
                    data['eligible']=selected[u]['eligible'].reindex(full_index).fillna(False)
                    data['background_eligible']=background_mask(selected[u],cfg).reindex(full_index).fillna(False)
                    data['load_observed']=selected[u]['cleaned'][selected[u]['load']].reindex(full_index).notna()
                    # Persistence remains continuous across month boundaries.
                    for b in cfg['alarm_budgets']:
                        threshold = data['threshold_budget_'+str(b)]
                        ratio = data.smoothed/threshold.where(np.isfinite(threshold))
                        stream, episodes = alarm_stream(ratio, view_policy(cfg,view))
                        scored = data.assign(threshold=threshold,threshold_status=data.get('threshold_status_budget_'+str(b)),ratio=ratio, active=stream.active, notification=stream.notification)
                        metrics, events = evaluate(scored, selected[u]['events'], cfg, start=first)
                        summaries.append(dict(experiment=name, unit=u, view=view, budget=b, **metrics))
                        period_summaries.extend(period_metrics(scored,selected[u]['events'],cfg,first,name,u,view,b,'adaptive'))
                        slug = view.replace(':','_')+'__'+str(b)
                        scored.to_parquet(ud/(slug+'.parquet'))
                        episodes.to_csv(ud/(slug+'_alarms.csv'), index=False, encoding='utf-8-sig')
                        events.to_csv(ud/(slug+'_events.csv'), index=False, encoding='utf-8-sig')
                        if b == cfg['alarm_budget']:
                            timelines[view] = scored
                if train_classifiers:
                    from .risk_dataset import alarm_features
                    timeline_features=alarm_features(timeline_features,timelines['mean::instant'],cfg)
                    timeline_features.to_parquet(ud/'interpretation_features.parquet')
                    write_catalog(timelines, timeline_features, selected[u], cfg, ud)
                frozen_folder=ud/'frozen';frozen_folder.mkdir(exist_ok=True)
                for view,parts in frozen_pieces[u].items():
                    data=pd.concat(parts).sort_index().reindex(full_index)
                    data['eligible']=selected[u]['eligible'].reindex(full_index).fillna(False)
                    data['background_eligible']=background_mask(selected[u],cfg).reindex(full_index).fillna(False)
                    data['load_observed']=selected[u]['cleaned'][selected[u]['load']].reindex(full_index).notna()
                    for budget in cfg['alarm_budgets']:
                        threshold=data['threshold_budget_'+str(budget)]
                        ratio=data.smoothed/threshold.where(np.isfinite(threshold))
                        stream,episodes=alarm_stream(ratio,view_policy(cfg,view))
                        scored=data.assign(threshold=threshold,threshold_status=data.get('threshold_status_budget_'+str(budget)),ratio=ratio,active=stream.active,notification=stream.notification)
                        metrics,_=evaluate(scored,selected[u]['events'],cfg,start=first)
                        frozen_summaries.append(dict(experiment=name,unit=u,view=view,budget=budget,policy='frozen_initial',**metrics))
                        period_summaries.extend(period_metrics(scored,selected[u]['events'],cfg,first,name,u,view,budget,'frozen_initial'))
                        slug=view.replace(':','_')+'__'+str(budget)
                        scored.to_parquet(frozen_folder/(slug+'.parquet'))
                        episodes.to_csv(frozen_folder/(slug+'_alarms.csv'),index=False,encoding='utf-8-sig')
            write_status(experiment=name,unit=u,status='complete',model=str(ud/'model'))
        pd.DataFrame(summaries).to_csv(root/'comparison.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(frozen_summaries).to_csv(root/'comparison_frozen.csv',index=False,encoding='utf-8-sig')
        pd.DataFrame(period_summaries).to_csv(root/'comparison_periods.csv',index=False,encoding='utf-8-sig')
        if report:report.safely('finish',name,spec,progress)
    def guarded_experiment(number,spec):
        name=experiment_name(spec)
        write_status(experiment=name,status='running',reason='')
        try:
            yield from _experiment(number,spec)
        except Exception as exc:
            error=type(exc).__name__+': '+str(exc)
            dest=root/'experiments'/name;dest.mkdir(parents=True,exist_ok=True)
            (dest/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            write_status(experiment=name,status='failed',reason=error)
            progress.say('Ошибка эксперимента '+name+': '+error+'. Остальные эксперименты продолжаются.',status='experiment_failed')
            if report:report.safely('finish',name,spec,progress,available=False)
    # Advance every detector of a family to the same month before updating risk.
    # Generators keep per-experiment state and the existing durable exports.
    from .monthly_risk import MonthlyRisk,family_key,interpretation_options
    risk_options=interpretation_options(interpretation)
    families={};risk_rows=[]
    for number,spec in enumerate(specs,1):families.setdefault(family_key(spec),[]).append((number,spec))
    for members in families.values():
        active=[];all_items=[]
        for number,spec in members:
            generator=guarded_experiment(number,spec)
            initial=next(generator,None)
            if initial is None:continue
            active.append([generator,initial]);all_items.extend(initial['items'])
        if not active:continue
        groups=[all_items] if cfg['risk_policy']['scope']=='group' else [[item] for item in all_items]
        sessions=[MonthlyRisk(cfg,group,contexts,risk_options) for group in groups] if train_classifiers else []
        snapshots={}
        while active:
            cutoff=min(row[1]['next_cutoff'] for row in active)
            batch=[]
            for row in active:
                if row[1]['next_cutoff']!=cutoff:continue
                step=next(row[0],None)
                if step is None:
                    row[1]={**row[1],'next_cutoff':None};continue
                row[1]=step;batch.append(step)
                for item in step['items']:
                    f=step['features'].get(item['unit'])
                    if f is not None:snapshots[(item['experiment'],item['unit'])]=f
            if report:report.safely('select_items',all_items,progress)
            for session in sessions:
                frames={item['unit']:snapshots[(item['experiment'],item['unit'])]
                    for item in session.items if (item['experiment'],item['unit']) in snapshots}
                with progress.stage(f'Риск · {cutoff:%Y-%m} · общий месячный шаг'):
                    risk_status,risk_timeline=session.step(cutoff,cutoff+pd.offsets.MonthBegin(1),frames,progress)
                for item in session.items:
                    risk_rows=[r for r in risk_rows if not (r['experiment']==item['experiment'] and r['unit']==item['unit'])]
                    risk_rows.extend(dict(experiment=item['experiment'],unit=item['unit'],head=head,**status)
                                     for head,status in risk_status.items())
                    if report:report.safely('set_monthly_risk',item,risk_status,risk_timeline.get(item['unit']))
            if train_classifiers:pd.DataFrame(risk_rows).to_csv(root/'risk_status.csv',index=False,encoding='utf-8-sig')
            ready=[]
            from .risk_reporting import readiness_rows
            by_item={}
            for row in risk_rows:by_item.setdefault((row['experiment'],row['unit']),{})[row['head']]=row
            for (experiment,unit),heads in by_item.items():
                table=readiness_rows(heads,cfg)
                if len(table):
                    table.insert(0,'котёл',unit);table.insert(0,'эксперимент',experiment);ready.append(table)
            if ready:pd.concat(ready,ignore_index=True).to_csv(root/'classifier_readiness.csv',index=False,encoding='utf-8-sig')
            for step in batch:
                if report:
                    with progress.stage(f'{step["name"]} · {cutoff:%Y-%m} · график с риском'):
                        report.safely('month',step['name'],step['spec'],step['number'],step['pieces'],step['selected'],progress)
            complete=[row for row in active if row[1]['next_cutoff'] is None]
            for row in complete:
                progress.view=general_view
                if report:report.safely('select_items',row[1]['items'],progress)
                assert next(row[0],None) is None
                active.remove(row)
    pd.DataFrame(statuses).to_csv(root/'status.csv', index=False, encoding='utf-8-sig')
    from .comparison import common_comparison
    progress.view=general_view
    with progress.stage('итоговое сравнение на общих часах'):
        common_comparison(root,contexts,cfg)
    failed=sum(r['status']=='failed' for r in statuses)
    progress.say(('Расчёт завершён с ошибками в '+str(failed)+' строках status.csv. ' if failed else 'Расчёт завершён. ')+
                 'Список готовых моделей: '+str((root/'models.csv').resolve()),status='complete_with_errors' if failed else 'complete')
    return dict(summary=pd.DataFrame(summaries), status=pd.DataFrame(statuses), interpretation=pd.DataFrame(risk_rows))


def period_metrics(timeline,events,cfg,first,experiment,unit,view,budget,policy):
    rows=[];last=timeline.index[-1]+pd.Timedelta(cfg['step'])
    for months in (1,3,6,None):
        end=min(last,first+pd.DateOffset(months=months)) if months else last
        if end<=first:continue
        summary,_=evaluate(timeline,events,cfg,start=first,end=end)
        rows.append(dict(experiment=experiment,unit=unit,view=view,budget=budget,policy=policy,
                         period_months=months if months else 'all',period_start=str(first),period_end=str(end),**summary))
    return rows
