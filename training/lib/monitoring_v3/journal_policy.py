"""Opt-in journal rules for the paired AAKR experiment; ordinary runs are unchanged."""
import numpy as np
import pandas as pd

STATE = 'Ж_Состояние'
ANOMALY = 'Ж_аномалия'


def options(cfg):
    if 'journal_comparison' in cfg and 'detector_policy' in cfg:
        raise ValueError('Use journal_comparison or detector_policy, not both')
    key='journal_comparison' if 'journal_comparison' in cfg else 'detector_policy'
    value = cfg.get(key)
    if value is None:
        return None
    allowed = {'start', 'stop', 'use_journal', 'anomaly_buffer_hours', 'drop_empty_initial',
               'allow_small_samples', 'minimum_history_months'}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError('Invalid '+key+' settings')
    result = dict(start='2025-07-01' if 'journal_comparison' in cfg else None, stop=None, use_journal=False,
                  anomaly_buffer_hours=5., drop_empty_initial=True,
                  allow_small_samples=False, minimum_history_months=1)
    result.update(value)
    for key in ('start', 'stop'):
        if result[key] is not None:
            stamp = pd.Timestamp(result[key])
            if pd.isna(stamp) or stamp.tz is not None:
                raise ValueError('Training policy ' + key + ': use a local ISO date')
    if result['start'] is not None and pd.Timestamp(result['start']) >= pd.Timestamp(cfg['first_test']):
        raise ValueError('Training start must precede first_test')
    if result['stop'] is not None and pd.Timestamp(result['stop']) <= pd.Timestamp(cfg['first_test']):
        raise ValueError('The paired source period contains no test hours')
    for key in ('use_journal', 'drop_empty_initial', 'allow_small_samples'):
        if not isinstance(result[key], bool):
            raise ValueError('Training policy ' + key + ' must be bool')
    hours = result['anomaly_buffer_hours']
    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not np.isfinite(hours) or hours < 0:
        raise ValueError('anomaly_buffer_hours must be finite and nonnegative')
    months=result['minimum_history_months']
    if isinstance(months,bool) or not isinstance(months,int) or months<1:
        raise ValueError('minimum_history_months must be a positive integer')
    return result


def crop_source(raw, cfg):
    policy = options(cfg)
    if policy is None:
        return raw
    times = pd.to_datetime(raw['TimeValue'], errors='raise', format='mixed')
    keep = times.ge(pd.Timestamp(policy['start'])) if policy['start'] is not None else pd.Series(True,index=raw.index)
    if policy['stop'] is not None:
        keep &= times.lt(pd.Timestamp(policy['stop']))
    if not keep.any():
        raise ValueError('No source rows in the paired experiment period')
    return raw.loc[keep]


def anomalies(frame):
    if ANOMALY not in frame:
        raise ValueError('New dataset is missing ' + ANOMALY)
    raw = frame[ANOMALY]
    values = pd.to_numeric(raw, errors='coerce')
    if (raw.notna() & values.isna()).any() or (~values.dropna().isin([0, 1])).any():
        raise ValueError(ANOMALY + ' must contain 0, 1 or missing values')
    return values.eq(1)


def anomaly_window(frame,hours=5.,as_of=None):
    """Inclusive physical-time guard; evaluation can use the complete annotation."""
    marked = anomalies(frame)
    if as_of is not None:marked &= frame.index < pd.Timestamp(as_of)
    anchors = frame.index[marked].as_unit('ns').asi8
    times = frame.index.as_unit('ns').asi8
    buffer = pd.Timedelta(hours=hours).value
    # Inclusive +/- buffer in physical time, including around missing grid hours.
    guarded = (np.searchsorted(anchors, times + buffer, side='right') >
               np.searchsorted(anchors, times - buffer, side='left'))
    return pd.Series(guarded, index=frame.index)


def training_masks(frame, cfg, as_of):
    """Only annotations at timestamps strictly before the current fit can be used."""
    policy = options(cfg)
    if policy is None or not policy['use_journal']:
        return pd.Series(True, index=frame.index), pd.Series(False, index=frame.index)
    if STATE not in frame:
        raise ValueError('New dataset is missing ' + STATE)
    return frame[STATE].eq('Работа'),anomaly_window(frame,policy['anomaly_buffer_hours'],as_of)


def background_mask(context, cfg):
    frame = context['frame']
    background = frame['Состояние'].eq('Работа')
    policy = options(cfg)
    # Live inference has no journal: annotations are only training/evaluation
    # metadata, never required predictor inputs. Source loading validates them.
    if policy is not None and policy['use_journal'] and ANOMALY in frame:
        background &= ~anomaly_window(frame,policy['anomaly_buffer_hours'])
    return background
