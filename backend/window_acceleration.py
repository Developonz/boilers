"""Skip discarded quality reports only for an exactly recognised inference path."""
import ast
import hashlib
import inspect
import os
import textwrap

import numpy as np
import pandas as pd


_FEATURES = {
    '0d148051855e9de29f3025cf92c2cdd0df561dc7a1f6337bc8707e016d4bc56d',
    '8bf7af6e3ab8e1a8e04bd1158c4e0e0618e81db51ed0089bf3a56fb3f21367a2',
}
_CLEANER = 'f78bba73bb8a775d54961e308f52dc29d2f04b8cc361119d229e7f34bba56d6f'


def digest(function):
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    return hashlib.sha256(ast.dump(tree.body[0], include_attributes=False).encode()).hexdigest()


def cleaned_inputs(frame, targets, rules, step='1h'):
    """Same cleaned values; callers have been verified to discard flags/features."""
    output = frame.copy()
    per_h = float(pd.Timedelta('1h') / pd.Timedelta(step))
    for column in targets:
        rule = {**rules.get('defaults', {}), **rules.get('sensors', {}).get(column, {})}
        kind = rule.get('kind', 'unreviewed')
        if kind not in ('unreviewed', 'continuous', 'discrete', 'rare'):
            raise ValueError(f'Unknown kind for {column}: {kind}')
        x = pd.to_numeric(frame[column], errors='coerce').replace([np.inf, -np.inf], np.nan)
        invalid = x.isna()
        if 'min' in rule:
            invalid |= x.lt(rule['min'])
        if 'max' in rule:
            invalid |= x.gt(rule['max'])
        if kind == 'continuous' and rule.get('mask_frozen', False):
            same = x.notna() & x.eq(x.shift())
            age = x.groupby((~same).cumsum()).cumcount() / per_h
            invalid |= x.notna() & age.ge(rule.get('frozen_hours', 24))
        output[column] = x.mask(invalid)
    return output, None, None


def install_window_acceleration(runtime):
    if os.getenv('MODEL_ACCELERATION', '1').lower() in ('0', 'false', 'off'):
        return False
    features = getattr(runtime, 'features', None)
    if features is None:
        window = getattr(runtime.predict, '__globals__', {}).get('WindowModel')
        features = getattr(window, 'features', None)
    try:
        function = getattr(features, '__func__', features)
        if function is None or digest(function) not in _FEATURES:
            return False
        namespace = function.__globals__
        original = namespace['clean']
        if getattr(original, '_dashboard_fast', False):
            return True
        cleaner = original.__globals__.get('SensorCleaner')
        if cleaner is None or digest(cleaner.transform) != _CLEANER:
            return False
        def clean(frame, targets, rules, step='1h'):
            # A spike mask needs rolling statistics; preserve the original path.
            if any({**rules.get('defaults', {}), **rules.get('sensors', {}).get(c, {})}.get('mask_spikes', False) for c in targets):
                return original(frame, targets, rules, step)
            return cleaned_inputs(frame, targets, rules, step)
        clean._dashboard_fast = True
        namespace['clean'] = clean
        return True
    except (OSError, TypeError, SyntaxError, KeyError):
        return False
