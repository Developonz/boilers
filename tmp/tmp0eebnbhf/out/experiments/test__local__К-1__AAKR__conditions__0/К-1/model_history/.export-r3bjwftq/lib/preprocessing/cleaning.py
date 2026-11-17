"""Causal per-sensor quality flags and explicitly configured masks."""

import numpy as np
import pandas as pd


class SensorCleaner:
    def __init__(self, rules, step="1h"):
        self.rules = rules
        self.step = step

    def transform(self, frame, targets):
        """Suspicion is retained; masking requires an explicit per-sensor policy."""
        rules, step = (self.rules, self.step)
        out, flags, features = (frame.copy(), {}, {})
        per_h = float(pd.Timedelta("1h") / pd.Timedelta(step))
        for c in targets:
            rule = {**rules.get("defaults", {}), **rules.get("sensors", {}).get(c, {})}
            kind = rule.get("kind", "unreviewed")
            if kind not in ("unreviewed", "continuous", "discrete", "rare"):
                raise ValueError(f"Unknown kind for {c}: {kind}")
            x = pd.to_numeric(frame[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
            delta = x.diff()
            same = x.notna() & x.eq(x.shift())
            group = (~same).cumsum()
            age = x.groupby(group).cumcount() / per_h
            window = max(2, int(rule.get("window_hours", 168) * per_h))
            history = delta.shift().rolling(
                window, min_periods=max(2, min(window, int(24 * per_h)))
            )
            scale = (history.quantile(0.75) - history.quantile(0.25)) / 1.349
            spike = delta.sub(history.median()).abs().gt(
                rule.get("spike_factor", 8.0) * scale
            ) & scale.gt(1e-09)
            freeze = x.notna() & age.ge(rule.get("frozen_hours", 24)) & (kind == "continuous")
            invalid = x.isna()
            if "min" in rule:
                invalid |= x.lt(rule["min"])
            if "max" in rule:
                invalid |= x.gt(rule["max"])
            mask = invalid | freeze & bool(rule.get("mask_frozen", False))
            mask |= spike & bool(rule.get("mask_spikes", False)) & (kind == "continuous")
            out[c] = x.mask(mask)
            for key, val in dict(
                missing=x.isna(),
                spike=spike.fillna(False),
                frozen=freeze.fillna(False),
                masked=mask,
            ).items():
                flags[c, key] = val
            features[c + "::held_hours"] = age.where(x.notna())
            features[c + "::changed"] = (x.notna() & x.shift().notna() & ~same).astype(float)
            features[c + "::delta"] = delta
        flag_frame = pd.DataFrame(flags, index=frame.index)
        flag_frame.columns = pd.MultiIndex.from_tuples(
            flag_frame.columns, names=["sensor", "quality"]
        )
        return (out, flag_frame, pd.DataFrame(features, index=frame.index))


def clean(frame, targets, rules, step="1h"):
    return SensorCleaner(rules, step).transform(frame, targets)
