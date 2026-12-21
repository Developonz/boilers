"""One unit preparation contract for training, saved-model checks and inference."""

from copy import deepcopy

import pandas as pd

from ..events.registry import build_registry as registry
from .cleaning import SensorCleaner
from .contracts import PreparedUnit, validate_prepared_unit
from .evidence import evidence_features, fit_evidence, reference_end
from .features import ConditionFeatureBuilder
from .regimes import OperatingRegimeDetector, run_threshold


class UnitPreprocessor:
    def __init__(self, config, rules):
        self.config = config
        self.rules = rules
        self.cleaner = SensorCleaner(rules, config["step"])
        self.regimes = OperatingRegimeDetector(config)
        self.features = ConditionFeatureBuilder(config["step"])

    def prepare(
        self, frame, roles, unit, threshold=None, regime_spec=None, build_events=True
    ) -> PreparedUnit:
        cfg, rules = (self.config, self.rules)
        if any(
            (
                str(c).strip().casefold() in ("состояние", "_тип") and r != "exclude"
                for c, r in roles.items()
            )
        ):
            raise ValueError("Repair metadata cannot be model inputs or targets")
        loads = [c for c, r in roles.items() if r == "load"]
        if len(loads) != 1:
            raise ValueError(f"{unit}: exactly one load channel required")
        load = loads[0]
        if threshold is None:
            threshold = cfg["run_thresholds"].get(unit)
        source = "manual" if threshold is not None else "initial_past"
        if threshold is None:
            threshold = run_threshold(
                frame[load],
                frame.get("Состояние"),
                reference_end(frame, cfg, load),
                cfg["threshold_fraction"],
            )
        regime_spec = (
            regime_spec if regime_spec is not None else fit_evidence(frame, roles, unit, cfg)
        )
        targets = [c for c, r in roles.items() if r == "target"]
        checked = targets + [c for c, r in roles.items() if r in ("load", "condition")]
        cleaned, all_flags, changes = self.cleaner.transform(frame, checked)
        flags = all_flags.loc[:, all_flags.columns.get_level_values("sensor").isin(targets)]
        evidence = evidence_features(cleaned, regime_spec)
        mode = self.regimes.transform(cleaned[load], threshold, evidence)
        features = self.features.transform(cleaned, roles, mode, unit)
        from ..events.registry import empty_registry

        events = registry(frame, mode, cfg, unit) if build_events else empty_registry()
        tests = frame.get("_Тип", pd.Series("", index=frame.index)).isin(["ИСП", "ЗРР"])
        eligible = mode.eligible & ~tests
        input_columns = [c for c, r in roles.items() if r in ("load", "condition", "state")]
        input_coverage = cleaned[input_columns].notna().mean(axis=1)
        prepared = dict(
            frame=frame,
            cleaned=cleaned,
            roles=roles,
            unit=unit,
            targets=targets,
            preparation_rules=deepcopy(rules),
            preparation_config={
                k: deepcopy(cfg[k])
                for k in ("step", "startup_hours", "load_hold_hours", "regime_policy")
            },
            threshold=float(threshold),
            threshold_source=source,
            load=load,
            regime=mode,
            features=features,
            quality=flags,
            input_quality=all_flags,
            changes=changes,
            events=events,
            eligible=eligible,
            regime_spec=regime_spec,
            regime_policy=cfg["regime_policy"],
            input_coverage=input_coverage,
            preparation_reference_end=pd.Timestamp(regime_spec["reference_end"]),
        )

        return validate_prepared_unit(prepared)


def prepare_unit(
    frame, roles, unit, cfg, rules, threshold=None, regime_spec=None, build_events=True
):
    return UnitPreprocessor(cfg, rules).prepare(
        frame, roles, unit, threshold, regime_spec, build_events
    )
