"""Portable inference. Its public Result interface also serves the existing dashboard."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ..alarms.prediction import score_context, scoring_context
from ..alarms.scoring import alarm_stream, view_policy
from ..alarms.thresholds import split_view
from ..artifacts.serialization import load_artifact
from ..decorators import numerical_job
from ..preprocessing.load import load_from_components
from ..preprocessing.regimes import regimes
from ..preprocessing.unit import prepare_unit


class Model:
    def __init__(self, folder):
        self.folder = Path(folder)
        package = load_artifact(self.folder / "state.joblib")
        self.__dict__.update(package)
        self.cfg = json.loads((self.folder / "config.json").read_text(encoding="utf-8"))
        self.cols = list(self.state["scale"].index)
        self.q = {v["name"]: self.state["scale"].to_numpy() for v in self.cfg["views"]}

    def needed(self):
        return list(self.roles)

    def normalize_input(self, frame, roles=None):
        from ..preprocessing.grid import normalize_grid

        inverse = {v: k for k, v in self.cfg.get("input_aliases", {}).items()}
        numeric = (
            [inverse.get(c, c) for c, r in self.roles.items() if r != "state"]
            if roles is None
            else [r["original"] for r in roles if r["role"] in ("load", "condition", "target")]
        )
        states = (
            [inverse.get(c, c) for c, r in self.roles.items() if r == "state"]
            if roles is None
            else [r["original"] for r in roles if r["role"] == "state"]
        )
        return normalize_grid(frame, self.config["step"], numeric, states)[0]

    def operating_mode(self, frame):
        raw = frame.rename(columns=self.cfg.get("input_aliases", {}))
        raw = load_from_components(raw, getattr(self, "load_definition", None))
        from ..preprocessing.cleaning import clean
        from ..preprocessing.evidence import evidence_features

        numeric = [c for c, r in self.roles.items() if r in ("condition", "load")]
        raw = raw.reindex(columns=list(dict.fromkeys(list(raw) + list(self.roles))))
        cleaned, _, _ = clean(raw, numeric, self.rules, self.config["step"])
        evidence = evidence_features(cleaned, self.regime_spec) if self.regime_spec else None
        return regimes(cleaned[self.cfg["run_col"]], self.threshold, self.config, evidence)["mode"]

    @numerical_job
    def score(self, frame, prepared=False, period_start=None):
        raw = frame.rename(columns=self.cfg.get("input_aliases", {})).copy()
        raw = load_from_components(raw, getattr(self, "load_definition", None))
        if not isinstance(raw.index, pd.DatetimeIndex):
            raw.index = pd.to_datetime(raw.index)
        if raw.index.has_duplicates or not raw.index.is_monotonic_increasing:
            raise ValueError("Inference requires unique, increasing timestamps")
        raw = raw.asfreq(self.config["step"])
        missing = [c for c in self.roles if c not in raw]
        if missing:
            raw = pd.concat([raw, pd.DataFrame(np.nan, index=raw.index, columns=missing)], axis=1)
        raw["Состояние"] = "Нет данных"
        hashes = pd.util.hash_pandas_object(raw, index=True).to_numpy()
        cache = getattr(self, "_prepared_cache", None)
        if (
            cache is not None
            and len(hashes) <= len(cache[0])
            and np.array_equal(hashes, cache[0][: len(hashes)])
        ):
            context = cache[1]
        else:
            context = prepare_unit(
                raw,
                self.roles,
                self.unit,
                self.config,
                self.rules,
                threshold=self.threshold,
                regime_spec=self.regime_spec,
                build_events=False,
            )
            self._prepared_cache = (hashes, context)
        start = pd.Timestamp(period_start) if period_start is not None else raw.index[0]
        context = scoring_context(
            context,
            self.spec,
            self.config,
            start,
            raw.index[-1] + pd.Timedelta(self.config["step"]),
        )
        raw = context["frame"]
        interpreter = self.folder / "interpreter.joblib"
        risk_heads = sorted(self.folder.glob("risk_*h.joblib"))
        need_features = interpreter.exists() or bool(risk_heads)
        views, matrices, errors, features, med, spread = score_context(
            self.state,
            context,
            self.spec,
            self.config,
            return_expected=True,
            with_features=need_features,
        )
        hourly, shares, episodes = ({}, {}, [])
        share_cache = {}
        for name, data in views.items():
            stream, eps = alarm_stream(data.ratio, view_policy(self.config, name))
            hourly[name, "ошибка"] = data.score
            hourly[name, "сглаженная"] = data.smoothed
            hourly[name, "порог"] = data.threshold
            hourly[name, "отношение"] = data.ratio
            hourly[name, "выше порога"] = data.ratio.gt(1)
            hourly[name, "тревога"] = stream.active
            hourly[name, "уведомление"] = stream.notification
            hourly[name, "покрытие"] = data.coverage
            for column in data:
                if column.startswith("aakr_"):
                    hourly[name, column] = data[column]
            _, base_view = split_view(name)
            if base_view not in share_cache:
                a = matrices[name]
                share_cache[base_view] = a.div(a.sum(axis=1).replace(0, np.nan), axis=0) * 100
            shares[name] = share_cache[base_view]
            for e in eps.itertuples():
                episodes.append(
                    {
                        "вид": name,
                        "начало": e.confirmed,
                        "конец": e.end,
                        "часов": float((e.end - e.confirmed) / pd.Timedelta("1h")),
                        "пик": e.peak,
                        "главные датчики": "",
                        "первое превышение": e.start,
                    }
                )
        from ..preprocessing.datasets import dataset

        f, y = dataset(
            context,
            self.spec["variant"],
            self.spec["horizon"],
            self.config,
            method=self.spec["method"],
        )
        monitor = self.state.get("condition_monitor")
        if monitor is not None and monitor.heads:
            from ..preprocessing.condition_inputs import target_values

            y = pd.concat(
                [y] + [target_values(context, [s], h.horizon) for s, h in monitor.heads.items()],
                axis=1,
            )
        if need_features:
            from ..risk.residual_dataset import alarm_features

            primary, _ = alarm_stream(views["mean::instant"].ratio, self.config)
            features = alarm_features(features, primary, self.config).drop(
                columns=["episode_group"], errors="ignore"
            )
        expected = (
            pd.concat({"ожидание": med, "разброс": spread, "факт": y}, axis=1)
            .swaplevel(0, 1, axis=1)
            .sort_index(axis=1)
        )
        interpretation = pd.DataFrame(dict(label="unknown", confidence=np.nan), index=raw.index)
        if interpreter.exists():
            from ..risk.residual_features import predict_head

            package = load_artifact(interpreter)
            interpretation = predict_head(package, features)
            if package.get("available_at"):
                interpretation.loc[
                    interpretation.index < pd.Timestamp(package["available_at"]),
                    ["label", "confidence"],
                ] = ["unknown", np.nan]
        for risk_head in risk_heads:
            hours = risk_head.stem[len("risk_") : -1]
            if risk_head.exists():
                from ..risk.residual_features import predict_head

                package = load_artifact(risk_head)
                from ..risk.residual_training import probabilities as head_probabilities

                probability, classes = head_probabilities(
                    package, features, require_calibration=True
                )
                raw_score, raw_classes = head_probabilities(
                    dict(package, calibrator=None), features
                )
                interpretation[f"risk_{hours}h"] = (
                    probability[:, classes.index("1.0")] if "1.0" in classes else np.nan
                )
                interpretation[f"risk_{hours}h_score"] = (
                    raw_score[:, raw_classes.index("1.0")] if "1.0" in raw_classes else np.nan
                )
                interpretation[f"risk_{hours}h_status"] = package.get("report", {}).get(
                    "probability_status", "unknown"
                )
                usable = context["eligible"] & features.features_valid.fillna(False)
                if package.get("risk_policy", self.config["risk_policy"])["samples"] == "episodes":
                    usable &= features.episode_active.eq(1)
                interpretation.loc[~usable, [f"risk_{hours}h", f"risk_{hours}h_score"]] = np.nan
                if package.get("available_at"):
                    interpretation.loc[
                        interpretation.index < pd.Timestamp(package["available_at"]),
                        f"risk_{hours}h",
                    ] = np.nan
                    interpretation.loc[
                        interpretation.index < pd.Timestamp(package["available_at"]),
                        f"risk_{hours}h_score",
                    ] = np.nan
        interpretation.loc[~context["eligible"], "label"] = "unknown"
        unusable = ~context["eligible"]
        if need_features:
            unusable = unusable | ~features.features_valid.fillna(False)
        interpretation.loc[unusable, "confidence"] = np.nan
        interpretation.loc[unusable, "label"] = "unknown"
        return SimpleNamespace(
            hourly=pd.DataFrame(hourly, index=raw.index),
            mode=context["regime"]["mode"],
            sensor_errors=matrices,
            contrib_share=shares,
            expected=expected,
            alarms=pd.DataFrame(
                episodes,
                columns=[
                    "вид",
                    "начало",
                    "конец",
                    "часов",
                    "пик",
                    "главные датчики",
                    "первое превышение",
                ],
            ),
            missing=missing,
            interpretation=interpretation,
            quality=context["quality"],
            state_checks=monitor.states.evaluate(context)
            if monitor is not None and monitor.states is not None
            else pd.DataFrame(),
        )
