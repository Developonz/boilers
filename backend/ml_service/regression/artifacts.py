"""Load deployed model packages and normalize their inference interface."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from shared.model_packages.runtime import without_bytecode_writes
from shared.model_packages.scheduled import scheduled_versions
from shared.telemetry.access import read_json

from .acceleration import install_acceleration
from .scoring_policy import install_scoring_policy, mask_spikes_enabled
from .types import (
    M_PRESTOP,
    M_RUN,
    M_START,
    M_STOP,
    DataUnavailable,
    LoadedModel,
)


def find_model_dir(root: Path) -> Path:
    """Папка модели: сама MODEL_DIR (если в ней config.json) или вложенная папка с config.json
    (при нескольких — analogs_plus, иначе первая по имени)."""
    if (root / "config.json").exists():
        return root
    found = sorted(p.parent for p in root.glob("*/config.json"))
    if not found:
        raise DataUnavailable(
            f"Модель не найдена: положите папку модели из deploy/К-2_hourly/ (с config.json и model.py) в {root}"
        )
    preferred = [p for p in found if p.name == "analogs_plus"]
    return (preferred or found)[0]


def model_available(config, at, *, require_boundary=False):
    available = config.get("available_at")
    trained_until = config.get("trained_until")
    return (
        (not require_boundary or bool(available or trained_until))
        and (not available or at >= pd.Timestamp(available))
        and (not trained_until or at > pd.Timestamp(trained_until))
    )


def regressor_candidates(root):
    candidates = [(active, folder, read_json(folder / "config.json"))
                  for active, folder in reversed(scheduled_versions(root, "regressor"))]
    try:
        original = find_model_dir(root)
    except DataUnavailable:
        if not candidates:
            raise
    else:
        candidates.append((None, original, read_json(original / "config.json")))
    return candidates


def deployed_regressor(candidates, at):
    return next((path for active, path, config in candidates
                 if (active is None or active <= at)
                 and model_available(config, at, require_boundary=True)), None)


def regressor_history_root(root, months_dir, base_dir):
    if months_dir:
        return base_dir / months_dir
    try:
        original = find_model_dir(root)
    except DataUnavailable:
        original = root
    return original.parent if original.name == "final" else original.parent / (original.name + "_history")


def load_model(root: Path, view_name: str, model_unit: str = "") -> LoadedModel:
    try:
        from shared.model_packages.identity import artifact_identity

        before = artifact_identity(find_model_dir(root))
        loaded = _load_model(root, view_name, model_unit)
        loaded.artifact_key = artifact_identity(loaded.folder)
        if before != loaded.artifact_key:
            raise DataUnavailable("Пакет модели обновился во время загрузки; повторите запрос.")
        return loaded
    except DataUnavailable:
        raise
    except Exception as exc:
        raise DataUnavailable(f"Не удалось загрузить модель из {root}: {exc}") from exc


def _load_model(root: Path, view_name: str, model_unit: str = "") -> LoadedModel:
    folder = find_model_dir(root)
    if not (folder / "model.py").exists():
        raise DataUnavailable(f"В папке модели {folder} нет model.py (её создаёт k2_deploy.py)")
    spec = importlib.util.spec_from_file_location(
        "k2_model_" + re.sub(r"\W", "_", folder.name), folder / "model.py"
    )
    module = importlib.util.module_from_spec(spec)
    with without_bytecode_writes():
        spec.loader.exec_module(module)
        model = module.load(str(folder))
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    install_acceleration(model, module)
    install_scoring_policy(model, module)
    cfg["dashboard_mask_spikes"] = mask_spikes_enabled()
    if str(cfg.get("version", "")).startswith("02-v4"):
        return load_v4_model(folder, model, cfg, view_name, model_unit)
    views = cfg.get("views") or []
    if not views:
        raise DataUnavailable(f"В {folder / 'config.json'} нет видов (views)")
    view = next((v for v in views if v.get("name") == view_name), None)
    if view is None:
        raise DataUnavailable(f"Нет вида «{view_name}». Доступны: {[v['name'] for v in views]}")
    roles: Dict[str, str] = {}
    q: Dict[str, float] = {}
    sens_file = folder / "sensors.csv"
    if sens_file.exists():
        sens = pd.read_csv(sens_file, encoding="utf-8-sig")
        roles = dict(zip(sens["датчик"], sens.get("роль", pd.Series("проверяется", index=sens.index))))
        qcol = f"обычная ошибка: {view['name']}"
        if qcol in sens:
            q = dict(zip(sens["датчик"], pd.to_numeric(sens[qcol], errors="coerce")))
    bools: List[Tuple[str, str]] = []
    scaler_num: List[str] = []
    scaler_file = folder / "scaler.json"
    if scaler_file.exists():
        scaler = json.loads(scaler_file.read_text(encoding="utf-8"))
        bools = [(str(c), str(m)) for c, m in scaler.get("bools", [])]
        scaler_num = list(scaler.get("num", []))
    # Keep the exported core in canonical names; expose raw boiler names to the UI.
    if cfg.get("input_aliases"):
        display = {common: raw for raw, common in cfg["input_aliases"].items()}
        rename = lambda c: display.get(c, c)
        model = LegacyAdapter(model, module, display)
        cfg["run_col"] = rename(cfg["run_col"])
        cfg["blank_cols"] = [rename(c) for c in cfg.get("blank_cols", [])]
        if cfg.get("cond_spec"):
            cfg["cond_spec"]["mills"] = {rename(c): v for c, v in cfg["cond_spec"].get("mills", {}).items()}
        roles = {rename(c): v for c, v in roles.items()}
        q = {rename(c): v for c, v in q.items()}
        scaler_num = [rename(c) for c in scaler_num]
        bools = [(rename(c), v) for c, v in bools]
    return LoadedModel(
        folder=folder,
        model=model,
        module=module,
        cfg=cfg,
        view=view,
        roles=roles,
        q=q,
        bools=bools,
        scaler_num=scaler_num,
    )


class LegacyAdapter:
    """Use the export unchanged; translate only result labels back to raw sensor names."""

    def __init__(self, core, module, display):
        self.core, self.module, self.display = core, module, display
        self._input_capture = None
        enabled = os.getenv("MODEL_ACCELERATION", "1").strip().lower() not in {"0", "false", "off"}
        if (
            enabled
            and core.cfg.get("causal_cleaning")
            and core.cfg.get("input") != "residuals"
            and callable(getattr(core, "_inputs", None))
        ):
            self._input_capture = ContextVar("legacy_prepared_inputs", default=None)
            original = core._inputs

            def observed_inputs(frame, rows, ok):
                result = original(frame, rows, ok)
                collector = self._input_capture.get()
                if collector is not None:
                    collector.update(index=frame.index, missing=result[1])
                return result

            core._inputs = observed_inputs

    def score(self, raw):
        captured = {}
        token = self._input_capture.set(captured) if self._input_capture else None
        try:
            result = self.core.score(raw)
        finally:
            if self._input_capture:
                self._input_capture.reset(token)
        # Report invalid sensor inputs as unscored, not as zero deviation.
        # _inputs is the export's own preparation, including its causal filters.
        if (
            self.core.cfg.get("causal_cleaning")
            and self.core.cfg.get("input") != "residuals"
            and callable(getattr(self.core, "_inputs", None))
        ):
            if captured:
                index, missing = captured["index"], captured["missing"]
            else:
                canonical = self.module.prepare(raw.rename(columns=self.core.cfg.get("input_aliases", {})))
                ok = result.mode.isin([M_RUN, M_PRESTOP]).to_numpy()
                _, missing = self.core._inputs(canonical, ok, ok)
                index = canonical.index
            valid = pd.DataFrame(~missing, index=index, columns=self.core.scaler.num)
            result.sensor_errors = {
                v: frame.where(valid.reindex(index=frame.index, columns=frame.columns))
                for v, frame in result.sensor_errors.items()
            }
        rename = lambda c: self.display.get(c, c)
        result.sensor_errors = {v: frame.rename(columns=rename) for v, frame in result.sensor_errors.items()}
        result.contrib_share = {v: frame.rename(columns=rename) for v, frame in result.contrib_share.items()}
        if result.expected is not None:
            result.expected = result.expected.rename(columns=rename, level=0)
        checks = getattr(result, "state_checks", None)
        if (
            isinstance(checks, pd.DataFrame)
            and not checks.empty
            and {"state_sensor", "current_sensor"}.issubset(checks.columns)
        ):
            result.state_checks = checks.assign(
                state_sensor=checks["state_sensor"].map(rename),
                current_sensor=checks["current_sensor"].map(rename),
            )
        result.missing = [rename(c) for c in result.missing]
        return result


def causal_mode(series, threshold, startup, prestop=0, min_stop=0, ffill=0):
    """V4 mode display uses only values available at each timestamp."""
    running = series.notna() & series.gt(threshold)
    groups = running.ne(running.shift()).cumsum()
    times = series.index.to_series()
    age = times - times.groupby(groups).transform("first")
    return pd.Series(
        np.where(~running, M_STOP, np.where(age < pd.Timedelta(hours=startup), M_START, M_RUN)),
        index=series.index,
    )


class V4Adapter:
    """Translate v4 results to the dashboard API without independent cleanup."""

    def __init__(self, core, unit, display):
        self.core, self.unit, self.display = core, unit, display
        self.module = sys.modules[core.__class__.__module__]

    def score(self, raw):
        views, signed = self.core.score_raw(raw, self.unit)
        rename = {
            c: self.core.schemas[self.unit]["names"].get(self.module.canonical_name(c, self.unit), c)
            for c in raw.columns
        }
        canonical = raw.rename(columns=rename)
        display = lambda key: self.display.get(key, key)
        actual = canonical.reindex(columns=self.core.targets).apply(pd.to_numeric, errors="coerce")
        expected = actual - signed * self.core.q
        norm = pd.DataFrame(1.0, index=actual.index, columns=actual.columns).where(expected.notna())
        fields = {}
        for key in self.core.targets:
            for label, source in [("факт", actual), ("ожидание", expected), ("разброс", norm)]:
                fields[(display(key), label)] = source[key]
        expected_table = pd.DataFrame(fields)
        hourly, errors, shares, episodes = {}, {}, {}, []
        for view, frame in views.items():
            stream = self.module.alarm_stream(frame.ratio, self.core.config)
            hourly[(view, "отношение")] = frame.ratio
            hourly[(view, "тревога")] = stream.active
            values = signed.copy()
            slow_h = self.core.config["views"][view]["slow_h"]
            if slow_h:
                values = values.apply(lambda col: self.module.contiguous_transform(col, slow_h))
            values = values.abs().rename(columns=display)
            errors[view] = values
            shares[view] = values.div(values.sum(axis=1).replace(0, np.nan), axis=0) * 100
            for ep in self.module.alarm_episodes(stream).itertuples():
                episodes.append((view, ep.start, ep.end, ep.hours, ep.peak))
        load = canonical[self.core.load]
        threshold = self.core.run_thresholds.get(self.unit, self.core.default_run_threshold)
        mode = causal_mode(load, threshold, self.core.config["startup_h"])
        missing = [display(k) for k in self.core.roles if k not in canonical]
        return SimpleNamespace(
            hourly=pd.DataFrame(hourly),
            mode=mode,
            sensor_errors=errors,
            expected=expected_table,
            contrib_share=shares,
            alarms=pd.DataFrame(episodes, columns=["вид", "начало", "конец", "часов", "пик"]),
            missing=missing,
        )


def load_v4_model(folder, core, config, view_name, model_unit=""):
    unit = model_unit or os.environ.get("MODEL_UNIT", "").strip()
    if not unit and len(core.schemas) == 1:
        unit = next(iter(core.schemas))
    if unit not in core.schemas:
        raise DataUnavailable(
            "Для модели v4 задайте MODEL_UNIT в backend/.env, например К-7. "
            f"Схемы модели: {list(core.schemas)}"
        )
    if core.config["data_kind"] != "hourly":
        raise DataUnavailable(
            "Этот дашборд читает часовую сетку. Для instant используйте API модели v4 напрямую."
        )
    display = core.schemas[unit].get("display", {})
    views = [
        dict(name=name, top=spec["top"], slow_h=spec["slow_h"], thr=core.thresholds[name]["threshold"])
        for name, spec in core.config["views"].items()
    ]
    view = next((v for v in views if v["name"] == view_name), None)
    if view is None:
        raise DataUnavailable(f"Нет вида «{view_name}». Доступны: {[v['name'] for v in views]}")
    cfg = dict(
        config,
        views=views,
        core=core.method,
        title=f"{core.method}, {unit}, v4",
        run_col=display.get(core.load, core.load),
        run_thr=core.run_thresholds.get(unit, core.default_run_threshold),
        startup_steps=core.config["startup_h"],
        smooth_steps=core.config["smooth_h"],
        persist_steps=core.config["persist_h"],
        prestop_steps=0,
        min_stop_steps=0,
        ffill_steps=0,
        version="02-v4",
        unit=unit,
    )
    role_labels = {"target": "проверяется", "state": "состояние механизма"}
    roles = {display.get(k, k): role_labels.get(role, "условие") for k, role in core.roles.items()}
    q = {display.get(k, k): float(core.q[i]) for i, k in enumerate(core.targets)}
    for channel in core.encoder.categories:
        roles[display.get(channel, channel)] = "состояние механизма"
    numeric = [display.get(k, k) for k, role in core.roles.items() if role != "state"]
    return LoadedModel(
        folder=folder,
        model=V4Adapter(core, unit, display),
        module=SimpleNamespace(detect_mode=causal_mode),
        cfg=cfg,
        view=view,
        roles=roles,
        q=q,
        bools=[],
        scaler_num=numeric,
    )
