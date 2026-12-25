"""Skip model inference for authoritative repair/reserve snapshots; retain raw charts."""

from types import SimpleNamespace

import pandas as pd

from shared.telemetry.access import read_json


def assessment_paused(state):
    # Working/restricted/test states must still use telemetry and their models.
    # Missing or stale repair snapshots do not provide a basis for skipping.
    return state.get("operatingStateSource") == "repairs" and state.get("operatingState") in {
        "repair", "planned_no_penalty", "cold_reserve",
    }


def paused_evaluation(service, at, reason):
    """Construct the usual UI data contract without loading or invoking weights."""
    from shared.storage.keys import digest

    from .artifacts import find_model_dir
    from .types import M_STOP, DataUnavailable, Evaluation, LoadedModel, SensorEval

    at, (frame, numeric, text) = service.paused_data(at)
    cfg, roles, bools, columns = {}, {}, [], []
    folder = service.model_root
    try:
        folder = find_model_dir(folder)
        cfg = dict(read_json(folder / "config.json"))
        if (folder / "sensors.csv").exists():
            sensors = pd.read_csv(folder / "sensors.csv", encoding="utf-8-sig")
            roles = dict(zip(sensors["датчик"], sensors["роль"]))
        if (folder / "scaler.json").exists():
            scaler = read_json(folder / "scaler.json")
            columns, bools = list(scaler.get("num", [])), list(scaler.get("bools", []))
    except (OSError, ValueError, KeyError, DataUnavailable):
        # Repairs are valid even before an initial detector has been published.
        cfg, roles, columns, bools = {}, {}, [], []
    display = {canonical: raw for raw, canonical in cfg.get("input_aliases", {}).items()}
    rename = lambda name: display.get(name, name)
    roles = {rename(name): role for name, role in roles.items()}
    columns = [rename(name) for name in columns]
    bools = [(rename(name), value) for name, value in bools]
    cfg["run_col"] = rename(cfg.get("run_col", "__unknown_load__"))
    if columns or roles:
        keep = set(columns or roles) | {cfg["run_col"]}
        numeric = [c for c in numeric if c in keep]
        text = [c for c in text if c in roles or c in dict(bools)]
    views = cfg.get("views") or []
    view = next((v for v in views if isinstance(v, dict) and v.get("name") == service.view_name), {})
    lm = LoadedModel(folder=folder, model=None, module=SimpleNamespace(), cfg=cfg,
                     view=view, roles=roles, q={}, bools=bools, scaler_num=columns)
    lm.inference_paused = True
    lm.artifact_key = digest(["paused-observations-v1", str(folder), cfg, roles])
    numeric = [c for c in numeric if c not in lm.state_columns]
    text = list(dict.fromkeys([*text, *[c for c in frame if c in lm.state_columns]]))
    history = frame.loc[at - pd.Timedelta(hours=max(168, service.window_h) - 1):at]
    window = history.loc[at - pd.Timedelta(hours=service.window_h - 1):at, numeric + text]
    missing = pd.Series(float("nan"), index=history.index)
    sensors = {
        c: SensorEval(c, "checked" if roles.get(c) == "проверяется" else "none", reason=reason)
        for c in numeric
    }
    service.last_performance = dict(inference_skipped=True, skip_reason=reason, score_seconds=0)
    from ml_service.regression.kos import method
    return Evaluation(health_method=method(service), at=at, lm=lm, hist=history, window=window, numeric=numeric, text=text,
                      mode=pd.Series(M_STOP, index=history.index), ratio=missing, alarm=missing.eq(1),
                      health=missing.copy(), errors=None, errors_smooth=None, expected=None,
                      episodes=[], sensors=sensors, frozen_hours={}, missing=[], mode_now=M_STOP,
                      ratio_now=None, alarm_now=False, health_now=None, not_scored_reason=reason,
                      alarm_sensors=[])
