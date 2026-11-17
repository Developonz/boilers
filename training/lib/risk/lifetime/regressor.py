"""Read causal detector results from any model registered in ModelFactory."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ...alarms.scoring import alarm_stream, view_policy
from ...artifacts.serialization import load_artifact


def uses_regressor(options):
    return options["trigger"] == "regressor" or "sensors_regressor" in options["feature_sets"]


def source_spec(options):
    return dict(
        method=options["regressor_method"],
        variant=options["regressor_variant"],
        scenario=options["regressor_scenario"],
        horizon=float(options["regressor_horizon"]),
        view=options["regressor_view"],
    )


def source_id(options):
    if not uses_regressor(options):
        return "raw"
    identity = {
        **source_spec(options),
        "root": str(Path(options["regressor_root"]).resolve()),
        "experiments": {
            u: str(Path(p).resolve()) for u, p in options["regressor_experiments"].items()
        },
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    method = "".join(c if c.isalnum() or c in "-+_" else "_" for c in options["regressor_method"])
    return method + "_" + digest


def validate_source(actual, expected_source=None, required=False):
    if required and not isinstance(actual, dict):
        raise ValueError(
            "Нет описания источника отклонений; используйте load_regressor или передайте regressor_source"
        )
    if expected_source and actual is not None:
        if not isinstance(actual, dict) or any(
            actual.get(k) != v
            for k, v in expected_source.items()
            if k not in {"directory", "selection_id"}
        ):
            raise ValueError(
                "Источник отклонений не совпадает с обучением: "
                + str(actual)
                + "; ожидался "
                + str(expected_source)
            )


def validate_scores(scores, expected_source=None, require_source=False):
    if not isinstance(scores.index, pd.DatetimeIndex) or not scores.index.is_unique:
        raise ValueError("Регрессор: нужен уникальный DatetimeIndex")
    required = {"ratio", "alarm", "model_cutoff"}
    if not required.issubset(scores):
        raise ValueError("Регрессор: отсутствуют " + str(sorted(required - set(scores))))
    cutoff = pd.to_datetime(scores.model_cutoff, errors="coerce")
    valid = scores.ratio.notna()
    if (valid & (cutoff.isna() | cutoff.gt(scores.index.to_series()))).any():
        raise ValueError("Регрессор: оценки без даты доступности или из будущей версии модели")
    actual = scores.attrs.get("regressor_source")
    validate_source(actual, expected_source, require_source)
    return scores.sort_index()


def _row_horizon(row):
    if row.get("variant") != "forecast":
        return 0.0
    value = row.get("horizon")
    if pd.isna(value):
        # New columns leave legacy registry rows empty; their original names
        # still identify the horizon after appending newer model versions.
        name = str(row.get("experiment", "")).split("__spread-", 1)[0]
        value = name.rsplit("__", 1)[-1]
    try:
        return float(value)
    except (ValueError, TypeError):
        return np.nan


def _explicit_spec(dest, unit, registry):
    rows = (
        registry.loc[registry.experiment.eq(dest.name) & registry.unit.eq(unit)]
        if {"experiment", "unit"}.issubset(registry)
        else pd.DataFrame()
    )
    if len(rows) == 1:
        row = rows.iloc[0].to_dict()
        return dict(
            method=row["method"],
            variant=row["variant"],
            scenario=row["scenario"],
            horizon=_row_horizon(row),
        )
    state = dest / unit / "model" / "state.joblib"
    if state.exists():
        spec = load_artifact(state)["spec"]
        if unit not in spec["recipients"]:
            raise ValueError("Котёл не является получателем выбранного эксперимента: " + unit)
        return {k: spec[k] for k in ("method", "variant", "scenario", "horizon")}
    description = dest / "experiment.json"
    if description.exists():
        spec = json.loads(description.read_text(encoding="utf-8"))
        if unit not in spec["recipients"]:
            raise ValueError("Котёл не является получателем выбранного эксперимента: " + unit)
        return {k: spec[k] for k in ("method", "variant", "scenario", "horizon")}
    parts = dest.name.rsplit("__", 5)
    if len(parts) != 6:
        raise ValueError("Нельзя установить тип выбранного эксперимента: " + str(dest))
    return dict(method=parts[3], variant=parts[4], scenario=parts[1], horizon=float(parts[5]))


def load_regressor(contexts, options):
    from ...config import lifetime_options

    options = lifetime_options(options)
    if not uses_regressor(options):
        return {}, pd.DataFrame([dict(unit=u, status="not_required") for u in contexts])
    wanted = source_spec(options)
    root = Path(options["regressor_root"])
    index_path = root / "models.csv"
    registry = pd.read_csv(index_path) if index_path.exists() else pd.DataFrame()
    result, audit = {}, []
    for unit in contexts:
        explicit = options["regressor_experiments"].get(unit)
        if explicit:
            dest = Path(explicit)
            actual = _explicit_spec(dest, unit, registry)
            if any(actual.get(k) != v for k, v in wanted.items() if k != "view"):
                raise ValueError(f"{unit}: выбран другой эксперимент: {actual}; ожидался {wanted}")
        else:
            rows = registry
            for column, value in (
                ("unit", unit),
                ("method", options["regressor_method"]),
                ("scenario", options["regressor_scenario"]),
                ("variant", options["regressor_variant"]),
            ):
                rows = rows.loc[rows[column].eq(value)] if column in rows else pd.DataFrame()
            if not rows.empty:
                rows = rows.loc[
                    rows.apply(lambda row: _row_horizon(row) == wanted["horizon"], axis=1)
                ]
            if len(rows) != 1:
                audit.append(
                    dict(
                        unit=unit, status="missing_or_ambiguous_regressor", rows=len(rows), **wanted
                    )
                )
                continue
            # Registry paths are informative; relative experiment paths survive moving a run.
            dest = root / "experiments" / str(rows.iloc[0].experiment)
        frames, residuals, policies = [], [], []
        for path in sorted((dest / "scored").glob(f"*/{unit}*.joblib")):
            if path.name not in {unit + ".joblib", unit + ".detector.joblib"}:
                continue
            if path.name == unit + ".joblib" and path.with_name(unit + ".detector.joblib").exists():
                continue
            item = load_artifact(path)
            month = item.get("month", {})
            view = month.get("views", {}).get(options["regressor_view"])
            if view is not None:
                frames.append(view)
                residuals.append(month["errors"].reindex(view.index))
                config = item.get("report_config", {})
                if all(k in config for k in ("step", "persist_hours", "merge_hours")):
                    policies.append(
                        {k: config[k] for k in ("step", "persist_hours", "merge_hours")}
                    )
        if not frames or (
            not policies and all("alarm" not in f and "active" not in f for f in frames)
        ):
            package_path = dest / unit / "model" / "state.joblib"
            if package_path.exists():
                original = load_artifact(package_path)["config"]
                file = (
                    dest
                    / unit
                    / (
                        options["regressor_view"].replace(":", "_")
                        + "__"
                        + str(float(original["alarm_budget"]))
                        + ".parquet"
                    )
                )
                if file.exists():
                    frames = [pd.read_parquet(file)]
                    residual_file = dest / unit / "prequential_errors.parquet"
                    residuals = [
                        pd.read_parquet(residual_file)
                        if residual_file.exists()
                        else pd.DataFrame(index=frames[0].index)
                    ]
                    policies = [{k: original[k] for k in ("step", "persist_hours", "merge_hours")}]
        if frames:
            scores = pd.concat(frames).sort_index()
            errors = pd.concat(residuals).sort_index()
            if scores.index.has_duplicates:
                # Detector-only and legacy classifier caches may contain the same month.
                duplicates = scores.loc[scores.index.duplicated(keep=False)]
                for _, group in duplicates.groupby(level=0):
                    if (
                        not (group.eq(group.iloc[0]) | (group.isna() & group.iloc[0].isna()))
                        .all()
                        .all()
                    ):
                        raise ValueError(
                            f"{unit}: конфликтующие копии оценок регрессора; выберите одну папку"
                        )
                scores = scores.loc[~scores.index.duplicated(keep="first")]
                errors = errors.loc[~errors.index.duplicated(keep="first")]
            if "alarm" not in scores:
                if "active" in scores:
                    scores["alarm"] = scores.active
                else:
                    if not policies or any(p != policies[0] for p in policies):
                        raise ValueError(
                            f"{unit}: нет единой сохранённой конфигурации подтверждения тревоги регрессора"
                        )
                    ratio = scores.ratio.where(
                        scores.get("eligible", pd.Series(True, index=scores.index)).eq(True)
                    )
                    scores["alarm"] = alarm_stream(
                        ratio, view_policy(policies[0], options["regressor_view"])
                    )[0].active
            identity = {
                **wanted,
                "unit": unit,
                "experiment": dest.name,
                "selection_id": source_id(options),
            }
            scores.attrs["regressor_source"] = identity
            errors.attrs["regressor_source"] = identity
            result[unit] = dict(scores=validate_scores(scores), errors=errors, source=identity)
            audit.append(
                dict(
                    unit=unit,
                    status="ready",
                    rows=len(scores),
                    start=scores.index.min(),
                    end=scores.index.max(),
                    directory=str(dest),
                    **wanted,
                )
            )
        else:
            audit.append(dict(unit=unit, status="no_monthly_scores", directory=str(dest)))
    return result, pd.DataFrame(audit)


def regressor_features(scores, errors, index, step="1h"):
    identity = scores.attrs.get("regressor_source")
    if errors is not None and len(errors.columns) and identity:
        actual = errors.attrs.get("regressor_source")
        validate_source(actual, identity, required=True)
        if actual.get("selection_id") != identity.get("selection_id"):
            raise ValueError("Оценки и индивидуальные ошибки взяты из разных запусков регрессора")
    scores = validate_scores(scores).reindex(index)
    known = scores.ratio.notna()
    active = scores.alarm.eq(True) & known
    contiguous = index.to_series().diff().eq(pd.Timedelta(step))
    segments = (~active | ~active.shift(fill_value=False) | ~contiguous).cumsum()
    age = active.groupby(segments).cumcount() * pd.Timedelta(step) / pd.Timedelta("1h")
    ratio = pd.to_numeric(scores.ratio, errors="coerce").replace([np.inf, -np.inf], np.nan)
    out = pd.DataFrame(
        {
            "regressor::ratio": ratio,
            "regressor::alarm_age_hours": age.where(active),
            "regressor::alarm": active.astype(float).where(known),
        },
        index=index,
    )
    blocks = (~known | ~known.shift(fill_value=False) | ~contiguous).cumsum()
    for h in (6, 24):
        out[f"regressor::ratio_mean_{h}h"] = ratio.groupby(blocks).transform(
            lambda s: s.rolling(f"{h}h", min_periods=1).mean()
        )
        out[f"regressor::ratio_delta_{h}h"] = ratio.groupby(blocks).diff(
            int(pd.Timedelta(hours=h) / pd.Timedelta(step))
        )
    if errors is not None:
        error = (
            errors.reindex(index)
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )
        out = pd.concat([out, error.add_prefix("regressor::error::")], axis=1)
    return out.astype("float32"), active, age
