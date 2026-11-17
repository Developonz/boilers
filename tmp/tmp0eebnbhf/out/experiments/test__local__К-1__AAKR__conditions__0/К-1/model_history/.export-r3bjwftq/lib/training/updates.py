"""Safe candidate continuation and comparison against the previous fitted version."""

import numpy as np
import pandas as pd

from ..models.snapshots import snapshot_model
from ..progress import current_progress, phase


def update_candidate(
    previous,
    features,
    targets,
    validation_f,
    validation_y,
    *,
    memory_history=None,
    tuning_data=None,
):
    with phase("копирование предыдущей модели"):
        candidate = snapshot_model(previous)
    with phase("дообучение кандидата"):
        candidate.update(
            features,
            targets,
            **({"memory_history": memory_history} if memory_history is not None else {}),
        )
        if tuning_data is not None:
            with phase("AAKR · подбор ширины ядра на независимой норме"):
                candidate.tune_bandwidth(*tuning_data)
    if not previous.cfg.get("validate_candidate", True):
        progress = current_progress()
        if progress:
            progress.say(
                "Обновление принято без проверки кандидата",
                status="candidate_validation_disabled",
                accepted=True,
            )
        return (
            candidate,
            dict(accepted=True, validation_status="disabled", trees=candidate.tree_counts()),
        )
    shared = {}
    if (
        getattr(previous, "shared_prediction_inputs", False)
        and previous.method == "CatBoost"
        and len(validation_f)
        and any(
            (
                kind == "catboost"
                for model in (previous, candidate)
                for kind, _ in model.predictors.values()
            )
        )
    ):
        with phase("подготовка общих проверочных входов"):
            shared["prediction_input"] = previous._tree_prediction_input(validation_f)
    with phase(f"проверочные прогнозы старой модели: {len(validation_f)} строк"):
        om, oscale = previous.expected(validation_f, validation_y, **shared)
    with phase(f"проверочные прогнозы новой модели: {len(validation_f)} строк"):
        nm, nscale = candidate.expected(validation_f, validation_y, **shared)
    with phase("сравнение ошибок и решение об обновлении"):
        actual = validation_y.reindex(columns=previous.targets)
        old = actual.sub(om).div(oscale).replace([np.inf, -np.inf], np.nan).abs().median().median()
        new = actual.sub(nm).div(nscale).replace([np.inf, -np.inf], np.nan).abs().median().median()
        oe = validation_y.sub(om).abs().div(previous.scale).median().median()
        ne = validation_y.sub(nm).abs().div(previous.scale).median().median()
        accepted = bool(
            np.isfinite(ne)
            and (
                not np.isfinite(oe)
                or ne <= max(oe, 1e-06) * (1 + previous.cfg["validation_tolerance"])
            )
        )
        per_old = actual.sub(om).abs().div(previous.scale).median()
        per_new = actual.sub(nm).abs().div(previous.scale).median()
        critical = [c for c in previous.cfg.get("critical_sensors", []) if c in actual]
        failed = [
            c
            for c in critical
            if pd.notna(per_new[c])
            and pd.notna(per_old[c])
            and (
                per_new[c]
                > max(float(per_old[c]), 1e-06) * (1 + previous.cfg["validation_tolerance"])
            )
        ]
        catastrophic = [
            c
            for c in actual
            if pd.notna(per_new[c])
            and pd.notna(per_old[c])
            and (per_new[c] > max(float(per_old[c]) * 3.0, 0.5))
        ]
        failed = sorted(set(failed + catastrophic))
        accepted = accepted and (not failed)
        progress = current_progress()
        if progress:
            progress.say(
                ("Кандидат принят" if accepted else "Кандидат отклонён")
                + f": ошибка старой модели {oe:.6g}, новой {ne:.6g}",
                status="candidate_decision",
                accepted=accepted,
                old_physical_error=float(oe),
                new_physical_error=float(ne),
            )
    return (
        candidate if accepted else previous,
        dict(
            accepted=accepted,
            old_error=float(old),
            new_error=float(new),
            old_physical_error=float(oe),
            new_physical_error=float(ne),
            validation_status="checked",
            critical_regressions=failed,
            target_errors={c: dict(old=float(per_old[c]), new=float(per_new[c])) for c in actual},
            trees=candidate.tree_counts(),
        ),
    )
