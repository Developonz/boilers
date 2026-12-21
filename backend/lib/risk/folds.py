"""Folds for sensor-window risk classification."""

import pandas as pd

from .splitting import direct_split


def rolling_policy(rolling):
    defaults = dict(
        adaptive_validation=True,
        max_validation_days=730,
        validation_step_days=30,
        min_train_events=2,
        min_validation_events=2,
        min_validation_negative_groups=2,
    )
    result = {k: rolling.get(k, v) for k, v in defaults.items()}
    if not isinstance(result["adaptive_validation"], bool):
        raise ValueError("adaptive_validation должен быть bool")
    for key in defaults.keys() - {"adaptive_validation"}:
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(key + " должен быть целым >= 1")
    if result["max_validation_days"] < rolling.get("validation_days", 90):
        raise ValueError("max_validation_days меньше начального validation_days")
    return result


def adaptive_direct_fold(meta, options, fold, rolling):
    """Find a past-only split; try both longer and shorter validation periods."""
    policy = rolling_policy(rolling)
    b = pd.Timestamp(fold["validation_end"])
    initial = pd.Timestamp(fold["train_end"])
    t = meta.index.get_level_values("time")
    past = meta.loc[t < b].copy()
    known = pd.to_datetime(past.label_known_at).le(b)
    available = past.eligible & past.label.notna() & known
    positives = past.loc[available & past.label.eq(1)]
    past_audit = dict(
        past_positive_events=int(positives.label_group.nunique()),
        past_positive_hours=len(positives),
        past_background_hours=int((available & past.label.eq(0)).sum()),
    )
    starts = [initial]
    if policy["adaptive_validation"]:
        limit = max(b - pd.Timedelta(days=policy["max_validation_days"]), t.min())
        left = initial
        while left > limit:
            left = max(limit, left - pd.Timedelta(days=policy["validation_step_days"]))
            starts.append(left)
        # A longer validation can consume the very events that train needs.
        # Trying only earlier boundaries misses feasible shorter validations.
        right_limit = b - pd.Timedelta(hours=options["window_hours"]) - pd.Timedelta("1h")
        right = initial
        while right < right_limit:
            right = min(right_limit, right + pd.Timedelta(days=policy["validation_step_days"]))
            starts.append(right)
        gap = pd.Timedelta(hours=options["window_hours"])
        times = positives.index.get_level_values("time")
        groups = positives.assign(_time=times).groupby("label_group", sort=False)
        candidates = list(groups["_time"].min()) + list(
            pd.to_datetime(positives.label_known_at).unique()
        )
        for moment in candidates:
            for candidate in (
                pd.Timestamp(moment),
                pd.Timestamp(moment) + gap + pd.Timedelta("1h"),
            ):
                if limit <= candidate <= right_limit:
                    starts.append(candidate)
        starts = list(dict.fromkeys(starts))
    best = None
    attempts = []
    for a in starts:
        opts = {
            **options,
            "train_end": str(a),
            "validation_end": str(b),
            "test_end": fold["test_end"],
            "allow_single_class_evaluation": True,
        }
        try:
            _, summary, _ = direct_split(past, opts)
            train = summary.loc[summary.partition.eq("train")].iloc[0]
            val = summary.loc[summary.partition.eq("validation")].iloc[0]
            audit = dict(
                train_rows=int(train.rows),
                train_positive=int(train.positive),
                train_negative=int(train.negative),
                train_events=int(train.positive_events),
                validation_rows=int(val.rows),
                validation_positive=int(val.positive),
                validation_negative=int(val.negative),
                validation_events=int(val.positive_events),
                validation_negative_groups=int(val.negative_groups),
            )
            ready = (
                audit["train_events"] >= policy["min_train_events"]
                and audit["validation_events"] >= policy["min_validation_events"]
                and (
                    audit["validation_negative_groups"] >= policy["min_validation_negative_groups"]
                )
                and (audit["train_negative"] > 0)
                and (audit["validation_negative"] > 0)
            )
            attempt = dict(train_end=str(a), ready=ready, **audit)
            attempts.append(attempt)
            deficit = (
                max(0, policy["min_train_events"] - audit["train_events"])
                + max(0, policy["min_validation_events"] - audit["validation_events"])
                + max(
                    0,
                    policy["min_validation_negative_groups"] - audit["validation_negative_groups"],
                )
            )
            attempt["deficit"] = deficit
            if best is None or deficit < best["deficit"]:
                best = attempt
            if ready:
                return {
                    **fold,
                    "nominal_train_end": str(initial),
                    "train_end": str(a),
                    **audit,
                    **past_audit,
                    "validation_days_actual": float((b - a) / pd.Timedelta("1D")),
                    "split_status": "ready"
                    if a == initial
                    else ("validation_expanded" if a < initial else "validation_shortened"),
                    "split_attempts": len(attempts),
                    "split_reason": "",
                }
        except ValueError as exc:
            attempts.append(dict(train_end=str(a), ready=False, reason=str(exc)))
    chosen = best or {"train_end": str(initial)}
    return {
        **fold,
        **{k: v for k, v in chosen.items() if k not in ("ready", "deficit")},
        **past_audit,
        "nominal_train_end": str(initial),
        "split_status": "insufficient_past_events",
        "split_attempts": len(attempts),
        "split_reason": f"К {b} доступно {past_audit['past_positive_events']} аварий с пригодными известными предаварийными часами. "
        f"Лучшее разделение: train={chosen.get('train_events', 0)} аварий, validation={chosen.get('validation_events', 0)} аварий / {chosen.get('validation_negative_groups', 0)} групп фона. "
        f"Требуется train >= {policy['min_train_events']}, validation >= {policy['min_validation_events']} / {policy['min_validation_negative_groups']}. "
        "Проверены более длинная и короткая validation, границы событий; тест для подбора не использовался.",
    }


def rolling_direct_folds(contexts, cfg, rolling):
    allowed = {"folds", "validation_days", "test_days", "end", *rolling_policy(rolling)}
    if set(rolling) - allowed:
        raise ValueError("Неизвестные параметры ROLLING: " + str(set(rolling) - allowed))
    count = int(rolling.get("folds", 3))
    validation = int(rolling.get("validation_days", 90))
    test = int(rolling.get("test_days", 90))
    if min(count, validation, test) < 1:
        raise ValueError("Число периодов и длительности должны быть положительными.")
    end = (
        pd.Timestamp(rolling["end"])
        if rolling.get("end")
        else max((c["frame"].index[-1] for c in contexts.values())) + pd.Timedelta(cfg["step"])
    )
    folds = []
    for i in range(count):
        test_end = end - pd.Timedelta(days=test * (count - 1 - i))
        test_start = test_end - pd.Timedelta(days=test)
        validation_start = test_start - pd.Timedelta(days=validation)
        folds.append(
            dict(
                fold=f"fold_{i + 1:02d}",
                train_end=str(validation_start),
                validation_end=str(test_start),
                test_end=str(test_end),
            )
        )
    return folds
