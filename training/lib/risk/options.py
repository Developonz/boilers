"""Options for sensor-window risk classification."""

DIRECT_DEFAULTS = dict(
    window_hours=24,
    lags_hours=[12, 24],
    trends_hours=[6, 24],
    delta_hours=[1, 6],
    switch_hours=[6, 24],
    include_since_start=True,
    include_startup=True,
    minimum_numeric_coverage=0.7,
    horizon_hours=168,
    min_lead_hours=0,
    train_step_hours=6,
    seed=42,
    iterations=400,
    depth=4,
    learning_rate=0.05,
    early_stopping_rounds=50,
    threads=2,
    threshold_metric="f2",
    minimum_precision=None,
    balance_train=False,
    event_weights=False,
    train_end=None,
    validation_end=None,
    test_end=None,
    restore=True,
    allow_single_class_evaluation=False,
    deployment_only=False,
    macro_thresholds=True,
    alarm_selection=False,
    alarm_persist_hours=3,
    alarm_merge_hours=12,
    alarm_budget=2.0,
    alarm_background_fraction=0.05,
    alarm_candidates=61,
)


def direct_options(overrides=None):
    options = {**DIRECT_DEFAULTS, **(overrides or {})}
    extra = set(options) - set(DIRECT_DEFAULTS)
    if extra:
        raise ValueError("Неизвестные параметры: " + str(sorted(extra)))
    if options["window_hours"] != 24:
        raise ValueError("Этот контракт признаков рассчитан на окно 24 часа.")
    if not isinstance(options["deployment_only"], bool):
        raise ValueError("deployment_only должен быть bool")
    for name in ("lags_hours", "trends_hours", "delta_hours", "switch_hours"):
        if any((h <= 0 or h > 24 for h in options[name])):
            raise ValueError(name + ": допустимы часы от 0 до 24.")
    for name in (
        "train_step_hours",
        "iterations",
        "depth",
        "early_stopping_rounds",
        "threads",
        "horizon_hours",
    ):
        if options[name] <= 0:
            raise ValueError(name + " должен быть положительным.")
    if options["min_lead_hours"] < 0 or options["min_lead_hours"] >= options["horizon_hours"]:
        raise ValueError("min_lead_hours должен быть меньше горизонта и неотрицательным.")
    if options["threshold_metric"] not in ("f05", "f1", "f2"):
        raise ValueError("threshold_metric: f05, f1 или f2.")
    if options["minimum_precision"] is not None and (not 0 <= options["minimum_precision"] <= 1):
        raise ValueError("minimum_precision: число от 0 до 1 или None.")
    if (
        options["alarm_persist_hours"] <= 0
        or options["alarm_merge_hours"] < 0
        or options["alarm_budget"] < 0
    ):
        raise ValueError("Неверные параметры подтверждения/бюджета тревог.")
    if not 0 <= options["alarm_background_fraction"] <= 1 or options["alarm_candidates"] < 3:
        raise ValueError("Неверная доля фоновой тревоги / число кандидатов.")
    if not 0 < options["minimum_numeric_coverage"] <= 1:
        raise ValueError("Неверная полнота измерений.")
    if bool(options["train_end"]) != bool(options["validation_end"]):
        raise ValueError("Задайте обе границы train_end / validation_end или оставьте обе None.")
    return options
