"""Settings for descriptive, model-free comparisons before failures in 01."""

import math
from copy import deepcopy
from numbers import Real

DEFAULTS = dict(
    windows_hours=[6, 24, 72, 168],
    reference_days=90,
    load_tolerance_fraction=0.05,
    load_change_fraction=0.05,
    stable_hours=3,
    max_anchor_gap_hours=6,
    state_sensors=None,
    match_fuel=True,
    season_days=None,
    sensors=None,
    min_controls=8,
    max_controls=24,
    min_control_days=3,
    max_controls_per_day=4,
    min_window_rows=4,
    minimum_coverage=0.5,
    effect_threshold=2.0,
    scale_floor_fraction=0.005,
    scale_floors={},
    anomaly_buffer_hours=5,
    background_windows=12,
    top_sensors=8,
    max_event_plots=8,
)


def prefailure_options(overrides=None):
    """Reject typos instead of silently using a different matching policy."""
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("PRE_FAILURE должен быть словарём")
    extra = set(overrides or {}) - set(DEFAULTS)
    if extra:
        raise ValueError("Неизвестные настройки PRE_FAILURE: " + ", ".join(sorted(extra)))
    options = deepcopy(DEFAULTS)
    options.update(deepcopy(overrides or {}))
    for key in (
        "reference_days",
        "load_tolerance_fraction",
        "load_change_fraction",
        "stable_hours",
        "max_anchor_gap_hours",
        "minimum_coverage",
        "effect_threshold",
        "scale_floor_fraction",
        "anomaly_buffer_hours",
    ):
        value = options[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"PRE_FAILURE[{key!r}] должно быть положительным конечным числом")
    if options["minimum_coverage"] > 1:
        raise ValueError("minimum_coverage должно быть <= 1")
    for key in (
        "min_controls",
        "max_controls",
        "min_control_days",
        "max_controls_per_day",
        "min_window_rows",
        "background_windows",
        "top_sensors",
        "max_event_plots",
    ):
        value = options[key]
        lower = 0 if key in ("background_windows", "max_event_plots") else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < lower:
            raise ValueError(f"PRE_FAILURE[{key!r}] должно быть целым >= {lower}")
    if options["min_controls"] > options["max_controls"]:
        raise ValueError("min_controls не может превышать max_controls")
    if options["min_control_days"] > options["max_controls"]:
        raise ValueError("min_control_days не может превышать max_controls")
    windows = options["windows_hours"]
    if (
        not isinstance(windows, (list, tuple))
        or not windows
        or any(
            isinstance(w, bool) or not isinstance(w, Real) or not math.isfinite(w) or w <= 0
            for w in windows
        )
    ):
        raise ValueError("windows_hours — непустой список положительных часов")
    options["windows_hours"] = sorted(set(float(w) for w in windows))
    for key in ("sensors", "state_sensors"):
        value = options[key]
        if value is not None and (
            not isinstance(value, list)
            or any(not isinstance(c, str) for c in value)
            or len(set(value)) != len(value)
        ):
            raise ValueError(f"{key}: используйте None или список разных имён")
    if not isinstance(options["match_fuel"], bool):
        raise ValueError("match_fuel должно быть bool")
    days = options["season_days"]
    if days is not None and (
        isinstance(days, bool)
        or not isinstance(days, Real)
        or not math.isfinite(days)
        or not 0 < days <= 183
    ):
        raise ValueError("season_days: None или число от 0 до 183")
    floors = options["scale_floors"]
    if not isinstance(floors, dict) or any(
        not isinstance(k, str)
        or isinstance(v, bool)
        or not isinstance(v, Real)
        or not math.isfinite(v)
        or v <= 0
        for k, v in floors.items()
    ):
        raise ValueError("scale_floors: словарь {имя датчика: положительный масштаб}")
    return options
