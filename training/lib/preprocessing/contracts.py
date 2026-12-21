"""The prepared-unit schema, checked at preparation and reuse boundaries."""

from typing import NotRequired, TypedDict, cast

import pandas as pd


class UnitContext(TypedDict):
    unit: str
    frame: pd.DataFrame
    cleaned: pd.DataFrame
    roles: dict[str, str]
    targets: list[str]
    load: str
    regime: pd.DataFrame
    eligible: pd.Series
    input_coverage: pd.Series
    events: pd.DataFrame
    threshold: float
    threshold_source: str
    regime_spec: dict
    regime_policy: dict
    preparation_rules: dict
    preparation_config: dict
    preparation_reference_end: pd.Timestamp
    path: NotRequired[str]
    aliases: NotRequired[dict]
    declared_units: NotRequired[dict]
    original_roles: NotRequired[list]
    audit: NotRequired[pd.DataFrame]
    zones: NotRequired[pd.DataFrame]
    observed_cleaned: NotRequired[pd.DataFrame]


class PreparedUnit(UnitContext):
    """Full preparation; risk workflows may explicitly release these larger matrices."""

    features: pd.DataFrame
    quality: pd.DataFrame
    input_quality: pd.DataFrame
    changes: pd.DataFrame


_ALIGNED = (
    "cleaned",
    "features",
    "quality",
    "input_quality",
    "changes",
    "regime",
    "eligible",
    "input_coverage",
)


def _validate_unit(context, schema, *, require_source=False):
    """Check shape/schema, without copying matrices or scanning all sensor values."""
    if not isinstance(context, dict):
        raise ValueError("Подготовленный котёл должен быть словарём PreparedUnit")
    unit = context.get("unit", "?")

    def fail(message):
        raise ValueError(f"{unit}: нарушена схема PreparedUnit: {message}")

    required = schema.__required_keys__
    missing = required - context.keys()
    if missing:
        fail("отсутствуют поля " + ", ".join(sorted(missing)))
    frame = context["frame"]
    if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.DatetimeIndex):
        fail("frame должен быть DataFrame с DatetimeIndex")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        fail("время должно быть уникальным и возрастающим")
    if frame.index.tz is not None:
        fail("время должно быть без часового пояса")
    if not frame.columns.is_unique:
        fail("повторяются имена исходных столбцов")
    for name in _ALIGNED:
        if name not in context:
            continue
        values = context[name]
        expected = pd.Series if name in ("eligible", "input_coverage") else pd.DataFrame
        if not isinstance(values, expected) or not values.index.equals(frame.index):
            fail(name + " имеет другой индекс времени")
        if isinstance(values, pd.DataFrame) and not values.columns.is_unique:
            fail(name + " содержит повторяющиеся столбцы")
    if not pd.api.types.is_bool_dtype(context["eligible"].dtype):
        fail("eligible должен быть булевой маской")
    if not pd.api.types.is_numeric_dtype(context["input_coverage"].dtype):
        fail("input_coverage должен содержать числа")
    roles = context["roles"]
    if not isinstance(roles, dict) or set(roles.values()) - {
        "load",
        "target",
        "condition",
        "state",
        "exclude",
    }:
        fail("недопустимые роли каналов")
    needed = {c for c, role in roles.items() if role != "exclude"}
    if needed - set(context["cleaned"]):
        fail(
            "в cleaned отсутствуют каналы из roles: "
            + str(sorted(needed - set(context["cleaned"])))
        )
    if [c for c, role in roles.items() if role == "load"] != [context["load"]]:
        fail("требуется ровно один согласованный датчик нагрузки")
    targets = context["targets"]
    if len(set(targets)) != len(targets) or set(targets) != {
        c for c, role in roles.items() if role == "target"
    }:
        fail("targets не совпадают с каналами роли target")
    if not isinstance(context["events"], pd.DataFrame):
        fail("events должен быть DataFrame")
    if not {"mode", "eligible"}.issubset(context["regime"]):
        fail("regime должен содержать mode и eligible")
    for name in ("quality", "input_quality"):
        if name not in context:
            continue
        columns = context[name].columns
        if not isinstance(columns, pd.MultiIndex) or "sensor" not in columns.names:
            fail(name + " должен иметь столбцы (sensor, flag)")
        if set(columns.get_level_values("sensor")) - set(context["cleaned"]):
            fail(name + " ссылается на отсутствующие каналы")
    if require_source and not {"path", "aliases", "declared_units", "original_roles"}.issubset(
        context
    ):
        fail("нет описания источника или сопоставления датчиков")
    return context


def validate_prepared_unit(context, *, require_source=False) -> PreparedUnit:
    return cast(PreparedUnit, _validate_unit(context, PreparedUnit, require_source=require_source))


def validate_unit_context(context, *, require_source=False) -> UnitContext:
    return cast(UnitContext, _validate_unit(context, UnitContext, require_source=require_source))
