"""Features for sensor-window risk classification."""

import numpy as np
import pandas as pd

from .options import direct_options


def _direct_category(series):

    def value(v):
        if pd.isna(v):
            return "__MISSING__"
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            return str(int(v))
        return str(v)

    return series.astype(object).map(value)


def _direct_slope(frame, hours, step):
    """OLS on actual elapsed hours; available observations only, not imputed zeros."""
    window = max(1, int(pd.Timedelta(hours=hours) / step))
    t = pd.Series((frame.index - frame.index[0]) / pd.Timedelta("1h"), index=frame.index)
    count = frame.rolling(window, min_periods=1).count()
    tx = frame.mul(t, axis=0).rolling(window, min_periods=1).sum()
    sx = frame.rolling(window, min_periods=1).sum()
    st = frame.notna().astype(float).mul(t, axis=0).rolling(window, min_periods=1).sum()
    st2 = frame.notna().astype(float).mul(t * t, axis=0).rolling(window, min_periods=1).sum()
    denominator = st2 - st * st / count
    return ((tx - st * sx / count) / denominator.where(denominator > 1e-08)).where(count >= 2)


def direct_features(context, cfg, options, eligible_only=False, start=None):
    return SensorWindowFeatures(cfg, options).transform(context, eligible_only, start)


def direct_native(features, columns, categorical):
    out = {}
    for c in columns:
        values = features[c] if c in features else pd.Series(np.nan, index=features.index)
        out[c] = (
            _direct_category(values)
            if c in categorical
            else pd.to_numeric(values, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .astype("float32")
        )
    return pd.DataFrame(out, index=features.index)


class SensorWindowFeatures:
    """Build causal numeric and categorical windows under a frozen feature contract."""

    def __init__(self, config, options):
        self.config = config
        self.options = direct_options(options)

    def transform(self, context, eligible_only=False, start=None):
        """Features for both fit and inference. No labels or future sensor values used."""
        cfg, options = (self.config, self.options)
        index = context["frame"].index
        if index.has_duplicates or not index.is_monotonic_increasing:
            raise ValueError("История должна иметь уникальный отсортированный индекс времени.")
        step = pd.Timedelta(cfg["step"])
        for h in [
            *options["lags_hours"],
            *options["delta_hours"],
            *options["switch_hours"],
            *options["trends_hours"],
        ]:
            if pd.Timedelta(hours=h) % step:
                raise ValueError("Окна и лаги должны делиться на шаг данных.")
        roles = context["roles"]
        numeric = [c for c, r in roles.items() if r in ("target", "condition", "load")]
        categories = [c for c, r in roles.items() if r == "state"]
        if any((str(c).strip().casefold() in ("состояние", "_тип") for c in numeric + categories)):
            raise ValueError("Служебная разметка ремонта не может быть входом классификатора.")
        if not numeric:
            raise ValueError(context["unit"] + ": нет числовых датчиков.")
        data = (
            context["cleaned"]
            .reindex(columns=numeric)
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )
        coverage = data.notna().mean(axis=1)
        modes = ["работа", "пуск"] if options["include_startup"] else ["работа"]
        operation = context["regime"]["mode"].isin(modes)
        evidence = context.get("regime_spec", {})
        auto_currents = any(
            (
                a.get("source") == "early_past"
                and a.get("threshold") is not None
                and pd.notna(a.get("threshold"))
                for a in evidence.get("audit", [])
            )
        )
        needs_reference = context.get("threshold_source") == "initial_past" or auto_currents
        reference_end = pd.Timestamp(
            context.get("preparation_reference_end", evidence.get("reference_end", index[0]))
        )
        reference_ready = pd.Series(
            index >= reference_end if needs_reference else True, index=index
        )
        eligible = operation & coverage.ge(options["minimum_numeric_coverage"]) & reference_ready
        contiguous = index.to_series().diff().eq(step)
        segment = (~eligible | ~eligible.shift(fill_value=False) | ~contiguous).cumsum()
        schema = []
        blocks = []

        def record(sensor, operation, kind="numeric"):
            prefix = "num" if sensor in numeric else "cat"
            name = f"{prefix}::{sensor}::{operation}"
            description = {
                "value": "Текущее значение",
                "min_24h": "Минимум доступных значений за 24 часа",
                "max_24h": "Максимум доступных значений за 24 часа",
                "mean_24h": "Среднее за 24 часа",
                "std_24h": "Стандартное отклонение за 24 часа, ddof=0",
                "held_hours": "Наблюдаемое время без изменения; на начале участка нижняя оценка",
            }.get(operation)
            if description is None:
                hours = operation.rsplit("_", 1)[-1]
                description = (
                    "Значение " + hours + " назад"
                    if operation.startswith("lag_")
                    else "Изменение за " + hours
                    if operation.startswith("delta_")
                    else "Наклон линейного тренда за " + hours + ", единиц датчика в час"
                    if operation.startswith("trend_")
                    else "Количество известных переключений за " + hours
                )
            schema.append(
                dict(
                    feature=name,
                    sensor=sensor,
                    operation=operation,
                    description=description,
                    kind=kind,
                    units=context.get("declared_units", {}).get(sensor, ""),
                )
            )
            return name

        names = {}
        for operation in [
            "value",
            *[f"lag_{h}h" for h in options["lags_hours"]],
            "min_24h",
            "max_24h",
            "mean_24h",
            "std_24h",
            *[f"trend_{h}h" for h in options["trends_hours"]],
            *[f"delta_{h}h" for h in options["delta_hours"]],
        ]:
            names[operation] = {c: record(c, operation) for c in numeric}
        cat_names = {}
        for c in categories:
            cat_names[c] = {
                "value": record(c, "value", "category"),
                "held_hours": record(c, "held_hours"),
            }
            for h in options["switch_hours"]:
                cat_names[c][f"switches_{h}h"] = record(c, f"switches_{h}h")
        for _, chunk in data.loc[eligible].groupby(segment.loc[eligible], sort=False):
            history_index = chunk.index
            if start is not None:
                if chunk.index[-1] < pd.Timestamp(start):
                    continue
                chunk = chunk.loc[pd.Timestamp(start) - pd.Timedelta("24h") :]
            out = []
            rolling = chunk.rolling(max(1, int(pd.Timedelta("24h") / step)), min_periods=1)
            out.append(chunk.rename(columns=names["value"]).astype("float32"))
            for h in options["lags_hours"]:
                out.append(
                    chunk.shift(int(pd.Timedelta(hours=h) / step))
                    .rename(columns=names[f"lag_{h}h"])
                    .astype("float32")
                )
            for statistic in ("min", "max", "mean"):
                out.append(
                    getattr(rolling, statistic)()
                    .rename(columns=names[statistic + "_24h"])
                    .astype("float32")
                )
            std = rolling.std(ddof=0).where(rolling.count() >= 2)
            out.append(std.rename(columns=names["std_24h"]).astype("float32"))
            for h in options["trends_hours"]:
                out.append(
                    _direct_slope(chunk, h, step)
                    .rename(columns=names[f"trend_{h}h"])
                    .astype("float32")
                )
            for h in options["delta_hours"]:
                out.append(
                    chunk.diff(int(pd.Timedelta(hours=h) / step))
                    .rename(columns=names[f"delta_{h}h"])
                    .astype("float32")
                )
            for c in categories:
                source = context["frame"][c].reindex(history_index)
                known = source.notna()
                values = _direct_category(source)
                previous = values.shift()
                previous_known = known.shift(fill_value=False)
                change = known & previous_known & values.ne(previous)
                consecutive = (~known | ~previous_known | values.ne(previous)).cumsum()
                held = source.groupby(consecutive).cumcount() * step / pd.Timedelta("1h")
                fields = {
                    cat_names[c]["value"]: values,
                    cat_names[c]["held_hours"]: held.where(known),
                }
                for h in options["switch_hours"]:
                    count = (
                        change.astype(float)
                        .rolling(max(1, int(pd.Timedelta(hours=h) / step)), min_periods=1)
                        .sum()
                    )
                    fields[cat_names[c][f"switches_{h}h"]] = count.where(known)
                out.append(pd.DataFrame(fields, index=history_index).reindex(chunk.index))
            blocks.append(pd.concat(out, axis=1))
        columns = [s["feature"] for s in schema]
        output_index = index[eligible] if eligible_only else index
        if start is not None:
            output_index = output_index[output_index >= pd.Timestamp(start)]
        features = (
            pd.concat(blocks).reindex(output_index)
            if blocks
            else pd.DataFrame(index=output_index, columns=columns)
        )
        features["unit"] = str(context["unit"])
        schema.append(
            dict(
                feature="unit",
                sensor="",
                operation="boiler_id",
                description="Идентификатор котла",
                kind="category",
                units="",
            )
        )
        if options["include_since_start"]:
            features["since_start_hours"] = context["regime"]["since_start_hours"].where(eligible)
            schema.append(
                dict(
                    feature="since_start_hours",
                    sensor="",
                    operation="time_since_start",
                    description="Время после пуска; при неизвестном начале NaN",
                    kind="numeric",
                    units="h",
                )
            )
        for entry in schema:
            c = entry["feature"]
            if entry["kind"] == "category":
                features[c] = _direct_category(features[c])
            else:
                features[c] = (
                    pd.to_numeric(features[c], errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                    .astype("float32")
                )
        meta = pd.DataFrame(
            dict(
                eligible=eligible,
                numeric_coverage=coverage,
                mode=context["regime"]["mode"],
                preparation_ready=reference_ready,
            ),
            index=index,
        ).reindex(output_index)
        return (features, meta, pd.DataFrame(schema))
