"""docker compose exec -T ml-service python - --boiler 4 < ./docker/check_kts.py"""
import argparse
import gc
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd


@contextmanager
def trace_scale(core):
    """Observe the last scored row in this diagnostic process, including robust reweighting."""
    model = (getattr(core, "state", None) or {}).get("model")
    kernel = getattr(model, "kernel", None)
    trace = {"model": type(model).__name__, "kernel": type(kernel).__name__,
             "spread": getattr(kernel, "spread_mode", "не указан")}
    if (getattr(kernel, "spread_mode", None) != "local"
            or not hasattr(kernel, "_spread") or not hasattr(kernel, "_estimate")):
        yield trace
        return
    estimate, spread = kernel._estimate, kernel._spread
    trace.update(mode=getattr(kernel, "mode", "?"), minimum=getattr(kernel, "spread_min_effective", 5.0))

    def measured(mean, second, den, squared_weights):
        result = spread(mean, second, den, squared_weights)
        trace["current"] = np.square(den[-1].astype(float)) / np.maximum(squared_weights[-1], 1e-300)
        return result

    def observe(*args, **kwargs):
        trace.pop("current", None)
        result = estimate(*args, **kwargs)
        if not isinstance(result, tuple):
            return result
        # A robust second pass replaces only channels with a finite new expectation.
        # For sparse batches the last row may have been skipped altogether.
        valid = np.isfinite(result[0][-1])
        if kwargs.get("flagged") is None:
            trace["effective"] = np.full(valid.shape, np.nan)
        current = trace.get("current")
        if current is not None and current.shape == valid.shape and "effective" in trace:
            trace["effective"][valid] = current[valid]
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(kernel, "_spread", measured))
        stack.enter_context(patch.object(kernel, "_estimate", observe))
        if trace["mode"] == "conditions_only" and hasattr(kernel, "_weights"):
            cond, weights = kernel._cond, kernel._weights

            def coordinates(*args, **kwargs):
                result = cond(*args, **kwargs)
                trace["query"] = result[-1].astype(np.float32)
                return result

            def capture(dc, ds, cnt, q, h, distance_offset=None):
                result = weights(dc, ds, cnt, q, h, distance_offset)
                trace["weights"] = result[-1].copy()
                trace["offset"] = None if distance_offset is None else distance_offset[-1:].copy()
                trace["h"] = float(np.asarray(h).reshape(-1)[-1])
                trace["dc"] = dc[-1].copy()
                trace["q"] = q
                return result

            stack.enter_context(patch.object(kernel, "_cond", coordinates))
            stack.enter_context(patch.object(kernel, "_weights", capture))
        yield trace


def explain_weights(core, trace):
    """Hold normalization and penalties fixed and remove one distance term at a time."""
    if "weights" not in trace or "query" not in trace:
        return
    model = core.state["model"]
    kernel = model.kernel
    weights = trace["weights"].astype(float)
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        print("  Не удалось нормировать веса памяти")
        return
    top = weights.argmax()
    effective = weights.sum() ** 2 / (weights @ weights)
    print(f"  Версия расчёта расстояния {getattr(model, 'aakr_distance_contract', 'не указана')} | "
          f"главный аналог {model.memory_f.index[top]} | доля веса {weights[top]/weights.sum():.2%} | "
          f"эффективных аналогов до отбора по каналам {effective:.3f}")
    columns = getattr(kernel, "distance_columns", None)
    if columns is None:
        columns = np.arange(kernel.Mc.shape[1])
    names = []
    for column in model.encoder.columns:
        if column in model.encoder.categories:
            names.extend([column] * (len(model.encoder.categories[column]) + 1))
        else:
            names.extend([column, column + " (пропуск)"])
    if len(names) != kernel.Mc.shape[1] or trace["q"] != len(columns):
        print("  Разметка признаков экспорта не совпала с координатами ядра")
        return
    terms = np.square(trace["query"][columns] - kernel.Mc[:, columns])
    if not np.allclose(terms.sum(axis=1), trace["dc"], rtol=1e-5):
        print("  Не удалось воспроизвести расстояние ядра для разбора признаков")
        return
    ranks = []
    for j, col in enumerate(columns):
        without = np.maximum(trace["dc"].astype(float) - terms[:, j], 0)
        w = kernel._weights(without[None], 0, 0, trace["q"], trace["h"], trace["offset"])[0]
        if np.isfinite(w).all() and w.sum() > 0:
            ranks.append((w.sum() ** 2 / (w @ w), names[col]))
    print("  Эффективных аналогов при исключении одной координаты из расстояния")
    for count, name in sorted(ranks, reverse=True)[:5]:
        print(f"    {name} → {count:.3f}")


def scale_report(hour, trace, has_prediction):
    print(f"  Модель {trace['model']} | ядро {trace['kernel']} | разброс {trace['spread']}")
    fields = [f"{key}={value}" for key, value in hour.items() if str(key).startswith("aakr_")]
    print("  " + (" | ".join(fields) if fields else "В результате нет полей aakr_"))
    if not has_prediction:
        print("  За выбранный час нет ожиданий для проверки весов")
        return
    if trace["spread"] == "statistical":
        print("  Статистический разброс не требует локальных аналогов")
        return
    if "effective" not in trace:
        print("  Веса не получены. Экспорт не предоставил совместимый расчёт локального разброса")
        return
    values = trace["effective"]
    finite = values[np.isfinite(values)]
    if not len(finite):
        print("  Нет конечных значений эффективного числа аналогов")
        return
    minimum = trace["minimum"]
    print(f"  ААКР {trace['mode']} | эффективные аналоги для разброса по каналам "
          f"мин {finite.min():.3f}, медиана {np.median(finite):.3f}, макс {finite.max():.3f} | "
          f"требуется {minimum:g} | ниже минимума {int((finite < minimum).sum())}/{len(finite)}")


def inputs_report(core, at):
    cache = getattr(core, "_prepared_cache", None)
    if not cache:
        return "Экспорт не предоставляет данные подготовки входов"
    ctx = cache[1]
    raw, clean = ctx["frame"].loc[at], ctx["cleaned"].loc[at]
    parts, inputs = [], []
    for role, title in (("load", "нагрузка"), ("condition", "условия"), ("state", "состояния")):
        cols = [c for c, r in ctx["roles"].items() if r == role]
        inputs.extend(cols)
        before, after = raw.reindex(cols).count(), clean.reindex(cols).count()
        parts.append(f"{title} {before}→{after}/{len(cols)}")
    values = clean.reindex(inputs)
    coverage = values.count() / len(inputs) if inputs else 0.0
    cfg = core.config
    minimum = cfg["minimum_coverage"]
    parts.append(f"входы {coverage:.2%}, минимум {minimum:.2%}")
    blocked = []
    if not ctx["eligible"].loc[at]:
        blocked.append("час исключён при подготовке режима")
    if coverage < minimum:
        blocked.append("недостаточно входов")
    if not {"journal_comparison", "detector_policy"}.intersection(cfg) and core.state.get("unsafe_normal"):
        blocked.append("обучающая норма отклонена")
    parts.append(", ".join(blocked) or "проверки режима и входов пройдены")
    missing = values[values.isna()].index
    if len(missing):
        parts.append("примеры пропусков " + ", ".join(map(str, missing[:4])))
    return " | ".join(parts)


def diagnose(service, requested):
    source = service.hourly_path
    first, last = source.bounds()
    at = last if requested is None else requested
    if not first <= at <= last:
        raise ValueError(f"час вне истории {first} — {last}")
    lm = service.model_for(at, service.model())
    warm = max(service.history_h or 0, int(lm.cfg.get("smooth_steps", 6)), 168)
    start = at - pd.Timedelta(hours=warm - 1)
    if service.history_h is None:
        print(f"  Для диагностики история ограничена {warm} ч")
    frame, numeric, _ = service.history_window(start, at, source.version())
    print(f"  {at} | {lm.folder.name} | {len(frame)} ч истории")
    row = frame.loc[at]
    for title, cols in (("проверяемые", lm.checked), ("состояния", sorted(lm.state_columns))):
        values = row.reindex(cols)
        print(f"  {title} {values.count()}/{len(cols)}", end="")
        if title == "состояния":
            codes = pd.to_numeric(values, errors="coerce").count()
            print(f", из них числовых кодов {codes}", end="")
    print(flush=True)
    if not lm.cfg.get("causal_cleaning") and lm.cfg.get("version") != "02-v4":
        cols = [c for c in numeric if c in lm.inputs and c not in lm.state_columns]
        frame, _ = service._clean(frame, cols)
    core = getattr(lm.model, "core", lm.model)
    with trace_scale(core) as trace:
        result = lm.model.score(frame)
    view = lm.view["name"]
    hour = result.hourly[view].loc[at]
    print(f"  {view} | режим {result.mode.loc[at]} | покрытие {hour.get('покрытие')} | "
          f"отношение {hour.get('отношение')}")
    has_prediction = False
    if result.expected is not None:
        expected = result.expected.loc[at]
        print("  " + " | ".join(f"{key} {group.count()}/{len(group)}"
                                for key, group in expected.groupby(level=1)))
        has_prediction = any(key == "ожидание" and group.notna().any()
                             for key, group in expected.groupby(level=1))
    scale_report(hour, trace, has_prediction)
    if has_prediction:
        explain_weights(core, trace)
    print("  " + inputs_report(core, at))


def main():
    print("check_kts.py v4 | диагностика весов ААКР", flush=True)
    from ml_service.dashboard.fleet_registry import load_fleet
    from ml_service.dashboard.settings import BASE_DIR, DashboardSettings
    from shared.storage.database import DatabaseSettings, PostgresStore
    from shared.telemetry.repair_states import _unit

    parser = argparse.ArgumentParser()
    parser.add_argument("--boiler", type=int, action="append")
    parser.add_argument("--at", type=pd.Timestamp)
    args = parser.parse_args()
    if args.at is not None and (args.at.tz is not None or args.at.floor("h") != args.at):
        parser.error("Нужен целый час местного времени без часового пояса")
    store = PostgresStore(replace(DatabaseSettings.from_env(), manage_schema=False))
    try:
        settings = DashboardSettings.from_environment(BASE_DIR, store)
        if not settings.database_catalog:
            parser.error("Требуется каталог PostgreSQL")
        fleet = load_fleet(BASE_DIR, settings.fleet_config, {}, settings.service_defaults, store=store)
        selected = {f"К-{n}" for n in args.boiler or []}
        found = False
        for boiler in fleet.boilers:
            name = boiler.unit["name"]
            if selected and _unit(name) not in selected:
                continue
            found = True
            print(boiler.tpp["name"], name, flush=True)
            try:
                diagnose(boiler.service, args.at)
            except Exception as exc:
                print(f"  Ошибка диагностики {type(exc).__name__} — {exc}", flush=True)
            finally:
                boiler.service.release_inference_memory()
                gc.collect()
        if not found:
            parser.error("Котёл не найден")
    finally:
        store.close()


if __name__ == "__main__":
    main()
