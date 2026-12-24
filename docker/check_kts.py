"""docker compose exec -T ml-service python - --boiler 4 < check_kts.py"""
import argparse
import gc
from dataclasses import replace

import pandas as pd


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
    result = lm.model.score(frame)
    view = lm.view["name"]
    hour = result.hourly[view].loc[at]
    print(f"  {view} | режим {result.mode.loc[at]} | покрытие {hour.get('покрытие')} | "
          f"отношение {hour.get('отношение')}")
    if result.expected is not None:
        expected = result.expected.loc[at]
        print("  " + " | ".join(f"{key} {group.count()}/{len(group)}"
                                for key, group in expected.groupby(level=1)))
    print("  " + inputs_report(getattr(lm.model, "core", lm.model), at))


def main():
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
