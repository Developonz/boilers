"""Print the KOS bindings and candidates from the deployed PostgreSQL catalog."""

import re
from dataclasses import replace

from shared.storage.database import DatabaseSettings, PostgresStore
from shared.telemetry.kos_source import KosSource, kos_enabled

from ml_service.regression.kos import SOURCES, resolve, target

PATTERNS = (
    r"кпд|к\.п\.д",
    r"т\s*ух|[тt].*ух.*газ|газ.*(?:за|после) взп",
    r"избыт|альф|α",
    r"присос|конвект|кш|Δα",
    r"разр[еяж].*топ",
    r"q\s*4|недож",
)


def main():
    if not kos_enabled():
        print("KOS_ENABLED=false. Для КА-1 используется оценка ААКР, импорт показателей КОС отключён.")
        return
    store = PostgresStore(replace(DatabaseSettings.from_env(), manage_schema=False))
    try:
        for boiler in store.catalog_fleet():
            if not target(boiler["tpp_id"], boiler["name"]):
                continue
            config = KosSource.from_env()
            channels = store.catalog_channels(boiler["registry_id"])
            names = tuple((c.strip(), r["name"]) for c, r in channels.items())
            bindings = resolve(names)
            codes = {c.strip(): r["external_id"] for c, r in channels.items()}
            print(boiler["tpp_name"], boiler["name"])
            coverage = 0
            if config:
                with store.connection() as db:
                    row = db.execute(
                        """SELECT max(at_hour) AS last,count(alpha) AS alpha,count(leakage) AS leakage
                        FROM kos_hourly WHERE boiler_id=%s AND source_key=%s""",
                        (boiler["registry_id"], config.key),
                    ).fetchone()
                print("КХД", config.table, "последний час UTC", row["last"])
            for j, ((title, (weight, _)), pattern) in enumerate(
                zip(SOURCES.items(), PATTERNS)
            ):
                if config and j in (2, 3):
                    count = row["alpha" if j == 2 else "leakage"]
                    print(
                        title,
                        "→",
                        config.alpha if j == 2 else config.leakage,
                        "часов",
                        count,
                    )
                    if count:
                        coverage += weight
                    continue
                selected = bindings[title]
                if selected:
                    coverage += weight
                    print(
                        " ",
                        title,
                        "→",
                        ", ".join(f"{c} [{codes[c]}]" for c in selected),
                    )
                else:
                    candidates = [
                        f"{n} [{codes[c]}]"
                        for c, n in names
                        if re.search(pattern, f"{n} {c}", re.IGNORECASE)
                    ]
                    print(
                        " ",
                        title,
                        "— нет привязки. Кандидаты",
                        ", ".join(candidates) or "отсутствуют",
                    )
            print(f"Покрытие весов по справочнику {coverage}%")
    finally:
        store.close()


if __name__ == "__main__":
    main()
