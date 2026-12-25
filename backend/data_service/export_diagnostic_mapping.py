"""Export only confirmed identifiers for the standalone notebook."""

import csv
import os
import sys
from dataclasses import replace

from shared.storage.database import DatabaseSettings, PostgresStore
from shared.telemetry.repair_states import _unit


def main():
    store = PostgresStore(replace(DatabaseSettings.from_env(), manage_schema=False))
    station = os.getenv("DIAGNOSTIC_STATION_ID") or os.getenv("KHD_STATION_ID") or "1"
    try:
        with store.connection() as db:
            rows = db.execute(
                """SELECT b.name,d.item_id,d.kod_itemopc,s.id FROM diagnostic_bindings d
                 JOIN sensors s ON s.id=d.sensor_id AND s.kod_itemopc=d.kod_itemopc
                 JOIN boilers b ON s.boiler_id=b.id JOIN stations st ON b.station_id=st.id
                 WHERE st.external_id=%s ORDER BY b.id,d.item_id""",
                (station,),
            ).fetchall()
        if not rows:
            raise SystemExit("Нет привязок, проверьте журнал data-service")
        writer = csv.writer(sys.stdout)
        writer.writerow(["boiler", "item_id", "kod_itemopc", "sensor_id"])
        for r in rows:
            writer.writerow(
                [int(_unit(r["name"])[2:]), r["item_id"], r["kod_itemopc"], r["id"]]
            )
    finally:
        store.close()


if __name__ == "__main__":
    main()
