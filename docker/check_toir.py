"""Run via docker compose exec -T ml-service python - < docker/check_toir.py."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

import pandas as pd
from shared.storage.database import DatabaseSettings, PostgresStore


def recover_text(data, expected):
    normalized = data.removeprefix(b"\xef\xbb\xbf").replace(b"\r\n", b"\n")
    for newline in (b"\n", b"\r\n"):
        for bom in (b"", b"\xef\xbb\xbf"):
            candidate = bom + normalized.replace(b"\n", newline)
            if hashlib.sha256(candidate).hexdigest() == expected:
                return candidate
    return None


def verify_config(folder, apply):
    path = folder / "config.json"
    marker = folder / "manifest.json"
    if path.is_symlink() or marker.is_symlink():
        return "символическая ссылка, проверить вручную"
    manifest = marker.read_bytes()
    expected = json.loads(manifest)["config.json"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() == expected:
        return "OK"
    candidate = recover_text(data, expected)
    if candidate is None:
        return "нужен исходный экспорт"
    if not apply:
        return "можно восстановить переводы строк или BOM"
    backup = folder / ("config.json.before-" + hashlib.sha256(data).hexdigest()[:16])
    if not backup.exists():
        with backup.open("xb") as out:
            out.write(data)
    if backup.is_symlink() or backup.read_bytes() != data:
        raise ValueError("Конфликт резервной копии")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
        temp = Path(out.name)
        out.write(candidate)
    try:
        shutil.copymode(path, temp)
        if marker.read_bytes() != manifest or path.read_bytes() != data:
            raise ValueError("Экспорт меняется во время проверки")
        if hashlib.sha256(temp.read_bytes()).hexdigest() != expected:
            raise ValueError("Проверка временного файла не пройдена")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return "восстановлено по исходной контрольной сумме"


def models(root, apply):
    counts = Counter()
    for marker in sorted(root.rglob("manifest.json")):
        folder = marker.parent
        if not (folder / "classifier.cbm").exists() and not (folder / "state.joblib").exists():
            continue
        kind = "риск" if (folder / "classifier.cbm").exists() else "регрессор"
        try:
            status = verify_config(folder, apply)
        except (ValueError, OSError, KeyError, TypeError) as error:
            status = str(error)
        counts[kind, status] += 1
        if status != "OK" and counts[kind, status] <= 4:
            print(kind, status, folder)
    if not counts:
        print("В каталоге нет экспортов с manifest.json", root)
    for key, n in counts.items():
        print(*key, n)


def database_report(store, at):
    with store.connection() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        conn.execute("SET LOCAL statement_timeout = '30s'")
        if conn.execute("SELECT to_regclass('repair_snapshots') AS t").fetchone()["t"]:
            stations = conn.execute("SELECT station,max(snapshot_at) AS last FROM repair_snapshots GROUP BY station").fetchall()
            print("Последние снимки до сдвига", stations or "таблица пуста")
        else:
            print("Таблица repair_snapshots отсутствует")
        for r in conn.execute("""SELECT last_error,count(*) AS hours FROM hourly_backfill
                WHERE status='retry' GROUP BY last_error ORDER BY hours DESC LIMIT 6"""):
            print("Повторы", r)
        print("Котёл | час | показания | очередь | КОС / ААКР | причина | сохранённый дашборд")
        for b in conn.execute("""SELECT b.id,b.name,(SELECT max(timestamp) FROM telemetry_hours
                WHERE boiler_id=b.id) AS last FROM boilers b ORDER BY b.id""").fetchall():
            if not b["last"]:
                print(b["name"], "нет локальных часов")
                continue
            last = pd.Timestamp(b["last"])
            hours = [store.timestamp(at)] if at else [last, last - pd.Timedelta(days=20)]
            for hour in hours:
                row = conn.execute("""
                    SELECT (SELECT count(*) FROM sensors WHERE boiler_id=%(b)s AND source_column IS NOT NULL) AS total,
                        (SELECT count(*) FROM sensors s JOIN sensor_measurements m ON m.sensor_id=s.id
                         WHERE s.boiler_id=%(b)s AND s.source_column IS NOT NULL AND m.timestamp=%(t)s
                         AND CASE WHEN s.signal_type='numeric' THEN m.value_numeric IS NOT NULL
                                  ELSE m.value_text IS NOT NULL END) AS present,
                        q.status, latest.* FROM (SELECT 1) base
                    LEFT JOIN hourly_backfill q ON q.boiler_id=%(b)s AND q.timestamp=%(t)s
                    LEFT JOIN LATERAL (
                        SELECT c.reason,r.health_coefficient AS health,
                            CASE WHEN h.dashboard_key IS NULL THEN 'нет'
                              WHEN EXISTS (SELECT 1 FROM telemetry_revision_changes v
                                WHERE v.boiler_id=c.boiler_id AND v.revision>(h.dashboard_source_version->>1)::bigint
                                  AND (v.changed_from IS NULL OR v.changed_from<=c.timestamp)) THEN 'устарел'
                              ELSE 'есть' END AS saved
                        FROM calculations c JOIN model_versions m ON m.id=c.model_version_id
                        LEFT JOIN regressor_results r ON r.calculation_id=c.id
                        LEFT JOIN dashboard_hours h ON h.calculation_id=c.id
                        WHERE c.boiler_id=%(b)s AND c.timestamp=%(t)s AND m.kind='regressor'
                        ORDER BY c.id DESC LIMIT 1
                    ) latest ON true
                """, {"b": b["id"], "t": hour}).fetchone()
                local = pd.Timestamp(hour).tz_convert(store.settings.timezone)
                health = row["health"] if row["saved"] != "устарел" else None
                print(b["name"], f"{local:%d.%m %H:%M}", f"{row['present']}/{row['total']}",
                      row["status"] or "—", health if health is not None else "—",
                      row["reason"] or "—", row["saved"] or "нет", sep=" | ")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--at")
    parser.add_argument("--restore-text", action="store_true")
    args = parser.parse_args()
    print("ML", {k: os.getenv(k) for k in ("KHD_REPAIRS_TABLE", "KHD_REPAIRS_STATION", "REPAIRS_SHIFT_H")})
    try:
        with build_opener(ProxyHandler({})).open("http://data-service:8002/health", timeout=6) as response:
            print("Сервис данных", json.load(response).get("warehouse"))
    except OSError as exc:
        print("Сервис данных недоступен", exc)
    models(Path("/app/models"), args.restore_text)
    db = PostgresStore(replace(DatabaseSettings.from_env(), manage_schema=False))
    try:
        database_report(db, args.at)
    finally:
        db.close()


if __name__ == "__main__":
    main()
