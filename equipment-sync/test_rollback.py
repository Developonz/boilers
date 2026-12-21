import sqlite3
import unittest
from copy import deepcopy
from unittest.mock import patch

import rollback
from test_sync import fixture


class RevertTest(unittest.TestCase):
    def setUp(self):
        self.before = fixture()
        self.after = deepcopy(self.before)
        self.after["equipment"][0].update(external_id="000036488", name="Вентилятор")
        self.after["equipment"].append(
            {"id": 4, "boiler_id": 5, "external_id": "000005678", "name": "Двигатель"}
        )
        self.after["links"][1]["equipment_id"] = 4

    def test_refuses_drift(self):
        later = deepcopy(self.after)
        later["equipment"][0]["name"] = "Новая правка"
        with self.assertRaises(ValueError):
            rollback.inverse(self.before, self.after, later)

    def test_revert_and_reference_conflict(self):
        plan = rollback.inverse(self.before, self.after, self.after)
        self.assertEqual(plan["changed"], [5])
        with sqlite3.connect(":memory:") as db:
            self.addCleanup(db.close)
            db.executescript("""
                PRAGMA foreign_keys=ON;
                CREATE TABLE equipment(id INTEGER PRIMARY KEY, boiler_id INT,external_id TEXT,name TEXT);
                CREATE TABLE sensor_equipment(sensor_id INT,equipment_id INT REFERENCES equipment(id));
                CREATE TABLE reviews(equipment_id INT REFERENCES equipment(id));
            """)
            db.executemany(
                "INSERT INTO equipment VALUES (:id,:boiler_id,:external_id,:name)",
                self.after["equipment"],
            )
            db.executemany(
                "INSERT INTO sensor_equipment VALUES (:sensor_id,:equipment_id)",
                self.after["links"],
            )
            db.execute("INSERT INTO reviews VALUES (4)")
            db.commit()
            db.row_factory = sqlite3.Row

            def snapshot(conn, station):
                return {
                    **self.before,
                    "equipment": [
                        dict(r)
                        for r in conn.execute("SELECT * FROM equipment ORDER BY id")
                    ],
                    "links": [
                        dict(r)
                        for r in conn.execute(
                            "SELECT * FROM sensor_equipment ORDER BY sensor_id,equipment_id"
                        )
                    ],
                }

            def batch(conn, statement, rows):
                conn.executemany(statement.replace("%s", "?"), rows)

            with (
                patch("database.batch", batch),
                patch("database.read_state", snapshot),
                patch("database.invalidate") as notify,
            ):
                with self.assertRaises(sqlite3.IntegrityError), db:
                    rollback.restore(db, plan, "1", self.before)
                self.assertEqual(snapshot(db, "1"), self.after)
                db.execute("DELETE FROM reviews")
                with db:
                    rollback.restore(db, plan, "1", self.before)
                self.assertEqual(snapshot(db, "1"), self.before)
                notify.assert_called_once_with(db, [5])
