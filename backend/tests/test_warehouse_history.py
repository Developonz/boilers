"""Compare compressed transfer against the existing raw OPC reducer."""

import os
import threading
import unittest
from dataclasses import replace
from unittest.mock import patch

import pandas as pd
import psycopg
from data_service import warehouse as wh
from data_service.warehouse_history import read_history


class HistoryTests(unittest.TestCase):
    def test_timeout_halves_only_failed_range(self):
        begin = pd.Timestamp("2026-01-01", tz="UTC")
        task = wh.GapTask(
            1,
            (begin, begin, begin + 4 * wh.HOUR, begin + 4 * wh.HOUR),
            set(),
            set(),
            {"1": {"id": 1}},
        )

        def fetch(source, scope, tasks, *args):
            _, start, finish, _ = tasks[0].window
            if finish - start > 2 * wh.HOUR:
                raise psycopg.errors.QueryCanceled()
            return {1: [finish]}

        with patch("data_service.warehouse_history.compact_history", side_effect=fetch):
            self.assertEqual(
                read_history(None, None, [task], None, threading.Event())[1],
                [begin + 2 * wh.HOUR, begin + 4 * wh.HOUR],
            )

    def test_narrow_to_missing_hours(self):
        start = pd.Timestamp("2026-01-01", tz="UTC")
        end = start + 168 * wh.HOUR
        target = start + 85 * wh.HOUR
        existing = {
            (1, at)
            for at in pd.date_range(start + wh.HOUR, end, freq="h")
            if at != target
        }
        task = wh.GapTask(
            1, (start, start, end, end), existing, set(), {"1": {"id": 1}}
        )
        with patch("data_service.warehouse_history.compact_history") as fetch:
            read_history(None, None, [task], None, threading.Event())
            self.assertEqual(
                fetch.call_args.args[2][0].window[1:3], (target - wh.HOUR, target)
            )
            self.assertEqual(task.window[1:3], (start, end))
            task.existing.add((1, target))
            self.assertEqual(
                read_history(None, None, [task], None, threading.Event()), {1: []}
            )
            fetch.assert_called_once()

    @unittest.skipUnless(os.getenv("TEST_POSTGRES_PORT"), "TEST_POSTGRES_PORT required")
    def test_transfer(self):
        with psycopg.connect(
            host="127.0.0.1",
            port=int(os.environ["TEST_POSTGRES_PORT"]),
            user="postgres",
            dbname="postgres",
            autocommit=True,
        ) as db:
            db.execute("""CREATE TEMP TABLE item_opc(source_system_id int,kod_itemopc int);
                CREATE TEMP TABLE value_opc(source_system_id int,kod_itemopc int,curr_status int,
                    time_value timestamp,curr_value float8, curr_text text);
                INSERT INTO value_opc VALUES
                (151,1,192,'2026-01-01 00:10',10,NULL),(151,1,192,'2026-01-01 00:30',20,NULL),
                (151,1,192,'2026-01-01 00:30',20,NULL),(151,1,192,'2026-01-01 00:51',NULL,NULL),
                (151,1,192,'2026-01-01 01:30',40,NULL),(151,1,192,'2026-01-01 03:00',10,NULL),
                (151,2,192,'2025-12-01',0,'off'),(151,2,192,'2026-01-01 00:45',1,'on'),
                (151,2,192,'2026-01-01 03:00',0,'off'),
                (153,1,192,'2026-01-01 00:59',99,NULL),(151,1,0,'2026-01-01 00:49',99,NULL),
                (151,3,192,'2025-11-01',2,NULL);
                INSERT INTO value_opc SELECT 151,4,192,t,extract(second FROM t),NULL
                FROM generate_series('2026-01-01'::timestamp,'2026-01-01 01:59:59','1 second') t;
                INSERT INTO value_opc SELECT 151,2,192,t,1,'on'
                FROM generate_series('2026-01-01 00:45:01'::timestamp,'2026-01-01 00:59:59','1 second') t""")
            cfg = wh.WarehouseSettings(
                {},
                "pg_temp",
                "Asia/Irkutsk",
                None,
                None,
                10,
                2,
                24,
                7,
                24,
                "",
                group_read=True,
                compact_gaps=True,
            )
            start = pd.Timestamp("2025-12-31 16:00Z")
            end = start + 4 * wh.HOUR
            source = wh.OpcWarehouse(db, cfg)
            tasks = []
            for boiler, codes in [(1, [1, 2, 4]), (2, [3])]:
                channels = {
                    str(i): {
                        "boiler_id": boiler,
                        "id": i,
                        "signal_type": "numeric" if i != 2 else "categorical",
                    }
                    for i in codes
                }
                tasks.append(
                    wh.GapTask(
                        boiler,
                        (start, start, end, end),
                        set(),
                        {end} if boiler == 2 else set(),
                        channels,
                    )
                )
            stop = threading.Event()
            with self.assertLogs(wh.logger, level="INFO") as logs:
                data = read_history(source, 151, tasks, cfg, stop)
            self.assertTrue(
                any("исходных строк 8107, передано 8 " in line for line in logs.output),
                logs.output,
            )
            raw = wh.read_gap_pair(source, 151, tasks, replace(cfg, gap_seeds={}), stop)
            self.assertEqual(sorted(data[1]), sorted(raw[1]))
            self.assertEqual(data[2], [(3, end, 2.0, None)])
            self.assertNotIn(start + 3 * wh.HOUR, [row[1] for row in data[1]])
            db.execute(
                "INSERT INTO value_opc VALUES(151,1,192,'2026-01-01 00:30',21,NULL)"
            )
            with self.assertLogs(wh.logger, level="WARNING") as logs:
                partial = read_history(source, 151, tasks, cfg, stop)
            self.assertIn("конфликт", logs.output[0])
            self.assertEqual(
                sorted(partial[1]), sorted(row for row in data[1] if row[0] != 1)
            )
            self.assertEqual(partial[2], data[2])
