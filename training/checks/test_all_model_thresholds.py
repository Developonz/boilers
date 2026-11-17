"""Full supported model/scenario matrix, all threshold methods and budgets."""

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import joblib
import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "checks")]
from lib.alarms.scoring import alarm_stream, evaluate, view_policy
from lib.alarms.thresholds import split_view
from lib.artifacts.detector_bundle import export
from lib.config import experiments, load
from lib.inference.runtime import Model
from lib.preprocessing.catalog import load_sources
from lib.preprocessing.datasets import align_contexts, transfer_preparation
from lib.threads import numerical_threads
from lib.training.pipeline import score_month, update_at
from test_runtime_performance import fixture


def sources(folder):
    cfg = fixture(folder)
    source = Path(cfg["data_root"]) / "К-1" / "hourly.parquet"
    frame = pd.read_parquet(source)
    t = np.arange(len(frame))
    frame["contact"] = (t % 360 >= 330).astype(float)
    frame.to_parquet(source, index=False)
    book = openpyxl.load_workbook(cfg["sensor_file"])
    sheet = book["К-1"]
    sheet.append(["contact", "проверять", "contact", ""])
    copy = book.copy_worksheet(sheet)
    copy.title = "К-2"
    book.save(cfg["sensor_file"])
    donor = Path(cfg["data_root"]) / "К-2"
    donor.mkdir()
    second = frame.copy()
    second["temperature"] += 0.3
    second["pressure"] += 0.02
    second.to_parquet(donor / "hourly.parquet", index=False)
    Path(cfg["sensor_rules"]).write_text(
        json.dumps(
            {
                "sensors": {
                    "temperature": {"group": "temperature"},
                    "pressure": {"group": "pressure"},
                    "contact": {"kind": "rare"},
                }
            }
        ),
        encoding="utf-8",
    )
    return load(
        overrides={
            **cfg,
            "groups": {"test": ["К-1", "К-2"]},
            "models": [
                "analogs",
                "AAKR",
                "MSET",
                "CatBoost",
                "HistGradientBoosting",
                "CatBoostMulti",
                "CatBoostCorrection",
            ],
            "feature_sets": ["conditions", "related", "forecast"],
            "horizons": [1, 6],
            "scenarios": ["local", "pooled", "transfer"],
            "threads": 2,
            "cb_initial_trees": 3,
            "threshold_policy": dict(
                min_fit_rows=24,
                min_conformal_rows=24,
                min_budget_rows=24,
                min_regime_rows=4,
                iterations=3,
                quantile=0.9,
                load_bins=2,
            ),
        }
    )


class AllModelThresholdsTests(unittest.TestCase):
    def test_226_targets_shared_and_classic_models(self):
        with tempfile.TemporaryDirectory() as tmp, numerical_threads(2):
            cfg = sources(tmp)
            path = Path(cfg["data_root"]) / "К-1" / "hourly.parquet"
            data = pd.read_parquet(path)
            t = np.arange(len(data))
            extra = {}
            book = openpyxl.load_workbook(cfg["sensor_file"])
            sheet = book["К-1"]
            for number in range(223):
                name = f"target_{number:03d}"
                extra[name] = (
                    number
                    + (0.1 + number / 200) * data.load.to_numpy()
                    + 0.02 * np.sin(t / (10 + number))
                )
                sheet.append([name, "проверять", name, "C"])
            book.save(cfg["sensor_file"])
            pd.concat([data, pd.DataFrame(extra)], axis=1).to_parquet(path, index=False)
            cfg = load(
                overrides={
                    **cfg,
                    "groups": {"test": ["К-1"]},
                    "scenarios": ["local"],
                    "models": ["AAKR", "MSET", "CatBoostMulti"],
                    "feature_sets": ["conditions", "related"],
                }
            )
            contexts, _ = load_sources(cfg)
            self.assertEqual(len(contexts["К-1"]["targets"]), 226)
            for spec in experiments(cfg):
                with self.subTest(method=spec["method"], variant=spec["variant"]):
                    print(f"226 targets {spec['method']}/{spec['variant']}", flush=True)
                    state, audit = update_at(contexts, spec, pd.Timestamp("2024-03-01"), cfg)
                    self.assertIsNotNone(state, audit)
                    state, audit = update_at(contexts, spec, pd.Timestamp("2024-04-01"), cfg, state)
                    self.assertIsNotNone(state, audit)
                    self.assertEqual(len(state["model"].targets), 226)
                    month = score_month(
                        state,
                        contexts["К-1"],
                        spec,
                        cfg,
                        pd.Timestamp("2024-04-01"),
                        pd.Timestamp("2024-05-01"),
                        with_features=False,
                    )
                    self.assertEqual(len(month["predictions"].columns), 226)
                    for view, d in month["views"].items():
                        self.assertTrue(d.score.notna().any(), view)
                        for budget in cfg["alarm_budgets"]:
                            self.assertTrue(np.isfinite(d["threshold_budget_" + str(budget)]).all())
                    folder = Path(tmp) / "wide_export" / spec["method"] / spec["variant"]
                    export(state, contexts["К-1"], spec, cfg, folder)
                    result = Model(folder).score(
                        contexts["К-1"]["frame"], period_start="2024-04-01"
                    )
                    self.assertEqual(len(result.expected.columns.get_level_values(0).unique()), 226)

    def test_default_threshold_parameters_for_every_model(self):
        records = []
        with tempfile.TemporaryDirectory() as tmp, numerical_threads(2):
            cfg = sources(tmp)
            cfg = load(
                overrides={
                    **cfg,
                    "groups": {"test": ["К-1"]},
                    "scenarios": ["local"],
                    "threshold_policy": {},
                }
            )
            path = Path(cfg["data_root"]) / "К-1" / "hourly.parquet"
            data = pd.read_parquet(path)
            data = pd.concat([data, data], ignore_index=True)
            data["TimeValue"] = pd.date_range("2024-01-01", periods=len(data), freq="h")
            data.to_parquet(path, index=False)
            contexts, _ = load_sources(cfg)
            cases = list(experiments(cfg))
            self.assertEqual(len(cases), 17)
            for number, spec in enumerate(cases, 1):
                with self.subTest(
                    method=spec["method"], variant=spec["variant"], horizon=spec["horizon"]
                ):
                    print(
                        f"default {number}/17 {spec['method']}/{spec['variant']}/{spec['horizon']}",
                        flush=True,
                    )
                    state, audit = update_at(contexts, spec, pd.Timestamp("2024-06-01"), cfg)
                    self.assertIsNotNone(state, audit)
                    for policy in ("regime", "quantile", "conformal"):
                        self.assertTrue(
                            state["adaptive_thresholds"]["К-1"]["mean::instant"][policy][
                                "available"
                            ],
                            audit,
                        )
                    month = score_month(
                        state,
                        contexts["К-1"],
                        spec,
                        cfg,
                        pd.Timestamp("2024-06-01"),
                        pd.Timestamp("2024-07-01"),
                        with_features=False,
                    )
                    for view, budgets in state["thresholds"]["К-1"].items():
                        for budget, meta in budgets.items():
                            self.assertTrue(np.isfinite(meta["threshold"]))
                            self.assertNotEqual(meta["status"], "fallback_threshold_model_error")
                            self.assertTrue(
                                np.isfinite(
                                    month["views"][view]["threshold_budget_" + budget]
                                ).all()
                            )
                            records.append(
                                dict(
                                    method=spec["method"],
                                    variant=spec["variant"],
                                    horizon=spec["horizon"],
                                    view=view,
                                    budget=budget,
                                    status=meta["status"],
                                    fit_rows=meta.get("fit_rows"),
                                    conformal_rows=meta.get("conformal_rows"),
                                )
                            )
            if os.environ.get("MODEL_MATRIX_OUTPUT"):
                folder = Path(os.environ["MODEL_MATRIX_OUTPUT"])
                folder.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(records).to_csv(
                    folder / "default_thresholds.csv", index=False, encoding="utf-8-sig"
                )

    def test_full_lifecycle_matrix(self):
        records = []
        exports = []
        started = time.perf_counter()
        report = (
            Path(os.environ["MODEL_MATRIX_OUTPUT"])
            if os.environ.get("MODEL_MATRIX_OUTPUT")
            else None
        )
        with tempfile.TemporaryDirectory() as tmp, numerical_threads(2):
            cfg = sources(tmp)
            contexts, issues = load_sources(cfg)
            self.assertFalse(issues)
            cases = list(experiments(cfg))
            self.assertEqual(len(cases), 85)
            first_case = int(os.environ.get("MODEL_MATRIX_START", "1"))
            last_case = int(os.environ.get("MODEL_MATRIX_END", str(len(cases))))
            if not 1 <= first_case <= last_case <= len(cases):
                raise ValueError("MODEL_MATRIX_START/END must select a nonempty range within 1..85")
            expected_exports = sum(len(s["recipients"]) for s in cases[first_case - 1 : last_case])
            raw_files = {}
            for unit, c in contexts.items():
                path = Path(tmp) / (unit + ".parquet")
                c["frame"].to_parquet(path)
                raw_files[unit] = str(path)
            for number, spec in enumerate(cases, 1):
                if not first_case <= number <= last_case:
                    continue
                label = f"{spec['method']}/{spec['variant']}/{spec['horizon']}/{spec['scenario']}/{'+'.join(spec['sources'])}"
                print(f"{number}/{len(cases)} {label}", flush=True)
                with self.subTest(case=label):
                    try:
                        members = list(dict.fromkeys(spec["sources"] + spec["recipients"]))
                        selected = (
                            align_contexts(contexts, members)
                            if spec["scenario"] != "local"
                            else {u: contexts[u] for u in members}
                        )
                        selected = transfer_preparation(selected, spec, cfg)
                        with redirect_stdout(io.StringIO()):
                            initial, audit = update_at(
                                selected, spec, pd.Timestamp("2024-03-01"), cfg
                            )
                        self.assertIsNotNone(initial, audit)
                        # A real serialization boundary between initial fit and continuation.
                        checkpoint = Path(tmp) / "checkpoint.joblib"
                        joblib.dump(initial, checkpoint)
                        previous = joblib.load(checkpoint)
                        with redirect_stdout(io.StringIO()):
                            state, audit = update_at(
                                selected, spec, pd.Timestamp("2024-04-01"), cfg, previous
                            )
                        self.assertIsNotNone(state, audit)
                        self.assertNotIn(
                            audit["status"], ["initial", "unsafe_retracted_normal_history"]
                        )
                        self.assertFalse(
                            set(state["ingested"]) & set(state["reserved_calibration"])
                        )
                        self.assertFalse(set(state["ingested"]) & set(state["reserved_validation"]))
                        for unit, views in state["thresholds"].items():
                            for view, budgets in views.items():
                                self.assertEqual(set(budgets), {"0.5", "1.0", "2.0"})
                                self.assertNotIn(
                                    "fallback_threshold_model_error",
                                    {m["status"] for m in budgets.values()},
                                )
                            for policy in ("regime", "quantile", "conformal"):
                                self.assertTrue(
                                    state["adaptive_thresholds"][unit]["mean::instant"][policy][
                                        "available"
                                    ]
                                )
                        for unit in spec["recipients"]:
                            c = selected[unit]
                            cutoff = pd.Timestamp("2024-04-01")
                            end = pd.Timestamp("2024-05-01")
                            month = score_month(
                                state, c, spec, cfg, cutoff, end, with_features=False
                            )
                            base_names = {v for v in month["views"] if split_view(v)[0] == "global"}
                            self.assertIn("rare_changes::event", base_names)
                            expected = {
                                v if p == "global" else p + "::" + v
                                for v in base_names
                                if not v.endswith("::event")
                                for p in ("global", "regime", "quantile", "conformal")
                            } | {"rare_changes::event"}
                            self.assertEqual(set(month["views"]), expected)
                            folder = Path(tmp) / "exports" / str(number) / unit
                            export(state, c, spec, cfg, folder)
                            runtime = Model(folder)
                            for budget in cfg["alarm_budgets"]:
                                runtime.config["alarm_budget"] = budget
                                result = runtime.score(
                                    c["frame"].loc[: end - pd.Timedelta(cfg["step"])],
                                    period_start=cutoff,
                                )
                                for view, d in month["views"].items():
                                    key = "threshold_budget_" + str(budget)
                                    threshold = d[key]
                                    self.assertTrue(np.isfinite(threshold).all(), view)
                                    self.assertTrue(threshold.gt(0).all(), view)
                                    pd.testing.assert_series_equal(
                                        result.hourly[(view, "порог")].reindex(d.index),
                                        threshold,
                                        check_names=False,
                                        check_freq=False,
                                    )
                                    pd.testing.assert_series_equal(
                                        result.hourly[(view, "сглаженная")].reindex(d.index),
                                        d.smoothed,
                                        check_names=False,
                                        check_freq=False,
                                        rtol=1e-8,
                                        atol=1e-8,
                                    )
                                    ratio = d.smoothed / threshold
                                    full_ratio = result.hourly[(view, "отношение")]
                                    np.testing.assert_allclose(
                                        full_ratio.reindex(d.index),
                                        ratio,
                                        rtol=1e-8,
                                        atol=1e-8,
                                        equal_nan=True,
                                    )
                                    stream, _ = alarm_stream(
                                        full_ratio, view_policy(runtime.config, view)
                                    )
                                    pd.testing.assert_series_equal(
                                        result.hourly[(view, "тревога")],
                                        stream.active,
                                        check_names=False,
                                    )
                                    metric, _ = evaluate(
                                        d.assign(
                                            ratio=ratio,
                                            active=stream.active.reindex(d.index),
                                            notification=stream.notification.reindex(d.index),
                                        ),
                                        c["events"],
                                        cfg,
                                        start=cutoff,
                                    )
                                    if view == "rare_changes::event":
                                        self.assertTrue(threshold.eq(0.5).all())
                                    records.append(
                                        dict(
                                            case=number,
                                            method=spec["method"],
                                            variant=spec["variant"],
                                            horizon=spec["horizon"],
                                            scenario=spec["scenario"],
                                            sources="+".join(spec["sources"]),
                                            unit=unit,
                                            update_status=audit["status"],
                                            view=view,
                                            threshold_method=split_view(view)[0],
                                            budget=budget,
                                            rows=len(d),
                                            scored=int(d.score.notna().sum()),
                                            threshold_min=float(threshold.min()),
                                            threshold_max=float(threshold.max()),
                                            fallback_fraction=float(
                                                d["threshold_status_budget_" + str(budget)]
                                                .str.contains("fallback")
                                                .mean()
                                            ),
                                            recall=metric["recall"],
                                            precision=metric["precision"],
                                            status="passed",
                                        )
                                    )
                            exports.append(
                                dict(
                                    folder=str(folder),
                                    raw=raw_files[unit],
                                    start=str(cutoff),
                                    views=len(expected),
                                )
                            )
                    except Exception as exc:
                        records.append(
                            dict(
                                case=number,
                                method=spec["method"],
                                variant=spec["variant"],
                                horizon=spec["horizon"],
                                scenario=spec["scenario"],
                                sources="+".join(spec["sources"]),
                                status="failed",
                                problem=type(exc).__name__ + ": " + str(exc),
                            )
                        )
                        raise
                    finally:
                        if report:
                            report.mkdir(parents=True, exist_ok=True)
                            pd.DataFrame(records).to_csv(
                                report / "all_models_thresholds.csv",
                                index=False,
                                encoding="utf-8-sig",
                            )
            # Use the export's own model.py in a fresh process, with no training imports.
            index = Path(tmp) / "exports.json"
            index.write_text(json.dumps(exports, ensure_ascii=False), encoding="utf-8")
            program = """import importlib.util,json,sys
from pathlib import Path
import pandas as pd
rows=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
for row in rows:
 p=Path(row['folder'])/'model.py'
 spec=importlib.util.spec_from_file_location('portable_loader',p)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 model=module.load()
 result=model.score(pd.read_parquet(row['raw']),period_start=row['start'])
 assert len(result.hourly.columns.get_level_values(0).unique())==row['views']
 assert result.hourly[('mean::instant','отношение')].notna().any()
print('portable_exports',len(rows))
"""
            process = subprocess.run(
                [sys.executable, "-X", "utf8", "-c", program, str(index)],
                cwd=tmp,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=240,
            )
            self.assertEqual(process.returncode, 0, process.stderr[-6000:])
            self.assertEqual(len(exports), expected_exports)
            if report:
                summary = dict(
                    experiments=last_case - first_case + 1,
                    case_range=[first_case, last_case],
                    recipient_exports=len(exports),
                    comparisons=len(records),
                    failures=sum(r["status"] == "failed" for r in records),
                    elapsed_seconds=round(time.perf_counter() - started, 2),
                    portable_stdout=process.stdout.strip(),
                )
                (report / "summary.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
                )


if __name__ == "__main__":
    unittest.main()
