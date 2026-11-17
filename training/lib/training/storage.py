"""Atomic experiment artifacts and current execution status."""

import json
import os
from pathlib import Path

import pandas as pd

from ..artifacts.storage import atomic_dump

__all__ = ["atomic_dump", "write_update_reports", "StatusLedger"]


def write_update_reports(dest, rows):
    pd.DataFrame(rows).to_json(
        dest / "updates.json", orient="records", indent=2, force_ascii=False, date_format="iso"
    )
    calibration = []
    targets = []
    sensor_calibration = []
    admission = []
    vectors = []
    for row in rows:
        admission.extend(
            (
                dict(month=row.get("cutoff"), unit=unit, status=row.get("status"), **values)
                for unit, values in row.get("admission_by_unit", {}).items()
            )
        )
        vectors.extend(
            (
                dict(month=row.get("cutoff"), **item)
                for item in row.get("complete_vector_missingness", [])
            )
        )
        for unit, views in row.get("calibration_by_unit", {}).items():
            for view, budgets in views.items():
                for budget, details in budgets.items():
                    calibration.append(
                        {
                            **details,
                            "month": row.get("cutoff"),
                            "unit": unit,
                            "view": view,
                            "budget": budget,
                            "calibration_start": row.get("calibration_start"),
                        }
                    )
        for sensor, details in row.get("target_errors", {}).items():
            targets.append(
                dict(
                    month=row.get("cutoff"), sensor=sensor, accepted=row.get("accepted"), **details
                )
            )
        sensor_calibration.extend(
            (
                dict(month=row.get("cutoff"), **d)
                for d in row.get("calibration_sensor_diagnostics", [])
            )
        )
    pd.DataFrame(calibration).to_csv(
        dest / "calibration_diagnostics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(targets).to_csv(
        dest / "target_update_diagnostics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(sensor_calibration).to_csv(
        dest / "calibration_sensor_diagnostics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(admission).to_csv(
        dest / "admission_diagnostics.csv", index=False, encoding="utf-8-sig"
    )
    if vectors:
        pd.DataFrame(vectors).to_csv(
            dest / "complete_vector_missingness.csv", index=False, encoding="utf-8-sig"
        )


class StatusLedger:
    """One mutable status list, durably published after each transition."""

    def __init__(self, root, rows):
        self.root = Path(root)
        self.rows = rows

    def write(self, **value):
        name = value["experiment"]
        for row in self.rows:
            if row["experiment"] == name and ("unit" not in value or row["unit"] == value["unit"]):
                row.update(value)
        path = self.root / "status.csv"
        temporary = path.with_suffix(".csv.tmp")
        pd.DataFrame(self.rows).to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
        dest = self.root / "experiments" / name
        if dest.is_dir():
            temporary = dest / "status.json.tmp"
            temporary.write_text(
                json.dumps(
                    [r for r in self.rows if r["experiment"] == name],
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
            os.replace(temporary, dest / "status.json")

    @staticmethod
    def mark_interrupted(root, exc):
        """Mark unfinished rows atomically; ready models and completed rows survive."""
        path = Path(root) / "status.csv"
        if path.exists():
            status = pd.read_csv(path)
            waiting = status.status.isin(["running", "planned"])
            status["reason"] = status.get("reason", pd.Series("", index=status.index)).astype(
                "string"
            )
            status.loc[waiting, "status"] = (
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "aborted"
            )
            status.loc[waiting, "reason"] = type(exc).__name__ + ": " + str(exc)
            tmp = path.with_suffix(".csv.tmp")
            status.to_csv(tmp, index=False, encoding="utf-8-sig")
            os.replace(tmp, path)
            for name, rows in status.groupby("experiment"):
                dest = path.parent / "experiments" / name
                if dest.is_dir():
                    tmp = dest / "status.json.tmp"
                    tmp.write_text(
                        rows.to_json(orient="records", force_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    os.replace(tmp, dest / "status.json")
