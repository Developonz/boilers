"""Storage for sensor-window risk classification."""

import json
from pathlib import Path


def save_classifier_package(package, path):
    """Keep the previous recoverable model until its replacement is complete."""
    from ..artifacts.training_cache import TrainingCache

    TrainingCache(path).save(package)


def _direct_save_reports(package, folder):
    folder = Path(folder)
    for name, key in [
        ("metrics", "metrics"),
        ("split_summary", "split_summary"),
        ("balance_summary", "balance_summary"),
        ("threshold_search", "threshold_table"),
        ("feature_importance", "importance"),
    ]:
        package[key].to_csv(folder / (name + ".csv"), index=False, encoding="utf-8-sig")
    package["schema"].to_csv(folder / "feature_schema.csv", index=False, encoding="utf-8-sig")
    package["predictions"].to_parquet(folder / "test_predictions.parquet")
    if "validation_predictions" in package:
        package["validation_predictions"].to_parquet(folder / "validation_predictions.parquet")
    if "alarm_search" in package:
        package["alarm_search"].to_csv(
            folder / "alarm_threshold_search.csv", index=False, encoding="utf-8-sig"
        )
    (folder / "settings.json").write_text(
        json.dumps(
            dict(
                options=package["options"],
                boundaries=package["boundaries"],
                threshold=package["threshold"],
                threshold_status=package["threshold_status"],
                thresholds=package.get("thresholds"),
                feature_columns=package["columns"],
                categorical_columns=package["categorical"],
                dropped_columns=package["dropped_columns"],
                score_status=package["score_status"],
                training_purpose=package.get("training_purpose", "evaluation"),
                available_at=package["available_at"],
                alarm_step=package.get("alarm_step", "1h"),
                train_prevalence=package.get("train_prevalence"),
                validation_selection=package.get("validation_selection"),
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _experiment_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    temporary.replace(path)
