"""Public risk APIs, loaded on demand without importing notebook presentation."""

from importlib import import_module

_EXPORTS = {
    "direct_alarm_evaluate": (".alarms", "direct_alarm_evaluate"),
    "direct_event_report": (".alarms", "direct_event_report"),
    "cached_direct_labels": (".cache", "cached_direct_labels"),
    "experiment_columns": (".cache", "experiment_columns"),
    "load_experiment_features": (".cache", "load_experiment_features"),
    "prepare_direct_cache": (".cache", "prepare_direct_cache"),
    "trim_direct_contexts": (".cache", "trim_direct_contexts"),
    "direct_dataset": (".dataset", "direct_dataset"),
    "direct_report_summary": (".evaluation", "direct_report_summary"),
    "DirectExperimentSuite": (".experiments", "DirectExperimentSuite"),
    "experiment_families": (".experiments", "experiment_families"),
    "run_direct_suite": (".experiments", "run_direct_suite"),
    "select_validation_variants": (".experiments", "select_validation_variants"),
    "SensorWindowFeatures": (".features", "SensorWindowFeatures"),
    "_direct_category": (".features", "_direct_category"),
    "_direct_slope": (".features", "_direct_slope"),
    "direct_features": (".features", "direct_features"),
    "direct_native": (".features", "direct_native"),
    "adaptive_direct_fold": (".folds", "adaptive_direct_fold"),
    "rolling_direct_folds": (".folds", "rolling_direct_folds"),
    "rolling_policy": (".folds", "rolling_policy"),
    "direct_predict": (".inference", "direct_predict"),
    "direct_metrics": (".metrics", "direct_metrics"),
    "DIRECT_DEFAULTS": (".options", "DIRECT_DEFAULTS"),
    "direct_options": (".options", "direct_options"),
    "_direct_figure_html": ("..reporting.classifier", "_direct_figure_html"),
    "direct_nonzero_importance": ("..reporting.classifier", "direct_nonzero_importance"),
    "direct_plot_segments": ("..reporting.classifier", "direct_plot_segments"),
    "direct_report_html": ("..reporting.classifier", "direct_report_html"),
    "direct_standard_report": ("..reporting.classifier", "direct_standard_report"),
    "direct_table_html": ("..reporting.classifier", "direct_table_html"),
    "_direct_masks": (".splitting", "_direct_masks"),
    "_direct_stratified_positions": (".splitting", "_direct_stratified_positions"),
    "direct_balance": (".splitting", "direct_balance"),
    "direct_split": (".splitting", "direct_split"),
    "_direct_save_reports": (".storage", "_direct_save_reports"),
    "_experiment_json": (".storage", "_experiment_json"),
    "aggregate_direct_folds": ("..reporting.classifier_suite", "aggregate_direct_folds"),
    "combined_direct_report": ("..reporting.classifier_suite", "combined_direct_report"),
    "direct_rolling_alarm_summary": (
        "..reporting.classifier_suite",
        "direct_rolling_alarm_summary",
    ),
    "render_direct_suite": ("..reporting.classifier_suite", "render_direct_suite"),
    "direct_alarm_thresholds": (".thresholds", "direct_alarm_thresholds"),
    "direct_threshold": (".thresholds", "direct_threshold"),
    "direct_thresholds": (".thresholds", "direct_thresholds"),
    "DirectRiskClassifier": (".training", "DirectRiskClassifier"),
    "direct_fit": (".training", "direct_fit"),
}
__all__ = [name for name in _EXPORTS if not name.startswith("_")]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
