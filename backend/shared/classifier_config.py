"""Classifier configuration shared by the catalogue importer and the ML runtime."""

import math


def probability(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and 0 <= value <= 1 else None


def validate_head(settings):
    if not isinstance(settings.get("enabled", True), bool):
        raise ValueError("classifier.enabled must be true or false")
    if (
        settings.get("threshold") is not None
        and probability(settings["threshold"]) is None
    ):
        raise ValueError("classifier.threshold: укажите конечное число от 0 до 1")


def classifier_configs(settings):
    if not isinstance(settings, dict):
        raise ValueError("classifier must be an object")
    configs = settings.get("models")
    primary = settings.get("primary_horizon")
    if primary is not None:
        if isinstance(primary, bool) or int(primary) <= 0:
            raise ValueError("classifier.primary_horizon must be positive")
        primary = int(primary)
    if configs is None:
        configs = [settings]
    if not isinstance(configs, list) or not configs:
        raise ValueError("classifier.models must be nonempty")
    if any(not isinstance(item, dict) for item in configs):
        raise ValueError("Each classifier.models item must be an object")
    base = {k: v for k, v in settings.items() if k not in ("models", "primary_horizon")}
    return primary, [{**base, **item} for item in configs]
