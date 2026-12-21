"""Persist regressor evaluations and apply expert decisions to their presentation."""

import math
import threading
from collections import OrderedDict

from shared.model_packages.identity import artifact_identity
from ml_service.regression.service import regressor_settings
from shared.storage.database import DatabaseUnavailable
from shared.storage.keys import digest
from shared.storage.reviews import review_json
from shared.telemetry.fingerprints import frame_identity


class DashboardPersistence:
    def __init__(self, store, sensor_catalog=None):
        self.store = store
        self.sensor_catalog = sensor_catalog
        self._known_reviews = OrderedDict()
        self._review_lock = threading.Lock()

    @staticmethod
    def _decorate(parameter, review):
        parameter["expertReview"] = review
        parameter["alarmSuppressed"] = bool(review and review["decision"] == "rejected")
        parameter["rawRiskLevel"] = parameter["riskLevel"]
        if parameter["alarmSuppressed"]:
            parameter["riskLevel"] = "N"

    @staticmethod
    def detector_key(bundle, boiler):
        lm = bundle["ev"].lm
        return digest(
            [
                getattr(lm, "artifact_key", None) or artifact_identity(lm.folder),
                lm.cfg,
                boiler.service.view_name,
            ]
        )

    def annotate(self, bundle, boiler, apply_reviews=True):
        """Copy presentation only. Never mutate cached regression errors, KTS or risk."""
        result = {**bundle, "parameters": {k: dict(p) for k, p in bundle["parameters"].items()}}
        result["storage"] = {"status": "disabled", "reason": "PostgreSQL не настроен"}
        if not self.store.enabled:
            return result
        ev = bundle["ev"]
        model_key = self.detector_key(bundle, boiler)
        try:
            self.store.initialize()
            if not hasattr(ev, "_postgres_input_key"):
                fingerprint = getattr(boiler.service, "input_fingerprint", None)
                ev._postgres_input_key = (fingerprint(ev) if fingerprint is not None
                                          else frame_identity(ev.hist, ev.at))
            parameters = []
            for p in bundle["parameters"].values():
                sensor_id = (
                    self.sensor_catalog(p["column"], bundle["prefix"])
                    if self.sensor_catalog
                    else None
                )
                evaluation = ev.sensors.get(p["column"])
                value = (
                    evaluation.ratio if evaluation is not None and evaluation.evaluated else None
                )
                parameters.append(
                    dict(
                        column=p["column"],
                        name=p["name"],
                        sensor_id=sensor_id,
                        equipment=p.get("equipment", []),
                        deviation=float(value)
                        if value is not None and math.isfinite(value)
                        else None,
                        unit=(getattr(ev.lm, "declared_units", {}).get(p["column"])
                              if getattr(ev.lm, "inference_paused", False) else p.get("unit")),
                        signal_type='categorical' if p.get('type') == 'categorical' else 'numeric',
                    )
                )
            input_key = ev._postgres_input_key
            cfg = ev.lm.cfg
            details = {
                'artifact_hash': getattr(ev.lm, 'artifact_key', None) or artifact_identity(ev.lm.folder),
                'method': cfg.get('method') or cfg.get('title') or 'regressor',
                'available_at': cfg.get('available_at') or cfg.get('trained_until'),
                'metadata': dict(view=boiler.service.view_name),
                'settings': regressor_settings(boiler.service),
                'status': 'ok' if ev.ratio_now is not None else 'no_estimate',
                'reason': getattr(ev, 'not_scored_reason', None),
                'result': dict(score=getattr(ev, 'score_now', None),
                    threshold=getattr(ev, 'threshold_now', None),
                    health_coefficient=getattr(ev, 'health_now', None),
                    is_anomaly=bool(ev.alarm_now) if ev.ratio_now is not None else None),
            }
            records = self.store.observations(
                boiler.key,
                (boiler.tpp["name"], boiler.unit["name"], boiler.unit.get("description")),
                ev.at,
                model_key,
                input_key,
                parameters,
                details=details,
            )
            reviews = (
                {r["sensor_id"]: review_json(r) for r in self.store.reviews(boiler.key, model_key)}
                if apply_reviews
                else {}
            )
            for p in result["parameters"].values():
                observations = records.get(p["column"], [])
                p["observations"] = observations
                self._decorate(
                    p, reviews.get(observations[0]["sensor_id"]) if observations else None
                )
            with self._review_lock:
                if not apply_reviews:
                    result["storage"] = {"status": "ok", "modelKey": model_key,
                        'calculationId': next((r['calculation_id'] for rows in records.values() for r in rows), None)}
                    result["states"] = [
                        result["parameters"].get(p["name"], p) for p in bundle.get("states", [])
                    ]
                    return result
                self._known_reviews[(boiler.key, model_key)] = {
                    p["column"]: p["expertReview"] for p in result["parameters"].values()
                }
                self._known_reviews.move_to_end((boiler.key, model_key))
                while len(self._known_reviews) > 64:
                    self._known_reviews.popitem(last=False)
            result["storage"] = {"status": "ok", "modelKey": model_key,
                'calculationId': next((r['calculation_id'] for rows in records.values() for r in rows), None)}
        except DatabaseUnavailable as exc:
            result["storage"] = {"status": "unavailable", "reason": str(exc)}
            with self._review_lock:
                known = self._known_reviews.get((boiler.key, model_key))
            if known is not None:
                for p in result["parameters"].values():
                    self._decorate(p, known.get(p["column"]))
                result["storage"]["reason"] += (
                    " Использованы последние известные решения экспертов."
                )
                # Do not attach old observation IDs to a different hour: writes stay disabled.
        result["states"] = [
            result["parameters"].get(p["name"], p) for p in bundle.get("states", [])
        ]
        return result
