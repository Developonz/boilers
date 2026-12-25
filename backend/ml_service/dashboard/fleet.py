"""Fleet assembly from independent boiler calculation jobs."""

from __future__ import annotations

import time

from fastapi import HTTPException

from ml_service.jobs.queue import CalculationBusy
from shared.storage.database import DatabaseUnavailable
from shared.telemetry.access import telemetry_moment

from .views import (
    _average,
    _sum_or_none,
    aggregate_trend,
    data_source_label,
    empty_unit,
    station_overview,
)


class FleetOverview:
    def __init__(self, fleet, presenter):
        self.fleet = fleet
        self.presenter = presenter

    def progressive_fleet(self, run, *, retry_deferred=False):
        """Render only finished jobs; pending boilers keep their places in the view."""
        units_by_station, alerts, notices, ranges = {}, [], [], []
        counts = dict(ready=0, failed=0, running=0, queued=0, cancelled=0)
        jobs = {
            key: ("queued" if retry_deferred and job.retryable else job.status, job.future)
            for key, job in run.jobs.copy().items()
        }
        snapshots = {key: future.result() for key, (status, future) in jobs.items() if status == "ready"}
        review_versions = [
            dict(
                tpp_id=key[0],
                boiler_id=key[1],
                model_key=snapshot["_review_model_key"],
            )
            for key, snapshot in snapshots.items()
            if snapshot.get("_review_model_key")
        ]
        fleet_reviews = {}
        review_read_failed = False
        if self.presenter.store.enabled and review_versions:
            try:
                for row in self.presenter.store.snapshot_reviews(review_versions):
                    fleet_reviews.setdefault((row["tpp_id"], row["boiler_id"], row["model_key"]), {})[
                        row["sensor_id"]
                    ] = row
            except DatabaseUnavailable:
                review_read_failed = True
        for boiler in self.fleet.boilers:
            status, future = jobs[boiler.key]
            counts[status] += 1
            if status == "ready":
                snapshot = snapshots[boiler.key]
                reviews = (
                    None
                    if review_read_failed
                    else fleet_reviews.get((*boiler.key, snapshot.get("_review_model_key")), {})
                )
                payload = (
                    self.presenter.present_fleet_snapshot(snapshot, boiler, reviews)
                    if snapshot.get("_boiler_key")
                    else snapshot
                )
                unit = dict(payload["unit"], calculationStatus="ready")
                data_range = payload.get("overview", {}).get("dataRange")
                if data_range:
                    ranges.append(data_range)
                for alert in payload.get("alerts", []):
                    alerts.append(
                        dict(
                            alert,
                            id=f"{boiler.tpp['id']}-{unit['id']}-{alert['id']}",
                            stationId=boiler.tpp["id"],
                            stationName=boiler.tpp["name"],
                            unitId=unit["id"],
                            unitName=unit["name"],
                            severity="critical" if alert["riskLevel"] == "A" else "warning",
                            title=alert["parameter"],
                            time=unit.get("lastUpdate"),
                        )
                    )
            else:
                error = None
                if status == "failed":
                    exc = future.exception()
                    if isinstance(exc, HTTPException):
                        error = str(exc.detail)
                    elif isinstance(exc, CalculationBusy):
                        error = str(exc)
                    else:
                        error = "Ошибка расчёта котла"
                    notices.append(f"{boiler.tpp['name']} / {boiler.unit['name']}: {error}")
                unit = dict(empty_unit(boiler.unit, error), calculationStatus=status)
                try:
                    moment, _ = telemetry_moment(boiler.service.hourly_path, run.at)
                    unit.update(self.presenter.repairs.lookup(boiler.tpp, boiler.unit, moment))
                except (OSError, ValueError, RuntimeError, AttributeError):
                    pass
            units_by_station.setdefault(boiler.tpp["id"], []).append(unit)
        result = self.assemble_fleet(units_by_station, alerts, notices, ranges)
        pending = counts["queued"] + counts["running"]
        result["calculation"] = dict(
            id=run.id,
            **counts,
            total=len(jobs),
            complete=pending == 0,
            pollAfterMs=min(5000, 1500 + int(max(0, time.monotonic() - run.created) // 10) * 500),
        )
        result["dataStatus"] = "calculating" if pending else result["dataStatus"]
        result["requestedAt"] = str(run.at) if run.at is not None else None
        return result

    def assemble_fleet(self, units_by_station, alerts, notices, ranges):
        stations = [station_overview(tpp, units_by_station[tpp["id"]]) for tpp in self.fleet.stations()]
        units = [u for station in stations for u in station["units"]]
        available = [u for u in units if u["dataAvailable"]]
        running = [u for u in available if u["operatingMode"] == "running"]
        critical = sum(u["technicalStatus"] == "critical" for u in available)
        warning = sum(u["technicalStatus"] == "warning" for u in available)
        normal = sum(u["technicalStatus"] == "normal" for u in available)
        reserve = sum(u.get("operatingState") == "cold_reserve" for u in units)
        trend = aggregate_trend(units)
        as_of = max((u["lastUpdate"] for u in available if u["lastUpdate"]), default=None)
        data_range = dict(
            start=min((r["start"] for r in ranges if r.get("start")), default=None),
            end=max((r["end"] for r in ranges if r.get("end")), default=None),
            minAsOf=min((r["minAsOf"] for r in ranges if r.get("minAsOf")), default=None),
        )
        return {
            "generatedAt": as_of,
            "asOf": as_of,
            "dataRange": data_range,
            "dataSource": "hourly",
            "dataSourceLabel": data_source_label(),
            "isSynthetic": False,
            "dataStatus": "ok" if available else "no_data",
            "notice": "\n".join(notices) or None,
            "summary": {
                "stationsTotal": len(stations),
                "unitsTotal": len(units),
                "unitsWithData": len(available),
                "unitsOnline": len(running),
                "unitsRunning": len(running),
                "unitsNormal": normal,
                "unitsAttention": warning,
                "unitsCritical": critical,
                "unitsWithDeviations": warning + critical,
                "unitsReserve": reserve,
                "averageHealth": _average([u["healthScore"] for u in available if u.get("healthMethod")=="aakr-ratio-v1"], 0),
                "activeAlerts": len(alerts),
                "totalGenerationMw": _sum_or_none([u.get("outputMw") for u in available]),
                "totalElectricPowerMw": _sum_or_none([u.get("outputMw") for u in available]),
                "efficiencyPct": _average([u.get("efficiencyPct") for u in available]),
                "averageBoilerGrossEfficiencyPct": _average(
                    [u.get("boilerGrossEfficiencyPct") for u in available]
                ),
                "availabilityPct": round(len(running) / len(available) * 100, 1) if available else None,
                "runningPct": round(len(running) / len(available) * 100, 1) if available else None,
            },
            "healthSparkline": [p["value"] for p in trend],
            "healthTrend": trend,
            "generationSparkline": [],
            "generationTrend": [],
            "stations": stations,
            "alerts": alerts,
        }
