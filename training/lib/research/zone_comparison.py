"""Compare admission policies on one immutable source preparation."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pandas as pd

from ..config import experiments, load
from ..models.registry import ModelFactory
from ..preprocessing.catalog import load_sources
from ..preprocessing.zones import label_unit, read_limits
from ..training.pipeline import run

BRANCHES = ("baseline", "sensor", "hour")


@dataclass
class ZoneComparison:
    configs: dict
    contexts: dict
    output: Path
    audit: pd.DataFrame
    identity: str

    @classmethod
    def prepare(
        cls,
        config,
        workbook="../форма.xlsx",
        output="runs/zones",
        exclude_yellow=False,
        calibration_methods=("baseline",),
        green_quantile=0.99,
        min_green_rows=168,
        min_red_episodes=3,
        max_green_fraction=0.01,
    ):
        if type(exclude_yellow) is not bool:
            raise ValueError("exclude_yellow должен быть True или False")
        if (
            not isinstance(calibration_methods, (tuple, list))
            or "baseline" not in calibration_methods
            or set(calibration_methods) - {"baseline", "green_only", "zone_optimized"}
            or len(set(calibration_methods)) != len(calibration_methods)
        ):
            raise ValueError(
                "Укажите baseline и выбранные варианты калибровки без повторов"
            )
        if len(calibration_methods) > 1 and "threshold_policy" not in config:
            config = load(overrides=config)
        if len(calibration_methods) > 1 and config["threshold_policy"]["methods"] != [
            "global"
        ]:
            raise ValueError(
                "Калибровка по зонам требует PROFILE.threshold_methods = ['global']"
            )
        if not (
            0 < green_quantile < 1
            and 0 <= max_green_fraction < 1
            and type(min_green_rows) is int
            and min_green_rows > 0
            and type(min_red_episodes) is int
            and min_red_episodes > 0
        ):
            raise ValueError("Некорректные параметры калибровки по зонам")
        specs = list(experiments(config))
        if not specs or any(
            ModelFactory.classical_kernel(s["method"], s["variant"]) for s in specs
        ):
            raise ValueError(
                "Для сравнения нужны неполные векторы. Для ААКР выберите conditions или conditions_neighbors."
            )
        content = Path(workbook).read_bytes() if workbook is not None else None
        root = Path(output) / ("red_yellow" if exclude_yellow else "red")
        contexts, _ = load_sources(config, root / "audit")
        rules = read_limits(content, contexts) if content is not None else {}
        audits = []
        for unit, context in contexts.items():
            if content is None:
                context["zones"] = pd.DataFrame(index=context["frame"].index)
                audits.append(pd.DataFrame())
                continue
            labels, audit = label_unit(context, rules[unit])
            context["zones"] = labels
            folder = root / "audit" / unit
            audit.to_csv(folder / "zone_rules.csv", index=False, encoding="utf-8-sig")
            labels.to_parquet(folder / "zones.parquet")
            if labels.empty or not labels.ge(0).any().any():
                raise ValueError(f"{unit}: нет размеченных данных, проверьте {folder}")
            audits.append(audit)
        policy = {
            "contract": 1,
            "sha256": sha256(content or b"without-zones").hexdigest(),
            "exclude_yellow": exclude_yellow,
        }
        if content is None and len(calibration_methods) > 1:
            raise ValueError("Для калибровки по зонам требуется форма.xlsx")
        configs = {
            branch: load(
                overrides={
                    **config,
                    "output": str(root / branch),
                    "zone_policy": dict(policy, branch=branch),
                }
            )
            for branch in (BRANCHES if content is not None else ("baseline",))
        }
        for method in calibration_methods:
            if method == "baseline":
                continue
            calibration = {
                "method": method,
                "green_quantile": green_quantile,
                "min_green_rows": min_green_rows,
                "min_red_episodes": min_red_episodes,
                "max_green_fraction": max_green_fraction,
            }
            for branch in BRANCHES:
                name = f"{branch}__{method}"
                configs[name] = load(
                    overrides={
                        **configs[branch],
                        "output": str(root / name),
                        "zone_policy": dict(
                            policy, branch=branch, calibration=calibration
                        ),
                    }
                )
        stamps = {
            u: (c["_preparation_signature"], c["_source_stamp"])
            for u, c in contexts.items()
        }
        identity = sha256(
            json.dumps([configs, stamps], sort_keys=True, default=str).encode()
        ).hexdigest()
        return cls(
            configs, contexts, root, pd.concat(audits, ignore_index=True), identity
        )

    def summary(self):
        rows = []
        limit = 1 if self.configs["baseline"]["zone_policy"]["exclude_yellow"] else 2
        for unit, context in self.contexts.items():
            level = context["zones"].loc[context["eligible"]].max(axis=1).fillna(-1)
            rows.append(
                dict(
                    unit=unit,
                    parsed_sensors=len(context["zones"].columns),
                    eligible=len(level),
                    green=int(level.eq(0).sum()),
                    yellow_only=int(level.eq(1).sum()),
                    red=int(level.eq(2).sum()),
                    unknown_only=int(level.lt(0).sum()),
                    hour_remaining=int(level.lt(limit).sum()),
                )
            )
        return pd.DataFrame(rows)

    def blocking_sensors(self):
        """Rank sensors on eligible hours only. Do not alter the training mask."""
        rows = []
        for unit, context in self.contexts.items():
            zones = context["zones"].loc[context["eligible"]]
            red = zones.eq(2)
            values = context["cleaned"].loc[zones.index, zones.columns]
            frame = pd.DataFrame(
                {
                    "eligible": len(zones),
                    "red_hours": red.sum(),
                    "red_pct": (100 * red.mean()).round(2),
                    "only_red_sensor": red.loc[red.sum(axis=1).eq(1)].sum(),
                    "yellow_hours": zones.eq(1).sum(),
                    "value_min": values.min(),
                    "value_median": values.median(),
                    "value_max": values.max(),
                }
            )
            frame.index.name = "sensor"
            rows.append(frame.reset_index().assign(unit=unit))
        keys = ["unit", "sensor", "code", "original", "red"]
        rules = self.audit.loc[self.audit.status.eq("parsed"), keys]
        return rules.merge(
            pd.concat(rows), on=["unit", "sensor"], validate="1:1"
        ).sort_values(["unit", "red_hours"], ascending=[True, False])

    def run(self):
        if "hour" in self.configs and not self.summary().hour_remaining.any():
            raise ValueError(
                "Для hour не осталось ни одного допустимого часа по всем котлам. "
                "Проверьте blocking_sensors() и границы в форме. "
                "Обучение не запущено, прежние результаты сохранены."
            )
        marker = self.output / "comparison.id"
        marker.write_text("running", encoding="ascii")
        for branch, cfg in self.configs.items():
            print("Отбор и калибровка —", branch)
            run(cfg, contexts=self.contexts, train_classifiers=False)
        marker.write_text(self.identity, encoding="ascii")
        return self.report()

    def report(self, *, baseline_sensor_only=False):
        from ..reporting.zones import compare

        marker = self.output / "comparison.id"
        if not marker.exists() or marker.read_text(encoding="ascii") != self.identity:
            raise ValueError("Нет завершённого сравнения для этих данных и настроек.")
        branches = (
            ("baseline", "sensor") if baseline_sensor_only else tuple(self.configs)
        )
        return compare(
            self.output,
            self.contexts,
            self.configs["baseline"],
            branches,
            report_dir=self.output / "baseline_sensor"
            if baseline_sensor_only
            else self.output,
        )
