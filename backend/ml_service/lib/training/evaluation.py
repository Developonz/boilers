"""Accumulate causal predictions and persist detector evaluations without a notebook."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..alarms.scoring import alarm_stream, evaluate, view_policy
from ..events.journal import background_mask
from .policies import period_metrics


class DetectorHistory:
    def __init__(self, units):
        self.views = {u: {} for u in units}
        self.frozen_views = {u: {} for u in units}
        self.errors = {u: [] for u in units}
        self.features = {u: [] for u in units}
        self.predictions = {u: [] for u in units}
        self.diagnostics = {u: [] for u in units}
        self.state_checks = {u: [] for u in units}

    def append(self, unit, month):
        for name, values in month["views"].items():
            self.views[unit].setdefault(name, []).append(values)
        for name, values in month.get("frozen_views", {}).items():
            self.frozen_views[unit].setdefault(name, []).append(values)
        self.errors[unit].append(month["errors"])
        self.diagnostics[unit].extend(month["diagnostics"])
        if not month.get("state_checks", pd.DataFrame()).empty:
            self.state_checks[unit].append(month["state_checks"])
        if "predictions" in month:
            self.predictions[unit].append(month["predictions"])
        if month["features"] is not None:
            self.features[unit].append(month["features"])


@dataclass
class DetectorEvaluation:
    summary: list = field(default_factory=list)
    frozen: list = field(default_factory=list)
    periods: list = field(default_factory=list)
    statuses: list = field(default_factory=list)


class DetectorEvaluator:
    def __init__(self, config, spec, name, directory):
        self.config, self.spec, self.name, self.directory = config, spec, name, directory

    def write(self, history, contexts, first, beginning, end, progress, with_features=False):
        result = DetectorEvaluation()
        for unit in self.spec["recipients"]:
            context, folder = contexts[unit], self.directory / unit
            folder.mkdir(exist_ok=True)
            ix = context["frame"].index
            ix = ix[(ix >= beginning) & (ix < end)]
            if not len(ix):
                result.statuses.append(
                    dict(unit=unit, status="no_recipient_observations_in_period")
                )
                continue
            if not history.errors[unit]:
                result.statuses.append(
                    dict(
                        unit=unit, status="no_scored_recipient_history", model=str(folder / "model")
                    )
                )
                continue
            self._write_predictions(history, unit, folder, ix)
            with progress.stage(self.name + f" · {unit} · тревоги, метрики и отчёты"):
                timelines = self._write_views(
                    history.views[unit], context, folder, ix, first, "adaptive", result
                )
                if with_features:
                    from ..risk.residual_dataset import alarm_features
                    from ..risk.residual_features import write_catalog

                    features = pd.concat(history.features[unit]).sort_index().reindex(ix)
                    features = alarm_features(features, timelines["mean::instant"], self.config)
                    features.to_parquet(folder / "interpretation_features.parquet")
                    write_catalog(timelines, features, context, self.config, folder)
                frozen_folder = folder / "frozen"
                frozen_folder.mkdir(exist_ok=True)
                self._write_views(
                    history.frozen_views[unit],
                    context,
                    frozen_folder,
                    ix,
                    first,
                    "frozen_initial",
                    result,
                )
            result.statuses.append(dict(unit=unit, status="complete", model=str(folder / "model")))
        return result

    @staticmethod
    def _write_predictions(history, unit, folder, index):
        pd.concat(history.errors[unit]).sort_index().reindex(index).to_parquet(
            folder / "prequential_errors.parquet"
        )
        if history.predictions[unit]:
            pd.concat(history.predictions[unit]).sort_index().reindex(index).to_parquet(
                folder / "prequential_predictions.parquet"
            )
        pd.DataFrame(history.diagnostics[unit]).to_csv(
            folder / "prediction_diagnostics.csv", index=False, encoding="utf-8-sig"
        )
        if history.state_checks[unit]:
            pd.concat(history.state_checks[unit], ignore_index=True).to_parquet(
                folder / "state_checks.parquet", index=False
            )

    def _write_views(self, views, context, folder, index, first, policy, result):
        cfg, unit = self.config, context["unit"]
        timelines = {}
        for view, parts in views.items():
            data = pd.concat(parts).sort_index().reindex(index)
            data["eligible"] = context["eligible"].reindex(index).fillna(False)
            data["background_eligible"] = background_mask(context, cfg).reindex(index).fillna(False)
            data["load_observed"] = context["cleaned"][context["load"]].reindex(index).notna()
            for budget in cfg["alarm_budgets"]:
                threshold = data["threshold_budget_" + str(budget)]
                ratio = data.smoothed / threshold.where(np.isfinite(threshold))
                stream, episodes = alarm_stream(ratio, view_policy(cfg, view))
                scored = data.assign(
                    threshold=threshold,
                    threshold_status=data.get("threshold_status_budget_" + str(budget)),
                    ratio=ratio,
                    active=stream.active,
                    notification=stream.notification,
                )
                metrics, events = evaluate(scored, context["events"], cfg, start=first)
                row = dict(experiment=self.name, unit=unit, view=view, budget=budget, **metrics)
                if policy == "adaptive":
                    result.summary.append(row)
                else:
                    result.frozen.append(dict(row, policy=policy))
                result.periods.extend(
                    period_metrics(
                        scored, context["events"], cfg, first, self.name, unit, view, budget, policy
                    )
                )
                slug = view.replace(":", "_") + "__" + str(budget)
                scored.to_parquet(folder / (slug + ".parquet"))
                episodes.to_csv(folder / (slug + "_alarms.csv"), index=False, encoding="utf-8-sig")
                if policy == "adaptive":
                    events.to_csv(
                        folder / (slug + "_events.csv"), index=False, encoding="utf-8-sig"
                    )
                if budget == cfg["alarm_budget"]:
                    timelines[view] = scored
        return timelines
