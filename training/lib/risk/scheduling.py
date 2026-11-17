"""Optional synchronized residual classifiers, independent of detector-only runs."""

import pandas as pd

from ..reporting.risk import readiness_rows
from .monthly import MonthlyRisk, family_key, interpretation_options


class ResidualRiskWorkflow:
    def __init__(self, session, interpretation=None):
        self.session = session
        self.options = interpretation_options(interpretation)
        self.rows = []

    def run(self, runners):
        families = {}
        for runner in runners:
            families.setdefault(family_key(runner.spec), []).append(runner)
        for family in families.values():
            self._run_family(family)
        return self.rows

    def _run_family(self, runners):
        active = []
        for runner in runners:
            try:
                runner.start()
                active.append(runner)
            except Exception as exc:
                runner.fail(exc)
        if not active:
            return
        cfg, progress = self.session.cfg, self.session.progress
        items = [item for runner in active for item in runner.items]
        groups = [items] if cfg["risk_policy"]["scope"] == "group" else [[i] for i in items]
        classifiers = [MonthlyRisk(cfg, g, self.session.contexts, self.options) for g in groups]
        snapshots = {}
        while active:
            cutoff = min(r.next_cutoff for r in active)
            batch = []
            for runner in list(active):
                if runner.next_cutoff != cutoff:
                    continue
                try:
                    result = runner.step()
                    batch.append((runner, result))
                    for item in result.items:
                        features = result.features.get(item["unit"])
                        if features is not None:
                            snapshots[item["experiment"], item["unit"]] = features
                except Exception as exc:
                    runner.fail(exc)
                    active.remove(runner)
            if self.session.report:
                self.session.report.safely("select_items", items, progress)
            for classifier in classifiers:
                self._classify_month(classifier, snapshots, cutoff)
            self._save_status()
            for runner, result in batch:
                runner.show_month(result)
            for runner in list(active):
                if runner.next_cutoff is None:
                    progress.view = self.session.general_view
                    try:
                        runner.finish()
                    except Exception as exc:
                        runner.fail(exc)
                    active.remove(runner)

    def _classify_month(self, classifier, snapshots, cutoff):
        progress, report = self.session.progress, self.session.report
        frames = {
            item["unit"]: snapshots[item["experiment"], item["unit"]]
            for item in classifier.items
            if (item["experiment"], item["unit"]) in snapshots
        }
        with progress.stage(f"Риск · {cutoff:%Y-%m} · общий месячный шаг"):
            status, timeline = classifier.step(
                cutoff, cutoff + pd.offsets.MonthBegin(1), frames, progress
            )
        for item in classifier.items:
            self.rows = [
                r
                for r in self.rows
                if not (r["experiment"] == item["experiment"] and r["unit"] == item["unit"])
            ]
            self.rows.extend(
                dict(experiment=item["experiment"], unit=item["unit"], head=head, **value)
                for head, value in status.items()
            )
            if report:
                report.safely("set_monthly_risk", item, status, timeline.get(item["unit"]))

    def _save_status(self):
        root, cfg = self.session.root, self.session.cfg
        pd.DataFrame(self.rows).to_csv(root / "risk_status.csv", index=False, encoding="utf-8-sig")
        by_item = {}
        for row in self.rows:
            by_item.setdefault((row["experiment"], row["unit"]), {})[row["head"]] = row
        ready = []
        for (experiment, unit), heads in by_item.items():
            table = readiness_rows(heads, cfg)
            if len(table):
                table.insert(0, "котёл", unit)
                table.insert(0, "эксперимент", experiment)
                ready.append(table)
        if ready:
            pd.concat(ready, ignore_index=True).to_csv(
                root / "classifier_readiness.csv", index=False, encoding="utf-8-sig"
            )
