"""Source history/annotation selection, separate from file IO and numerical cleaning."""

from dataclasses import dataclass

import pandas as pd

from ..events.journal import ANOMALY, STATE, anomalies, crop_source, event_mask_column, event_journal_background, options


@dataclass(frozen=True)
class SourceSelection:
    frame: pd.DataFrame
    roles: dict
    units: dict
    aliases: dict
    source_roles: list
    preparation_config: dict
    exclusions: list


class SourcePreparationPolicy:
    def __init__(self, config):
        self.config = config
        self.options = options(config)

    @property
    def enabled(self):
        return self.options is not None

    def crop(self, raw, source_roles):
        if not self.enabled:
            return raw
        if any(
            (r["role"] != "exclude" and str(r["original"]).startswith("Ж_") for r in source_roles)
        ):
            raise ValueError("Journal annotations cannot be predictor features or targets")
        return crop_source(raw, self.config)

    def apply(self, mapped, grid, channel_roles, declared_units, aliases, source_roles):
        cfg, policy = self.config, self.options
        comparison_exclusions, preparation_cfg = [], cfg
        if self.enabled:
            if policy["use_journal"]:
                if STATE not in grid or ANOMALY not in grid:
                    raise ValueError("New dataset requires " + STATE + " and " + ANOMALY)
                mapped = pd.concat([mapped, grid[[STATE, ANOMALY]]], axis=1)
                anomalies(mapped)
            elif policy["use_event_journal"]:
                mapped = pd.concat([mapped, grid[[event_mask_column(grid)]]], axis=1)
                event_journal_background(mapped)
            reference = pd.Timestamp(cfg["first_test"])
            if policy["allow_small_samples"]:
                load_name = next((c for c, r in channel_roles.items() if r == "load"))
                observed = mapped.index[mapped[load_name].gt(0) & mapped["Состояние"].eq("Работа")]
                if len(observed) and (not (observed < reference).any()):
                    reference = observed[0] + pd.DateOffset(months=policy["minimum_history_months"])
                    preparation_cfg = {**cfg, "first_test": str(reference)}
            if policy["drop_empty_initial"]:
                initial = mapped.loc[mapped.index < reference]
                comparison_exclusions = [c for c in channel_roles if not initial[c].notna().any()]
                if any((channel_roles[c] == "load" for c in comparison_exclusions)):
                    raise ValueError("Load has no observations before first_test")
                mapped = mapped.drop(columns=comparison_exclusions)
                channel_roles = {
                    c: r for c, r in channel_roles.items() if c not in comparison_exclusions
                }
                declared_units = {c: v for c, v in declared_units.items() if c in channel_roles}
                aliases = {c: v for c, v in aliases.items() if v in channel_roles}
                source_roles = [
                    dict(r, role="exclude") if r["key"] in comparison_exclusions else r
                    for r in source_roles
                ]
        return SourceSelection(
            mapped,
            channel_roles,
            declared_units,
            aliases,
            source_roles,
            preparation_cfg,
            comparison_exclusions,
        )
