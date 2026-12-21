"""Past-only admission of normal history, including late event annotations."""

import pandas as pd

from ..events.registry import event_type_at


class NormalHistorySelector:
    def __init__(self, config):
        self.config = config

    def select(self, context, as_of):
        """Select only mature rows and repair labels already available at as_of."""
        cfg = self.config
        frame, events = (context["frame"], context["events"])
        ix, as_of = (frame.index, pd.Timestamp(as_of))
        stop = as_of - pd.Timedelta(days=cfg["admission_delay_days"])
        required = [c for c, r in context["roles"].items() if r in ("load", "condition", "state")]
        enough_inputs = (
            context.get("observed_cleaned", context["cleaned"])[required].notna().mean(axis=1).ge(cfg["minimum_coverage"])
        )
        ok = context["eligible"] & (ix < stop) & frame["Состояние"].eq("Работа") & enough_inputs
        if "journal_comparison" in cfg or "detector_policy" in cfg:
            from ..events.journal import training_masks

            journal_work, guarded = training_masks(frame, cfg, as_of)
            ok &= journal_work & ~guarded
        for e in events.itertuples():
            observed = getattr(e, "stop_detected_at", e.label_available_at)
            effective, available = event_type_at(e, as_of)
            known = pd.notna(available) and available < as_of
            if not known and (pd.isna(observed) or observed >= as_of):
                continue
            if effective in ("Авария", "Неизвестно") or not known:
                anchor = e.stop if not pd.isna(e.stop) and e.stop < as_of else e.start
                ok &= ~(
                    (ix >= anchor - pd.Timedelta(days=cfg["admission_delay_days"])) & (ix < anchor)
                )
            if known and (not e.open_ended) and (e.end < as_of):
                ok &= ~((ix >= e.end) & (ix < e.end + pd.Timedelta(hours=cfg["post_repair_hours"])))
        return ok


def healthy(context, as_of, cfg):
    return NormalHistorySelector(cfg).select(context, as_of)
