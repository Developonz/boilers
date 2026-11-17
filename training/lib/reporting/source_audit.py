"""Persist preparation diagnostics independently of source reading."""

import json

import pandas as pd

from ..preprocessing.history import healthy


def audit_unit(context, cfg, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest.mkdir(parents=True, exist_ok=True)
    c = context
    c["audit"].to_csv(dest / "sensor_audit.csv", index=False, encoding="utf-8-sig")
    c["events"].to_csv(dest / "events_to_review.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(c["regime_spec"]["audit"]).to_csv(
        dest / "motor_current_audit.csv", index=False, encoding="utf-8-sig"
    )
    c["regime"].assign(
        eligible=c["eligible"], healthy=healthy(c, cfg["first_test"], cfg)
    ).to_parquet(dest / "regimes.parquet")
    c["quality"].to_parquet(dest / "quality.parquet")
    sensor = c["frame"][c["targets"]].agg(["count", "nunique", "min", "max"]).T
    sensor["missing_fraction"] = c["frame"][c["targets"]].isna().mean()
    sensor.to_csv(dest / "sensor_statistics.csv", encoding="utf-8-sig")
    step_h = float(pd.Timedelta(cfg["step"]) / pd.Timedelta("1h"))
    audit = dict(
        unit=c["unit"],
        source=c["path"],
        rows=len(c["frame"]),
        raw_rows=c["raw_rows"],
        invalid_timestamps=c["invalid_timestamps"],
        duplicate_timestamps=c["duplicate_timestamps"],
        load=c["load"],
        threshold=c["threshold"],
        threshold_source=c["threshold_source"],
        threshold_history_end=str(c["preparation_reference_end"]),
        load_current_conflicts=int(c["regime"]["evidence_conflict"].sum()),
        modes_hours={
            str(k): float(v * step_h) for k, v in c["regime"]["mode"].value_counts().items()
        },
        work_label_but_stopped=int(
            (c["frame"]["Состояние"].eq("Работа") & c["regime"]["mode"].eq("стоит")).sum()
        ),
        load_unknown=int(c["regime"]["mode"].eq("неизвестно").sum()),
        label_status="repair reasons and correctness require human review",
    )
    (dest / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    from ..reporting.plots import plot_preparation

    fig = plot_preparation(c)
    fig.savefig(dest / "load_and_modes.png", dpi=130)
    plt.close(fig)
