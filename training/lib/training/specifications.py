"""Deterministic experiment selection independent of execution."""

from ..models.registry import CORRECTION_BASES, ModelFactory


def experiments(cfg):
    for group, members in cfg["groups"].items():
        for scenario in cfg["scenarios"]:
            sources = [[u] for u in members] if scenario in ("local", "transfer") else [members]
            for donors in sources:
                targets = (
                    donors
                    if scenario == "local"
                    else [u for u in members if u not in donors]
                    if scenario == "transfer"
                    else members
                )
                if not targets:
                    continue
                methods = list(
                    dict.fromkeys(
                        (
                            m
                            for chosen in cfg["models"]
                            for m in (
                                CORRECTION_BASES if chosen == "CatBoostCorrection" else (chosen,)
                            )
                        )
                    )
                )
                for method in methods:
                    for variant in cfg["feature_sets"]:
                        if not ModelFactory.supports(method, variant):
                            continue
                        for horizon in cfg["horizons"] if variant == "forecast" else [0]:
                            yield dict(
                                group=group,
                                scenario=scenario,
                                sources=donors,
                                recipients=targets,
                                method=method,
                                variant=variant,
                                horizon=horizon,
                            )
