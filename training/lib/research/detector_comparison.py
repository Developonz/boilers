"""Journal comparison for every selected detector, using the ordinary lifecycle."""

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

from ..config import comparison_options, load
from ..config import detector_config as configure
from ..preprocessing.catalog import load_sources
from ..training.pipeline import run
from .journal_comparison import TITLES, assert_comparable


@dataclass
class DetectorComparison:
    configs: dict
    contexts: dict
    output: Path
    results: dict = field(default_factory=dict)

    @classmethod
    def prepare(cls, config, profile=None, comparison=None):
        """No fitting: apply the same selection, changing journal admission only."""
        settings = comparison_options(comparison)
        configs, contexts = {}, {}
        for branch, root_key, paths_key in (
            ("old", "old_root", "old_paths"),
            ("journal", "new_root", "new_paths"),
        ):
            values = deepcopy(config)
            values.update(
                data_root=settings[root_key],
                data_paths=settings[paths_key],
                first_test=settings["first_test"],
                output=str(Path(settings["output"]) / branch),
            )
            policy = {
                **(profile or {}),
                "enabled": True,
                "use_journal": branch == "journal",
                "start": settings["start"],
                "stop": settings["stop"],
            }
            cfg = configure(load(overrides=values), policy)
            prepared, issues = load_sources(cfg, Path(cfg["output"]) / "audit", strict=False)
            if issues:
                raise ValueError(TITLES[branch] + ": " + str(issues))
            configs[branch], contexts[branch] = cfg, prepared
        assert_comparable(contexts)
        return cls(configs, contexts, Path(settings["output"]))

    def run(self):
        """Save each monthly state and all recipient exports through the shared runner."""
        for branch, cfg in self.configs.items():
            print(TITLES[branch] + " · " + ", ".join(cfg["models"]))
            self.results[branch] = run(
                cfg, contexts=self.contexts[branch], train_classifiers=False, live_options=None
            )
        return self.results
