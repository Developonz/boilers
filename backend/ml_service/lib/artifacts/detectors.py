"""Publish every recipient's model before monthly prediction can be interrupted."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .publication import export_ready, newer_export, publish_export, record_export


class DetectorModelPublisher:
    def __init__(self, root, directory, name, spec, config, progress):
        self.root = root
        self.directory = directory
        self.name = name
        self.spec = spec
        self.config = config
        self.progress = progress

    def publish(self, state, contexts, cutoff, token, importance_dir=None):
        from .detector_bundle import export, write_diagnostics

        reports = []

        tag = (
            f"{self.spec['method']} · {'+'.join(self.spec['sources'])} · {cutoff:%Y-%m}"
        )
        for unit in self.spec["recipients"]:
            context = contexts[unit]
            history = self.directory / unit / "model_history" / f"{cutoff:%Y-%m}"
            current = self.directory / unit / "model"
            description = {
                key: context.get(key)
                for key in (
                    "roles",
                    "aliases",
                    "declared_units",
                    "threshold",
                    "regime_spec",
                )
            }
            export_token = hashlib.sha256(
                (
                    "inference-only-v1:"
                    + token
                    + json.dumps(
                        description, sort_keys=True, ensure_ascii=False, default=str
                    )
                ).encode()
            ).hexdigest()
            with self.progress.stage(tag + f" · {unit} · экспорт модели для дашборда"):
                if not export_ready(history, export_token):
                    history.parent.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(
                        prefix=".export-", dir=history.parent
                    ) as staging:
                        export(
                            state,
                            context,
                            self.spec,
                            self.config,
                            staging,
                            fingerprint=export_token,
                            inference_only=True,
                        )
                        if not export_ready(staging, export_token):
                            raise ValueError(
                                "Неполный пакет регрессора: предыдущая модель сохранена"
                            )
                        publish_export(Path(staging), history, consume_source=True)
                if not newer_export(current, state["cutoff"]) and not export_ready(
                    current, export_token
                ):
                    publish_export(history, current)
                record_export(
                    self.root,
                    self.name,
                    unit,
                    self.spec,
                    state,
                    cutoff,
                    current,
                    history,
                )
            reports.append((unit, context, export_token))
            self.progress.say(
                "Готовая модель для дашборда: " + str(current.resolve()),
                model_dir=str(current.resolve()),
            )

        # Diagnostic tables are optional and cannot block publication of another recipient.
        for unit, context, fingerprint in reports:
            folder = self.directory / unit / "diagnostics" / f"{cutoff:%Y-%m}"
            try:
                marker = folder / "fingerprint.txt"
                if (
                    marker.is_file()
                    and marker.read_text(encoding="ascii") == fingerprint
                ):
                    continue
                folder.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix=".reports-", dir=folder.parent) as temp:
                    write_diagnostics(state, context, self.config, Path(temp))
                    (Path(temp) / "fingerprint.txt").write_text(
                        fingerprint, encoding="ascii"
                    )
                    publish_export(Path(temp), folder, consume_source=True)
            except Exception as exc:
                self.progress.say(
                    f"Не удалось сохранить диагностику {unit}: {exc}",
                    status="diagnostics_failed",
                )
