"""Convert published model/model_history packages without loading learned weights."""

import argparse
import json
import os
from pathlib import Path
import sys

from lib.artifacts.shared_runtime import convert_package


def packages(root):
    for directory, folders, files in os.walk(root, followlinks=False):
        folders[:] = sorted(name for name in folders
                            if name not in {"lib", "runtime", "runtimes", "__pycache__"}
                            and not name.startswith("."))
        if {"config.json", "manifest.json"}.issubset(files):
            yield Path(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Общий версионированный runtime без переобучения")
    parser.add_argument("--source", required=True, type=Path,
                        help="Каталог моделей/экспериментов, котла или одного пакета")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path, help="Новая папка; исходники не изменяются")
    target.add_argument("--in-place", action="store_true", help="Атомарно заменить существующие пакеты")
    parser.add_argument("--dry-run", action="store_true", help="Только показать найденные пакеты")
    parser.add_argument("--standalone", action="store_true",
                        help="Дополнительно вложить нужный runtime в каждый пакет для автономного переноса")
    args = parser.parse_args(argv)
    source = args.source.resolve()
    if not source.is_dir():
        parser.error("Не найдена папка источника: " + str(source))
    output = source if args.in_place else args.output.resolve()
    if not args.in_place and (output == source or output.is_relative_to(source) or source.is_relative_to(output)):
        parser.error("--output должен быть отдельным от --source каталогом, без вложения друг в друга")
    found = sorted(packages(source))
    if not found:
        parser.error("Не найдены пакеты с config.json и manifest.json")
    # A single-package in-place conversion must not publish its only runtime
    # inside the very directory about to be atomically replaced.
    store = ((source.parent if args.in_place else output.parent)
             if source in found else output) / "runtimes"
    results = []
    for number, package in enumerate(found, 1):
        destination = output / package.relative_to(source)
        print(f"[{number}/{len(found)}] {package}", flush=True)
        if args.dry_run:
            continue
        try:
            if not destination.resolve().is_relative_to(output):
                raise ValueError("Путь назначения через ссылку выходит за --output: " + str(destination))
            result = convert_package(package, destination, store, standalone=args.standalone)
        except Exception as error:
            result = dict(status="failed", folder=str(destination), error=f"{type(error).__name__}: {error}")
        result["source"] = str(package)
        results.append(result)
        print("  " + result["status"] + (": " + result["error"] if "error" in result else ""), flush=True)
    if args.dry_run:
        print(f"Найдено пакетов: {len(found)}. Файлы не изменены.")
        return 0
    # Preserve temporal version indices without copying training checkpoints,
    # predictions or registries containing absolute paths to the old machine.
    if not args.in_place and not any(r["status"] == "failed" for r in results):
        for index in source.rglob("index.json"):
            if any(parent == index.parent for p in found for parent in p.parents):
                target_index = output / index.relative_to(source)
                target_index.parent.mkdir(parents=True, exist_ok=True)
                if target_index.exists() and target_index.read_bytes() != index.read_bytes():
                    raise FileExistsError("Другой индекс уже существует: " + str(target_index))
                target_index.write_bytes(index.read_bytes())
    report = output / "compact_models_report.json"
    if args.in_place and source in found:
        report = source.parent / (source.name + "_compact_models_report.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    temporary_report = report.with_suffix(".json.tmp")
    temporary_report.write_text(json.dumps(dict(runtime_dir=str(store), packages=results), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary_report, report)
    failed = sum(r["status"] == "failed" for r in results)
    print(f"Пакетов: {len(found)}; ошибок: {failed}. Runtime: {store}\nОтчёт: {report}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
