"""Execute notebook cells and preserve inline results without starting a kernel."""

import ast
import io
import json
import os
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


def _training_cell(source):
    tree = ast.parse(source)
    return any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "run"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "LF"
        for n in ast.walk(tree)
    )


def execute(notebook, output, config=None, check_only=False):
    notebook, output = Path(notebook).resolve(), Path(output).resolve()
    if notebook == output:
        raise ValueError("Исполненный результат нужно сохранять отдельно от исходного ноутбука.")
    output.parent.mkdir(parents=True, exist_ok=True)
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    if check_only:
        stop = next(
            (
                i
                for i, cell in enumerate(nb["cells"])
                if cell["cell_type"] == "code" and _training_cell("".join(cell["source"]))
            ),
            None,
        )
        if stop is None:
            raise ValueError(
                "В ноутбуке не найдена ячейка LF.run(...); проверка входов не может определить границу обучения"
            )
        nb["cells"] = nb["cells"][:stop]

    def save(**kwargs):
        tmp = output.with_suffix(output.suffix + ".tmp")
        tmp.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, output)

    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell.update(execution_count=None, outputs=[])
    previous = os.environ.get("BOILER_CONFIG_JSON")
    previous_backend = os.environ.get("MPLBACKEND")
    os.environ["MPLBACKEND"] = "Agg"  # Save plots without GUI windows in a night run.
    if config:
        os.environ["BOILER_CONFIG_JSON"] = str(Path(config).resolve())
    old_cwd, old_path = Path.cwd(), list(sys.path)
    namespace = {"__name__": "__main__", "__file__": str(notebook)}
    os.chdir(notebook.parent)
    sys.path.insert(0, str(notebook.parent))
    print(f"Python: {sys.executable}\nНоутбук: {notebook}\nВывод: {output}", flush=True)
    from IPython.core.interactiveshell import InteractiveShell

    shell = InteractiveShell.instance()
    original_publish = shell.display_pub.publish
    active_cell = None
    display_outputs = {}

    def publish(data, metadata=None, **kwargs):
        if active_cell is None:
            return
        display_id = (kwargs.get("transient") or {}).get("display_id")
        if kwargs.get("update") and display_id in display_outputs:
            for output in display_outputs[display_id]:
                output.update(data=data, metadata=metadata or {})
            return
        output = dict(output_type="display_data", data=data, metadata=metadata or {})
        active_cell["outputs"].append(output)
        if display_id:
            display_outputs.setdefault(display_id, []).append(output)

    shell.display_pub.publish = publish
    try:
        count = 0
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            count += 1
            print(f"Ячейка {count}: выполнение", flush=True)
            cell["execution_count"] = count
            active_cell = cell
            captured_out, captured_err = io.StringIO(), io.StringIO()
            failure = None
            try:
                with (
                    redirect_stdout(_Tee(sys.stdout, captured_out)),
                    redirect_stderr(_Tee(sys.stderr, captured_err)),
                ):
                    exec(
                        compile("".join(cell["source"]), f"{notebook.name}:cell_{i}", "exec"),
                        namespace,
                    )
            except BaseException as exc:
                failure = exc
                lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
                cell["outputs"].append(
                    dict(
                        output_type="error",
                        ename=type(exc).__name__,
                        evalue=str(exc),
                        traceback=lines,
                    )
                )
            finally:
                for name, buffer in [("stdout", captured_out), ("stderr", captured_err)]:
                    if buffer.getvalue():
                        cell["outputs"].insert(
                            0,
                            dict(
                                output_type="stream",
                                name=name,
                                text=buffer.getvalue().splitlines(keepends=True),
                            ),
                        )
                save()
            if failure is not None:
                raise failure
    finally:
        shell.display_pub.publish = original_publish
        os.chdir(old_cwd)
        sys.path[:] = old_path
        if previous is None:
            os.environ.pop("BOILER_CONFIG_JSON", None)
        else:
            os.environ["BOILER_CONFIG_JSON"] = previous
        if previous_backend is None:
            os.environ.pop("MPLBACKEND", None)
        else:
            os.environ["MPLBACKEND"] = previous_backend
    if check_only and namespace.get("ISSUES"):
        raise ValueError("Проверка источников обнаружила проблемы: " + str(namespace["ISSUES"]))
    print("Проверка входов завершена." if check_only else "Все ячейки выполнены.", flush=True)
    return nb


class _Tee:
    """Keep console progress visible and save it into the executed notebook."""

    def __init__(self, stream, buffer):
        self.stream, self.buffer = stream, buffer

    def write(self, text):
        self.buffer.write(text)
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)
