"""Notebook execution preserves bounded display updates and stops before fitting."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.training.notebook import execute


class NotebookExecutionTests(unittest.TestCase):
    def test_check_only_recognizes_training_with_keyword_arguments_and_keeps_last_display(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            source = root / "source.ipynb"
            output = root / "result.ipynb"
            cells = [
                'from IPython.display import display, HTML\nh = display(HTML("first"), display_id="progress")',
                'h.update(HTML("last"))\nISSUES = []',
                "RESULT = LF.run(CFG, contexts=CONTEXTS, train_classifiers=False)",
            ]
            book = dict(
                cells=[
                    dict(cell_type="code", source=s.splitlines(keepends=True), outputs=[])
                    for s in cells
                ]
            )
            source.write_text(json.dumps(book), encoding="utf-8")
            before = source.read_bytes()
            directory, path = Path.cwd(), list(sys.path)
            environment = {k: os.environ.get(k) for k in ("BOILER_CONFIG_JSON", "MPLBACKEND")}
            result = execute(source, output, check_only=True)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(len(result["cells"]), 2)
            displays = [
                o
                for c in result["cells"]
                for o in c.get("outputs", [])
                if o["output_type"] == "display_data"
            ]
            self.assertEqual(len(displays), 1)
            self.assertEqual(displays[0]["data"]["text/html"], "last")
            self.assertEqual(Path.cwd(), directory)
            self.assertEqual(sys.path, path)
            self.assertEqual({k: os.environ.get(k) for k in environment}, environment)
            self.assertTrue(output.is_file())

    def test_missing_training_cell_reports_a_clear_error(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source.ipynb"
            source.write_text(json.dumps(dict(cells=[])), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "не найдена ячейка"):
                execute(source, Path(temp) / "result.ipynb", check_only=True)
