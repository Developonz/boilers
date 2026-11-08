"""Ночной запуск 02_Регрессоры.ipynb обычным Python, без регистрации ядра.

python run_overnight.py
python run_overnight.py --config my_settings.json
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.training.notebook import execute

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", default=str(Path(__file__).parent / "02_Регрессоры.ipynb"))
    parser.add_argument("--output", default=None)
    parser.add_argument("--config")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    suffix = "preflight" if args.check_only else "executed"
    output = args.output or str(Path(__file__).parent / "runs" / f"02_{suffix}.ipynb")
    execute(args.notebook, output, args.config, args.check_only)
