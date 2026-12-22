"""命令行入口：python -m eval.run_eval --dataset ..."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.runner import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
