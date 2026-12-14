#!/usr/bin/env python3
"""AnnotationToolkit tools. Run `python tools/atk.py --help`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from atk.cli import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())
