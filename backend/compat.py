"""Narrow Python 3.14 fallback for pure-Python packages in the project venv.

The repository's Python 3.11 virtualenv launcher is stale on this host, but its
pure-Python Kafka and NetworkX packages remain usable by the available Python.
Compiled packages are deliberately not loaded this way.
"""
from pathlib import Path
import sys


def append_project_venv_site_packages() -> bool:
    candidates=(Path(__file__).resolve().parents[1]/".venv"/"Lib"/"site-packages",
                Path(__file__).resolve().parents[1]/".venv"/"lib"/"python3.11"/"site-packages")
    for path in candidates:
        if path.is_dir() and str(path) not in sys.path:
            sys.path.append(str(path))
            return True
    return False
