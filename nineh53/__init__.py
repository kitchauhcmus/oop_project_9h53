"""Expose this project as the valid Python package name ``nineh53``."""

from pathlib import Path

# The project root contains the data, datasets, and utils packages.
__path__ = [str(Path(__file__).resolve().parent.parent)]
