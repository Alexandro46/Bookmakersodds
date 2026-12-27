#!/usr/bin/env python3
# Provenance: drafted with ChatGPT (OpenAI) assistance. Task: replace duplicated downloader logic with a backwards-compatible wrapper around code/01_get_data.py.
"""Backward-compatible downloader entry point; implementation lives in code/01_get_data.py."""
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
runpy.run_path(str(ROOT / "code" / "01_get_data.py"), run_name="__main__")
