"""Shared project paths and filesystem helpers."""
# Provenance: drafted with ChatGPT (OpenAI) assistance. Task: provide portable project-root discovery and directory helpers for the staged notebooks.
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "football_data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = PROJECT_ROOT / "figures"


def ensure_project_directories() -> None:
    """Create runtime output folders without overwriting existing files."""
    for directory in (RAW_DATA_DIR, OUTPUT_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
