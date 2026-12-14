"""Paths and settings. Everything can be overridden with environment variables (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _path(value: str) -> str:
    p = Path(value)
    return str(p if p.is_absolute() else ROOT / p)


def sections_path() -> str:
    """The real textbook if it is there (never committed), otherwise the small demo corpus."""
    explicit = os.environ.get("GRAMMAR_SECTIONS")
    if explicit:
        return _path(explicit)
    real = ROOT / "data" / "sections.jsonl"
    return str(real if real.exists() else ROOT / "data" / "demo" / "sections.jsonl")


def embed_model() -> str:
    """'BAAI/bge-m3' (real), 'hash' (offline stand-in for demos/tests) or 'none' (BM25 only)."""
    return os.environ.get("GRAMMAR_EMBED_MODEL", "BAAI/bge-m3")


INDEX_DIR = str(ROOT / "data" / "index")
DB_PATH = str(ROOT / "results" / "runs.sqlite")
DEFAULT_MODEL = os.environ.get("GRAMMAR_MODEL", "deepseek:deepseek-flash")
