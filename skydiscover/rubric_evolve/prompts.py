"""Prompt texts, loaded verbatim; MANIFEST.json pins their hashes."""
import hashlib
import json
from pathlib import Path

DIR = Path(__file__).resolve().parent / "prompts"


def load(name: str) -> str:
    text = (DIR / f"{name}.txt").read_text()
    expected = json.loads((DIR / "MANIFEST.json").read_text())[name]
    if hashlib.sha256(text.encode()).hexdigest() != expected:
        raise ValueError(f"Prompt {name} differs from its manifest")
    return text
