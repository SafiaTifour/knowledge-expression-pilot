from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import load_dataset  # noqa: E402


@pytest.fixture(scope="session")
def dataset_path() -> Path:
    return ROOT / "data" / "questions.json"


@pytest.fixture(scope="session")
def dataset(dataset_path: Path):
    return load_dataset(dataset_path)
