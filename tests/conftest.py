"""Shared fixtures. Training and prediction smoke tests run the REAL code path (vendored KERMT trainer, tm.checkpoint, the SDK's
predictor runner) on a CPU in seconds, with two stand-ins:

  * the encoder is a tiny, randomly initialised KERMT (`TINY_ENCODER`, no --checkpoint_path) because the real pretrained
    checkpoint is 282 MB and is baked into the Docker image, not into this repo;
  * `torch.cuda.set_device` is a no-op, because upstream calls it unconditionally (task/train.py, task/predict.py) and a CPU-only
    torch has no such function.

Fixture data is generated here in code: no data file is ever committed (owner's rule).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("cuik_molmaker")

TINY_ENCODER = ["--hidden_size", "32", "--depth", "2", "--num_attn_head", "2", "--ffn_hidden_size", "32"]

_PREFIX = ["C", "CC", "CCC", "CO", "CCO", "CN", "CCN", "CCCl", "CF", "CC(=O)", "C(C)C", "OC"]
_SUFFIX = ["c1ccccc1", "c1ccncc1", "C1CCCCC1", "c1ccccc1O", "c1ccccc1Cl", "c1ccsc1", "C1CCNCC1", "c1ccc2ccccc2c1"]


def make_rows(limit: int | None = None) -> list[tuple[str, float]]:
    """(smiles, Crippen logP) for a few dozen small valid molecules."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen

    RDLogger.DisableLog("rdApp.*")
    seen, rows = set(), []
    for prefix in _PREFIX:
        for suffix in _SUFFIX:
            mol = Chem.MolFromSmiles(prefix + suffix)
            if mol is None:
                continue
            canonical = Chem.MolToSmiles(mol)
            if canonical in seen:
                continue
            seen.add(canonical)
            rows.append((prefix + suffix, round(Crippen.MolLogP(mol), 4)))
    return rows[:limit] if limit else rows


def write_csv(path: Path, header: list[str], rows) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


@pytest.fixture
def rows():
    return make_rows()


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    """A fresh platform-style run directory; the SDK writes metrics.jsonl, checkpoints.jsonl and datasets.jsonl here."""
    import torch

    directory = tmp_path / "run"
    directory.mkdir()
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(directory))
    monkeypatch.setenv("TAMARIND_METRICS_FILE", str(directory / "metrics.jsonl"))
    monkeypatch.delenv("TAMARIND_HYPERPARAMETERS", raising=False)
    monkeypatch.delenv("TAMARIND_ARTIFACT_DIR", raising=False)
    monkeypatch.setattr(torch.cuda, "set_device", lambda *args, **kwargs: None, raising=False)
    monkeypatch.chdir(ROOT)
    # The SDK keeps its checkpoint bookkeeping in module globals: a second run in one process must start clean.
    from tamarind.finetune import runtime

    monkeypatch.setattr(runtime, "_managed", [])
    monkeypatch.setattr(runtime, "_next_index", 0)
    return directory
