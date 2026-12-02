"""KERMT property predictor: serves the models train.py registers, with the behaviour of the built-in kermt-inference tool.

Port of tamarind-utils @ 902329d6f: tool_scripts/run-kermt-inference.sh, run_scripts/run_kermt.py inference() (:280-324) and
get_inputs.py kermt_inference() (:17451-17487), which run upstream `main.py predict` (NVIDIA-Digital-Bio/KERMT @ 8828743,
vendored in kermt/ and task/) through the neighbour-width launcher kermt_fixed_pad.py.

What the built-in does and this predictor keeps:
  * every best-validation model.pt in the weights directory is one ensemble member; the prediction is the mean of the members
    (task/predict.py:241-263). Only `model.pt`: a last_checkpoint.pt would be the LAST epoch, not the best one.
  * the scaler and the training arguments (task names, features) come from checkpoint 0 alone (task/predict.py:153-155); the
    members of one run share one split and one scaler, which is what makes that correct.
  * the neighbour-list width is floored at 4 (kermt_fixed_pad.install) so a molecule's prediction does not depend on its
    batch-mates, and predictions run at batch size 1, which is what the built-in does (the website fans inference out one
    SMILES per job). A molecule with an atom of degree > 4 (SF6, PF6-, aryl-SF5) widens ITS OWN batch only, as in the built-in.
  * an unparseable SMILES gives a blank prediction row, not a missing one (task/predict.py:205-225, 268-272).
  * the one task column is named `predicted` (process_outputs.py:27722-27744); classification models give probabilities.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import tamarind as tm

SIDECAR = "tamarind_sidecar.json"
PREDICT_BATCH_SIZE = 1


def parse_smiles(value) -> list[str]:
    """One SMILES, several (newline, space or comma separated: none of those is valid SMILES), or a list. Order is kept."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        items = [str(v) for v in value]
    else:
        text = str(value).strip()
        if text.startswith("["):
            try:
                loaded = json.loads(text)
                if isinstance(loaded, list):
                    return parse_smiles(loaded)
            except ValueError:
                pass
        items = re.split(r"[\s,]+", text)
    return [s.strip() for s in items if s and s.strip()]


def find_members(weights_dir: Path) -> list[Path]:
    """The ensemble: every model.pt under the weights directory, in a fixed order (fold_0/model_0/model.pt, ...)."""
    return sorted(p for p in Path(weights_dir).rglob("model.pt") if p.is_file())


def run_upstream_predict(members: list[Path], smiles: list[str], batch_size: int = PREDICT_BATCH_SIZE):
    """Upstream `main.py predict` in-process (main.py:117-120): returns (task_names, one row of values or None per SMILES)."""
    import numpy as np
    from rdkit import RDLogger

    import kermt_fixed_pad
    from kermt.data.torchvocab import MolVocab  # noqa: F401 - imported for checkpoint unpickling, as main.py does
    from kermt.util.parsing import get_newest_train_args, parse_args
    from kermt.util.utils import setup_determinism
    from task.predict import make_predictions

    kermt_fixed_pad.install()
    RDLogger.logger().setLevel(RDLogger.CRITICAL)
    with tempfile.TemporaryDirectory(prefix="kermt_predict_") as tmp:
        tmp_dir = Path(tmp)
        # Stage the members flat as model_<i>.pt, as run_kermt.py:_stage_checkpoints does: --checkpoint_dir ensembles every .pt it walks.
        staged = tmp_dir / "ckpt"
        staged.mkdir()
        for index, member in enumerate(members):
            target = staged / f"model_{index}.pt"
            try:
                os.link(member, target)
            except OSError:
                shutil.copy(member, target)
        input_csv = tmp_dir / "input.csv"
        input_csv.write_text("smiles\n" + "\n".join(smiles) + "\n")
        saved = sys.argv
        sys.argv = [
            "main.py", "predict",
            "--data_path", str(input_csv),
            "--output_path", str(tmp_dir / "predictions.csv"),
            "--checkpoint_dir", str(staged),
            "--batch_size", str(batch_size),
        ]
        try:
            args = parse_args()
        finally:
            sys.argv = saved
        # os.walk order is the filesystem's; the scaler and training args come from checkpoint 0, so fix the order.
        args.checkpoint_paths = [str(staged / f"model_{i}.pt") for i in range(len(members))]
        setup_determinism(args.seed)
        result = make_predictions(args, get_newest_train_args())
        if not isinstance(result, tuple):  # every SMILES was invalid: upstream returns [None] * n and main.py would not unpack it
            task_names = list(getattr(args, "task_names", []) or [])
            return task_names, [None] * len(smiles)
        avg_preds, test_smiles = result
        rows = [None] * len(test_smiles)
        for position, original in enumerate(args.valid_indices):  # write_prediction's None-insertion for invalid SMILES
            rows[original] = np.asarray(avg_preds[position], dtype=float).reshape(-1).tolist()
        return list(args.task_names), rows


@tm.predictor(
    gpu="T4",
    memory="12Gi",
    task="score",
    inputs=[
        {
            "name": "smiles", "type": "smiles", "required": True, "displayName": "SMILES",
            "descr": "One or more SMILES to predict on (separate several with a newline).",
        }
    ],
    outputs={"predicted": "number"},
)
class KermtPredictor:
    def load(self, artifact_dir):
        """artifact_dir is the ONE registered directory: every ensemble member's model.pt plus tamarind_sidecar.json."""
        import kermt_fixed_pad

        self.dir = Path(artifact_dir)
        self.members = find_members(self.dir)
        if not self.members:
            raise FileNotFoundError(f"no model.pt under {self.dir}: this is not a model trained by tamarind-finetune-kermt")
        sidecar_path = self.dir / SIDECAR
        self.sidecar = json.loads(sidecar_path.read_text()) if sidecar_path.is_file() else {}
        width = self.sidecar.get("minNeighborWidth", kermt_fixed_pad.KERMT_MIN_NEIGHBOR_WIDTH)
        if width != kermt_fixed_pad.KERMT_MIN_NEIGHBOR_WIDTH:
            raise ValueError(f"the model was trained with neighbour width {width}; this predictor installs {kermt_fixed_pad.KERMT_MIN_NEIGHBOR_WIDTH}")

    def predict(self, inputs):
        smiles = parse_smiles(inputs.get("smiles") or os.environ.get("smiles"))
        if not smiles:
            raise ValueError("no SMILES: the smiles input is empty")
        task_names, rows = run_upstream_predict(self.members, smiles)
        if len(task_names) != 1:
            raise ValueError(
                f"this predictor serves single-task models (the finetune keeps one property column); the model has {len(task_names)} tasks"
            )
        out = []
        for smi, row in zip(smiles, rows):
            out.append({"smiles": smi, "predicted": None if row is None else row[0]})
        return out
