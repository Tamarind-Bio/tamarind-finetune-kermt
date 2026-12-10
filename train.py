"""KERMT property prediction: finetune NV-KERMT-70M-v2 on a SMILES + property CSV, reporting through tm_track.

Port of the built-in kermt-finetune (tamarind-utils @ 902329d6f: tool_scripts/run-kermt-finetune.sh,
run_scripts/run_kermt.py finetune(), run_scripts/kermt_fixed_pad.py, get_inputs.py kermt_finetune()), which drives
upstream `main.py finetune` (NVIDIA-Digital-Bio/KERMT @ 8828743, vendored in kermt/ and task/). The trainer is run
in-process through the same entry upstream's main.py uses, with the tracking hooks installed (kermt_tracking.py).

The predictor is in predictor.py.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import tamarind as tm

import tm_track

# Where the Dockerfile bakes the pretrained checkpoint and its vocabularies (outside /app).
BASE_CKPT_DEFAULT = "/opt/kermt/model/NV-KERMT-70M-v2/kermt_contrastive_v2.0.pt"
BASE_MODEL_NAME = "NV-KERMT-70M-v2"  # what the built-in registers as baseModel (finetune_output_processor.py:1350)
SIDECAR_FORMAT = "kermt-finetune/1"


@tm.training_run(
    gpu="L4",
    memory="24Gi",
    cpu=4,
    timeout_hours=16,
    hyperparameters={
        "epochs": tm.Int(30, 1, 300, description="Number of training epochs"),
        "batchSize": tm.Int(32, 1, 512, description="Training batch size"),
        "ensembleSize": tm.Int(
            1, 1, 5,
            description="Number of models to train and ensemble. Higher is more accurate and costs proportionally more compute.",
        ),
        "splitType": tm.Choice(
            "scaffold_balanced", ["random", "scaffold_balanced"],
            description="How to split the training CSV. With a custom validation CSV it still decides which 80% of the training CSV is "
                        "kept (the other 20% is dropped). scaffold_balanced groups molecules "
                        "by Bemis-Murcko scaffold. It changes the validation set: do not compare runs across values.",
        ),
        "metric": tm.Choice(
            "rmse", ["rmse", "mae", "r2", "spearmanr"],
            description="Regression only: the metric that selects the best checkpoint (the built-in default is rmse).",
            conditionals=[{"otherSettingName": "datasetType", "checkType": "equals", "otherSettingValue": "regression"}],
        ),
        "classificationMetric": tm.Choice(
            "auc", ["auc", "prc-auc", "accuracy"],
            description="Classification only: the metric that selects the best checkpoint (the built-in default is auc).",
            conditionals=[{"otherSettingName": "datasetType", "checkType": "equals", "otherSettingValue": "classification"}],
        ),
    },
    objective=("val/score", "max"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/score"},
        {"type": "curve", "metric": "val/loss"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "curve", "metric": "train/lr"},
        {"type": "distribution", "metric": "val/score"},
        {"type": "distribution", "metric": "test/score"},
        {"type": "scatter", "metric": "val/score", "x": "epochs"},
    ],
)
def main():
    hp = tm.hyperparameters()
    cfg = JobConfig.from_environment(hp)
    run_job(cfg)


# --------------------------------------------------------------------------------------------- configuration

def _env(name: str, default: str | None = None) -> str | None:
    """One job setting from the environment. An unset optional input can arrive as '', 'None' or 'null'
    (run_kermt.py `_get`), all of which mean absent."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    text = raw.strip()
    return default if text in ("", "None", "null") else text


@dataclass
class JobConfig:
    csv_file: str
    property_column: str
    smiles_column: str = "smiles"
    dataset_type: str = "regression"
    validation_mode: str = "random"
    validation_csv: str | None = None
    epochs: int = 30
    batch_size: int = 32
    ensemble_size: int = 1
    split_type: str = "scaffold_balanced"
    metric: str = "rmse"
    # None trains from a randomly initialised model: ONLY for the CPU smoke test (dev/ and tests/), never reachable from main().
    base_checkpoint: str | None = BASE_CKPT_DEFAULT
    # Extra upstream CLI arguments, again only for the smoke test (a tiny encoder so a CPU run takes seconds).
    extra_args: list[str] = field(default_factory=list)
    work_dir: Path | None = None
    hyperparameters: dict = field(default_factory=dict)

    @classmethod
    def from_environment(cls, hp: dict) -> JobConfig:
        csv_file = _env("csvFile")
        if not csv_file:
            raise ValueError("No training CSV: the csvFile input is required.")
        dataset_type = _env("datasetType", "regression")
        # Two fields because the valid metrics differ by dataset type and upstream raises on a mismatch (run_kermt.py:213-218).
        metric = hp["classificationMetric"] if dataset_type == "classification" else hp["metric"]
        base = BASE_CKPT_DEFAULT
        if not Path(base).is_file():
            raise FileNotFoundError(
                f"The pretrained KERMT checkpoint {base} is not in the image. It is baked at build time "
                "(Dockerfile); a missing file means a broken image, and training from random weights would be a different model."
            )
        return cls(
            csv_file=csv_file,
            property_column=_env("propertyColumn") or "",
            smiles_column=_env("smilesColumn", "smiles"),
            dataset_type=dataset_type,
            validation_mode=_env("validationMode", "random"),
            validation_csv=_env("validationCsvFile"),
            epochs=int(hp["epochs"]),
            batch_size=int(hp["batchSize"]),
            ensemble_size=int(hp["ensembleSize"]),
            split_type=str(hp["splitType"]),
            metric=str(metric),
            base_checkpoint=base,
            hyperparameters=dict(hp),
        )


# --------------------------------------------------------------------------------------------- data preparation

def rename_smiles(df, smiles_col):
    """Rename the chosen column to `smiles`, dropping any column already using that name (get_inputs.py:_kermt_rename_smiles).

    pandas permits duplicate column labels, so renaming onto a name the frame already carries would yield two `smiles` columns
    and the first (the one the user did not pick) would win downstream.
    """
    if smiles_col != "smiles" and "smiles" in df.columns:
        df = df.drop(columns=["smiles"])
    return df.rename(columns={smiles_col: "smiles"})


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def require_readable_labels(df, column: str, dataset_type: str, source: str) -> None:
    """Refuse a property column the trainer cannot read, before it fails there with a bare message.

    Upstream reads every target with `float(x)` (kermt/data/moldataset.py:76), so a text label ('active') dies with "could not
    convert string to float", and a classification run asserts every label is 0 or 1 (kermt/util/utils.py:467), which fails with
    an empty AssertionError for anything else. Both inputs crashed the built-in the same way; nothing that trained before is
    refused here. The values are checked as the CSV the trainer reads will spell them (`to_csv`).
    """
    values = [str(v) for v in df[column].unique()]
    text = [v for v in values if not _is_number(v)]
    if text:
        raise ValueError(
            f"Property column '{column}' in the {source} must hold numbers (for a classification run, only 0 and 1), but "
            f"{len(text)} distinct value(s) are not numbers (e.g. {', '.join(repr(v) for v in sorted(text)[:5])}). Encode the "
            "property as a number (for a classification run 1 = positive, 0 = negative) and resubmit."
        )
    if dataset_type == "classification":
        other = [v for v in values if float(v) not in (0.0, 1.0)]
        if other:
            raise ValueError(
                f"Property column '{column}' in the {source} must hold only 0 and 1 for a classification run (binary "
                f"labels), but {len(other)} distinct value(s) are something else (e.g. "
                f"{', '.join(repr(v) for v in sorted(other)[:5])}). Encode the classes as 1 (positive) and 0 (negative), "
                "or choose regression, and resubmit."
            )


def prepare_data(cfg: JobConfig, work: Path) -> tuple[Path, Path | None]:
    """Shape the user's CSV for KERMT, as get_inputs.py kermt_finetune() does (:17370-17449).

    KERMT has no --targets flag: every non-smiles column is a target and the smiles column is positional (first), so only the
    chosen two columns are kept, smiles first. Rows missing either are dropped. Returns (training csv, validation csv or None).
    """
    import pandas as pd

    smiles_col = cfg.smiles_column or "smiles"
    property_col = cfg.property_column
    df = pd.read_csv(cfg.csv_file)
    if smiles_col not in df.columns:
        raise ValueError(f"Column '{smiles_col}' not found in the uploaded CSV.\nAvailable columns: {list(df.columns)[:20]}")
    if not property_col:
        raise ValueError("Missing required field 'propertyColumn'. Select the column holding the property you want to train on.")
    if property_col not in df.columns:
        raise ValueError(f"Column '{property_col}' not found in the uploaded CSV.\nAvailable columns: {list(df.columns)[:20]}")
    if property_col == smiles_col:
        raise ValueError(f"The SMILES column and the property column must be different, but both are set to '{smiles_col}'.")
    if property_col == "smiles" and smiles_col != "smiles":
        raise ValueError(
            f"The property column cannot be named 'smiles' while a different column ('{smiles_col}') holds the SMILES. "
            "Please rename the property column."
        )
    df = df.dropna(subset=[smiles_col, property_col])
    if df.empty:
        raise ValueError(
            f"No rows remain after dropping entries with a missing '{smiles_col}' or '{property_col}'. Please check the uploaded CSV."
        )
    require_readable_labels(df, property_col, cfg.dataset_type, "training CSV")
    df = rename_smiles(df, smiles_col)[["smiles", property_col]]
    work.mkdir(parents=True, exist_ok=True)
    train_csv = work / "input.csv"
    df.to_csv(train_csv, index=False)

    val_csv = None
    if cfg.validation_mode == "custom":
        if not cfg.validation_csv:
            raise ValueError("validationMode is 'custom' but no validation CSV was uploaded (validationCsvFile).")
        vdf = pd.read_csv(cfg.validation_csv)
        if smiles_col not in vdf.columns or property_col not in vdf.columns:
            raise ValueError(
                f"The validation CSV must carry the same '{smiles_col}' and '{property_col}' columns as the training CSV."
            )
        vdf = vdf.dropna(subset=[smiles_col, property_col])
        if vdf.empty:
            raise ValueError(
                f"No rows remain in the validation CSV after dropping entries with a missing '{smiles_col}' or '{property_col}'."
            )
        require_readable_labels(vdf, property_col, cfg.dataset_type, "validation CSV")
        vdf = rename_smiles(vdf, smiles_col)[["smiles", property_col]]
        val_csv = work / "validation.csv"
        vdf.to_csv(val_csv, index=False)
    return train_csv, val_csv


def build_argv(cfg: JobConfig, train_csv: Path, val_csv: Path | None, save_dir: Path) -> list[str]:
    """The `main.py finetune` command line the built-in assembles (run_kermt.py finetune(), :200-231)."""
    argv = [
        "finetune",
        "--data_path", str(train_csv),
        "--save_dir", str(save_dir),
        # dataset_type accepts classification|regression ONLY (run_kermt.py:208-211).
        "--dataset_type", cfg.dataset_type,
        "--split_type", cfg.split_type,
        "--metric", cfg.metric,
        "--epochs", str(cfg.epochs),
        "--batch_size", str(cfg.batch_size),
        "--ensemble_size", str(cfg.ensemble_size),
    ]
    if cfg.base_checkpoint:
        argv += ["--checkpoint_path", cfg.base_checkpoint]
    if val_csv is not None:
        argv += ["--separate_val_path", str(val_csv)]
    return argv + list(cfg.extra_args)


# --------------------------------------------------------------------------------------------- the run

def assert_best_checkpoint(save_dir: Path) -> list[Path]:
    """Return the run's best-validation checkpoints, or raise naming what was found instead (run_kermt.py:_assert_best_checkpoint)."""
    produced = sorted(p for p in save_dir.rglob("model.pt") if p.is_file())
    if not produced:
        other = sorted(p.name for p in save_dir.rglob("*.pt"))
        raise RuntimeError(
            f"finetune selected no best-validation checkpoint (no model.pt under {save_dir}); found "
            + (", ".join(other) or "no .pt files")
        )
    return produced


def run_upstream_finetune(argv: list[str]):
    """What upstream main.py does for `finetune` without WORLD_SIZE (main.py:64-92, 107-109), minus argv parsing it owns."""
    from rdkit import RDLogger

    import kermt_fixed_pad
    from kermt.data.torchvocab import MolVocab  # noqa: F401 - imported for checkpoint (un)pickling, as main.py does
    from kermt.util.parsing import parse_args
    from kermt.util.utils import create_logger, setup_determinism
    from task.cross_validate import cross_validate

    # Every KERMT entry point must run with the neighbour-list width floored at 4 (run_kermt.py:25-29, :205): training and
    # inference then see the same graphs and a molecule's output no longer depends on its batch-mates.
    kermt_fixed_pad.install()
    RDLogger.logger().setLevel(RDLogger.CRITICAL)
    saved = sys.argv
    sys.argv = ["main.py", *argv]
    try:
        args = parse_args()
    finally:
        sys.argv = saved
    print(f"Setting up with random seed: {args.seed}", flush=True)
    setup_determinism(args.seed)
    print(f"args: {args}", flush=True)
    logger = create_logger(name="train", save_dir=args.save_dir, quiet=False)
    return cross_validate(args, logger)


def run_job(cfg: JobConfig) -> Path:
    """Prepare the data, train, and leave the complete artifact where the platform registers it. Returns the work directory."""
    import kermt_tracking

    work = cfg.work_dir or (tm.run_dir() / "work")
    shutil.rmtree(work, ignore_errors=True)  # a restarted job must not ensemble the previous attempt's members
    train_csv, val_csv = prepare_data(cfg, work)
    save_dir = work / "model"
    save_dir.mkdir(parents=True, exist_ok=True)

    sidecar = {
        "format": SIDECAR_FORMAT,
        "baseModel": BASE_MODEL_NAME,
        "datasetType": cfg.dataset_type,
        "propertyColumn": cfg.property_column,
        "metric": cfg.metric,
        "ensembleSize": cfg.ensemble_size,
        "splitType": cfg.split_type,
        "validationMode": cfg.validation_mode,
        "minNeighborWidth": 4,  # kermt_fixed_pad.KERMT_MIN_NEIGHBOR_WIDTH: the predictor installs the same floor
        "hyperparameters": cfg.hyperparameters,
    }
    tm.base_model(BASE_MODEL_NAME)  # the weights --checkpoint_path starts every member from; also in the sidecar
    tracker = kermt_tracking.Tracker(
        metric=cfg.metric, ensemble_size=cfg.ensemble_size, save_root=save_dir, sidecar=sidecar
    )
    kermt_tracking.HOOKS.install(tracker)
    try:
        run_upstream_finetune(build_argv(cfg, train_csv, val_csv, save_dir))
    finally:
        kermt_tracking.HOOKS.uninstall()

    unscored = tracker.members_never_selected()
    if unscored:
        # Their model.pt is the untrained starting weights (see Tracker.members_never_selected). The built-in would
        # register such a run (run_kermt.py:227 only checks that a model.pt exists); here it fails, and whatever a platform
        # could register is removed first (a checkpoint of the members that did improve would still carry the untrained
        # ones).
        shutil.rmtree(tm.run_dir() / "checkpoints", ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)
        raise RuntimeError(
            f"ensemble member(s) {', '.join(map(str, unscored))} never had a finite validation {cfg.metric} in any of "
            f"{cfg.epochs} epoch(s), so no epoch was ever selected and the saved model would be the untrained starting "
            f"weights; not registering it. The validation set cannot score this metric (for example, a classification "
            f"validation set holding one class has no auc, and r2 needs at least 2 rows): add rows, pick another metric, "
            f"or change splitType."
        )
    members = assert_best_checkpoint(save_dir)
    print(f"finetune produced {len(members)} checkpoint file(s)", flush=True)
    if tracker.best_step is None:
        # Every member improved, but no recorded checkpoint holds the final best ensemble: no write succeeded, or the write of
        # the last improvement failed and an older checkpoint (older weights) survives. The platform registers the best
        # checkpoint that still exists, so remove them all and let it register the artifact directory, which must hold the
        # same complete bundle a checkpoint would (the working tree still has every member's final model.pt).
        shutil.rmtree(tm.run_dir() / "checkpoints", ignore_errors=True)
        artifact = tm.artifact_dir()
        kermt_tracking.write_bundle(save_dir, artifact)
        tm_track.write_sidecar(artifact, sidecar)
        print(f"no checkpoint holds the final ensemble; wrote it to {artifact}", flush=True)
    shutil.rmtree(work, ignore_errors=True)  # the registered directory is a hard-linked copy; drop the working tree
    return work


# The predictor is declared in predictor.py (the build reads decorators from every .py file).

if __name__ == "__main__":
    main()
