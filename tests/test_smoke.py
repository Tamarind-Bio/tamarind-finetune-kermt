"""CPU smoke: the real training path on a tiny fixture, then the real predictor on what it registered, then the conformance checker.

Stand-ins (see conftest.py): a tiny random-init encoder instead of the 282 MB pretrained checkpoint, and a no-op torch.cuda.set_device.
Everything else is the shipped code: vendored KERMT trainer and predictor, the tracking hooks, tm_track, the SDK's checkpoint
bookkeeping and its predictor runner.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import ROOT, TINY_ENCODER, write_csv

import train as train_module

CHECKER = ROOT / "dev" / "check_conformance.py"


def _checker():
    spec = importlib.util.spec_from_file_location("check_conformance", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _train(run_dir, tmp_path, rows, *, ensemble_size=2, epochs=6, batch_size=16, split_type="random", metric="rmse",
           **overrides) -> Path:
    csv_path = write_csv(tmp_path / "data.csv", ["smi", "logp", "unused"], [(s, v, "x") for s, v in rows])
    cfg = train_module.JobConfig(
        csv_file=str(csv_path), property_column="logp", smiles_column="smi", epochs=epochs, batch_size=batch_size,
        ensemble_size=ensemble_size, split_type=split_type, metric=metric, base_checkpoint=None, extra_args=TINY_ENCODER,
        hyperparameters={"epochs": epochs}, **overrides,
    )
    train_module.run_job(cfg)
    return run_dir


def _remove_width_floor() -> None:
    import kermt_fixed_pad
    from kermt.data import molgraph

    while getattr(molgraph.BatchMolGraph.__init__, kermt_fixed_pad._MARK, False):
        molgraph.BatchMolGraph.__init__ = molgraph.BatchMolGraph.__init__.__wrapped__
    assert not getattr(molgraph.BatchMolGraph.__init__, kermt_fixed_pad._MARK, False)


def _registered_dir(run_dir: Path) -> Path:
    records = _jsonl(run_dir / "checkpoints.jsonl")
    chosen = _checker().chosen_checkpoint(records, ("val/score", "max"), run_dir)
    assert chosen is not None, "no checkpoint directory would register"
    return Path(chosen[0])


@pytest.fixture
def trained(run_dir, tmp_path, rows):
    return _train(run_dir, tmp_path, rows, ensemble_size=2, epochs=6)


def test_training_reports_what_the_platform_reads(trained):
    out = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(trained), "--objective", "val/score:max",
         "--require-file", "tamarind_sidecar.json", "--require-file", "fold_0/model_0/model.pt",
         "--require-file", "fold_0/model_1/model.pt", "--source", "train.py", "predictor.py"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr

    metrics = _jsonl(trained / "metrics.jsonl")
    curve = [m for m in metrics if "step" in m]
    # Both ensemble members report on ONE increasing step axis (member 1 starts after member 0's last step).
    steps = [m["step"] for m in curve if "val/score" in m]
    assert steps == sorted(set(steps)) and len(steps) == 12
    for name in ("train/loss", "val/loss", "val/rmse", "val/score", "train/lr", "epoch"):
        assert all(name in m for m in curve if "val/score" in m), name
    # val/score is the selection metric made higher-is-better: rmse is negated.
    assert all(m["val/score"] == pytest.approx(-m["val/rmse"]) for m in curve if "val/score" in m)
    # The ensemble's test score is logged AT the registered checkpoint's step (so the model card carries it) and as a summary.
    registered = [r for r in _jsonl(trained / "checkpoints.jsonl") if r["path"] == str(_registered_dir(trained))][-1]
    assert any(m.get("step") == registered["step"] and "test/rmse" in m for m in metrics)
    assert any("step" not in m and "final/test/rmse" in m for m in metrics)
    # train, validation and test are recorded
    assert {d["role"] for d in _jsonl(trained / "datasets.jsonl")} == {"train", "validation", "test"}


def test_one_directory_holds_the_whole_ensemble(trained):
    directory = _registered_dir(trained)
    members = sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*.pt"))
    # both members' best model.pt, and never a last_checkpoint.pt (restart state; kermt's --checkpoint_dir walk would ensemble it)
    assert members == ["fold_0/model_0/model.pt", "fold_0/model_1/model.pt"]
    sidecar = json.loads((directory / "tamarind_sidecar.json").read_text())
    assert sidecar["ensembleSize"] == 2 and sidecar["baseModel"] == "NV-KERMT-70M-v2" and sidecar["minNeighborWidth"] == 4
    # the working tree is gone: nothing but the checkpoint directories carries model weights out of the run
    assert not (trained / "work").exists()


def test_checkpoints_are_recorded_only_while_the_last_member_trains(trained):
    # CONTRACT section 4: a checkpoint is the WHOLE ensemble. Member 0 trains first (steps 0-5) and records none.
    metrics = _jsonl(trained / "metrics.jsonl")
    first_last_member_step = min(m["step"] for m in metrics if m.get("ensemble/member") == 1.0)
    records = _jsonl(trained / "checkpoints.jsonl")
    assert records and all(r["step"] >= first_last_member_step for r in records)


def test_predictor_serves_the_registered_directory(trained, tmp_path):
    from tamarind.finetune import predict as sdk_predict

    directory = _registered_dir(trained)
    _remove_width_floor()  # training installed it in this process; the predictor must install it on its own
    out = tmp_path / "predictions.csv"
    smiles = ["CCO", "c1ccccc1O", "not_a_smiles", "CCN(CC)CC"]
    sdk_predict.run("predictor.py:KermtPredictor", weights_dir=directory, inputs={"smiles": "\n".join(smiles)}, out=out)

    checker = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(trained), "--objective", "val/score:max", "--predictions", str(out),
         "--columns", "predicted"], capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert checker.returncode == 0, checker.stdout

    import csv

    # the predictor installed the neighbour-width floor on the real batch graph class (kermt_fixed_pad.py)
    import kermt_fixed_pad
    from kermt.data import molgraph

    assert getattr(molgraph.BatchMolGraph.__init__, kermt_fixed_pad._MARK, False)

    got = list(csv.DictReader(out.open()))
    assert [r["smiles"] for r in got] == smiles  # row order and count are preserved
    assert got[2]["predicted"] == ""  # an unparseable SMILES is a blank row, as in the built-in
    assert all(r["predicted"] != "" for r in (got[0], got[1], got[3]))


def test_prediction_is_the_mean_of_the_ensemble_members(trained, tmp_path):
    import predictor

    directory = _registered_dir(trained)
    members = predictor.find_members(directory)
    assert len(members) == 2
    smiles = ["CCO", "c1ccccc1O", "CCN(CC)CC", "C1CCCCC1"]
    model = predictor.KermtPredictor()
    model.load(directory)
    served = model.predict({"smiles": "\n".join(smiles)})
    singles = [predictor.run_upstream_predict([m], smiles)[1] for m in members]
    assert [r["smiles"] for r in served] == smiles
    for i in range(len(smiles)):
        assert served[i]["predicted"] == pytest.approx((singles[0][i][0] + singles[1][i][0]) / 2, abs=1e-5)
    # the two members really differ, so the mean is not vacuous
    assert any(abs(singles[0][i][0] - singles[1][i][0]) > 1e-6 for i in range(len(smiles)))


def test_ensemble_of_one_checkpoints_every_improvement(run_dir, tmp_path, rows):
    _train(run_dir, tmp_path, rows, ensemble_size=1, epochs=30, batch_size=8)
    records = _jsonl(run_dir / "checkpoints.jsonl")
    scores = [r["metrics"]["val/score"] for r in records]
    assert len(records) >= 2 and scores == sorted(scores) and len(set(scores)) == len(scores)  # strictly improving
    directory = _registered_dir(run_dir)
    assert directory.name == f"step-{records[-1]['step']:08d}"  # the best (= last) improvement is what registers
    # Review round 5: only that one is kept. The SDK's own pruning leaves the previous directory beside the new one (measured: 2
    # after 16 improvements), and each pins its own ~199 MB model.pt inode because upstream replaces model.pt on every save.
    retained = sorted(p.name for p in (run_dir / "checkpoints").iterdir())
    assert len(records) >= 3 and retained == [directory.name], f"superseded checkpoints are still on disk: {retained}"


def test_custom_validation_drops_a_fifth_of_the_training_rows_known_upstream_defect(run_dir, tmp_path, rows):
    """KNOWN DEFECT, NOT FIXED (task/train.py:682-684, upstream): with a separate validation CSV and no test CSV, upstream calls
    split_data(sizes=(0.8, 0.2, 0.0)) and discards the middle 20%. The model trains on 80% of the training CSV. This test pins
    the faithful behaviour so a future fix is a deliberate act."""
    n = len(rows)
    val_csv = write_csv(tmp_path / "val.csv", ["smi", "logp"], rows[:10])
    _train(run_dir, tmp_path, rows, ensemble_size=1, epochs=2, validation_mode="custom", validation_csv=str(val_csv))
    datasets = {d["role"]: d for d in _jsonl(run_dir / "datasets.jsonl")}
    assert datasets["train"]["rows"] == int(0.8 * n) and datasets["validation"]["rows"] == 10
    assert "test" not in datasets  # custom validation mode has no test slice: no test/* metrics
    assert not any("test/rmse" in m for m in _jsonl(run_dir / "metrics.jsonl"))


def test_custom_validation_still_applies_the_split_type_to_the_training_csv_and_the_docs_say_so(run_dir, tmp_path, rows, monkeypatch):
    """Review finding: the docs said splitType is ignored with a custom validation CSV. It is not (upstream task/train.py:691-693 splits
    the training CSV 80/20 with args.split_type, and the built-in forwards --split_type in every mode), so the two choices train on
    different rows. This pins the behaviour (the two training sets differ) and the wording (nothing claims the setting is ignored)."""
    val_csv = write_csv(tmp_path / "val.csv", ["smi", "logp"], rows[:10])
    hashes = {}
    for split_type in ("random", "scaffold_balanced"):
        directory = run_dir / split_type
        directory.mkdir()
        monkeypatch.setenv("TAMARIND_RUN_DIR", str(directory))
        monkeypatch.setenv("TAMARIND_METRICS_FILE", str(directory / "metrics.jsonl"))
        _train(directory, tmp_path, rows, ensemble_size=1, epochs=1, validation_mode="custom", validation_csv=str(val_csv),
               split_type=split_type)
        datasets = {d["role"]: d for d in _jsonl(directory / "datasets.jsonl")}
        # random keeps exactly 80%; scaffold_balanced keeps whole scaffold groups, so about 80%
        assert (datasets["train"]["rows"] == int(0.8 * len(rows))) if split_type == "random" else (0.6 * len(rows) < datasets["train"]["rows"] < len(rows))
        hashes[split_type] = datasets["train"]["hash"]
    assert hashes["random"] != hashes["scaffold_balanced"]
    for name in ("train.py", "README.md", "config.json"):
        assert "ignored with a custom validation" not in (ROOT / name).read_text().lower(), name


@pytest.mark.parametrize("ensemble_size", [1, 2])
def test_a_run_whose_validation_never_scores_fails_instead_of_registering_the_untrained_weights(
    run_dir, tmp_path, rows, ensemble_size
):
    """Review round 2 (Codex P1): upstream writes model.pt BEFORE the epoch loop (task/train.py:294-295) and again only when the
    validation score beats the best, and a NaN never does. A one-row validation set has no r2 (every epoch NaN), so the file
    stays the untrained starting weights; the fallback then registered them while saying it wrote the final ensemble. The run
    must fail, naming the cause, and leave nothing a platform could register."""
    import tamarind as tm

    val_csv = write_csv(tmp_path / "val.csv", ["smi", "logp"], rows[:1])
    with pytest.raises(RuntimeError, match="never had a finite validation r2"):
        _train(run_dir, tmp_path, rows, ensemble_size=ensemble_size, epochs=2, metric="r2", validation_mode="custom",
               validation_csv=str(val_csv))
    assert not (run_dir / "checkpoints").exists(), "a checkpoint of the untrained weights is still registrable"
    assert not list(Path(tm.artifact_dir()).rglob("model.pt")), "the untrained weights were written as the artifact"


def test_a_checkpoint_bundling_a_member_that_never_scored_is_not_left_registrable(run_dir, tmp_path, rows, monkeypatch):
    """The last member records checkpoints as it improves, and each bundles every earlier member's model.pt. If an earlier member
    never scored (its hook never fired here: the same state as a NaN-only validation set for that member), those checkpoints
    would register its untrained weights, so the failing run removes them too."""
    import kermt_tracking

    original = kermt_tracking.Tracker.on_best
    monkeypatch.setattr(
        kermt_tracking.Tracker, "on_best",
        lambda self, member, epoch, path, args: original(self, member, epoch, path, args) if member != 0 else None,
    )
    with pytest.raises(RuntimeError, match=r"member\(s\) 0 never had a finite validation rmse"):
        _train(run_dir, tmp_path, rows, ensemble_size=2, epochs=3)
    assert _jsonl(run_dir / "checkpoints.jsonl"), "no checkpoint was recorded, so the removal below proves nothing"
    assert not (run_dir / "checkpoints").exists()


def test_custom_validation_with_scaffold_balanced_can_leave_a_test_set_known_upstream_behaviour(run_dir, tmp_path):
    """KNOWN BEHAVIOUR, NOT FIXED (kermt/util/utils.py:560-569, upstream; review round 3): scaffold_split puts a whole scaffold that
    fits neither the 80% train bin nor the 20% bin of size (0.8, 0.2, 0.0) into its THIRD return value, which custom-validation mode
    keeps as test_data. Two scaffolds (10 benzenes, 6 pyridines) always overflow one of them, so the run trains on only one scaffold
    and reports test/* on the other. Pinned so a change is deliberate, and so the README keeps saying it."""
    from rdkit import Chem
    from rdkit.Chem import Crippen

    benzenes = ["Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1", "CCCCc1ccccc1", "COc1ccccc1", "CCOc1ccccc1", "Clc1ccccc1",
                "Fc1ccccc1", "Nc1ccccc1", "Oc1ccccc1"]
    pyridines = ["Cc1ccncc1", "CCc1ccncc1", "COc1ccncc1", "Clc1ccncc1", "Nc1ccncc1", "Oc1ccncc1"]
    rows = [(s, round(Crippen.MolLogP(Chem.MolFromSmiles(s)), 4)) for s in benzenes + pyridines]
    val_csv = write_csv(tmp_path / "val.csv", ["smi", "logp"], rows[:4])
    _train(run_dir, tmp_path, rows, ensemble_size=1, epochs=1, validation_mode="custom", validation_csv=str(val_csv),
           split_type="scaffold_balanced")
    datasets = {d["role"]: d for d in _jsonl(run_dir / "datasets.jsonl")}
    assert datasets["test"]["rows"] in (6, 10) and datasets["train"]["rows"] + datasets["test"]["rows"] == len(rows)
    assert any("test/rmse" in m for m in _jsonl(run_dir / "metrics.jsonl")), "the overflow is scored, not discarded"
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert "fits neither the 80% training bin nor the discarded 20% bin" in readme
    assert "With a custom validation CSV there is no test split and no `test/*`." not in readme


@pytest.mark.parametrize("fail_from", [2, 1], ids=["last improvements fail after one good checkpoint", "every write fails"])
def test_a_failed_checkpoint_write_never_leaves_a_stale_or_partial_model_registrable(run_dir, tmp_path, rows, monkeypatch, fail_from):
    """Review round 4 (Codex P2): tm.checkpoint records its directory before the write starts, so a write that dies half way left a
    directory holding part of the ensemble (it wins on the objective and registers), and when the LAST improvement failed an older
    checkpoint (older weights) stayed registrable, with the test scores logged at its step. A failed write now deletes its
    directory, and a run whose last improvement is not recorded registers the final ensemble through the artifact directory."""
    import tamarind as tm

    import kermt_tracking

    original, calls = kermt_tracking.Tracker._save, {"n": 0}

    def flaky(self, path):
        calls["n"] += 1
        if calls["n"] >= fail_from:
            (path / "partial.txt").write_text("half an ensemble")
            raise OSError("no space left on device")
        original(self, path)

    monkeypatch.setattr(kermt_tracking.Tracker, "_save", flaky)
    _train(run_dir, tmp_path, rows, ensemble_size=1, epochs=30, batch_size=8)
    assert calls["n"] >= 2, "fewer than two improvements, so the last one cannot have failed after a good one"
    records = _jsonl(run_dir / "checkpoints.jsonl")
    assert _checker().chosen_checkpoint(records, ("val/score", "max"), run_dir) is None, "a stale or partial directory registers"
    artifact = Path(tm.artifact_dir())
    assert (artifact / "fold_0" / "model_0" / "model.pt").is_file() and (artifact / "tamarind_sidecar.json").is_file()
    metrics = _jsonl(run_dir / "metrics.jsonl")
    assert not any("test/rmse" in m and "step" in m for m in metrics), "test scores are attached to a checkpoint that is not the model"
    assert any("final/test/rmse" in m for m in metrics), "the test score is still reported as a summary"


def test_a_failed_write_deletes_its_own_directory_at_once(run_dir, tmp_path, monkeypatch):
    """tm.checkpoint records a directory BEFORE the save runs, so one holding part of the ensemble would win on the objective and
    register if the run died (or the last improvement failed) before anything else was recorded. Checked straight after the
    failure, not at the end of a run, where later checkpoints and the fallback would hide it."""
    import kermt_tracking

    tracker = kermt_tracking.Tracker(metric="rmse", ensemble_size=1, save_root=tmp_path / "save", sidecar={})
    tracker.on_epoch(0, 0, 1.0, 1.0, 0.5, 0.1, None)

    def half_a_write(self, path):
        (path / "partial.txt").write_text("half an ensemble")
        raise OSError("no space left on device")

    monkeypatch.setattr(kermt_tracking.Tracker, "_save", half_a_write)
    tracker.on_best(0, 0, "model.pt", None)
    [record] = _jsonl(run_dir / "checkpoints.jsonl")
    assert not Path(record["path"]).exists(), "the directory of the failed write is still there"
    assert tracker.best_step is None and tracker.checkpoints == 0
