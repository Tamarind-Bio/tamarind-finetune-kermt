"""Unit tests: the data preparation port, the selection-metric sign, the vendored-patch inventory, the neighbour-width floor."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from conftest import ROOT, write_csv

import kermt_tracking
import predictor
import train as train_module


def _cfg(csv_path, **kw):
    base = {"csv_file": str(csv_path), "property_column": "y", "smiles_column": "smi", "base_checkpoint": None}
    base.update(kw)
    return train_module.JobConfig(**base)


def test_prepare_data_keeps_only_the_two_columns_smiles_first_and_drops_incomplete_rows(tmp_path):
    csv_path = write_csv(tmp_path / "d.csv", ["extra", "y", "smi"], [("a", 1.0, "CCO"), ("b", "", "CCN"), ("c", 3.0, ""), ("d", 4.0, "CCC")])
    train_csv, val_csv = train_module.prepare_data(_cfg(csv_path), tmp_path / "work")
    assert val_csv is None
    assert train_csv.read_text().splitlines() == ["smiles,y", "CCO,1.0", "CCC,4.0"]  # no `extra` column: KERMT would train on it


def test_prepare_data_does_not_let_an_unrelated_smiles_column_win(tmp_path):
    # get_inputs.py _kermt_rename_smiles: a CSV that already has an unrelated `smiles` column next to the chosen one.
    csv_path = write_csv(tmp_path / "d.csv", ["smiles", "canonical", "y"], [("WRONG", "CCO", 1.0), ("WRONG", "CCN", 2.0)])
    train_csv, _ = train_module.prepare_data(_cfg(csv_path, smiles_column="canonical"), tmp_path / "work")
    assert train_csv.read_text().splitlines() == ["smiles,y", "CCO,1.0", "CCN,2.0"]


@pytest.mark.parametrize(
    "header,kw,message",
    [
        (["smi", "y"], {"smiles_column": "nope"}, "Column 'nope' not found"),
        (["smi", "y"], {"property_column": "nope"}, "Column 'nope' not found"),
        (["smi", "y"], {"property_column": ""}, "Missing required field 'propertyColumn'"),
        (["smi", "y"], {"property_column": "smi"}, "must be different"),
        (["smiles", "y2"], {"smiles_column": "y2", "property_column": "smiles"}, "cannot be named 'smiles'"),
    ],
)
def test_prepare_data_refuses_what_the_builtin_refuses(tmp_path, header, kw, message):
    csv_path = write_csv(tmp_path / "d.csv", header, [("CCO", 1.0)])
    with pytest.raises(ValueError, match=message):
        train_module.prepare_data(_cfg(csv_path, **kw), tmp_path / "work")


@pytest.mark.parametrize(
    "dataset_type,labels,message",
    [
        pytest.param("classification", ["active", "inactive", "active"], r"only 0 and 1.*'active'|must hold numbers.*'active'",
                     id="classification, text labels (the form once promised active/inactive)"),
        pytest.param("classification", [0, 1, 2], r"only 0 and 1.*'2'", id="classification, three classes"),
        pytest.param("classification", [True, False, True], "must hold numbers", id="classification, True/False (written as text)"),
        pytest.param("regression", [1.5, "high", 2.5], "must hold numbers.*'high'", id="regression, a text value"),
        pytest.param("classification", [0, 1, 1], None, id="classification, 0 and 1"),
        pytest.param("classification", [0.0, 1.0, 1.0], None, id="classification, 0.0 and 1.0"),
        pytest.param("regression", [1.5, -2, 3e-5], None, id="regression, numbers"),
    ],
)
def test_prepare_data_refuses_labels_the_trainer_cannot_read(tmp_path, dataset_type, labels, message):
    """Review round 3: upstream reads each target with float() (moldataset.py:76) and a classification run asserts 0/1
    (utils.py:467); both used to fail deep in training with a bare message. Only inputs that crashed are refused."""
    smiles = ["CCO", "CCN", "CCC"]
    train = write_csv(tmp_path / "t.csv", ["smi", "y"], list(zip(smiles, labels)))
    val = write_csv(tmp_path / "v.csv", ["smi", "y"], list(zip(smiles, labels)))
    for cfg in (_cfg(train, dataset_type=dataset_type),
                _cfg(train, dataset_type=dataset_type, validation_mode="custom", validation_csv=str(val))):
        if message is None:
            train_module.prepare_data(cfg, tmp_path / "work")
        else:
            with pytest.raises(ValueError, match=message):
                train_module.prepare_data(cfg, tmp_path / "work")
    # a bad VALIDATION csv alone is refused too, and named as such
    if message is not None:
        good = write_csv(tmp_path / "g.csv", ["smi", "y"], [("CCO", 1.0), ("CCN", 0.0)])
        with pytest.raises(ValueError, match="validation CSV"):
            train_module.prepare_data(_cfg(good, dataset_type=dataset_type, validation_mode="custom", validation_csv=str(val)),
                                      tmp_path / "work2")


def test_the_form_does_not_promise_text_classification_labels():
    """Review round 3: config.json told users classification takes categorical labels such as active/inactive; the trainer
    only reads the numbers 0 and 1."""
    import json

    inputs = {i["name"]: i for i in json.loads((ROOT / "config.json").read_text())["inputs"]}
    descr = inputs["datasetType"]["descr"]
    assert "categorical" not in descr.lower()
    assert "0 and 1" in descr


def test_prepare_data_refuses_an_empty_table_and_a_missing_custom_validation_file(tmp_path):
    empty = write_csv(tmp_path / "e.csv", ["smi", "y"], [("CCO", "")])
    with pytest.raises(ValueError, match="No rows remain"):
        train_module.prepare_data(_cfg(empty), tmp_path / "w1")
    ok = write_csv(tmp_path / "ok.csv", ["smi", "y"], [("CCO", 1.0)])
    with pytest.raises(ValueError, match="no validation CSV"):
        train_module.prepare_data(_cfg(ok, validation_mode="custom"), tmp_path / "w2")


def test_prepare_data_shapes_the_custom_validation_csv_the_same_way(tmp_path):
    train = write_csv(tmp_path / "t.csv", ["smi", "y"], [("CCO", 1.0)])
    val = write_csv(tmp_path / "v.csv", ["junk", "smi", "y"], [("a", "CCN", 2.0), ("b", "CCC", "")])
    _, val_csv = train_module.prepare_data(_cfg(train, validation_mode="custom", validation_csv=str(val)), tmp_path / "work")
    assert val_csv.read_text().splitlines() == ["smiles,y", "CCN,2.0"]


def test_build_argv_matches_the_builtin_command_line(tmp_path):
    cfg = _cfg(tmp_path / "d.csv", base_checkpoint="/opt/kermt/model/NV-KERMT-70M-v2/kermt_contrastive_v2.0.pt", epochs=7,
               batch_size=16, ensemble_size=3, split_type="scaffold_balanced", metric="mae", dataset_type="regression")
    argv = train_module.build_argv(cfg, Path("in.csv"), Path("val.csv"), Path("save"))
    assert argv == [
        "finetune", "--data_path", "in.csv", "--save_dir", "save", "--dataset_type", "regression", "--split_type", "scaffold_balanced",
        "--metric", "mae", "--epochs", "7", "--batch_size", "16", "--ensemble_size", "3",
        "--checkpoint_path", "/opt/kermt/model/NV-KERMT-70M-v2/kermt_contrastive_v2.0.pt", "--separate_val_path", "val.csv",
    ]


@pytest.mark.parametrize(
    "metric,value,expected",
    [("rmse", 0.5, -0.5), ("mae", 2.0, -2.0), ("r2", 0.8, 0.8), ("spearmanr", 0.3, 0.3), ("auc", 0.9, 0.9), ("prc-auc", 0.7, 0.7), ("accuracy", 0.6, 0.6)],
)
def test_val_score_is_the_selection_metric_made_higher_is_better(metric, value, expected):
    # kermt/util/parsing.py:638: only rmse and mae are minimised.
    assert kermt_tracking.signed_score(metric, value) == expected


def test_the_vendored_trainer_differs_from_upstream_only_at_the_marked_sites():
    text = (ROOT / "task" / "train.py").read_text()
    assert len(re.findall(r"_TM\.on_(split|epoch|best|member_done|run_done)\(", text)) == 6  # best appears twice
    assert text.count("_TM.on_best(") == 2
    patch = (ROOT / "third_party" / "train.py.tamarind-patch.diff").read_text()
    added = [line for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")]
    assert all("TAMARIND" in line or "_TM" in line or "Vendored from" in line for line in added), added
    assert not [line for line in patch.splitlines() if line.startswith("-") and not line.startswith("---")]  # nothing removed


def test_hooks_do_nothing_until_a_tracker_is_installed():
    hooks = kermt_tracking.Hooks()
    hooks.on_epoch(0, 0, 1.0, 1.0, 1.0, 0.1, None)  # no implementation: must not raise
    boom = type("Boom", (), {"on_epoch": lambda self, *a: (_ for _ in ()).throw(RuntimeError("x"))})()
    hooks.install(boom)
    hooks.on_epoch(0, 0, 1.0, 1.0, 1.0, 0.1, None)  # a failing tracker never ends a training run


@pytest.mark.parametrize(
    "value,expected",
    [("CCO", ["CCO"]), ("CCO\nc1ccccc1\n", ["CCO", "c1ccccc1"]), ("CCO, CCN", ["CCO", "CCN"]), (["CCO", " CCN "], ["CCO", "CCN"]),
     ('["CCO","CCN"]', ["CCO", "CCN"]), (None, []), ("", [])],
)
def test_parse_smiles(value, expected):
    assert predictor.parse_smiles(value) == expected


def test_neighbour_width_is_floored_at_four_on_the_real_batch_graph():
    """kermt_fixed_pad (utils PR 2396): a lone small molecule must be padded to width 4, so its output equals the one it gets in a
    batch. Uses the vendored upstream BatchMolGraph, not a fake."""
    from argparse import Namespace

    import kermt_fixed_pad
    from kermt.data import molgraph

    args = Namespace(bond_drop_rate=0, no_cache=True, use_cuikmolmaker_featurization=False)
    try:
        import torch  # noqa: F401
        before = molgraph.BatchMolGraph.__init__
        kermt_fixed_pad.install()
        graph = molgraph.mol2graph(["CCO"], {}, args)
        assert graph.a2b.size(1) >= 4
        assert graph.a2a.shape == graph.a2b.shape
    finally:
        molgraph.BatchMolGraph.__init__ = before
