# KERMT Property Prediction Finetuning

Finetune NVIDIA's KERMT molecular graph transformer (`NV-KERMT-70M-v2`) on your own table of molecules and one property, on
Tamarind. Watch the loss and metric curves live, compare runs in Experiments, and run the trained model on new SMILES.
Open source; fork it to change the training.

## What it trains

A property predictor (regression or classification) on top of the pretrained KERMT encoder. You supply a CSV with a SMILES column
and one property column; every other column is ignored (KERMT would otherwise treat each extra column as another target, so
only the two you pick are kept, SMILES first). Rows missing either value are dropped. An optional second CSV with the same two
columns is the validation set (see Known defects before using it). Example (header plus rows):

```
smiles,logp
CCO,-0.0014
c1ccccc1O,1.3922
```

An ensemble of up to 5 models can be trained; the registered model is the whole ensemble.

## Settings

Inputs

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `csvFile` | file (csv) | required | Training table |
| `smilesColumn` | text | `smiles` | Column holding SMILES |
| `propertyColumn` | text | required | Column holding the property; must differ from the SMILES column |
| `datasetType` | dropdown | `regression` | `regression` or `classification` (0/1 labels) |
| `validationMode` | dropdown | `random` | `random` splits the training CSV; `custom` uses `validationCsvFile` |
| `validationCsvFile` | file (csv) | none | Only with `custom` |

Hyperparameters (same names, defaults and bounds as the built-in `kermt-finetune` form)

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `epochs` | int, 1 to 300 | 30 | Training epochs per ensemble member |
| `batchSize` | int, 1 to 512 | 32 | Training batch size |
| `ensembleSize` | int, 1 to 5 | 1 | Number of models trained and averaged |
| `splitType` | choice | `scaffold_balanced` | `random` or `scaffold_balanced`. **It changes the validation set**: do not rank runs with different values against each other, and do not sweep it. With a custom validation CSV the validation set is yours, but this still decides which 80% of the training CSV is kept for training (the other 20% is dropped, see Known defects), so it changes the training rows |
| `metric` | choice | `rmse` | Regression only: `rmse`, `mae`, `r2`, `spearmanr`. Picks the best epoch (see below). Changes what `val/score` means |
| `classificationMetric` | choice | `auc` | Classification only: `auc`, `prc-auc`, `accuracy`. Same role |

Not exposed, as in the built-in tool: learning rate (init 1e-4, max 1e-3, final 1e-4, 2 warmup epochs), dropout, seed (0), the
80/10/10 split fractions. A default run (30 epochs, ensemble 1) is minutes on one GPU; the form maximum (300 epochs x 5 models)
is inside the 16 h timeout, the built-in tool's default.

## What it reports

Live, one point per epoch, all ensemble members on one increasing step axis (`ensemble/member` says which):
`train/loss`, `val/loss`, `val/<metric>` (for example `val/rmse`), `val/score`, `train/lr`, `epoch`.

**Objective: `val/score`, maximised.** It is the selection metric made higher-is-better (`rmse` and `mae` are negated, the others
as they are), which is exactly the quantity the built-in trainer uses to decide which epoch's `model.pt` to keep. Registering
the best `val/score` therefore registers the epoch the built-in tool would have shipped, whichever metric you chose. (The audit's
candidate was `val/loss` minimised with `--select_by_loss`; that would change which epoch ships, so it was not used.)

Checkpoints: every time the last ensemble member improves, one checkpoint holding the whole ensemble is recorded (the finished
members plus that member's best epoch so far), so the registered directory is always a complete model. Once a checkpoint is
fully written the ones before it are deleted (they can only lose on the objective, and upstream replaces `model.pt` on every
improvement, so each old directory would keep its own ~199 MB file alive): one checkpoint directory is on disk at a time. During
the earlier members of an ensemble no checkpoint exists yet, and the run page shows curves only.

Final: `test/<metric>` and `test/score` of the ensemble on the 10% test split, logged at the registered checkpoint's step (so the
model card carries them) and as a summary. With a custom validation CSV and `random` there is no test split and no `test/*`; with `scaffold_balanced` see the first
Known defect: whole scaffolds that fit neither bin become a test set, and `test/*` is reported on them.

Datasets: train, validation and test fingerprints (`tm.log_dataset`), recorded right after the split. `scaffold_balanced` and
`random` splits are seeded (0), so two runs on the same CSV and `splitType` score on the same validation rows.

## Serving the model

`@tm.predictor` (`predictor.py`): input `smiles` (one or several, separated by a newline), output `predictions.csv` with
`predicted` (regression value, or the probability for classification) and `smiles`. An unparseable SMILES gives a blank row.
It behaves like the built-in `kermt-inference`: the mean over every ensemble member's best `model.pt`, scaler and arguments from
the first member, the neighbour-list width floored at 4 (`kermt_fixed_pad.py`, tamarind-utils PR 2396) and batch size 1, so a
molecule's prediction does not depend on what else is in the call. Serves models trained by this tool; the built-in
`kermt-inference` tool cannot read these models (the artifact is a sub-directory, not the built-in's model folder).
There is no base-model mode: the built-in `kermt` embeddings tool is a separate tool.

## Differences from the built-in Tamarind tool

Only what the platform forces or tracking needs:

- **Reporting** (the point of this repo): hyperparameters, live curves, checkpoints, datasets and test scores. The built-in tool
  registers no metric at all.
- **Resources.** Training declares L4 / 24Gi / 4 CPU. The built-in tool asks for a bare GPU (T4 / 12Gi / 3 CPU) and the platform
  escalates T4 to L4 to L40S on an out-of-memory error; a custom tool declares one tier, so this starts one tier up. Timeout 16 h
  (the built-in's default). The predictor declares T4 / 12Gi, the built-in's inference baseline.
- **Best checkpoint through `tm.checkpoint`**, written as `fold_0/model_<i>/model.pt` plus `tamarind_sidecar.json`
  (what the built-in kept in the model row: base model, data type, property column; plus metric, ensemble size and neighbour width).
  `last_checkpoint.pt` (restart state, 505 MB beside a 199 MB `model.pt`) is deleted after each member instead of after training.
- **Inputs.** The CSV pickers become a `file` input plus `text` inputs (custom tools have no csv or column input type).
  The two metric dropdowns lose their blank option: blank meant the KERMT default, which is now the default value (`rmse`, `auc`).
- **Custom validation mode without a validation CSV** is an error here; the built-in silently fell back to a random split.
- **A failed checkpoint write cannot register a wrong model.** `tm.checkpoint` records a directory before the ensemble is
  copied into it. If the copy fails (disk full, say), that directory is deleted at once, training goes on, and if the failed
  write was the last improvement every recorded checkpoint is removed after training and the final ensemble is written to the
  artifact directory instead, so the registered model is never an older epoch or half an ensemble; its test scores are then
  reported as a summary only (not attached to a checkpoint step). If the artifact write fails too, the run fails.
- **A property the trainer cannot read is refused up front.** Upstream reads every target with `float()`, and a classification
  run asserts every label is 0 or 1, so text labels (`active`) and classification labels other than 0 and 1 died deep in
  training with a bare message; the form text (copied from the built-in's, which promised `active/inactive`) said they were
  accepted. Now `datasetType` says classification takes the numbers 0 and 1, and the training and validation CSVs are checked
  before training. Nothing that trained before is refused.
- **A run whose validation score is never a number fails.** Upstream writes `model.pt` before the first epoch and again only when
  an epoch's validation score beats the best, and a NaN beats nothing: with a validation set that cannot score the metric (one
  class has no `auc`, one row has no `r2`) the file stays the untrained starting weights, and the built-in (the same upstream
  trainer, checking only that a `model.pt` exists) would register that model as a finished run. Here the run stops with an
  error naming the members and the metric, and nothing is registered. A run with at least one finite validation score per
  member is unchanged.
- The trainer runs in-process (upstream `main.py finetune` without `WORLD_SIZE`, as the built-in's launcher also forces), with the
  neighbour-width patch installed, instead of in a subprocess.
- Seven marked lines in the vendored `task/train.py` call the tracking hooks (`third_party/train.py.tamarind-patch.diff` is the
  complete diff against upstream; training is untouched).

## Known defects, not fixed (a faithful port)

- **Custom validation drops 20% of the training rows.** With a validation CSV and no test CSV, upstream calls
  `split_data(sizes=(0.8, 0.2, 0.0))` and discards the middle 20% (upstream `task/train.py:682-684`). With `random` the model trains
  on 80% of the training CSV and no row is held out for testing. With `scaffold_balanced` it can train on less than 80%: `scaffold_split` puts
  every whole scaffold that fits neither the 80% training bin nor the discarded 20% bin into its third return value (upstream
  `kermt/util/utils.py:560-569`), which this mode keeps as `test_data` (two scaffolds holding 60% and 40% of the rows leave
  one of them as the test set). Those rows are neither trained on nor validated on, `datasets` records them as `test` and
  `test/*` is reported on them; the built-in forwards the same split. Which 80% is kept follows `splitType` (upstream applies it to that split too, and the built-in tool forwards it in every mode), so the two choices train on different subsets. `tests/test_smoke.py` pins this.
- **The learning-rate schedule counts floor(training rows / batchSize) steps per epoch** (upstream `kermt/util/utils.py:724`),
  but the loader takes the ceiling (the last partial batch is kept), so warmup and decay finish early; with fewer training
  rows than `batchSize` (the default is 32) the count is 0 and the rate stays at its initial 1e-4 for the whole run (measured:
  `train/lr` 1e-4 on every epoch, finite loss, no crash). The built-in's trainer is the same file, and fixing it changes the
  schedule every run trains on, so it is kept; with a small CSV prefer a smaller `batchSize`.
- A molecule with an atom of more than four neighbours (SF6, PF6-, aryl-SF5) widens its own batch past the floor. The predictor
  runs at batch size 1, so only that molecule is affected; during training such a molecule can shift the other molecules in its batch.
- Prediction takes the scaler from the first ensemble member only; correct because the members of one run share one split.
- The validation set both selects the checkpoint and is the reported `val/*` score (optimistic); only `test/*` is held out.
- Upstream's `--early_stop_epoch` is not implemented (training always runs all epochs); `save_splits` is commented out upstream
  (the hooks record the split instead).

## Upstream and licences

- Code: NVIDIA-Digital-Bio/KERMT at `8828743036675d1b6d5f4586ef7bcfea70233d59`, **Apache-2.0** (vendored in `kermt/` and `task/`
  with a header naming the source file and pin; licence text in `third_party/KERMT-LICENSE-Apache-2.0.txt`; part of it carries the
  Tencent AI Lab MIT notice in the file header). Tamarind's `kermt_fixed_pad.py` is vendored from tamarind-utils.
- Weights: `nvidia/NV-KERMT-70M-v2` at revision `7df5eb3179235fdea1e8124db73215da33d77dce`, **NVIDIA Open Model License**
  (commercially usable; redistribution requires giving recipients the agreement and a notice file reading "Licensed by NVIDIA
  Corporation under the NVIDIA Open Model License"). The image build downloads them from Hugging Face with the checkpoint's sha256
  checked, keeps the licence text beside them and writes that notice (`/opt/kermt/model/NV-KERMT-70M-v2/`). The weights are not in
  this repository. A model you finetune is a Derivative Model, owned by you under the agreement.

## Develop locally (CPU, no Docker)

`cuik_molmaker` is on conda-forge only, so the smoke tests run in a conda env (the CI uses the same file):

```bash
micromamba create -y -n kermt-ci -f dev/environment-ci.yml
micromamba run -n kermt-ci pytest tests -q
```

The tests generate their fixtures in code and train a tiny randomly initialised encoder (the 282 MB pretrained checkpoint is baked
into the Docker image, not into this repo). To check a run's output by hand:

```bash
python dev/check_conformance.py tamarind_run --objective val/score:max --require-file tamarind_sidecar.json \
  --require-file fold_0/model_0/model.pt --source train.py predictor.py
```

`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
