"""Tracking hooks for the vendored KERMT trainer.

`task/train.py` (vendored from NVIDIA-Digital-Bio/KERMT, see third_party/train.py.tamarind-patch.diff) calls
`HOOKS` at seven marked sites. `HOOKS` does nothing until `install()` hands it a `Tracker`, so the trainer behaves
exactly like upstream outside this repo. The Tracker reports through `tm_track`; it never changes what is trained.

What it reports (the built-in kermt-finetune reports nothing today: finetune_output_processor.py:1337-1354 lifts no metric):

  per epoch   train/loss, val/loss, val/<metric> (the native name, for example val/rmse), val/score, train/lr, epoch
  val/score   the validation metric the trainer SELECTS ON, signed so that higher is better (rmse and mae are negated,
              parsing.py:638 `minimize_score`). It is the objective, so the registered model is the epoch the built-in
              tool would ship, whichever metric the user picked.
  split       tm.log_dataset for train / validation / test, right after the trainer's own split
  checkpoint  see Tracker.on_best
  final       test/<metric> and test/score of the ensemble, logged at the registered checkpoint's step
"""

from __future__ import annotations

import math
import os
import shutil
import sys
from pathlib import Path

import tm_track

MINIMISED = ("rmse", "mae")  # kermt/util/parsing.py:638: args.minimize_score = args.metric in ['rmse', 'mae']
OBJECTIVE = "val/score"


def signed_score(metric: str, value: float) -> float:
    """The selection metric with 'higher is better' for every metric."""
    return -value if metric in MINIMISED else value


def _warn(message: str) -> None:
    print(f"[kermt_tracking] {message}", file=sys.stderr, flush=True)


class Hooks:
    """What the vendored trainer calls. A no-op until a Tracker is installed; a hook never raises into training."""

    def __init__(self) -> None:
        self.impl = None

    def install(self, impl) -> None:
        self.impl = impl

    def uninstall(self) -> None:
        self.impl = None

    def _call(self, name: str, *args) -> None:
        if self.impl is None:
            return
        try:
            getattr(self.impl, name)(*args)
        except Exception as exc:  # noqa: BLE001 - reporting must never end a training run
            _warn(f"{name} failed: {type(exc).__name__}: {exc}")

    def on_split(self, train_data, val_data, test_data, args) -> None:
        self._call("on_split", train_data, val_data, test_data, args)

    def on_epoch(self, member, epoch, train_loss, val_loss, val_score, lr, args) -> None:
        self._call("on_epoch", member, epoch, train_loss, val_loss, val_score, lr, args)

    def on_best(self, member, epoch, model_path, args) -> None:
        self._call("on_best", member, epoch, model_path, args)

    def on_member_done(self, member, args) -> None:
        self._call("on_member_done", member, args)

    def on_run_done(self, ensemble_scores, args) -> None:
        self._call("on_run_done", ensemble_scores, args)


HOOKS = Hooks()


def link_or_copy(src: Path, dst: Path) -> None:
    """Hard link when the two paths share a filesystem (upstream replaces model.pt with os.replace, so the old inode
    a link points at is never rewritten), else copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def member_checkpoints(save_root: Path) -> list[Path]:
    """Every member's best-validation model.pt under the trainer's save root, in a fixed order.

    Only `model.pt`: upstream also writes last_checkpoint.pt every epoch (the LAST epoch's weights plus optimiser state,
    for restarts), and kermt's --checkpoint_dir walk would ensemble it with the best ones (run_kermt.py:_stage_checkpoints).
    """
    return sorted(p for p in save_root.rglob("model.pt") if p.is_file())


def write_bundle(save_root: Path, destination: Path) -> int:
    """The complete artifact: every ensemble member at its path relative to the save root (fold_0/model_<i>/model.pt)."""
    members = member_checkpoints(save_root)
    for source in members:
        link_or_copy(source, destination / source.relative_to(save_root))
    return len(members)


class Tracker:
    """Implements the hooks with tm_track.

    Ensemble members train one after another and each restarts its epoch counter at 0: one StepClock gives them one
    increasing step axis. A checkpoint is the WHOLE ensemble (CONTRACT section 4), so checkpoints are recorded only while
    the LAST member trains: by then members 0..N-2 are final, and the checkpoint holds them plus the last member's best
    epoch so far. With ensembleSize 1 that is every improvement. Before the last member starts there is no checkpoint
    (the run page shows curves, no model yet), which is the honest state: no complete ensemble exists.
    """

    def __init__(self, *, metric: str, ensemble_size: int, save_root: Path, sidecar: dict, clock=None) -> None:
        self.metric = metric
        self.ensemble_size = int(ensemble_size)
        self.save_root = Path(save_root)
        self.sidecar = dict(sidecar)
        self.clock = clock or tm_track.StepClock()
        self.checkpoints = 0
        self.scored_members: set[int] = set()
        # The step of the checkpoint holding the FINAL best ensemble: set by a write that succeeded, cleared by a later
        # improvement whose write failed. None at the end of training means no recorded checkpoint is the final model.
        self.best_step: int | None = None
        self._written: list[Path] = []  # directories of the writes that succeeded, oldest first
        self.test_metrics: dict[str, float] = {}
        self._current: tuple[int, dict[str, float]] | None = None

    # -- the split ---------------------------------------------------------------------------------------------
    def on_split(self, train_data, val_data, test_data, args) -> None:
        for role, data in (("train", train_data), ("validation", val_data), ("test", test_data)):
            if len(data) == 0:  # no test slice with a custom validation CSV unless the scaffold split overflows (task/train.py:682-684)
                continue
            rows = [(smiles, *[None if t is None else t for t in targets])
                    for smiles, targets in zip(data.smiles(), data.targets())]
            tm_track.log_dataset_safe(rows, role=role, name=f"{role} ({args.split_type}, seed {args.seed})")

    # -- one epoch ---------------------------------------------------------------------------------------------
    def on_epoch(self, member, epoch, train_loss, val_loss, val_score, lr, args) -> None:
        step = self.clock.step(int(epoch))
        metrics = {
            "train/loss": train_loss,
            "val/loss": val_loss,
            f"val/{self.metric}": val_score,
            OBJECTIVE: signed_score(self.metric, val_score) if _finite(val_score) else None,
            "train/lr": lr,
            "epoch": epoch,
        }
        if self.ensemble_size > 1:
            metrics["ensemble/member"] = member
        tm_track.log(metrics, step=step)
        self._current = (step, tm_track.numeric(metrics))

    # -- the trainer saved a new best model.pt for this member ---------------------------------------------------
    def on_best(self, member, epoch, model_path, args) -> None:
        self.scored_members.add(int(member))
        if member != self.ensemble_size - 1 or self._current is None:
            return
        step, metrics = self._current
        directory: list[Path] = []

        def save(path: Path) -> None:
            directory.append(path)
            self._save(path)

        try:
            written = tm_track.save_checkpoint(step, metrics, save, sidecar=self.sidecar)
        except Exception as exc:  # noqa: BLE001 - training goes on; run_job writes the final bundle if no checkpoint survives
            _warn(f"could not record the checkpoint at step {step}: {type(exc).__name__}: {exc}")
            # tm.checkpoint recorded this directory before the write began, and a directory holding part of the ensemble would
            # win on the objective and register as the model: delete it. The checkpoint recorded before it is now STALE (older
            # weights than this improvement), and so is every test score logged at its step, until a later write succeeds.
            self._discard(directory)
            self.best_step = None
            return
        self.checkpoints += 1
        self.best_step = step
        # This write is complete (copy, sidecar, and the check that it holds a file), so the checkpoints before it can only
        # lose on the objective. Delete them now: every one pins an inode per member (upstream replaces model.pt on each
        # improvement, so a hard link keeps the old ~199 MB file alive), and the SDK itself keeps the previous directory too.
        self._written.append(written)
        self._discard(self._written[:-1])
        del self._written[:-1]

    @staticmethod
    def _discard(directories) -> None:
        for path in directories:
            shutil.rmtree(path, ignore_errors=True)

    def members_never_selected(self) -> list[int]:
        """The ensemble members whose model.pt is still the untrained starting weights.

        Upstream writes model.pt once BEFORE the epoch loop (task/train.py:294-295, for a run of 0 epochs) and again only
        when an epoch's validation score beats the best so far. A NaN never beats anything, so a member whose validation
        score was NaN in every epoch (a one-class validation set has no auc, a one-row set no r2) never replaced it. Any
        finite score replaces it at least once (the first one beats +/-inf), so this is exactly the members that never
        had one.
        """
        return [m for m in range(self.ensemble_size) if m not in self.scored_members]

    def _save(self, path: Path) -> None:
        if write_bundle(self.save_root, path) != self.ensemble_size:
            raise RuntimeError(f"expected {self.ensemble_size} member checkpoints under {self.save_root}")

    # -- a member finished (its test evaluation has run) --------------------------------------------------------
    def on_member_done(self, member, args) -> None:
        for restart_state in Path(args.save_dir).rglob("last_checkpoint.pt"):
            restart_state.unlink()  # restart-only state (505 MB beside a 199 MB model.pt in a staging run)
        self.clock.next_segment()

    # -- the ensemble's test scores ---------------------------------------------------------------------------
    def on_run_done(self, ensemble_scores, args) -> None:
        scores = ensemble_scores if isinstance(ensemble_scores, (list, tuple)) else [ensemble_scores]
        finite = [float(s) for s in scores if _finite(s)]
        if not finite:  # no test slice (custom validation, no scaffold overflow) gives NaN
            return
        value = sum(finite) / len(finite)
        self.test_metrics = {f"test/{self.metric}": value, "test/score": signed_score(self.metric, value)}
        tm_track.log_final(self.test_metrics, self.best_step)


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
