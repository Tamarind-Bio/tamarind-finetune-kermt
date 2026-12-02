# Vendored from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8: run_scripts/kermt_fixed_pad.py (Tamarind code; fix merged as utils PR 2396).
# Unchanged apart from this header. Imported by train.py and predictor.py: install() floors the neighbour-list width at 4.
"""Run an upstream KERMT entry point with a fixed minimum neighbour-list width.

Usage (cwd = the KERMT checkout, which run_kermt._run already sets):

    python kermt_fixed_pad.py main.py finetune --data_path ...
    python kermt_fixed_pad.py task/extract_embeddings.py --checkpoint ...

WHY. Upstream KERMT (GROVER-derived; /opt/kermt in the image, NVIDIA-Digital-Bio/KERMT at
8828743, whose kermt/ task/ and main.py are unchanged since 81fd839) makes every
molecule's output depend on which OTHER molecules share its batch:

  * kermt/data/molgraph.py BatchMolGraph.__init__ pads each atom's incoming-bond list
    (a2b) to `max_num_bonds`, the largest atom degree in the whole BATCH, with index 0,
    and derives a2a = b2a[a2b] from it.
  * row 0 is a zero row on input, but MTBlock (kermt/model/layers.py) projects it
    through W_i, the activation and LayerNorm, after which it is a nonzero row.
  * kermt/util/nn_utils.py select_neighbor_and_aggregate sums the gathered neighbours
    with no mask, so every padding slot adds that nonzero row to the atom's message.

So an atom of degree d receives (batch width - d) copies of the padding row. Training
batches were almost always width 4 (any molecule with a quaternary C / N+ widens the
whole batch), while kermt-inference is fanned out one SMILES per job, so a molecule
whose own max degree is 2 or 3 was predicted at width 2 or 3 and got a different
answer from the one it gets inside a batch (up to 1.9 on a regression head, measured).

FIX. Never let a batch be narrower than KERMT_MIN_NEIGHBOR_WIDTH. That reproduces the
width the weights were trained at for every molecule whose atoms all have degree <= 4,
and it is applied to finetune, predict and embeddings alike, so training and inference
see the same geometry. Masking the padding properly would change what the pretrained
weights mean, so it is deliberately not attempted here.

RESIDUAL LIMIT. A molecule with an atom of degree > 4 (hypervalent S/P with five or six
heavy neighbours, e.g. SF6, an aryl-SF5 group, PF6-, PCl5) still widens its batch past 4,
and then every other molecule in that batch shifts too. (A sulfone is NOT one: its S has
four neighbours, so it sits exactly at the floor.) This floor removes the common case (width
< 4); it does not remove batch dependence above 4. Only an upstream masking change can.
"""
import functools
import os
import runpy
import sys

KERMT_MIN_NEIGHBOR_WIDTH = 4

_MARK = "_tamarind_fixed_neighbor_width"


def pad_neighbor_width(graph, width=KERMT_MIN_NEIGHBOR_WIDTH):
    """Widen a built BatchMolGraph's a2b to at least `width` columns, in place.

    The added columns are index 0, exactly what upstream itself pads with, so the result
    is the graph upstream would have built had a degree-`width` molecule been in the batch.
    a2a is REBUILT from the new a2b rather than padded on its own: it is b2a[a2b] upstream
    and get_components hands both to the model, so they must never disagree. b2b is
    reset because upstream derives it lazily from a2b (get_b2b).
    """
    import torch

    a2b = graph.a2b
    current = a2b.size(1)
    if current >= width:
        return graph
    pad = torch.zeros((a2b.size(0), width - current), dtype=a2b.dtype, device=a2b.device)
    graph.a2b = torch.cat([a2b, pad], dim=1)
    graph.a2a = graph.b2a[graph.a2b]
    graph.b2b = None
    graph.max_num_bonds = width
    return graph


def install(molgraph_module=None):
    """Wrap BatchMolGraph.__init__ so every batch built in this process is padded.

    Patching the CLASS reaches every construction site (mol2graph, MolCollator, the
    vocab collators, extract_embeddings) because they all build through this one class.
    Idempotent, so a second install cannot pad twice or stack wrappers.
    """
    if molgraph_module is None:
        from kermt.data import molgraph as molgraph_module
    cls = molgraph_module.BatchMolGraph
    if getattr(cls.__init__, _MARK, False):
        return cls
    original = cls.__init__

    @functools.wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        pad_neighbor_width(self)

    setattr(__init__, _MARK, True)
    cls.__init__ = __init__
    return cls


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit("usage: kermt_fixed_pad.py <upstream script> [args...]")
    script = argv[0]
    # main.py finetune spawns one process per GPU when WORLD_SIZE is set. Spawned children
    # re-import main.py fresh and never run this module, so they would train UNPATCHED
    # while this process looks patched. Refuse instead of producing a silent mismatch.
    if os.environ.get("WORLD_SIZE") and argv[1:2] == ["finetune"]:
        raise RuntimeError(
            "WORLD_SIZE is set: KERMT's DDP finetune spawns workers that would not carry "
            "the fixed neighbour width. Unset WORLD_SIZE to run the single-process path."
        )
    # Reproduce what `python <script>` sets up: sys.path[0] is the script's directory
    # (task/*.py rely on this) and argv[0] is the script as given.
    sys.path[0] = os.path.dirname(os.path.abspath(script))
    sys.argv = argv
    install()
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
