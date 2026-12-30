"""Checks for cache provenance and ONNX/PyTorch tie handling."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eval_fairness import provenance_from_cache  # noqa: E402
from eval_onnx_parity import disagreement_is_tie  # noqa: E402
from eval_run2 import FROZEN_PT_SHA256, SPACE_ONNX_SHA256  # noqa: E402
from run_ablation import default_epoch_budget_note  # noqa: E402


class FakeCache(dict):
    @property
    def files(self):
        return list(self.keys())


def test_cache_provenance_reads_recorded_pt_source():
    cache = FakeCache(
        scored_from=np.asarray("pt"),
        scored_sha256=np.asarray(FROZEN_PT_SHA256),
    )
    assert provenance_from_cache(cache) == ("pt", FROZEN_PT_SHA256)


def test_cache_provenance_reads_recorded_onnx_source():
    cache = FakeCache(
        scored_from=np.asarray("onnx"),
        scored_sha256=np.asarray(SPACE_ONNX_SHA256),
    )
    assert provenance_from_cache(cache) == ("onnx", SPACE_ONNX_SHA256)


def test_tie_requires_both_models_and_the_disagreed_pair():
    pt = np.array([0.0, 1.00000, 1.00004, 0.1, 0.2, 0.3, 0.4])
    onnx = np.array([0.0, 1.00003, 1.00000, 0.1, 0.2, 0.3, 0.4])
    assert disagreement_is_tie(pt, onnx, pt_cls=2, onnx_cls=1)

    # ONNX top two are close, but PyTorch is not tied.
    pt_clear = np.array([0.0, 0.2, 1.5, 0.1, 0.2, 0.3, 0.4])
    assert not disagreement_is_tie(pt_clear, onnx, pt_cls=2, onnx_cls=1)

    # Both models are tied, but the disagreed classes are not that pair.
    pt_other = np.array([1.00000, 1.00004, 0.1, 0.1, 0.2, 0.3, 0.4])
    onnx_other = np.array([1.00003, 1.00000, 0.1, 0.1, 0.2, 0.3, 0.4])
    assert not disagreement_is_tie(pt_other, onnx_other, pt_cls=2, onnx_cls=1)


def test_one_epoch_note_does_not_claim_five_epochs():
    note = default_epoch_budget_note(1)
    assert "Five epochs" not in note
    assert "1 epoch" in note


def test_five_epoch_note_keeps_notebook_budget():
    note = default_epoch_budget_note(5)
    assert "Five epochs matches notebook 02" in note


if __name__ == "__main__":
    test_cache_provenance_reads_recorded_pt_source()
    test_cache_provenance_reads_recorded_onnx_source()
    test_tie_requires_both_models_and_the_disagreed_pair()
    test_one_epoch_note_does_not_claim_five_epochs()
    test_five_epoch_note_keeps_notebook_budget()
    print("ok")
