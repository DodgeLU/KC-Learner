"""Helpers for the synthetic cross-device neural checks.

These are the operational acceptance thresholds approved for the current
float32 synthetic fixtures. They are not universal cross-device error bounds.
"""

from __future__ import annotations

import unittest

#: Same-checkpoint cross-device prediction probabilities.
PREDICTION_ATOL = 1e-5
PREDICTION_RTOL = 0.0

#: Cross-device hidden state, cell state, and memory tensors.
STATE_ATOL = 1e-5
STATE_RTOL = 1e-5

SYNTHETIC_ROWS = [
    (0, 0, 1, 1, (0, 0)),
    (0, 1, 0, 1, (1,)),
    (1, 2, 1, 7, (2,)),
    (0, 0, 1, 2, (0,)),
    (1, 1, 0, 7, (1, 1)),
    (1, 2, 1, 8, ()),
    (0, 2, 0, 3, (2,)),
    (1, 0, 1, 9, (0,)),
]


def rows():
    from kclearner.models.dkt import DKTRow

    return [
        DKTRow(student, problem, correct, solving, tags, f"r{index}")
        for index, (student, problem, correct, solving, tags) in enumerate(SYNTHETIC_ROWS)
    ]


def variants():
    """The four affected neural variants, sharing one synthetic fixture."""

    from kclearner.models.dkt import DKTQModel, DKTQCModel
    from kclearner.models.dkvmn import DKVMNQModel, DKVMNQCModel

    return (
        ("dkt_q", lambda: DKTQModel(4, emb_size=8, dropout=0.0)),
        ("dkt_qc", lambda: DKTQCModel(4, 3, emb_size=8, dropout=0.0)),
        ("dkvmn_q", lambda: DKVMNQModel(4, dim_s=8, size_m=4, dropout=0.0)),
        ("dkvmn_qc", lambda: DKVMNQCModel(4, 3, dim_s=8, size_m=4, dropout=0.0)),
    )


def replay(model, sequence, state=None):
    if state is None:
        return model.replay(sequence)
    if model.model_kind.startswith("dkt"):
        return model.replay(sequence, initial_state=state)
    return model.replay(sequence, initial_memory=state)


def final_state(model, result):
    return result.final_state if model.model_kind.startswith("dkt") else result.final_memory


def state_tensors(model, state):
    if model.model_kind.startswith("dkt"):
        return [tensor for pair in state.values() for tensor in pair]
    return list(state.values())


def torch_device(test: unittest.TestCase, name: str):
    """The CUDA device, or an explicit skip of a CUDA-required case."""

    import torch

    if not torch.cuda.is_available():
        test.skipTest(f"{name} requires CUDA")
    return torch.device("cuda:0")
