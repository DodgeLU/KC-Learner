"""Test-local harness for matched public pyKT Q-backend parity.

This module is **test-local**. It never modifies the public pyKT sources
and it never adds a production API. It only

* locates the installed public ``pykt-toolkit`` distribution and reports
  its actual version and import origin;
* builds a matched reference / production pair with identical, non-trivial,
  deterministic weights;
* executes the public pyKT reference model and records the quantities that
  the public pyKT API exposes, plus the quantities that are observable only
  through legitimate test-local PyTorch hooks (forward hooks and a
  ``TorchDispatchMode``), so that internal states can be compared instead
  of only comparing output shapes.

The KC-Learner side always executes the real production code path
(``kclearner.models.dkt.DKTQModel`` and
``kclearner.models.dkvmn.DKVMNQModel``).

No real dataset, no private project, no checkpoint, no TEST split.
"""

from __future__ import annotations

import importlib.metadata as metadata
import importlib.util
import sys
from pathlib import Path

import numpy as np

from optional_dependencies import TORCH_AVAILABLE

# torch is an optional extra. The callers guard their neural tests on its
# availability, so a module-level absence must not break test discovery. An
# installed but broken torch is not absence: its import error propagates.
if TORCH_AVAILABLE:
    import torch
else:  # pragma: no cover - exercised core-only
    torch = None

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

PYKT_DISTRIBUTION = "pykt-toolkit"
PYKT_IMPORT_NAME = "pykt"


# --------------------------------------------------------------------------
# Task A: public pyKT availability
# --------------------------------------------------------------------------
def pykt_distribution_version() -> str:
    """The installed version of the public pyKT distribution."""

    return metadata.version(PYKT_DISTRIBUTION)


def pykt_distribution_requirements() -> list[str]:
    return list(metadata.requires(PYKT_DISTRIBUTION) or [])


def pykt_import_origin() -> str:
    """The filesystem origin of the imported public ``pykt`` package."""

    spec = importlib.util.find_spec(PYKT_IMPORT_NAME)
    if spec is None or spec.origin is None:
        raise RuntimeError("the public pykt package is not importable")
    return str(Path(spec.origin).resolve())


def pykt_module_origin(module_name: str) -> str:
    """The filesystem origin of one public pyKT model module."""

    spec = importlib.util.find_spec(module_name)
    if spec is None or spec.origin is None:
        raise RuntimeError(f"the public module {module_name!r} is not importable")
    return str(Path(spec.origin).resolve())


def pykt_origin_is_outside_repository() -> bool:
    """The public pyKT must not be a local copy inside this repository."""

    origin = Path(pykt_import_origin()).resolve()
    return REPO_ROOT.resolve() not in origin.parents and origin != REPO_ROOT.resolve()


def environment_facts() -> dict:
    return {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pykt_distribution": PYKT_DISTRIBUTION,
        "pykt_version": pykt_distribution_version(),
        "pykt_import_origin": pykt_import_origin(),
        "pykt_dkt_module_origin": pykt_module_origin("pykt.models.dkt"),
        "pykt_dkvmn_module_origin": pykt_module_origin("pykt.models.dkvmn"),
        "pykt_requirements": pykt_distribution_requirements(),
        "device": "cpu",
    }


# --------------------------------------------------------------------------
# deterministic, non-trivial weights
# --------------------------------------------------------------------------
def fill_deterministic(module: torch.nn.Module, seed: int, scale: float = 0.3) -> None:
    """Fill every parameter with a deterministic non-trivial tensor."""

    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            noise = torch.randn(
                parameter.shape, generator=generator, dtype=torch.float32
            )
            parameter.copy_(scale * noise)


def build_dkt_pair(
    *,
    n_questions: int,
    emb_size: int,
    seed: int,
):
    """A matched public-pyKT DKT and a KC-Learner DKT-Q with one state dict.

    Returns ``(reference, production)``. Both objects hold the **same**
    public pyKT ``DKT`` module, so this harness measures wrapper/backend
    execution parity, not two independent mathematical implementations.
    """

    from kclearner.models.dkt import DKTQModel
    from pykt.models.dkt import DKT

    reference = DKT(num_c=n_questions, emb_size=emb_size, dropout=0.0)
    fill_deterministic(reference, seed)
    reference.eval()

    production = DKTQModel(n_questions, emb_size=emb_size, dropout=0.0)
    production.backend.load_state_dict(reference.state_dict(), strict=True)
    production.backend.eval()
    return reference, production


def build_dkvmn_pair(
    *,
    n_questions: int,
    dim_s: int,
    size_m: int,
    seed: int,
):
    """A matched public-pyKT DKVMN and a KC-Learner DKVMN-Q."""

    from kclearner.models.dkvmn import DKVMNQModel
    from pykt.models.dkvmn import DKVMN

    reference = DKVMN(
        num_c=n_questions, dim_s=dim_s, size_m=size_m, dropout=0.0
    )
    fill_deterministic(reference, seed)
    reference.eval()

    production = DKVMNQModel(
        n_questions, dim_s=dim_s, size_m=size_m, dropout=0.0
    )
    production.backend.load_state_dict(reference.state_dict(), strict=True)
    production.backend.eval()
    return reference, production


def production_rows(questions, responses, *, solving_ids=None):
    """Build the production input rows for a synthetic sequence."""

    from kclearner.models.dkt import DKTRow

    n = len(questions)
    if solving_ids is None:
        # Singleton bundles: one interaction per run. This is the matched
        # semantics for the public pyKT sequence execution.
        solving_ids = list(range(n))
    return [
        DKTRow(
            student_idx=0,
            problem_idx=int(questions[index]),
            correct=int(responses[index]),
            solving_id=int(solving_ids[index]),
            interaction_id=f"syn-parity-{index}",
        )
        for index in range(n)
    ]


# --------------------------------------------------------------------------
# Task B: DKT-Q reference execution
# --------------------------------------------------------------------------
if torch is not None:
    _DispatchModeBase = torch.utils._python_dispatch.TorchDispatchMode
else:  # pragma: no cover - the neural tests are skipped without torch
    _DispatchModeBase = object


class _DispatchCapture(_DispatchModeBase):
    """Capture the tensors of selected public pyKT operators.

    This is a test-local observer. It does not change any value and it
    does not touch the public pyKT sources.
    """

    def __init__(self) -> None:
        self.softmax: list = []
        self.stack: list = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        name = str(func)
        if "softmax" in name:
            self.softmax.append(result.detach().clone())
        elif "stack" in name:
            self.stack.append(result.detach().clone())
        return result


def run_dkt_reference(reference, questions, responses) -> dict:
    """Execute the public pyKT DKT and record every observable quantity."""

    captured: dict = {}

    def hook(_module, inputs, output):
        captured["lstm_input"] = inputs[0].detach().clone()
        captured["hidden_sequence"] = output[0].detach().clone()
        captured["final_h"] = output[1][0].detach().clone()
        captured["final_c"] = output[1][1].detach().clone()

    handle = reference.lstm_layer.register_forward_hook(hook)
    try:
        with torch.no_grad():
            probabilities = reference(
                torch.tensor([list(questions)], dtype=torch.long),
                torch.tensor([list(responses)], dtype=torch.long),
            )
    finally:
        handle.remove()

    return {
        "probabilities": probabilities.detach().clone(),
        "lstm_input": captured["lstm_input"],
        "hidden_sequence": captured["hidden_sequence"],
        "final_h": captured["final_h"],
        "final_c": captured["final_c"],
    }


def dkt_reference_interaction_input(reference_result, row_index) -> np.ndarray:
    """The public pyKT LSTM input of one time step.

    The public pyKT ``DKT`` encodes a question-response pair as
    ``q + num_c * r`` and embeds it with ``interaction_emb``. The
    ``lstm_layer`` forward hook exposes exactly that embedded input.
    """

    return (
        reference_result["lstm_input"][0, row_index].detach().float().cpu().numpy()
    )


def dkt_reference_prediction(reference_result, questions, responses, row_index) -> float:
    """The public pyKT prediction that corresponds to one production row.

    pyKT's ``DKT.forward`` returns, at time step ``t``, the probability for
    the question of step ``t`` computed from the hidden state that already
    consumed the response of step ``t``. The public evaluation harness
    pairs ``y[:, t]`` with the *shifted* question ``cshft[:, t]``, i.e. the
    question of step ``t + 1``. The KC-Learner DKT-Q path predicts the
    question of row ``t`` from the history that ends at row ``t - 1``.

    Therefore the matching public quantity of production row ``t`` is
    ``y[:, t - 1][question of row t]`` for ``t >= 1``. Production row ``0``
    predicts the first question from an empty history, for which the public
    pyKT sequence API produces no output; it is reported as unmatched.
    """

    if row_index < 1:
        raise IndexError("the first production row has no public pyKT counterpart")
    question = int(questions[row_index])
    step = row_index - 1
    return float(reference_result["probabilities"][0, step, question])


def dkt_reference_hidden(reference_result, row_index) -> np.ndarray:
    """The public pyKT hidden state that corresponds to a production row."""

    if row_index < 1:
        raise IndexError("the first production row has no public pyKT counterpart")
    step = row_index - 1
    return (
        reference_result["hidden_sequence"][0, step].detach().float().cpu().numpy()
    )


# --------------------------------------------------------------------------
# Task C: DKVMN-Q reference execution
# --------------------------------------------------------------------------
def run_dkvmn_reference(reference, questions, responses) -> dict:
    """Execute the public pyKT DKVMN and record every observable quantity."""

    captured: dict = {}

    def f_hook(_module, inputs, _output):
        captured["read_input"] = inputs[0].detach().clone()

    handle = reference.f_layer.register_forward_hook(f_hook)
    try:
        with _DispatchCapture() as capture, torch.no_grad():
            probabilities, features = reference(
                torch.tensor([list(questions)], dtype=torch.long),
                torch.tensor([list(responses)], dtype=torch.long),
                qtest=True,
            )
    finally:
        handle.remove()

    attention = capture.softmax[0]
    memory_stack = capture.stack[-1]
    dim_s = int(reference.dim_s)
    read_input = captured["read_input"][0]
    read = read_input[:, :dim_s]
    return {
        "probabilities": probabilities.detach().clone(),
        "features": features.detach().clone(),
        "attention": attention.detach().clone(),
        "memory_stack": memory_stack.detach().clone(),
        "read": read.detach().clone(),
    }


def dkvmn_production_steps(production, questions, responses, memory=None):
    """Execute the **production** DKVMN-Q path step by step.

    The production step function is ``kclearner.models.dkvmn.predict_run``,
    which is exactly what ``DKVMNQModel.replay`` calls. It is executed here
    directly so that the full attention matrix, the full read vector and the
    full value memory can be compared with the public reference instead of
    only comparing checksums.

    Every step is a singleton bundle, which is the matched semantics: the
    value memory is carried from step to step, and the read of a step
    happens before the write of that step.
    """

    from kclearner.models.dkvmn import predict_run

    torch_module = torch
    problems = torch.tensor(list(questions), dtype=torch.long)
    corrects = torch.tensor(list(responses), dtype=torch.long)
    current = (
        production.backend.Mv0.detach().clone()
        if memory is None
        else memory.detach().clone()
    )
    steps = []
    for index in range(int(problems.shape[0])):
        one_problem = problems[index : index + 1]
        one_correct = corrects[index : index + 1]
        probability, updated, attention, read, _concept, _logit = predict_run(
            torch_module,
            production.backend,
            current,
            one_problem,
            one_correct,
            None,
            production.n_questions,
        )
        steps.append(
            {
                "probability": float(probability[0].detach().cpu()),
                "attention": attention[0].detach().float().cpu().numpy(),
                "read": read[0].detach().float().cpu().numpy(),
                "memory_before": current.detach().float().cpu().numpy(),
                "memory_after": updated.detach().float().cpu().numpy(),
            }
        )
        current = updated
    return steps


def dkvmn_reference_memory(reference_result, step) -> np.ndarray:
    """The public pyKT value memory *before* the write of one step.

    The public pyKT write loop appends one memory entry per step, so
    ``memory_stack[:, t]`` is the memory after the writes of steps
    ``0 .. t - 1`` and therefore the memory that the read of step ``t``
    consumes. That is the read-before-write timing.
    """

    return (
        reference_result["memory_stack"][0, step].detach().float().cpu().numpy()
    )


def dkvmn_reference_read(reference_result, step) -> np.ndarray:
    return reference_result["read"][step].detach().float().cpu().numpy()


def dkvmn_reference_attention(reference_result, step) -> np.ndarray:
    return reference_result["attention"][0, step].detach().float().cpu().numpy()


# --------------------------------------------------------------------------
# sensitivity candidates
# --------------------------------------------------------------------------
def mutant_wrong_response_encoding(reference, questions, responses):
    """A wrong candidate: the responses are shifted by one position.

    The public pyKT model is **re-executed** with a wrong question-response
    encoding. A correct parity comparison must detect the difference.
    """

    shifted = list(responses[1:]) + [int(1 - int(responses[0]))]
    result = run_dkt_reference(reference, questions, shifted)
    return dkt_reference_prediction(result, questions, shifted, 1)


def mutant_wrong_prediction_alignment(reference_result, questions, responses):
    """A wrong candidate: the prediction is taken from the wrong step.

    The correct counterpart of production row ``t`` is the public pyKT
    output of step ``t - 1``. This candidate uses step ``t`` instead, so
    it consumes the response of row ``t`` before predicting row ``t``.
    """

    question = int(questions[1])
    return float(reference_result["probabilities"][0, 1, question])


def mutant_wrong_memory_timing(reference_result, step):
    """A wrong candidate: the read consumes the memory *after* the write."""

    return (
        reference_result["memory_stack"][0, step + 1].detach().float().cpu().numpy()
    )
