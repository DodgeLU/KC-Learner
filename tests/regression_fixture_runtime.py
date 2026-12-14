"""Shared execution runtime for the public regression fixtures.

This module is **not** a unittest module. It is the shared harness for
the public regression fixtures that live in ``tests/fixtures/regression``.

Two callers use it, and they are deliberately kept apart:

* ``tests/test_public_regression_fixtures.py`` executes the committed
  fixtures against the **current** production model layer and compares the
  result with the committed expected values. It never regenerates them.
* ``tools/regenerate_regression_fixtures.py`` executes the same specs
  against a **public release reference tree** (or, for the independent
  mathematical oracle fixtures, against the WP3.4 / WP3.5 oracle) in an
  isolated Python process and writes **new** fixture files to a
  user-specified directory.

The module imports the production model layer. When it is used with a
public release reference tree, that tree's ``src`` directory must already
be on ``sys.path`` *before* this module is imported. The module never
reads a real dataset, a real checkpoint, a private project, or the
network, and it never writes into the committed fixture directory.

Fixture file schema
-------------------

A fixture file is a JSON object with these top-level keys:

``fixture_id``
    Stable identifier.
``title``
    One-line human description.
``dataset_semantics``
    ``"ednet_compatible"`` or ``"assistments_compatible"``.
``model``
    ``{"name": ..., "family": ..., "config": {...}}``.
``execution``
    The input specification. Its ``kind`` selects the execution path:
    ``"streaming"``, ``"assistments_streaming"``, ``"neural"``,
    ``"streaming_checkpoint"``, or ``"neural_checkpoint"``.
``initial_state``
    Optional deterministic starting state.
``weights``
    Present only for neural fixtures. It describes a deterministic weight
    construction rule, never a binary blob.
``comparison``
    The declared numerical tolerances.
``provenance``
    Where the expected values come from. See the fixture README.
``expected``
    The fixed expected values. Filled by the regeneration utility.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

FIXTURE_SCHEMA_VERSION = "kclearner_regression_fixture_v1"

#: Where the committed public fixtures live.
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "regression"

#: Directory that holds the independent mathematical oracles.
TESTS_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Fixture loading
# ---------------------------------------------------------------------------


def load_fixture(name: str) -> dict:
    """Load one committed fixture file by file name."""

    path = FIXTURE_DIR / name
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def list_fixtures() -> list[str]:
    """Return the committed fixture file names, sorted.

    ``manifest.json`` is an index over the fixtures, not a fixture, so it
    is not part of the list.
    """

    return sorted(
        p.name
        for p in FIXTURE_DIR.glob("*.json")
        if p.name != "manifest.json"
    )


# ---------------------------------------------------------------------------
# Independent mathematical oracles (WP3.4 / WP3.5)
# ---------------------------------------------------------------------------


def _load_oracle(module_name: str):
    """Import a test-local oracle module by file path.

    The oracles never import the production package. They are the
    independent mathematical reference for the IRT and AR-KT anchors.
    """

    path = TESTS_DIR / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load oracle module {module_name}")
    module = importlib.util.module_from_spec(spec)
    # The dataclass decorator resolves the module through sys.modules, so
    # the module has to be registered before it is executed.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Deterministic neural weight construction
# ---------------------------------------------------------------------------


def lattice_weight_values(count: int, seed: int) -> list[float]:
    """Return the deterministic lattice weight values.

    ``v(n) = ((n * 37 + seed * 101) % 211 - 105) / 1000.0``

    The formula is a pure function of the flat index, so the resulting
    weights do not depend on the PyTorch RNG, on the PyTorch version, or
    on the construction order inside the backend module.
    """

    return [
        ((n * 37 + seed * 101) % 211 - 105) / 1000.0 for n in range(count)
    ]


def build_deterministic_weights(backend, seed: int) -> dict:
    """Build a full ``state_dict`` for ``backend`` from the lattice rule.

    Every parameter and buffer of the backend is overwritten, so the
    resulting model weights are fully determined by ``seed`` and by the
    declared model configuration.
    """

    import torch

    out: dict[str, Any] = {}
    counter = 0
    reference_state = backend.state_dict()
    for key in sorted(reference_state.keys()):
        reference = reference_state[key]
        count = int(reference.numel())
        shifted = lattice_weight_values(counter + count, seed)[counter:counter + count]
        counter += count
        tensor = torch.tensor(
            shifted, dtype=reference.dtype
        ).reshape(reference.shape)
        out[key] = tensor
    return out


def weight_state_dict_sha256(state_dict: dict) -> str:
    """Canonical SHA-256 over a state dict.

    The digest covers the sorted key names, the shapes, and the raw
    little-endian float bytes. It is the fixture's weight identity.
    """

    import numpy as np

    digest = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key]
        array = np.ascontiguousarray(tensor.detach().cpu().numpy())
        digest.update(key.encode("utf-8"))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(repr(tuple(array.shape)).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def torch_dtype_np(tensor):
    """Map a torch dtype onto the matching NumPy dtype."""

    import numpy as np
    import torch

    if tensor.dtype == torch.float32:
        return np.float32
    if tensor.dtype == torch.float64:
        return np.float64
    if tensor.dtype == torch.int64:
        return np.int64
    if tensor.dtype == torch.bool:
        return np.bool_
    raise TypeError(f"unsupported tensor dtype {tensor.dtype!r}")


# ---------------------------------------------------------------------------
# Streaming execution (IRT / AR-KT)
# ---------------------------------------------------------------------------


def _streaming_rows(spec: dict) -> list:
    from kclearner.models.streaming import StreamingRow

    rows = []
    for raw in spec["rows"]:
        rows.append(
            StreamingRow(
                student_idx=int(raw["student_idx"]),
                problem_idx=int(raw["problem_idx"]),
                group_id=int(raw["group_id"]),
                correct=int(raw["correct"]),
                tag_idxs=tuple(int(t) for t in raw.get("tag_idxs", ())),
                interaction_id=str(raw.get("interaction_id", "")),
                timestamp_ms=int(raw.get("timestamp_ms", 0)),
                group_last_timestamp_ms=int(
                    raw.get("group_last_timestamp_ms", 0)
                ),
                is_problem_oov=bool(raw.get("is_problem_oov", False)),
            )
        )
    return rows


def _build_streaming_model(spec: dict):
    name = spec["model"]["name"]
    config = dict(spec["model"].get("config", {}))
    # The problem-OOV execution semantics are an execution-level property,
    # not a hyperparameter. An unset value resolves to the historical
    # sentinel aliasing, which keeps every existing fixture byte-identical.
    semantics = spec.get("execution", {}).get("problem_oov_semantics_id")
    if semantics:
        config.setdefault("problem_oov_semantics_id", semantics)
    if name == "irt":
        from kclearner.models.irt import IRTModel

        return IRTModel(
            int(spec["model"]["n_students"]),
            int(spec["model"]["n_items"]),
            int(spec["model"].get("n_skills", 1)),
            **config,
        )
    if name == "ar_kt":
        from kclearner.models.ar_kt import ARKTModel

        return ARKTModel(
            int(spec["model"]["n_students"]),
            int(spec["model"]["n_items"]),
            int(spec["model"]["n_skills"]),
            **config,
        )
    raise ValueError(f"not a streaming model: {name!r}")


def _apply_initial_state(model, initial: dict | None) -> None:
    if not initial:
        return
    if "theta" in initial:
        values = initial["theta"]
        for index, value in enumerate(values):
            if index >= model.theta.shape[0]:
                break
            model.theta[index] = float(value)
    if "b" in initial:
        values = initial["b"]
        for index, value in enumerate(values):
            if index >= model.b.shape[0]:
                break
            model.b[index] = float(value)
    if "r_post" in initial:
        # The residual array is only meaningful for the AR-KT anchor. The
        # IRT anchor keeps a one-column residual array, so a wider initial
        # state is applied only as far as it fits.
        for learner, row in enumerate(initial["r_post"]):
            if learner >= model.r_post.shape[0]:
                break
            for kc, value in enumerate(row):
                if kc >= model.r_post.shape[1]:
                    break
                model.r_post[learner, kc] = float(value)


def _stream_row_observable(row) -> dict:
    return {
        "row_index": int(row.row_index),
        "interaction_id": str(row.interaction_id),
        "student_idx": int(row.student_idx),
        "problem_idx": int(row.problem_idx),
        "group_id": int(row.group_id),
        "run_id": int(row.run_id),
        "run_start": int(row.run_start),
        "run_end": int(row.run_end),
        "theta_pre": float(row.theta_pre),
        "b_pre": float(row.b_pre),
        "probability": float(row.probability),
        "correct": int(row.correct),
        "theta_post": float(row.theta_post),
        "b_post": float(row.b_post),
        "p_global": float(row.p_global),
        "p_art": float(row.p_art),
        "kc_ids": [int(t) for t in row.kc_ids],
        "r_post_pre": [float(v) for v in row.r_post_pre],
        "r_bar": float(row.r_bar),
        "e_group": float(row.e_group),
        "k_c": [[int(kc), int(count)] for kc, count in row.k_c],
        "r_post_post": [float(v) for v in row.r_post_post],
    }


def _stream_state_observable(model) -> dict:
    return {
        "theta": [float(v) for v in model.theta],
        "b": [float(v) for v in model.b],
        "r_post": [
            [float(v) for v in row] for row in model.r_post
        ],
        "r_seen": [[bool(v) for v in row] for row in model.r_seen],
        "last_r_update_ts": [
            [int(v) for v in row] for row in model.last_r_update_ts
        ],
    }


def _run_streaming(spec: dict, model, rows, phase: str) -> dict:
    result = model.run_streaming(rows, phase=phase)
    return {
        "rows": [_stream_row_observable(row) for row in result.rows],
        "run_spans": [list(span) for span in result.run_spans()],
        "final_state": _stream_state_observable(model),
    }


def _run_secondary(spec: dict, out: dict, key: str) -> None:
    """Run an optional second model of the same fixture.

    The secondary model shares the fixture input and the initial state
    but has its own model configuration. Its observable values are stored
    under ``out[key]`` so that the comparison code can treat them like
    any other block.
    """

    secondary = spec.get(key)
    if not secondary:
        return
    secondary_spec = dict(spec)
    secondary_spec["model"] = secondary
    model = _build_streaming_model(secondary_spec)
    _apply_initial_state(model, spec.get("initial_state"))
    kind = spec["execution"]["kind"]
    if kind == "assistments_streaming":
        rows = _assistments_rows(spec)
        from kclearner.data.adapters.assistments2017 import to_streaming_rows

        rows = to_streaming_rows(rows, family=secondary["family"])
    else:
        rows = _streaming_rows(spec["execution"])
    out[key] = _run_streaming(
        secondary_spec, model, rows, spec["execution"].get("phase", "train")
    )


# ---------------------------------------------------------------------------
# ASSISTments-compatible execution
# ---------------------------------------------------------------------------


def _build_assistments_vocabulary(spec: dict):
    from kclearner.data.adapters.assistments2017 import MainV1Vocabulary

    raw = spec["execution"]["vocabulary"]
    return MainV1Vocabulary(
        students_sorted=tuple(raw["students_sorted"]),
        problems_sorted=tuple(raw["problems_sorted"]),
        skills_sorted=tuple(raw["skills_sorted"]),
    )


def _assistments_rows(spec: dict):
    from kclearner.data.adapters.assistments2017 import AssistmentsModelRow

    rows = []
    for raw in spec["execution"]["rows"]:
        rows.append(
            AssistmentsModelRow(
                student_idx=int(raw["student_idx"]),
                problem_idx=int(raw["problem_idx"]),
                skill_idx=int(raw["skill_idx"]),
                group_id=int(raw["group_id"]),
                correct=int(raw["correct"]),
                timestamp=int(raw["timestamp"]),
                split=str(raw["split"]),
                metric_mask=bool(raw["metric_mask"]),
                oov_problem=bool(raw["oov_problem"]),
                interaction_id=str(raw.get("interaction_id", "")),
                learner_id=str(raw.get("learner_id", "")),
                item_id=str(raw.get("item_id", "")),
                skill_id=str(raw.get("skill_id", "")),
            )
        )
    return rows


def _assistments_observables(spec: dict) -> dict:
    from kclearner.data.adapters.assistments2017 import (
        IRT_OOV_PROBLEM_INDEX,
        oov_behavior,
        problem_index_for_streaming,
        to_streaming_rows,
    )

    vocabulary = _build_assistments_vocabulary(spec)
    model_rows = _assistments_rows(spec)
    family = spec["model"]["family"]
    policy = oov_behavior(family)

    metric_eligibility = [bool(row.metric_mask) for row in model_rows]
    oov_flags = [bool(row.oov_problem) for row in model_rows]
    dense_index = {}
    for item_id in vocabulary.problems_sorted:
        dense_index[item_id] = int(vocabulary.problem_index(item_id))

    out = {
        "metric_eligibility": metric_eligibility,
        "oov_flags": oov_flags,
        "dense_item_index": dense_index,
        "oov_sentinel_index": int(IRT_OOV_PROBLEM_INDEX),
        "oov_policy": {
            "family": policy.family,
            "receives_prediction": bool(policy.receives_prediction),
            "updates_learner_state": bool(policy.updates_learner_state),
            "updates_item_state": bool(policy.updates_item_state),
            "updates_kc_state": bool(policy.updates_kc_state),
            "eligible_for_metrics": bool(policy.eligible_for_metrics),
            "state_transparent": bool(policy.state_transparent),
            "fallback_problem_index": (
                None
                if policy.fallback_problem_index is None
                else int(policy.fallback_problem_index)
            ),
        },
    }

    # The OOV lookup rule is part of the frozen public contract.
    lookup_item = spec["execution"].get("oov_lookup_item_id")
    if lookup_item:
        index, eligible = problem_index_for_streaming(
            lookup_item, vocabulary
        )
        out["oov_lookup"] = {
            "item_id": lookup_item,
            "problem_idx": int(index),
            "metric_eligible": bool(eligible),
        }

    streamed = to_streaming_rows(model_rows, family=family)
    out["streamed_problem_index"] = [int(row.problem_idx) for row in streamed]
    out["streamed_kc_index"] = [
        [int(t) for t in row.tag_idxs] for row in streamed
    ]
    return out


# ---------------------------------------------------------------------------
# Neural execution (DKT / DKVMN)
# ---------------------------------------------------------------------------


def _neural_rows(spec: dict):
    from kclearner.models.dkt import DKTRow

    rows = []
    for raw in spec["rows"]:
        rows.append(
            DKTRow(
                student_idx=int(raw["student_idx"]),
                problem_idx=int(raw["problem_idx"]),
                correct=int(raw["correct"]),
                solving_id=int(raw["solving_id"]),
                tag_idxs=tuple(int(t) for t in raw.get("tag_idxs", ())),
                interaction_id=str(raw.get("interaction_id", "")),
            )
        )
    return rows


def _build_neural_model(spec: dict):
    name = spec["model"]["name"]
    config = dict(spec["model"].get("config", {}))
    n_items = int(spec["model"]["n_items"])
    n_kcs = int(spec["model"].get("n_kcs", 1))
    if name == "dkt_q":
        from kclearner.models.dkt import DKTQModel

        return DKTQModel(n_items, **config)
    if name == "dkt_qc":
        from kclearner.models.dkt import DKTQCModel

        return DKTQCModel(n_items, n_kcs, **config)
    if name == "dkvmn_q":
        from kclearner.models.dkvmn import DKVMNQModel

        return DKVMNQModel(n_items, **config)
    if name == "dkvmn_qc":
        from kclearner.models.dkvmn import DKVMNQCModel

        return DKVMNQCModel(n_items, n_kcs, **config)
    raise ValueError(f"not a neural model: {name!r}")


def _apply_neural_weights(model, spec: dict) -> dict:
    weights = spec.get("weights")
    if not weights:
        return {}
    seed = int(weights["seed"])
    state = build_deterministic_weights(model.backend, seed)
    model.backend.load_state_dict(state, strict=True)
    model.backend.eval()
    return {
        "seed": seed,
        "formula": weights["formula"],
        "state_dict_sha256": weight_state_dict_sha256(state),
    }


def _dkt_observable(replay) -> dict:
    rows = []
    for row in replay.rows:
        rows.append(
            {
                "row_index": int(row.row_index),
                "interaction_id": str(row.interaction_id),
                "learner_index": int(row.learner_index),
                "learner_row": int(row.learner_row),
                "solving_id": int(row.solving_id),
                "run_id": int(row.run_id),
                "run_start": int(row.run_start),
                "run_end": int(row.run_end),
                "problem_idx": int(row.problem_idx),
                "correct": int(row.correct),
                "kc_ids": [int(t) for t in row.kc_ids],
                "logit": float(row.logit),
                "probability": float(row.probability),
                "hidden_pre": [float(v) for v in row.hidden_pre],
                "kc_contribution_checksum": float(
                    row.kc_contribution_checksum
                ),
            }
        )
    final = {}
    for learner, (h, c) in sorted(replay.final_state.items()):
        final[str(learner)] = {
            "h": [float(v) for v in h.detach().cpu().reshape(-1).tolist()],
            "c": [float(v) for v in c.detach().cpu().reshape(-1).tolist()],
        }
    return {
        "rows": rows,
        "runs": [
            {
                "learner_index": int(run.learner_index),
                "solving_id": int(run.solving_id),
                "row_positions": [int(p) for p in run.row_positions],
            }
            for run in replay.runs
        ],
        "final_state": final,
    }


def _dkvmn_observable(replay) -> dict:
    rows = []
    for row in replay.rows:
        rows.append(
            {
                "row_index": int(row.row_index),
                "learner_index": int(row.learner_index),
                "solving_id": int(row.solving_id),
                "run_id": int(row.run_id),
                "run_start": int(row.run_start),
                "run_end": int(row.run_end),
                "problem_idx": int(row.problem_idx),
                "correct": int(row.correct),
                "kc_ids": [int(t) for t in row.kc_ids],
                "probability": float(row.probability),
                "logit": float(row.logit),
                "attention_checksum": float(row.attention_checksum),
                "read_checksum": float(row.read_checksum),
                "concept_checksum": float(row.concept_checksum),
                "memory_checksum": float(row.memory_checksum),
            }
        )
    final = {}
    for learner, memory in sorted(replay.final_memory.items()):
        final[str(learner)] = [
            float(v) for v in memory.detach().cpu().reshape(-1).tolist()
        ]
    return {
        "rows": rows,
        "runs": [
            {
                "learner_index": int(run.learner_index),
                "solving_id": int(run.solving_id),
                "row_positions": [int(p) for p in run.row_positions],
            }
            for run in replay.runs
        ],
        "final_memory": final,
    }


def _neural_observable(model, spec: dict, rows, initial_state=None):
    if spec["model"]["name"].startswith("dkt"):
        return _dkt_observable(model.replay(rows, initial_state=initial_state))
    return _dkvmn_observable(
        model.replay(rows, initial_memory=initial_state)
    )


# ---------------------------------------------------------------------------
# Fixture execution
# ---------------------------------------------------------------------------


def execute_fixture(spec: dict) -> dict:
    """Execute one fixture spec and return its observable values.

    The returned mapping has the same shape as the ``expected`` block of a
    committed fixture file. It contains no provenance and no tolerance.
    """

    kind = spec["execution"]["kind"]
    out: dict[str, Any] = {}

    if kind == "streaming":
        model = _build_streaming_model(spec)
        _apply_initial_state(model, spec.get("initial_state"))
        rows = _streaming_rows(spec["execution"])
        out.update(
            _run_streaming(
                spec, model, rows, spec["execution"].get("phase", "train")
            )
        )
        _run_secondary(spec, out, "secondary")
        return out

    if kind == "assistments_streaming":
        model = _build_streaming_model(spec)
        _apply_initial_state(model, spec.get("initial_state"))
        rows = _assistments_rows(spec)
        from kclearner.data.adapters.assistments2017 import to_streaming_rows

        family = spec["model"]["family"]
        streamed = to_streaming_rows(rows, family=family)
        out.update(
            _run_streaming(
                spec, model, streamed, spec["execution"].get("phase", "train")
            )
        )
        out.update(_assistments_observables(spec))
        _run_secondary(spec, out, "secondary")
        return out

    if kind == "neural":
        model = _build_neural_model(spec)
        weight_identity = _apply_neural_weights(model, spec)
        rows = _neural_rows(spec["execution"])
        out.update(_neural_observable(model, spec, rows))
        if weight_identity:
            out["weight_identity"] = weight_identity
        return out

    if kind == "streaming_checkpoint":
        model = _build_streaming_model(spec)
        _apply_initial_state(model, spec.get("initial_state"))
        rows = _streaming_rows(spec["execution"])
        split = int(spec["execution"]["prefix_row_count"])
        prefix_phase = spec["execution"].get("prefix_phase", "train")
        suffix_phase = spec["execution"].get("suffix_phase", "eval")
        prefix, suffix = rows[:split], rows[split:]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.npz"
            model.run_streaming(prefix, phase=prefix_phase)
            model.save_state(path)
            kind_name = model._model_kind
            del kind_name
            restored = type(model).load_state(path)
            continued = restored.run_streaming(suffix, phase=suffix_phase)

        uninterrupted_model = _build_streaming_model(spec)
        _apply_initial_state(uninterrupted_model, spec.get("initial_state"))
        uninterrupted_model.run_streaming(prefix, phase=prefix_phase)
        uninterrupted = uninterrupted_model.run_streaming(
            suffix, phase=suffix_phase
        )

        out["continued"] = {
            "rows": [_stream_row_observable(r) for r in continued.rows],
            "run_spans": [list(s) for s in continued.run_spans()],
            "final_state": _stream_state_observable(restored),
        }
        out["uninterrupted_rows"] = [
            _stream_row_observable(r) for r in uninterrupted.rows
        ]
        return out

    if kind == "neural_checkpoint":
        model = _build_neural_model(spec)
        weight_identity = _apply_neural_weights(model, spec)
        rows = _neural_rows(spec["execution"])
        split = int(spec["execution"]["prefix_row_count"])
        prefix, suffix = rows[:split], rows[split:]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runtime.pt"
            if spec["model"]["name"].startswith("dkt"):
                prefix_replay = model.replay(prefix)
                model.save_runtime(path, hidden=prefix_replay.final_state)
                restored, carried = type(model).load_runtime(path)
                continued = _dkt_observable(
                    restored.replay(suffix, initial_state=carried)
                )
            else:
                prefix_replay = model.replay(prefix)
                model.save_runtime(path, memory=prefix_replay.final_memory)
                restored, carried = type(model).load_runtime(path)
                continued = _dkvmn_observable(
                    restored.replay(suffix, initial_memory=carried)
                )

        uninterrupted_model = _build_neural_model(spec)
        _apply_neural_weights(uninterrupted_model, spec)
        if spec["model"]["name"].startswith("dkt"):
            uninterrupted = _dkt_observable(uninterrupted_model.replay(rows))
        else:
            uninterrupted = _dkvmn_observable(uninterrupted_model.replay(rows))
        out["continued"] = continued
        out["uninterrupted_rows"] = uninterrupted["rows"]
        if weight_identity:
            out["weight_identity"] = weight_identity
        return out

    raise ValueError(f"unknown execution kind {kind!r}")


# ---------------------------------------------------------------------------
# Independent mathematical oracle execution
# ---------------------------------------------------------------------------


def _complete_corrected_rows(
    spec: dict,
    rows: list[dict],
    out_rows: list[dict],
) -> list[dict]:
    """Complete the oracle rows with the identity fields of the fixture.

    Only the *identity* fields are taken from the fixture specification.
    Every numeric field stays the value the independent oracle derived.
    """

    family = spec["model"]["family"]
    use_skill = family == "ar_kt"
    completed: list[dict] = []
    for raw, entry in zip(rows, out_rows):
        completed.append(
            {
                "row_index": int(entry["row_index"]),
                "interaction_id": str(raw.get("interaction_id", "")),
                "student_idx": int(raw["student_idx"]),
                "problem_idx": int(raw["problem_idx"]),
                "group_id": int(raw["group_id"]),
                "run_id": int(entry["run_id"]),
                "run_start": int(entry["run_start"]),
                "run_end": int(entry["run_end"]),
                "theta_pre": float(entry["theta_pre"]),
                "b_pre": float(entry["b_pre"]),
                "probability": float(
                    entry["p_art"] if use_skill else entry["p_global"]
                ),
                "correct": int(raw["correct"]),
                "theta_post": float(entry["theta_post"]),
                "b_post": float(entry["b_post"]),
                "p_global": float(entry["p_global"]),
                "p_art": float(entry.get("p_art", entry["p_global"])),
                "kc_ids": (
                    [int(t) for t in raw.get("tag_idxs", ())] if use_skill else []
                ),
                "r_post_pre": [float(v) for v in entry.get("r_post_pre", [])],
                "r_bar": float(entry.get("r_bar", 0.0)),
                "e_group": float(entry.get("e_group", 0.0)),
                "k_c": [[int(kc), int(n)] for kc, n in entry.get("k_c", [])],
                "r_post_post": [float(v) for v in entry.get("r_post_post", [])],
            }
        )
    return completed


def _oracle_run_spans(
    rows: list[dict],
    grouped: list[list[dict]],
) -> list[list[int]]:
    """The bundle spans of the grouped rows.

    A bundle boundary is a change of ``(student, group id)``, exactly the
    rule the production walker uses.
    """

    spans: list[list[int]] = []
    index = 0
    for bundle in grouped:
        if not bundle:
            continue
        first = index
        last = index + len(bundle) - 1
        spans.append(
            [
                len(spans),
                first,
                last,
                int(bundle[0]["student_idx"]),
                int(bundle[0]["group_id"]),
            ]
        )
        index = last + 1
    return spans


def _oracle_span_per_row(
    grouped: list[list[dict]],
) -> list[list[int]]:
    """The bundle span of every row, in row order."""

    per_row: list[list[int]] = []
    index = 0
    run_id = 0
    for bundle in grouped:
        if not bundle:
            continue
        first = index
        last = index + len(bundle) - 1
        span = [
            run_id,
            first,
            last,
            int(bundle[0]["student_idx"]),
            int(bundle[0]["group_id"]),
        ]
        per_row.extend([span] * len(bundle))
        index = last + 1
        run_id += 1
    return per_row


def _oracle_final_state(spec: dict, model) -> dict:
    """The final observable state of the oracle model."""

    n_students = int(spec["model"]["n_students"])
    n_skills = int(spec["model"].get("n_skills", 1))
    state: dict = {
        "theta": [float(v) for v in model.theta],
        "b": [float(v) for v in model.b],
    }
    if spec["model"]["family"] == "ar_kt":
        r_post = [[0.0] * n_skills for _ in range(n_students)]
        r_seen = [[False] * n_skills for _ in range(n_students)]
        for (learner, kc), value in model.r_post.items():
            r_post[learner][kc] = float(value)
        for learner, kc in model.r_seen:
            r_seen[learner][kc] = True
        state["r_post"] = r_post
        state["r_seen"] = r_seen
    return state


def execute_fixture_with_oracle(spec: dict) -> dict:
    """Execute one fixture spec with the independent mathematical oracle.

    Only the fixture families that the WP3.4 / WP3.5 oracle covers are
    supported. The returned mapping uses the same field names as the
    production observable, so the comparison code is shared.
    """

    oracle_spec = spec["execution"].get("oracle")
    if not oracle_spec:
        raise ValueError("fixture has no oracle specification")
    module = _load_oracle(oracle_spec["module"])

    if spec["execution"]["kind"] == "assistments_streaming":
        # The oracle path must not import any production module, so the
        # rows are read straight from the fixture specification instead of
        # going through the production adapter.
        family = spec["model"]["family"]
        use_skill = family == "ar_kt"
        rows = [
            {
                "student_idx": int(raw["student_idx"]),
                "problem_idx": int(raw["problem_idx"]),
                "group_id": int(raw["group_id"]),
                "correct": int(raw["correct"]),
                "tag_idxs": (int(raw["skill_idx"]),) if use_skill else (),
                "is_problem_oov": bool(raw.get("oov_problem", False)),
                "interaction_id": str(raw.get("interaction_id", "")),
            }
            for raw in spec["execution"]["rows"]
        ]
    else:
        rows = spec["execution"]["rows"]

    # The oracle groups by explicit bundle boundaries. A bundle boundary is
    # a change of (learner, group id), exactly like the production walker.
    grouped: list[list[dict]] = []
    for raw in rows:
        key = (int(raw["student_idx"]), int(raw["group_id"]))
        if not grouped or (
            int(grouped[-1][0]["student_idx"]),
            int(grouped[-1][0]["group_id"]),
        ) != key:
            grouped.append([])
        grouped[-1].append(raw)

    config = dict(spec["model"].get("config", {}))
    n_students = int(spec["model"]["n_students"])
    n_items = int(spec["model"]["n_items"])

    if oracle_spec["module"] == "irt_mathematical_oracle":
        model = module.IRTOracle(n_students, n_items, **config)
    elif oracle_spec["module"] == "arkt_mathematical_oracle":
        model = module.ARKTOracle(
            n_students,
            n_items,
            int(spec["model"]["n_skills"]),
            **config,
        )
    else:
        raise ValueError(f"unknown oracle module {oracle_spec['module']!r}")

    initial = spec.get("initial_state") or {}
    for index, value in enumerate(initial.get("theta", [])):
        model.theta[index] = float(value)
    for index, value in enumerate(initial.get("b", [])):
        model.b[index] = float(value)
    for learner, row_values in enumerate(initial.get("r_post", [])):
        for kc, value in enumerate(row_values):
            model.set_r(learner, kc, float(value))

    oracle_bundles = []
    global_index = 0
    global_indices: list[int] = []
    corrected_oov = bool(oracle_spec.get("corrected_oov", False))
    for bundle in grouped:
        oracle_rows = []
        for row in bundle:
            is_oov = bool(row.get("is_problem_oov", False))
            if oracle_spec["module"] == "irt_mathematical_oracle":
                if corrected_oov:
                    oracle_rows.append(
                        module.OracleRow4(
                            learner=int(row["student_idx"]),
                            item=int(row["problem_idx"]),
                            y=int(row["correct"]),
                            is_problem_oov=is_oov,
                        )
                    )
                else:
                    oracle_rows.append(
                        (
                            int(row["student_idx"]),
                            int(row["problem_idx"]),
                            int(row["correct"]),
                        )
                    )
            else:
                oracle_rows.append(
                    module.OracleRow(
                        learner=int(row["student_idx"]),
                        item=int(row["problem_idx"]),
                        y=int(row["correct"]),
                        kcs=tuple(int(t) for t in row.get("tag_idxs", ())),
                        is_problem_oov=is_oov,
                    )
                )
            global_indices.append(global_index)
            global_index += 1
        oracle_bundles.append(oracle_rows)

    phase = spec["execution"].get("phase", "train")
    if corrected_oov:
        traces = model.run_corrected_oov(oracle_bundles, phase=phase)
    else:
        traces = model.run(oracle_bundles, phase=phase)

    out_rows = []
    span_per_row = _oracle_span_per_row(grouped)
    for position, trace in enumerate(traces):
        run_id, run_start, run_end, _s, _g = span_per_row[position]
        entry = {
            "row_index": global_indices[position],
            "run_id": int(run_id),
            "run_start": int(run_start),
            "run_end": int(run_end),
            "theta_pre": float(trace.theta_pre),
            "b_pre": float(trace.b_pre),
            "theta_post": float(trace.theta_post),
            "b_post": float(trace.b_post),
        }
        if oracle_spec["module"] == "irt_mathematical_oracle":
            entry["p_global"] = float(trace.p)
            if corrected_oov:
                # The corrected fixtures need the bundle innovation. The
                # historical oracle observable stays exactly as it was.
                entry["e_group"] = float(trace.e_group)
        else:
            entry["p_global"] = float(trace.p_global)
            entry["p_art"] = float(trace.p_art)
            entry["r_bar"] = float(trace.r_bar)
            entry["e_group"] = float(trace.e_group)
            entry["r_post_pre"] = [float(v) for v in trace.r_post_pre]
            entry["r_post_post"] = [float(v) for v in trace.r_post_post]
            entry["k_c"] = [
                (int(kc), int(count)) for kc, count in trace.k_c
            ]
        out_rows.append(entry)

    if corrected_oov:
        # The corrected fixtures record the oracle-derived observable only.
        # No production adapter is used, so the fixture stays genuinely
        # independent of the production implementation.
        out_rows = _complete_corrected_rows(spec, rows, out_rows)
        out = {
            "rows": out_rows,
            "run_spans": _oracle_run_spans(rows, grouped),
            "final_state": _oracle_final_state(spec, model),
        }
        return out

    state = {
        "theta": [float(v) for v in model.theta],
        "b": [float(v) for v in model.b],
    }
    if oracle_spec["module"] == "arkt_mathematical_oracle":
        r_post = [[0.0] * int(spec["model"]["n_skills"]) for _ in range(n_students)]
        r_seen = [[False] * int(spec["model"]["n_skills"]) for _ in range(n_students)]
        for (learner, kc), value in model.r_post.items():
            r_post[learner][kc] = float(value)
        for learner, kc in model.r_seen:
            r_seen[learner][kc] = True
        state["r_post"] = r_post
        state["r_seen"] = r_seen
    return {"rows": out_rows, "final_state": state}


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def compare(expected, actual, atol: float, rtol: float) -> dict:
    """Recursively compare an expected structure with an actual one.

    Only the keys that exist in ``expected`` are compared. The result
    reports the number of comparisons, the maximum absolute difference,
    the maximum relative difference, and the first mismatch.
    """

    stats = {
        "comparisons": 0,
        "max_abs_error": 0.0,
        "max_rel_error": 0.0,
        "mismatches": [],
    }
    _compare(expected, actual, "expected", atol, rtol, stats)
    return stats


def _compare(expected, actual, path: str, atol: float, rtol: float, stats) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            stats["mismatches"].append(
                {"path": path, "reason": "type", "expected": repr(expected)[:120]}
            )
            return
        for key, value in expected.items():
            if key not in actual:
                stats["mismatches"].append(
                    {"path": f"{path}.{key}", "reason": "missing"}
                )
                continue
            _compare(value, actual[key], f"{path}.{key}", atol, rtol, stats)
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            stats["mismatches"].append(
                {
                    "path": path,
                    "reason": "length",
                    "expected_length": len(expected),
                    "actual_length": (
                        len(actual) if isinstance(actual, list) else None
                    ),
                }
            )
            return
        for index, value in enumerate(expected):
            _compare(value, actual[index], f"{path}[{index}]", atol, rtol, stats)
        return
    if isinstance(expected, bool) or isinstance(actual, bool):
        if bool(expected) != bool(actual):
            stats["mismatches"].append(
                {"path": path, "reason": "bool", "expected": expected, "actual": actual}
            )
        return
    if isinstance(expected, int) and isinstance(actual, int):
        stats["comparisons"] += 1
        if expected != actual:
            stats["mismatches"].append(
                {"path": path, "reason": "int", "expected": expected, "actual": actual}
            )
        return
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        stats["comparisons"] += 1
        left = float(expected)
        right = float(actual)
        if left != left or right != right:  # NaN
            stats["mismatches"].append(
                {"path": path, "reason": "nan", "expected": left, "actual": right}
            )
            return
        if left in (float("inf"), float("-inf")) or right in (
            float("inf"),
            float("-inf"),
        ):
            if left != right:
                stats["mismatches"].append(
                    {
                        "path": path,
                        "reason": "inf",
                        "expected": left,
                        "actual": right,
                    }
                )
            return
        abs_error = abs(left - right)
        rel_error = abs_error / max(abs(left), abs(right), 1e-300)
        stats["max_abs_error"] = max(stats["max_abs_error"], abs_error)
        stats["max_rel_error"] = max(stats["max_rel_error"], rel_error)
        if abs_error > atol + rtol * max(abs(left), abs(right)):
            stats["mismatches"].append(
                {
                    "path": path,
                    "reason": "value",
                    "expected": left,
                    "actual": right,
                    "abs_error": abs_error,
                }
            )
        return
    if expected != actual:
        stats["comparisons"] += 1
        stats["mismatches"].append(
            {"path": path, "reason": "value", "expected": expected, "actual": actual}
        )


__all__ = [
    "FIXTURE_DIR",
    "FIXTURE_SCHEMA_VERSION",
    "build_deterministic_weights",
    "compare",
    "execute_fixture",
    "execute_fixture_with_oracle",
    "list_fixtures",
    "load_fixture",
    "lattice_weight_values",
    "weight_state_dict_sha256",
]
