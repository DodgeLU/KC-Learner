"""WP4-C-A1 synthetic lifecycle tests for the AKT adapter.

Every fixture in this module is hand-built and synthetic. No reference
dataset, no archive, no real learner record, no real TRAIN / VALID / TEST
file and no MASTER file is read. The rows are in-memory synthetic
:class:`~kclearner.data.schema.Interaction` objects and synthetic
:class:`~kclearner.experiments.akt_adapter.AKTRow` wrappers.

The suite is grouped into the eighteen required checks:

    10|``ModelLifecycleTests``
    Initialization, explicit configuration validation, input tensor
    construction, forward propagation, loss calculation, backpropagation,
    optimizer update, and model state management against the **actual**
    installed pyKT AKT. No mock replaces the model.

``CompositeKCRepresentationTests``
    D1 / P-05 / P-06: the unordered-set composite projection, duplicate
    atomic removal, deterministic vocabulary mapping, one interaction is
    one response target, and explicit unknown-composite handling.

``TemporalContractTests``
    The explicit temporal field mapping, the absence of an implicit
    fallback, equal-time leakage prevention, future-response exclusion,
    and the preservation of ``bundle_id = interaction_id``.

``ValidationLifecycleTests``
    The VALID lifecycle updates no parameter, and the next-response
    prediction returns finite, correctly aligned probabilities.

``ReproducibilityTests``
    A reproducible synthetic execution.

The synthetic configuration is explicitly labelled ``SYNTHETIC_NON_FORMAL``.
Its hyperparameters are **test values**, not approved research
hyperparameters; the formal D8 parameters and the formal D9 model seed
remain subject to the existing approval process.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

from optional_dependencies import requires_pykt, requires_torch

from kclearner.data.schema import Interaction
from kclearner.experiments.akt_adapter import (
    AKTAdapterError,
    AKTBundleAdapter,
    AKTRow,
    COMPOSITE_OOV_REJECT,
    COMPOSITE_OOV_RESERVED_INDEX,
    KC_INPUT_MODE_ATOMIC_INDICES,
    KC_INPUT_MODE_COMPOSITE_INDICES,
    MULTI_KC_COMPOSITE,
    TEMPORAL_FIELD_STEP_TIME,
    TEMPORAL_FIELD_TIMESTAMP,
    TIE_POLICY_EQUAL_STEP_TIME,
)

SYNTHETIC_CONFIG_LABEL = "SYNTHETIC_NON_FORMAL"
EXPECTED_PYKT_VERSION = "0.0.38"

#: The atomic KC identities of the synthetic fixture. The indices are the
#: positions in this tuple.
ATOMIC_KC_IDS = ("kc-a", "kc-b", "kc-c")

#: The composite vocabulary of the synthetic fixture, in
#: ``STRUCTURAL_NUMERIC_ORDER`` over the atomic-index tuples: the tuples
#: are compared element-wise, and a shorter tuple precedes a longer tuple
#: when it is a prefix.
COMPOSITE_VOCABULARY = (
    (0,),
    (0, 1),
    (0, 1, 2),
    (0, 2),
    (1,),
    (1, 2),
    (2,),
)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _pykt_version() -> str:
    from importlib.metadata import version

    return version("pykt-toolkit")


def _interaction(**overrides: object) -> Interaction:
    payload: dict[str, Any] = {
        "interaction_id": "L1:0",
        "learner_id": "L1",
        "item_id": "Q1",
        "correct": 1,
        "kc_ids": [0],
        "order": 0,
        "timestamp": None,
        "split": "fit",
        "metric_mask": True,
    }
    payload.update(overrides)
    if "bundle_id" not in overrides:
        payload["bundle_id"] = str(payload["interaction_id"])
    return Interaction.from_dict(payload)


def _row(**overrides: object) -> AKTRow:
    """A synthetic row carrying the authoritative ``step_time``."""

    step_time = overrides.pop("step_time", None)
    return AKTRow(interaction=_interaction(**overrides), step_time=step_time)


def _config(**overrides: object) -> dict[str, Any]:
    """A synthetic, test-only configuration.

    Every value here is a *test* value. None of them is a scientific
    default; the adapter still refuses to construct itself when any of
    the scientific parameters is absent.
    """

    payload: dict[str, Any] = {
        "oov_state_semantics_id": "retain_and_replay_v1",
        "formal_status": "NON_FORMAL",
        "context_window": 8,
        "tie_policy": TIE_POLICY_EQUAL_STEP_TIME,
        "tie_placeholder_response_token": 1,
        "multi_kc_policy": MULTI_KC_COMPOSITE,
        "missing_time_policy": "exclude_from_sequential_eligibility",
        "temporal_field": TEMPORAL_FIELD_STEP_TIME,
        "kc_input_mode": KC_INPUT_MODE_ATOMIC_INDICES,
        "composite_oov_policy": COMPOSITE_OOV_RESERVED_INDEX,
        "atomic_kc_ids": list(ATOMIC_KC_IDS),
        "composite_vocabulary": [list(key) for key in COMPOSITE_VOCABULARY],
        "item_ids": ["Q1", "Q2", "Q3"],
        "learner_ids": ["L1", "L2"],
        "d_model": 8,
        "n_blocks": 1,
        "num_attn_heads": 2,
        "d_ff": 8,
        "dropout": 0.0,
        "learning_rate": 0.01,
        "epochs": 1,
        "seed": 11,
    }
    payload.update(overrides)
    # The composite vocabulary belongs to the ``atomic_indices`` mode
    # only. In the ``composite_indices`` mode the upstream preparation
    # already projected the row, so the declaration does not apply.
    if payload.get("kc_input_mode") == KC_INPUT_MODE_COMPOSITE_INDICES:
        payload.pop("composite_vocabulary", None)
        payload.pop("atomic_kc_ids", None)
    return payload


def _train_rows() -> list[AKTRow]:
    return [
        _row(interaction_id="L1:0", order=0, step_time=100.0, correct=1, kc_ids=[0]),
        _row(interaction_id="L1:1", order=1, step_time=200.0, correct=0, kc_ids=[1]),
        _row(interaction_id="L1:2", order=2, step_time=300.0, correct=1, kc_ids=[0, 1]),
    ]


def _valid_rows() -> list[AKTRow]:
    """A VALID role with one tie group at ``step_time == 400``."""

    return [
        _row(
            interaction_id="L1:3",
            order=3,
            step_time=400.0,
            correct=1,
            kc_ids=[0],
            split="check",
        ),
        _row(
            interaction_id="L1:4",
            order=4,
            step_time=400.0,
            correct=0,
            kc_ids=[1],
            split="check",
        ),
        _row(
            interaction_id="L1:5",
            order=5,
            step_time=500.0,
            correct=0,
            kc_ids=[1],
            split="check",
        ),
    ]


def _test_rows() -> list[AKTRow]:
    """Synthetic TEST-role rows.

    These are in-memory synthetic rows. They are never read from a real
    TEST file and no real TEST file exists in this workspace.
    """

    return [
        _row(
            interaction_id="L1:6",
            order=6,
            step_time=600.0,
            correct=1,
            kc_ids=[0],
            split="hold",
        )
    ]


class _ForwardSpy:
    """Instrument the *actual* AKT forward calls of one adapter."""

    def __init__(self, adapter: AKTBundleAdapter) -> None:
        self.adapter = adapter
        self.calls: list[dict[str, Any]] = []
        model = adapter._ensure_model()
        self.model = model
        self._original = model.forward

        def _spy(q, t, p=None, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.calls.append(
                {
                    "q": [list(map(int, row)) for row in q.tolist()],
                    "t": [list(map(int, row)) for row in t.tolist()],
                    "p": [list(map(int, row)) for row in p.tolist()]
                    if p is not None
                    else None,
                }
            )
            return self._original(q, t, p, *args, **kwargs)

        model.forward = _spy  # type: ignore[method-assign]

    def stop(self) -> None:
        self.model.forward = self._original  # type: ignore[method-assign]

    def sequences(self) -> list[tuple[list[int], list[int], list[int]]]:
        out = []
        for call in self.calls:
            out.append((call["q"][0], call["t"][0], call["p"][0] if call["p"] else []))
        return out


def _frozen_model_copy(adapter: AKTBundleAdapter) -> dict[str, Any]:
    import torch

    state = adapter._ensure_model().state_dict()
    return {name: tensor.detach().clone() for name, tensor in state.items()}


# ----------------------------------------------------------------------
# 1-10: model lifecycle
# ----------------------------------------------------------------------
class ModelLifecycleTests(unittest.TestCase):
    """1-10: initialization, tensors, forward, loss, backward, update."""

    @requires_pykt
    def test_1_model_initialization_uses_the_installed_pykt_akt(self) -> None:
        import torch
        from pykt.models.akt import AKT as InstalledAKT

        adapter = AKTBundleAdapter(_config())
        model = adapter._ensure_model()
        self.assertIsInstance(model, InstalledAKT)
        self.assertEqual(type(model).__module__, "pykt.models.akt")
        self.assertEqual(type(model).__name__, "AKT")
        self.assertIsInstance(model, torch.nn.Module)
        self.assertGreater(len(list(model.parameters())), 0)
        self.assertEqual(_pykt_version(), EXPECTED_PYKT_VERSION)

    def test_2_explicit_configuration_validation_refuses_missing_values(self) -> None:
        for missing in (
            "context_window",
            "tie_policy",
            "tie_placeholder_response_token",
            "multi_kc_policy",
            "missing_time_policy",
            "temporal_field",
            "kc_input_mode",
            "composite_oov_policy",
            "atomic_kc_ids",
            "composite_vocabulary",
            "item_ids",
            "d_model",
            "n_blocks",
            "num_attn_heads",
            "d_ff",
            "dropout",
            "learning_rate",
            "epochs",
            "seed",
        ):
            config = _config()
            del config[missing]
            with self.subTest(missing=missing):
                with self.assertRaises(AKTAdapterError) as caught:
                    AKTBundleAdapter(config)
                self.assertIn(missing, str(caught.exception))

    def test_2_an_unknown_temporal_field_is_refused(self) -> None:
        with self.assertRaises(AKTAdapterError) as caught:
            AKTBundleAdapter(_config(temporal_field="first_transaction_time"))
        self.assertIn("temporal_field", str(caught.exception))

    def test_2_an_unknown_kc_input_mode_is_refused(self) -> None:
        with self.assertRaises(AKTAdapterError) as caught:
            AKTBundleAdapter(_config(kc_input_mode="whatever"))
        self.assertIn("kc_input_mode", str(caught.exception))

    @requires_torch
    def test_3_input_tensor_construction_has_the_declared_dimensions(self) -> None:
        import torch

        adapter = AKTBundleAdapter(_config())
        tensors = adapter.build_input_tensors(_train_rows())
        self.assertGreaterEqual(len(tensors), 1)
        for entry in tensors:
            q, t, p = entry["q"], entry["t"], entry["p"]
            self.assertIsInstance(q, torch.Tensor)
            self.assertIsInstance(t, torch.Tensor)
            self.assertIsInstance(p, torch.Tensor)
            self.assertEqual(q.dtype, torch.long)
            self.assertEqual(t.dtype, torch.long)
            self.assertEqual(p.dtype, torch.long)
            # batch size 1, sequence length L.
            self.assertEqual(tuple(q.shape), (1, 3))
            self.assertEqual(tuple(t.shape), (1, 3))
            self.assertEqual(tuple(p.shape), (1, 3))
            # The response slot holds one of the two AKT response tokens.
            self.assertTrue(all(0 <= value <= 1 for value in t[0].tolist()))

    @requires_torch
    def test_3_the_input_tensor_positions_match_the_rows(self) -> None:
        adapter = AKTBundleAdapter(_config())
        tensors = adapter.build_input_tensors(_train_rows())
        ids = [rid for entry in tensors for rid in entry["row_ids"]]
        self.assertEqual(ids, ["L1:0", "L1:1", "L1:2"])
        for entry in tensors:
            self.assertEqual(len(entry["positions"]), len(entry["row_ids"]))

    @requires_pykt
    def test_4_forward_propagation_produces_finite_probabilities(self) -> None:
        import torch

        from kclearner.experiments.akt_adapter import _pykt_cpu_device

        adapter = AKTBundleAdapter(_config())
        model = adapter._ensure_model()
        q = torch.tensor([[0, 1]], dtype=torch.long)
        t = torch.tensor([[1, 0]], dtype=torch.long)
        p = torch.tensor([[0, 1]], dtype=torch.long)
        with torch.no_grad(), _pykt_cpu_device():
            preds, reg = model(q, t, p)
        self.assertEqual(tuple(preds.shape), (1, 2))
        self.assertTrue(torch.isfinite(preds).all())
        self.assertTrue(bool(((preds >= 0.0) & (preds <= 1.0)).all()))
        self.assertIsInstance(reg, torch.Tensor)

    @requires_pykt
    def test_5_loss_calculation_is_finite(self) -> None:
        import torch

        from kclearner.experiments.akt_adapter import _pykt_cpu_device

        adapter = AKTBundleAdapter(_config())
        tensors = adapter.build_input_tensors(_train_rows())
        entry = tensors[0]
        model = adapter._ensure_model()
        with _pykt_cpu_device():
            preds, reg = model(entry["q"], entry["t"], entry["p"])
        targets = torch.tensor([1.0, 0.0, 1.0], dtype=preds.dtype)
        loss = torch.nn.functional.binary_cross_entropy(
            preds[0][entry["positions"]], targets
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(loss.detach()), 0.0)

    @requires_pykt
    def test_6_backpropagation_reaches_the_parameters(self) -> None:
        import torch

        from kclearner.experiments.akt_adapter import _pykt_cpu_device

        adapter = AKTBundleAdapter(_config())
        model = adapter._ensure_model()
        entry = adapter.build_input_tensors(_train_rows())[0]
        with _pykt_cpu_device():
            preds, reg = model(entry["q"], entry["t"], entry["p"])
        loss = torch.nn.functional.binary_cross_entropy(
            preds[0][entry["positions"]],
            torch.tensor([1.0, 0.0, 1.0], dtype=preds.dtype),
        )
        model.zero_grad()
        loss.backward()
        gradients = [
            parameter.grad for parameter in model.parameters() if parameter.requires_grad
        ]
        self.assertTrue(any(g is not None for g in gradients))
        self.assertTrue(
            any(g is not None and float(g.detach().abs().sum()) > 0.0 for g in gradients)
        )

    @requires_pykt
    def test_7_optimizer_update_changes_the_parameters(self) -> None:
        adapter = AKTBundleAdapter(_config())
        adapter.train(_train_rows())
        model = adapter._ensure_model()
        self.assertFalse(model.training)
        for name, tensor in model.state_dict().items():
            self.assertTrue(tensor.isfinite().all(), name)
        # A second training call must move the parameters, which proves the
        # optimizer step really runs.
        first = adapter.parameter_digest()
        adapter.train(_train_rows())
        second = adapter.parameter_digest()
        self.assertNotEqual(first, second)

    @requires_pykt
    def test_10_model_state_management_round_trips_through_a_checkpoint(self) -> None:
        import torch

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            source = AKTBundleAdapter(_config())
            source.train(_train_rows())
            source.save_checkpoint(path)
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            for key in (
                "format_id",
                "formal_status",
                "hyperparameters",
                "state_dict",
                "context",
                "implementation_fingerprint",
                "temporal_field",
                "kc_input_mode",
                "composite_vocabulary",
            ):
                self.assertIn(key, payload)
            self.assertEqual(payload["formal_status"], "NON_FORMAL")
            self.assertEqual(payload["temporal_field"], TEMPORAL_FIELD_STEP_TIME)

            restored = AKTBundleAdapter(_config())
            restored.load_checkpoint(path)
            original = source._ensure_model().state_dict()
            recovered = restored._ensure_model().state_dict()
            self.assertEqual(sorted(original), sorted(recovered))
            for name in original:
                self.assertTrue(
                    torch.allclose(original[name], recovered[name]), name
                )

    @requires_pykt
    def test_10_a_checkpoint_with_a_different_temporal_field_is_refused(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            source = AKTBundleAdapter(_config())
            source.train(_train_rows())
            source.save_checkpoint(path)
            other = AKTBundleAdapter(
                _config(temporal_field=TEMPORAL_FIELD_TIMESTAMP)
            )
            with self.assertRaises(AKTAdapterError) as caught:
                other.load_checkpoint(path)
            self.assertIn("temporal_field", str(caught.exception))


# ----------------------------------------------------------------------
# 3-6: composite KC representation
# ----------------------------------------------------------------------
class CompositeKCRepresentationTests(unittest.TestCase):
    """3-6: the approved D1 / P-05 / P-06 composite semantics."""

    def test_3_a_permuted_atomic_set_reaches_the_same_composite_concept(self) -> None:
        """``(5, 7)`` and ``(7, 5)`` map to the same composite concept."""

        adapter = AKTBundleAdapter(_config())
        row_a = _interaction(interaction_id="A", kc_ids=(1, 2))
        row_b = _interaction(interaction_id="B", kc_ids=(2, 1))
        self.assertEqual(
            adapter._concept_index(row_a), adapter._concept_index(row_b)
        )

    def test_5_duplicate_atomic_kc_indices_are_removed(self) -> None:
        adapter = AKTBundleAdapter(_config())
        with_duplicate = _interaction(interaction_id="A", kc_ids=(1, 1, 2))
        without_duplicate = _interaction(interaction_id="B", kc_ids=(1, 2))
        self.assertEqual(
            adapter._concept_index(with_duplicate),
            adapter._concept_index(without_duplicate),
        )

    def test_3_the_composite_vocabulary_mapping_is_deterministic(self) -> None:
        first = AKTBundleAdapter(_config())
        second = AKTBundleAdapter(_config())
        self.assertEqual(first.kc_ids, second.kc_ids)
        self.assertEqual(
            first.declared_semantic_parameters()["composite_vocabulary_size"],
            len(COMPOSITE_VOCABULARY),
        )

    def test_3_the_composite_vocabulary_must_be_in_structural_numeric_order(self) -> None:
        with self.assertRaises(AKTAdapterError) as caught:
            AKTBundleAdapter(
                _config(composite_vocabulary=[list(key) for key in ((1,), (0,))])
            )
        self.assertIn("STRUCTURAL_NUMERIC_ORDER", str(caught.exception))

    def test_3_a_composite_vocabulary_entry_must_be_canonical(self) -> None:
        with self.assertRaises(AKTAdapterError):
            AKTBundleAdapter(_config(composite_vocabulary=[[1, 0]]))
        with self.assertRaises(AKTAdapterError):
            AKTBundleAdapter(_config(composite_vocabulary=[[1, 1]]))

    @requires_pykt
    def test_4_a_multi_kc_interaction_is_one_response_target(self) -> None:
        adapter = AKTBundleAdapter(_config())
        rows = [
            _row(interaction_id="L1:0", order=0, step_time=100.0, kc_ids=[0, 1]),
            _row(interaction_id="L1:1", order=1, step_time=200.0, kc_ids=[1]),
        ]
        output = adapter.train(rows)
        self.assertEqual(len(output), 2)
        self.assertEqual(
            [item[0] for item in output], ["L1:0", "L1:1"]
        )

    @requires_pykt
    def test_4_a_multi_kc_interaction_is_not_expanded_into_several_labels(self) -> None:
        adapter = AKTBundleAdapter(_config())
        rows = [
            _row(interaction_id="L1:0", order=0, step_time=100.0, kc_ids=[0, 1, 2]),
        ]
        output = adapter.train(rows)
        self.assertEqual(len(output), 1)

    def test_6_an_unknown_composite_is_rejected_when_the_policy_says_so(self) -> None:
        adapter = AKTBundleAdapter(
            _config(
                composite_oov_policy=COMPOSITE_OOV_REJECT,
                composite_vocabulary=[[0], [1]],
            )
        )
        unknown = _interaction(interaction_id="A", kc_ids=(2,))
        with self.assertRaises(AKTAdapterError) as caught:
            adapter._concept_index(unknown)
        self.assertIn("not a declared composite concept", str(caught.exception))

    def test_6_an_unknown_composite_uses_the_reserved_index_when_declared(self) -> None:
        adapter = AKTBundleAdapter(
            _config(
                composite_oov_policy=COMPOSITE_OOV_RESERVED_INDEX,
                composite_vocabulary=[[0], [1]],
            )
        )
        unknown = _interaction(interaction_id="A", kc_ids=(2,))
        self.assertEqual(adapter._concept_index(unknown), 2)

    def test_6_the_reserved_index_is_reported_as_the_oov_index(self) -> None:
        adapter = AKTBundleAdapter(
            _config(
                composite_oov_policy=COMPOSITE_OOV_RESERVED_INDEX,
                composite_vocabulary=[[0], [1]],
            )
        )
        self.assertEqual(
            adapter.declared_semantic_parameters()["composite_oov_index"], 2
        )

    def test_the_composite_indices_mode_consumes_the_upstream_projection(self) -> None:
        adapter = AKTBundleAdapter(
            _config(
                kc_input_mode=KC_INPUT_MODE_COMPOSITE_INDICES,
                multi_kc_policy="first_kc",
                kc_ids=["c0", "c1"],
            )
        )
        row = _interaction(interaction_id="A", kc_ids=(1,))
        self.assertEqual(adapter._concept_index(row), 1)

    @requires_torch
    def test_item_identity_and_kc_identity_stay_separate(self) -> None:
        adapter = AKTBundleAdapter(_config())
        tensors = adapter.build_input_tensors(
            [
                _row(
                    interaction_id="L1:0",
                    order=0,
                    step_time=100.0,
                    kc_ids=[0],
                    item_id="Q3",
                )
            ]
        )
        entry = tensors[0]
        # The concept index and the item index are separate axes.
        self.assertEqual(entry["q"][0][0], 0)
        self.assertEqual(entry["p"][0][0], 2)

    def test_an_atomic_index_outside_the_declared_vocabulary_is_refused(self) -> None:
        adapter = AKTBundleAdapter(_config())
        row = _interaction(interaction_id="A", kc_ids=(9,))
        with self.assertRaises(AKTAdapterError) as caught:
            adapter._concept_index(row)
        self.assertIn("outside the declared atomic vocabulary", str(caught.exception))

    def test_the_wp4_b2_composite_vocabulary_binds_deterministically(self) -> None:
        """The adapter consumes the WP4-B2 vocabulary without renumbering."""

        from kclearner.data.algebra2005_canonical import build_composite_vocabulary
        from kclearner.experiments.akt_adapter import composite_vocabulary_config

        vocabulary = build_composite_vocabulary(
            [
                ("kc-a",),
                ("kc-b",),
                ("kc-c",),
                ("kc-a", "kc-b"),
                ("kc-a", "kc-c"),
                ("kc-b", "kc-c"),
                ("kc-a", "kc-b", "kc-c"),
            ]
        )
        binding = composite_vocabulary_config(
            vocabulary, atomic_kc_ids=list(ATOMIC_KC_IDS)
        )
        config = _config(**binding)
        adapter = AKTBundleAdapter(config)
        # The adapter's concept tokens are the preparation's tokens, in the
        # preparation's order, plus the reserved OOV token.
        self.assertEqual(list(adapter.kc_ids)[:-1], list(vocabulary.tokens))
        self.assertEqual(
            adapter.composite_vocabulary_tuples(),
            (
                (0,),
                (0, 1),
                (0, 1, 2),
                (0, 2),
                (1,),
                (1, 2),
                (2,),
            ),
        )

    def test_the_wp4_b2_binding_reaches_the_same_composite_concept(self) -> None:
        """A permuted atomic set reaches the composite of the vocabulary."""

        from kclearner.data.algebra2005_canonical import build_composite_vocabulary
        from kclearner.experiments.akt_adapter import composite_vocabulary_config

        vocabulary = build_composite_vocabulary(
            [("kc-a",), ("kc-b",), ("kc-a", "kc-b")]
        )
        binding = composite_vocabulary_config(
            vocabulary, atomic_kc_ids=list(ATOMIC_KC_IDS)
        )
        adapter = AKTBundleAdapter(_config(**binding))
        forward = adapter._concept_index(_interaction(interaction_id="A", kc_ids=(0, 1)))
        reverse = adapter._concept_index(_interaction(interaction_id="B", kc_ids=(1, 0)))
        self.assertEqual(forward, reverse)
        # The composite token of the vocabulary names the same concept.
        self.assertEqual(
            adapter.kc_ids[forward], vocabulary.token_of_index[vocabulary.lookup(
                vocabulary.tokens[1]
            )]
        )


# ----------------------------------------------------------------------
# 12-14: prediction lifecycle
# ----------------------------------------------------------------------
class ValidationLifecycleTests(unittest.TestCase):
    """11-14: validation, next-response prediction, probability range."""

    @requires_pykt
    def test_11_validation_does_not_update_the_parameters(self) -> None:
        adapter = AKTBundleAdapter(_config())
        adapter.train(_train_rows())
        before = adapter.parameter_digest()
        adapter.replay(_valid_rows())
        after = adapter.parameter_digest()
        self.assertEqual(before, after)

    def test_11_the_replay_does_not_build_an_optimizer(self) -> None:
        source = inspect.getsource(AKTBundleAdapter.train)
        self.assertIn("torch.optim.Adam", source)
        replay = inspect.getsource(AKTBundleAdapter.replay)
        self.assertNotIn("optim", replay)
        predict = inspect.getsource(AKTBundleAdapter.predict_next)
        self.assertNotIn("optim", predict)

    @requires_pykt
    def test_12_next_response_prediction_returns_one_probability_per_row(self) -> None:
        adapter = AKTBundleAdapter(_config())
        adapter.train(_train_rows())
        output = adapter.predict_next(_valid_rows())
        self.assertEqual(len(output), 3)
        self.assertEqual(
            [item[0] for item in output], ["L1:3", "L1:4", "L1:5"]
        )

    @requires_pykt
    def test_12_the_next_response_prediction_does_not_commit_the_response(self) -> None:
        adapter = AKTBundleAdapter(_config())
        adapter.train(_train_rows())
        before = len(adapter._context["L1"])
        adapter.predict_next(_valid_rows())
        self.assertEqual(len(adapter._context["L1"]), before)

    @requires_pykt
    def test_13_probabilities_are_finite_and_in_the_unit_interval(self) -> None:
        adapter = AKTBundleAdapter(_config())
        train_output = adapter.train(_train_rows())
        valid_output = adapter.replay(_valid_rows())
        test_output = adapter.continue_replay(_test_rows())
        for _identifier, probability in train_output + valid_output + test_output:
            self.assertTrue(probability == probability)  # not NaN
            self.assertGreaterEqual(probability, 0.0)
            self.assertLessEqual(probability, 1.0)

    @requires_pykt
    def test_14_prediction_and_label_alignment_is_one_to_one(self) -> None:
        adapter = AKTBundleAdapter(_config())
        train_output = adapter.train(_train_rows())
        valid_output = adapter.replay(_valid_rows())
        test_output = adapter.continue_replay(_test_rows())
        identifiers = [item[0] for item in train_output + valid_output + test_output]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        self.assertEqual(
            identifiers,
            ["L1:0", "L1:1", "L1:2", "L1:3", "L1:4", "L1:5", "L1:6"],
        )

    @requires_pykt
    def test_14_the_traversal_follows_the_declared_traversal(self) -> None:
        adapter = AKTBundleAdapter(_config())
        self.assertEqual(adapter.traversal_id, "recorded_split_order")
        shuffled = list(reversed(_train_rows()))
        output = adapter.train(shuffled)
        self.assertEqual([item[0] for item in output], ["L1:0", "L1:1", "L1:2"])


# ----------------------------------------------------------------------
# 15-17: temporal and causal safety
# ----------------------------------------------------------------------
class TemporalContractTests(unittest.TestCase):
    """15-17: explicit temporal mapping, equal-time leakage, future exclusion."""

    def test_17_the_temporal_field_is_explicit_in_the_configuration(self) -> None:
        adapter = AKTBundleAdapter(_config())
        self.assertEqual(adapter.temporal_field, TEMPORAL_FIELD_STEP_TIME)
        self.assertEqual(
            adapter.declared_semantic_parameters()["temporal_field"],
            TEMPORAL_FIELD_STEP_TIME,
        )
        self.assertEqual(
            adapter.declared_semantic_parameters()["temporal_field_fallback"],
            "none",
        )

    @requires_pykt
    def test_17_a_row_without_the_declared_field_is_a_validation_error(self) -> None:
        """The adapter does not fall back to ``timestamp``."""

        adapter = AKTBundleAdapter(_config())
        plain = _interaction(interaction_id="L1:0", timestamp=100.0)
        with self.assertRaises(AKTAdapterError) as caught:
            adapter.train([plain])
        self.assertIn("does not fall back to 'timestamp'", str(caught.exception))

    @requires_pykt
    def test_17_the_timestamp_field_can_be_declared_explicitly(self) -> None:
        adapter = AKTBundleAdapter(
            _config(
                temporal_field=TEMPORAL_FIELD_TIMESTAMP,
                kc_input_mode=KC_INPUT_MODE_COMPOSITE_INDICES,
                multi_kc_policy="first_kc",
                kc_ids=["c0", "c1"],
            )
        )
        rows = [
            Interaction.from_dict(
                {
                    "interaction_id": "L1:0",
                    "learner_id": "L1",
                    "item_id": "Q1",
                    "correct": 1,
                    "kc_ids": [0],
                    "order": 0,
                    "timestamp": 100.0,
                    "bundle_id": "L1:0",
                    "split": "fit",
                    "metric_mask": True,
                }
            )
        ]
        output = adapter.train(rows)
        self.assertEqual(len(output), 1)

    @requires_pykt
    def test_15_equal_time_responses_do_not_leak_into_each_other(self) -> None:
        """A tie sibling's observed response must not move its prediction."""

        def _run(valid_rows: Sequence[AKTRow]) -> dict[str, float]:
            adapter = AKTBundleAdapter(_config())
            adapter.train(_train_rows())
            return dict(adapter.replay(valid_rows))

        base = _run(_valid_rows())
        altered_rows = [
            _valid_rows()[0],
            _row(
                interaction_id="L1:4",
                order=4,
                step_time=400.0,
                correct=1,
                kc_ids=[1],
                split="check",
            ),
            _valid_rows()[2],
        ]
        altered = _run(altered_rows)
        self.assertAlmostEqual(base["L1:3"], altered["L1:3"], places=12)
        self.assertAlmostEqual(base["L1:4"], altered["L1:4"], places=12)

    @requires_pykt
    def test_15_the_tie_group_members_share_one_masked_forward_pass(self) -> None:
        adapter = AKTBundleAdapter(_config())
        adapter.train(_train_rows())
        spy = _ForwardSpy(adapter)
        try:
            adapter.replay(_valid_rows())
        finally:
            spy.stop()
        sequences = spy.sequences()
        self.assertGreaterEqual(len(sequences), 2)
        tie_q, tie_t, _tie_p = sequences[0]
        # The 3 committed TRAIN rows, then the 2 masked tie members.
        self.assertEqual(len(tie_q), 5)
        self.assertEqual(tie_t[:3], [1, 0, 1])
        self.assertEqual(tie_t[3:], [1, 1])
        self.assertEqual(adapter.tie_group_count, 1)

    @requires_pykt
    def test_15_the_tie_masking_is_confined_to_the_group(self) -> None:
        """A row after the tie group legitimately sees the group."""

        def _run(valid_rows: Sequence[AKTRow]) -> float:
            adapter = AKTBundleAdapter(_config())
            adapter.train(_train_rows())
            return dict(adapter.replay(valid_rows))["L1:5"]

        base = _run(_valid_rows())
        altered = _run(
            [
                _valid_rows()[0],
                _row(
                    interaction_id="L1:4",
                    order=4,
                    step_time=400.0,
                    correct=1,
                    kc_ids=[1],
                    split="check",
                ),
                _valid_rows()[2],
            ]
        )
        self.assertNotAlmostEqual(base, altered, places=12)

    @requires_pykt
    def test_16_a_future_response_does_not_change_an_earlier_prediction(self) -> None:
        def _run(valid_rows: Sequence[AKTRow]) -> dict[str, float]:
            adapter = AKTBundleAdapter(_config())
            adapter.train(_train_rows())
            return dict(adapter.replay(valid_rows))

        base = _run(_valid_rows())
        altered = _run(
            [
                _valid_rows()[0],
                _valid_rows()[1],
                _row(
                    interaction_id="L1:5",
                    order=5,
                    step_time=500.0,
                    correct=1,
                    kc_ids=[1],
                    split="check",
                ),
            ]
        )
        self.assertAlmostEqual(base["L1:3"], altered["L1:3"], places=12)
        self.assertAlmostEqual(base["L1:4"], altered["L1:4"], places=12)

    @requires_pykt
    def test_16_a_row_does_not_observe_its_own_response(self) -> None:
        adapter = AKTBundleAdapter(_config())
        adapter.train(_train_rows())
        state = _frozen_model_copy(adapter)
        base_context = {
            learner: list(entries) for learner, entries in adapter._context.items()
        }

        def _run(valid_rows: Sequence[AKTRow]) -> float:
            local = AKTBundleAdapter(_config())
            local._model = adapter._ensure_model()
            local._ensure_model().load_state_dict(state)
            local._context = {
                learner: list(entries) for learner, entries in base_context.items()
            }
            return dict(local.replay(valid_rows))["L1:5"]

        base = _run(_valid_rows())
        altered = _run(
            [
                _valid_rows()[0],
                _valid_rows()[1],
                _row(
                    interaction_id="L1:5",
                    order=5,
                    step_time=500.0,
                    correct=1,
                    kc_ids=[1],
                    split="check",
                ),
            ]
        )
        self.assertAlmostEqual(base, altered, places=12)

    @requires_pykt
    def test_the_bundle_id_is_not_used_for_grouping(self) -> None:
        """Two rows with the same ``bundle_id`` but different times are not a tie."""

        adapter = AKTBundleAdapter(_config())
        rows = [
            _row(interaction_id="L1:0", order=0, step_time=100.0, kc_ids=[0]),
            _row(interaction_id="L1:1", order=1, step_time=200.0, kc_ids=[1]),
        ]
        shared = _row(
            interaction_id="L1:2",
            order=2,
            step_time=300.0,
            kc_ids=[0],
            bundle_id="L1:0",
        )
        adapter.train(rows + [shared])
        self.assertEqual(adapter.tie_group_count, 0)

    def test_the_bundle_id_defaults_to_the_interaction_id(self) -> None:
        row = _row(interaction_id="L1:0")
        self.assertEqual(row.bundle_id, row.interaction_id)

    @requires_pykt
    def test_a_row_without_a_temporal_value_is_excluded_and_counted(self) -> None:
        adapter = AKTBundleAdapter(_config())
        rows = [
            _row(interaction_id="L1:0", order=0, step_time=100.0),
            _row(interaction_id="L1:1", order=1, step_time=None),
        ]
        output = adapter.train(rows)
        self.assertEqual(len(output), 1)
        self.assertEqual(adapter.excluded_missing_time_count, 1)


# ----------------------------------------------------------------------
# 18: reproducibility
# ----------------------------------------------------------------------
class ReproducibilityTests(unittest.TestCase):
    """18: a reproducible synthetic execution."""

    @requires_pykt
    def test_18_two_runs_produce_the_same_probabilities(self) -> None:
        def _run() -> list[tuple[str, float]]:
            adapter = AKTBundleAdapter(_config())
            output = list(adapter.train(_train_rows()))
            output.extend(adapter.replay(_valid_rows()))
            return output

        first = _run()
        second = _run()
        self.assertEqual(len(first), len(second))
        for (left_id, left_p), (right_id, right_p) in zip(first, second):
            self.assertEqual(left_id, right_id)
            self.assertAlmostEqual(left_p, right_p, places=12)

    @requires_pykt
    def test_18_the_parameter_digest_is_reproducible(self) -> None:
        first = AKTBundleAdapter(_config())
        first.train(_train_rows())
        second = AKTBundleAdapter(_config())
        second.train(_train_rows())
        self.assertEqual(first.parameter_digest(), second.parameter_digest())

    @requires_pykt
    def test_18_the_implementation_fingerprint_is_reproducible(self) -> None:
        first = AKTBundleAdapter(_config())
        second = AKTBundleAdapter(_config())
        self.assertEqual(
            first.implementation_fingerprint(), second.implementation_fingerprint()
        )

    @requires_pykt
    def test_18_the_checkpoint_bytes_are_stable_across_a_replay(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            adapter = AKTBundleAdapter(_config())
            adapter.train(_train_rows())
            adapter.save_checkpoint(path)
            before = path.read_bytes()
            adapter.replay(_valid_rows())
            adapter.continue_replay(_test_rows())
            adapter.save_checkpoint(path)
            after = path.read_bytes()
            self.assertEqual(
                hashlib.sha256(before).hexdigest(),
                hashlib.sha256(after).hexdigest(),
            )


# ----------------------------------------------------------------------
# CPU execution inside a CUDA-enabled PyTorch environment
# ----------------------------------------------------------------------
class CpuExecutionUnderCudaPyTorchTests(unittest.TestCase):
    """The AKT adapter is CPU-only and must stay on CPU.

    pyKT 0.0.38 puts its attention mask on a module-global device chosen at
    import time. With a CUDA build of PyTorch that global is CUDA, even
    though the adapter never requests it. The adapter therefore scopes the
    global to CPU around each forward pass. These tests are synthetic, use
    no CUDA tensor, and run in any environment.
    """

    @requires_pykt
    def test_the_scoped_override_pins_pykt_to_cpu(self) -> None:
        import pykt.models.akt as akt_module

        from kclearner.experiments.akt_adapter import _pykt_cpu_device

        with _pykt_cpu_device():
            self.assertEqual(str(akt_module.device), "cpu")

    @requires_pykt
    def test_the_forward_pass_keeps_every_tensor_on_cpu(self) -> None:
        import torch

        adapter = AKTBundleAdapter(_config())
        output = adapter.train(_train_rows())
        self.assertEqual(len(output), len(_train_rows()))
        model = adapter._ensure_model()
        self.assertFalse(any(parameter.is_cuda for parameter in model.parameters()))
        tensors = adapter.build_input_tensors(_train_rows())[0]
        for value in tensors.values():
            for tensor in value if isinstance(value, list) else (value,):
                if isinstance(tensor, torch.Tensor):
                    self.assertFalse(tensor.is_cuda)

    @requires_pykt
    def test_the_override_is_restored_after_the_forward_pass(self) -> None:
        import pykt.models.akt as akt_module

        adapter = AKTBundleAdapter(_config())
        sentinel = "sentinel-device"
        previous = akt_module.device
        akt_module.device = sentinel
        try:
            adapter.train(_train_rows())
            self.assertEqual(akt_module.device, sentinel)
        finally:
            akt_module.device = previous

    @requires_pykt
    def test_the_override_is_restored_when_the_forward_pass_raises(self) -> None:
        import pykt.models.akt as akt_module

        from kclearner.experiments.akt_adapter import _pykt_cpu_device

        previous = akt_module.device
        with self.assertRaises(RuntimeError):
            with _pykt_cpu_device():
                self.assertEqual(str(akt_module.device), "cpu")
                raise RuntimeError("synthetic failure")
        self.assertEqual(akt_module.device, previous)


# ----------------------------------------------------------------------
# the adapter must not silently use a forbidden clock
# ----------------------------------------------------------------------
class TemporalSourceHygieneTests(unittest.TestCase):
    """The adapter source must not name the forbidden clocks."""

    def test_the_adapter_source_does_not_name_the_forbidden_clocks(self) -> None:
        import kclearner.experiments.akt_adapter as module

        source = Path(module.__file__).read_text(encoding="utf-8")
        self.assertNotIn("First Transaction Time", source)
        self.assertNotIn('"Row"', source)
        self.assertNotIn("'Row'", source)

    def test_the_declared_semantic_parameters_name_the_temporal_contract(self) -> None:
        adapter = AKTBundleAdapter(_config())
        parameters = adapter.declared_semantic_parameters()
        self.assertEqual(parameters["temporal_field_fallback"], "none")
        self.assertEqual(
            parameters["bundle_semantics"], "bundle_id_is_never_used_for_grouping"
        )
        self.assertTrue(parameters["one_interaction_is_one_response_target"])


if __name__ == "__main__":
    unittest.main()
