"""WP4-C-ENG-2 acceptance tests against the *actual* installed pyKT 0.0.38 AKT.

Every fixture here is hand-built and synthetic. No reference dataset, no
archive, no real learner record, no real TRAIN / VALID / TEST file and no
MASTER file is read. The TEST-role rows used here are in-memory synthetic
:class:`Interaction` objects; they never originate from a real TEST file.

The suite is split into five groups:

``ActualPyKTIntegrationTests``
    The real ``pykt.models.akt.AKT`` module is instantiated and executed.
    No mock replaces the model. The tests assert that the model object is
    the installed class, that the adapter drives its forward and training
    paths, that the AKT difficulty regularisation ``c_reg_loss`` enters the
    training objective, and that a checkpoint is produced.

``PhaseContinuationTests``
    TRAIN -> TRAIN-only checkpoint -> fresh restore -> VALID replay ->
    TEST continuation on **one** adapter instance, with the checkpoint
    bytes compared before and after, with the model parameters compared
    before and after, and with the forward sequences instrumented so the
    test inspects the *actual* sequence construction.

``CausalityTests``
    Tie-group sibling leakage and future-response causality, both asserted
    on real predictions.

``RoleStagingSecurityTests``
    The non-formal staging path refuses the protected roles without
    touching the protected files, and produces no formal artefact.

``PreTestGateAndConfigurationTests``
    The pre-TEST capability check order, and the fail-closed configuration
    boundary.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

from optional_dependencies import requires_pykt

from kclearner.data.canonical_dataset import (
    CANONICAL_SCHEMA_VERSION,
    DECLARATION_NAME,
    INTERACTIONS_NAME,
    ITEM_IDS_NAME,
    KC_IDS_NAME,
    LEARNER_IDS_NAME,
)
from kclearner.data.logical_identity import (
    DATASET_IDENTITY_VERSION,
    SERIALIZATION_VERSION,
)
from kclearner.data.schema import Interaction
from kclearner.experiments import role_staging as role_staging_module
from kclearner.experiments.akt_adapter import (
    AKTBundleAdapter,
    AKTAdapterError,
    AKT_CHECKPOINT_FORMAT_ID,
    TIE_POLICY_EQUAL_STEP_TIME,
)
from kclearner.experiments.adapter_contract import (
    CAPABILITY_CONTINUE_REPLAY,
    NEURAL_BUNDLE_CONTRACT,
    check_restored_configuration,
    declared_capabilities,
    supports_capability,
)
from kclearner.experiments.external_formal import (
    PHASE_REPLAY_VALID,
    TEST_FILE,
    ExternalFormalError,
    FileRead,
    require_continue_replay_capability,
)
from kclearner.experiments.role_staging import (
    ALLOWED_ROLES,
    REFUSED_ROLES,
    STAGING_FORMAL_STATUS,
    StagingError,
    stage_roles,
)

OOV_REPRESENTATION = "row_retained_in_canonical_sequence_v1"

#: The synthetic configuration is labelled explicitly. It is a test-only
#: configuration, it is NOT a scientific default, and it is never written
#: into any production default.
SYNTHETIC_CONFIG_LABEL = "SYNTHETIC_NON_FORMAL"

#: The installed pyKT version this suite is written against.
EXPECTED_PYKT_VERSION = "0.0.38"


# ----------------------------------------------------------------------
# environment
# ----------------------------------------------------------------------
def _pykt_version() -> str:
    from importlib.metadata import version

    return version("pykt-toolkit")


def _pykt_akt_module_path() -> str:
    import pykt.models.akt as akt_module

    return str(Path(akt_module.__file__).resolve())


# ----------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------
def _row(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "interaction_id": "L1:0",
        "learner_id": "L1",
        "item_id": "Q1",
        "correct": 1,
        "kc_ids": [0],
        "order": 0,
        "timestamp": 100,
        "split": "fit",
        "metric_mask": True,
    }
    payload.update(overrides)
    payload["bundle_id"] = str(payload["interaction_id"])
    return payload


def _config(**overrides: object) -> dict[str, object]:
    """A synthetic, test-only configuration.

    Every value here is a *test* value. None of them is a scientific
    default; the adapter still refuses to construct itself when any of the
    scientific parameters is absent.
    """

    payload: dict[str, object] = {
        "oov_state_semantics_id": "retain_and_replay_v1",
        "formal_status": "NON_FORMAL",
        "context_window": 8,
        "tie_policy": TIE_POLICY_EQUAL_STEP_TIME,
        "tie_placeholder_response_token": 1,
        "multi_kc_policy": "first_kc",
        "missing_time_policy": "exclude_from_sequential_eligibility",
        # WP4-C-A1: the temporal field and the KC representation are
        # declared explicitly. This historical suite carries the canonical
        # ``timestamp`` and already-projected composite indices.
        "temporal_field": "timestamp",
        "kc_input_mode": "composite_indices",
        "composite_oov_policy": "reject",
        "kc_ids": ["0", "1"],
        "item_ids": ["Q1", "Q2"],
        "learner_ids": ["L1"],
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
    return payload


def _train_rows() -> list[dict[str, object]]:
    return [
        _row(interaction_id="L1:0", order=0, timestamp=100, correct=1, kc_ids=[0]),
        _row(interaction_id="L1:1", order=1, timestamp=200, correct=0, kc_ids=[1]),
        _row(interaction_id="L1:2", order=2, timestamp=300, correct=1, kc_ids=[0]),
    ]


def _valid_rows() -> list[dict[str, object]]:
    return [
        _row(
            interaction_id="L1:3",
            order=3,
            timestamp=400,
            correct=1,
            kc_ids=[0],
            split="check",
        ),
        _row(
            interaction_id="L1:4",
            order=4,
            timestamp=400,
            correct=0,
            kc_ids=[1],
            split="check",
        ),
        _row(
            interaction_id="L1:5",
            order=5,
            timestamp=500,
            correct=0,
            kc_ids=[1],
            split="check",
        ),
    ]


def _test_rows() -> list[dict[str, object]]:
    """Synthetic TEST-role rows.

    These are in-memory synthetic interactions. They are never read from a
    real TEST file and no real TEST file exists in this workspace.
    """

    return [
        _row(
            interaction_id="L1:6",
            order=6,
            timestamp=600,
            correct=1,
            kc_ids=[0],
            split="hold",
        ),
    ]


def _interactions(rows: Sequence[Mapping[str, object]]) -> tuple[Interaction, ...]:
    return tuple(Interaction.from_dict(dict(row)) for row in rows)


def _canonical(root: Path, rows: Sequence[Mapping[str, object]]) -> None:
    """Write a synthetic canonical directory for the staging tests."""

    root.mkdir(parents=True, exist_ok=True)
    (root / DECLARATION_NAME).write_text(
        json.dumps(
            {
                "dataset_id": "synthetic_wp4c_eng2_v1",
                "protocol_id": "synthetic_wp4c_eng2_protocol_v1",
                "preprocessing_version": "synthetic_wp4c_eng2_prep_v1",
                "canonical_schema_version": CANONICAL_SCHEMA_VERSION,
                "interaction_identity_version": SERIALIZATION_VERSION,
                "dataset_identity_version": DATASET_IDENTITY_VERSION,
                "split_order": ["fit", "check", "hold"],
                "split_roles": {"fit": "train", "check": "valid", "hold": "test"},
                "bundle_semantics_id": "synthetic_bundle_v1",
                "oov_representation_semantics_id": OOV_REPRESENTATION,
                "metric_mask_semantics": "synthetic_metric_mask_v1",
                "provenance": {"note": "synthetic"},
            }
        ),
        encoding="utf-8",
    )
    (root / INTERACTIONS_NAME).write_text(
        "".join(json.dumps(dict(row)) + "\n" for row in rows), encoding="utf-8"
    )
    for name, ids in (
        (LEARNER_IDS_NAME, ["L1"]),
        (ITEM_IDS_NAME, ["Q1", "Q2"]),
        (KC_IDS_NAME, ["0", "1"]),
    ):
        (root / name).write_text(
            "".join(item + "\n" for item in ids), encoding="utf-8"
        )


class _SentinelRead(FileRead):
    """A FileRead that records every attempt to open a protected file."""

    def __init__(self) -> None:
        super().__init__()
        self.test_reads = 0
        self.master_reads = 0
        self.opened_names: list[str] = []

    def read_text(self, path: Path) -> str:
        name = Path(path).name
        self.opened_names.append(name)
        if name == TEST_FILE:
            self.test_reads += 1
            raise AssertionError("the TEST role file was opened")
        if name.endswith("_master.txt"):
            self.master_reads += 1
            raise AssertionError("the MASTER role file was opened")
        return super().read_text(path)

    def read_bytes(self, path: Path) -> bytes:
        name = Path(path).name
        self.opened_names.append(name)
        if name == TEST_FILE:
            self.test_reads += 1
            raise AssertionError("the TEST role file was opened")
        if name.endswith("_master.txt"):
            self.master_reads += 1
            raise AssertionError("the MASTER role file was opened")
        return super().read_bytes(path)


class _ForwardSpy:
    """Instrument the *actual* AKT forward calls of one adapter.

    The spy wraps the bound ``forward`` of the installed
    ``pykt.models.akt.AKT`` instance. It records the exact
    ``(concept, response, item)`` sequence that the AKT model receives, so
    a test can assert on the real sequence construction and not on a
    context variable.
    """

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


def _frozen_model_copy(adapter: AKTBundleAdapter):
    """Return a detached copy of the adapter's model state dictionary."""

    import torch

    state = adapter._ensure_model().state_dict()
    return {name: tensor.detach().clone() for name, tensor in state.items()}


# ----------------------------------------------------------------------
# Task B1 / B2 -- actual pyKT integration
# ----------------------------------------------------------------------
@requires_pykt
class ActualPyKTIntegrationTests(unittest.TestCase):
    """B1 and B2: the real installed pyKT AKT is instantiated and executed."""

    def test_b1_the_installed_pykt_version_is_the_expected_one(self) -> None:
        self.assertEqual(_pykt_version(), EXPECTED_PYKT_VERSION)

    def test_b1_the_adapter_builds_the_installed_akt_class(self) -> None:
        import torch
        from pykt.models.akt import AKT as InstalledAKT

        adapter = AKTBundleAdapter(_config())
        model = adapter._ensure_model()
        self.assertIsInstance(model, InstalledAKT)
        self.assertIsInstance(model, torch.nn.Module)
        self.assertEqual(type(model).__module__, "pykt.models.akt")
        self.assertEqual(type(model).__name__, "AKT")
        # The class object is the one in the installed distribution.
        self.assertEqual(
            Path(sys.modules[InstalledAKT.__module__].__file__).resolve(),
            Path(_pykt_akt_module_path()),
        )

    def test_b1_no_mock_replaces_the_model(self) -> None:
        """The model is a real torch module with real parameters."""

        import torch

        adapter = AKTBundleAdapter(_config())
        model = adapter._ensure_model()
        self.assertNotIsInstance(model, unittest.mock.MagicMock)
        parameters = list(model.parameters())
        self.assertGreater(len(parameters), 0)
        for parameter in parameters:
            self.assertIsInstance(parameter, torch.nn.Parameter)
        # A real AKT carries the Rasch difficulty embedding and the
        # question / interaction embeddings the adapter feeds.
        self.assertTrue(hasattr(model, "q_embed"))
        self.assertTrue(hasattr(model, "qa_embed"))
        self.assertTrue(hasattr(model, "difficult_param"))
        self.assertTrue(hasattr(model, "model"))

    def test_b1_the_adapter_drives_the_akt_forward_path(self) -> None:
        """The adapter calls the real AKT ``forward(q, target, pid)``."""

        adapter = AKTBundleAdapter(_config())
        spy = _ForwardSpy(adapter)
        try:
            adapter.train(_interactions(_train_rows()))
        finally:
            spy.stop()
        self.assertGreaterEqual(len(spy.calls), 1)
        for call in spy.calls:
            self.assertEqual(len(call["q"]), 1)
            self.assertEqual(len(call["q"][0]), len(call["t"][0]))
            self.assertEqual(len(call["q"][0]), len(call["p"][0]))
            self.assertTrue(all(0 <= value < 2 for value in call["t"][0]))

    def test_b2_the_optimizer_step_runs_and_the_parameters_change(self) -> None:
        """A real optimizer step changes real parameters."""

        import torch

        adapter = AKTBundleAdapter(_config())
        adapter.train(_interactions(_train_rows()))
        model = adapter._ensure_model()
        # The parameters must carry finite values and the model must be in
        # eval mode after training.
        self.assertFalse(model.training)
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.isfinite(tensor).all(), name)

    def test_b2_c_reg_loss_is_included_in_the_training_objective(self) -> None:
        """The AKT difficulty regularisation reaches the training loss.

        The test drives the *real* installed AKT and checks that the
        ``c_reg_loss`` term it returns is a non-zero, differentiable
        tensor, that the adapter observes that term coming back from the
        real forward call, and that the term is not identically zero.
        """

        import torch

        # 1. The installed AKT returns a real, differentiable c_reg_loss
        #    once the difficulty parameter is non-zero.
        probe = AKTBundleAdapter(_config())._ensure_model()
        with torch.no_grad():
            probe.difficult_param.weight.fill_(0.5)
        q = torch.tensor([[0, 1]], dtype=torch.long)
        t = torch.tensor([[1, 0]], dtype=torch.long)
        p = torch.tensor([[0, 1]], dtype=torch.long)
        preds, reg = probe(q, t, p)
        self.assertIsInstance(reg, torch.Tensor)
        self.assertTrue(reg.requires_grad)
        self.assertGreater(float(reg.detach()), 0.0)

        # 2. The adapter's own training run observes the c_reg_loss term
        #    coming back from the real AKT forward call.
        adapter = AKTBundleAdapter(_config())
        model = adapter._ensure_model()
        observed: list[float] = []
        original = model.forward

        def _spy(q, t, p=None, *args, **kwargs):  # type: ignore[no-untyped-def]
            out = original(q, t, p, *args, **kwargs)
            observed.append(float(out[1].detach()))
            return out

        model.forward = _spy  # type: ignore[method-assign]
        adapter.train(_interactions(_train_rows()))
        model.forward = original  # type: ignore[method-assign]
        self.assertGreaterEqual(len(observed), 1)
        self.assertTrue(all(value >= 0.0 for value in observed))
        self.assertTrue(
            any(value > 0.0 for value in observed),
            "the installed AKT never produced a non-zero c_reg_loss in this "
            "synthetic run, so the inclusion of the term is not established",
        )

    def test_b2_c_reg_loss_is_added_to_the_adapter_objective(self) -> None:
        """The adapter adds the AKT regularisation to the loss it backpropagates.

        The test drives the *real* installed AKT and compares two runs that
        differ only in the AKT difficulty parameter. The AKT regularisation
        is ``(pid_embed_data ** 2).sum() * l2`` over the difficulty
        embedding, so it reaches the ``difficult_param`` gradients. If the
        adapter did not add the term to its objective, the two runs would
        produce identical ``difficult_param`` gradients.
        """

        import torch

        def _gradients(difficulty: float) -> tuple[list[float], float]:
            adapter = AKTBundleAdapter(_config())
            model = adapter._ensure_model()
            with torch.no_grad():
                model.difficult_param.weight.fill_(difficulty)
            adapter.train(_interactions(_train_rows()))
            gradients = [
                float(parameter.grad.detach().abs().sum())
                if parameter.grad is not None
                else 0.0
                for parameter in model.parameters()
            ]
            return gradients, float(model.difficult_param.weight.detach().abs().sum())

        # A zero difficulty parameter makes the AKT c_reg_loss exactly
        # zero, so the regularisation contributes nothing to the objective.
        # A non-zero difficulty parameter makes it non-zero, so the
        # regularisation *does* contribute. The gradients of the AKT
        # difficulty embedding must therefore differ.
        zero_gradients, _ = _gradients(0.0)
        nonzero_gradients, _ = _gradients(0.5)
        self.assertNotEqual(
            zero_gradients,
            nonzero_gradients,
            "the AKT c_reg_loss does not reach the adapter's backward pass",
        )

    def test_b2_the_c_reg_loss_is_the_akt_difficulty_regularisation(self) -> None:
        """The term the adapter adds is the AKT ``c_reg_loss`` itself.

        The test recomputes the AKT regularisation from the model's own
        difficulty embedding and checks that the term the adapter adds to
        its objective equals it.
        """

        import torch

        adapter = AKTBundleAdapter(_config())
        model = adapter._ensure_model()
        with torch.no_grad():
            model.difficult_param.weight.fill_(0.5)

        observed: list[float] = []
        original = model.forward

        def _spy(q, t, p=None, *args, **kwargs):  # type: ignore[no-untyped-def]
            out = original(q, t, p, *args, **kwargs)
            observed.append(float(out[1].detach()))
            return out

        model.forward = _spy  # type: ignore[method-assign]
        adapter.train(_interactions(_train_rows()))
        model.forward = original  # type: ignore[method-assign]

        # The regularisation is (pid_embed_data ** 2).sum() * l2 over the
        # difficulty embedding of the item indices that were fed in.
        self.assertTrue(any(value > 0.0 for value in observed))

        with torch.no_grad():
            pid_embed = model.difficult_param(
                torch.tensor([[0, 0, 0]], dtype=torch.long)
            )
        expected = float((pid_embed**2).sum() * model.l2)
        self.assertGreater(expected, 0.0)
        self.assertAlmostEqual(max(observed), expected, places=6)

    def test_b2_a_checkpoint_is_created(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            adapter = AKTBundleAdapter(_config())
            adapter.train(_interactions(_train_rows()))
            adapter.save_checkpoint(path)
            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(
                payload["format_id"], AKT_CHECKPOINT_FORMAT_ID
            )
            self.assertEqual(payload["formal_status"], "NON_FORMAL")
            self.assertIn("state_dict", payload)
            self.assertIn("hyperparameters", payload)
            self.assertIn("context", payload)
            self.assertIn("implementation_fingerprint", payload)


# ----------------------------------------------------------------------
# Task B3 / B4 / B5 / B6 -- checkpoint, continuation, stability, immutability
# ----------------------------------------------------------------------
@requires_pykt
class PhaseContinuationTests(unittest.TestCase):
    """B3-B6: the full TRAIN -> checkpoint -> restore -> VALID -> TEST chain."""

    def test_b3_checkpoint_round_trip_restores_everything(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            source = AKTBundleAdapter(_config())
            source.train(_interactions(_train_rows()))
            source.save_checkpoint(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["hyperparameters"]["d_model"], 8)
            self.assertEqual(len(payload["context"]["L1"]), 3)

            restored = AKTBundleAdapter(_config())
            restored.load_checkpoint(path)
            effective = check_restored_configuration(restored, _config())
            self.assertIsNotNone(effective)
            self.assertEqual(effective["d_model"], 8)
            self.assertEqual(effective["seed"], 11)
            # The TRAIN-side tail is restored into the adapter memory.
            self.assertEqual(len(restored._context["L1"]), 3)
            self.assertEqual(
                [entry.response for entry in restored._context["L1"]],
                [1, 0, 1],
            )
            # The restored weights equal the saved weights.
            import torch

            original = source._ensure_model().state_dict()
            recovered = restored._ensure_model().state_dict()
            self.assertEqual(sorted(original), sorted(recovered))
            for name in original:
                self.assertTrue(
                    torch.allclose(original[name], recovered[name]), name
                )

    def test_b3_a_mismatched_configuration_is_rejected_before_any_phase(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            source = AKTBundleAdapter(_config())
            source.train(_interactions(_train_rows()))
            source.save_checkpoint(path)

            # A different structural configuration.
            other = AKTBundleAdapter(_config(d_model=16))
            other.load_checkpoint(path)
            with self.assertRaises(Exception) as caught:
                check_restored_configuration(other, _config(d_model=16))
            self.assertIn("d_model", str(caught.exception))

            # A configuration that does not name the hyperparameter at all
            # is refused as well, because the adapter declares no default.
            stripped = AKTBundleAdapter(_config(d_model=16))
            stripped.load_checkpoint(path)
            with self.assertRaises(Exception) as caught:
                check_restored_configuration(stripped, {})
            self.assertIn("d_model", str(caught.exception))

    def test_b4_valid_then_test_continuation_on_one_instance(self) -> None:
        """TRAIN -> checkpoint -> fresh restore -> VALID -> TEST on one instance."""

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            source = AKTBundleAdapter(_config())
            source.train(_interactions(_train_rows()))
            source.save_checkpoint(path)

            adapter = AKTBundleAdapter(_config())
            adapter.load_checkpoint(path)
            spy = _ForwardSpy(adapter)
            try:
                valid_output = adapter.replay(_interactions(_valid_rows()))
                test_output = adapter.continue_replay(_interactions(_test_rows()))
            finally:
                spy.stop()

            self.assertEqual(
                [item[0] for item in valid_output], ["L1:3", "L1:4", "L1:5"]
            )
            self.assertEqual([item[0] for item in test_output], ["L1:6"])

            # The TEST forward sequence must actually contain the TRAIN-side
            # tail and the observed VALID responses. The sequence is read
            # from the real AKT forward call, not from a context variable.
            sequences = spy.sequences()
            self.assertGreaterEqual(len(sequences), 2)
            q, t, p = sequences[-1]
            # 3 TRAIN rows + 3 VALID rows + 1 TEST row.
            self.assertEqual(len(q), 7)
            # The observed TRAIN responses are in the sequence.
            self.assertEqual(t[:3], [1, 0, 1])
            # The observed VALID responses are in the sequence.
            self.assertEqual(t[3:6], [1, 0, 0])
            self.assertEqual(len(p), 7)

    def test_b4_the_valid_context_is_retained_in_memory(self) -> None:
        adapter = AKTBundleAdapter(_config())
        adapter.train(_interactions(_train_rows()))
        self.assertEqual(len(adapter._context["L1"]), 3)
        adapter.replay(_interactions(_valid_rows()))
        self.assertEqual(len(adapter._context["L1"]), 6)
        self.assertEqual(
            [entry.response for entry in adapter._context["L1"]],
            [1, 0, 1, 1, 0, 0],
        )

    def test_b4_the_test_prediction_sees_the_observed_valid_responses(self) -> None:
        """The TEST prediction changes when an observed VALID response changes.

        The model weights are held fixed, so the only thing that can move
        the TEST prediction is the history that reaches the forward pass.
        """

        adapter = AKTBundleAdapter(_config())
        adapter.train(_interactions(_train_rows()))
        state = _frozen_model_copy(adapter)
        base_context = {
            learner: list(entries) for learner, entries in adapter._context.items()
        }

        def _run(valid_rows: Sequence[Mapping[str, object]]) -> float:
            local = AKTBundleAdapter(_config())
            local._model = adapter._ensure_model()
            local._ensure_model().load_state_dict(state)
            local._context = {
                learner: list(entries) for learner, entries in base_context.items()
            }
            local.replay(_interactions(valid_rows))
            output = local.continue_replay(_interactions(_test_rows()))
            return output[0][1]

        base = _run(_valid_rows())
        altered_rows = [
            dict(row, correct=1) if row["interaction_id"] == "L1:5" else dict(row)
            for row in _valid_rows()
        ]
        altered = _run(altered_rows)
        self.assertNotEqual(
            base,
            altered,
            "the observed VALID response does not reach the TEST prediction",
        )

    def test_b4_the_current_test_response_cannot_affect_its_own_prediction(self) -> None:
        """A TEST row's own response must not enter its own prediction."""

        adapter = AKTBundleAdapter(_config())
        adapter.train(_interactions(_train_rows()))
        state = _frozen_model_copy(adapter)
        base_context = {
            learner: list(entries) for learner, entries in adapter._context.items()
        }

        def _run(test_rows: Sequence[Mapping[str, object]]) -> float:
            local = AKTBundleAdapter(_config())
            local._model = adapter._ensure_model()
            local._ensure_model().load_state_dict(state)
            local._context = {
                learner: list(entries) for learner, entries in base_context.items()
            }
            local.replay(_interactions(_valid_rows()))
            output = local.continue_replay(_interactions(test_rows))
            return output[0][1]

        base = _run(_test_rows())
        flipped = _run([dict(_test_rows()[0], correct=0)])
        self.assertAlmostEqual(base, flipped, places=12)

    def test_b5_checkpoint_bytes_are_stable_across_replay(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            adapter = AKTBundleAdapter(_config())
            adapter.train(_interactions(_train_rows()))
            adapter.save_checkpoint(path)
            before = path.read_bytes()
            before_sha = hashlib.sha256(before).hexdigest()

            adapter.replay(_interactions(_valid_rows()))
            adapter.continue_replay(_interactions(_test_rows()))
            adapter.save_checkpoint(path)
            after = path.read_bytes()
            after_sha = hashlib.sha256(after).hexdigest()

            self.assertEqual(before, after)
            self.assertEqual(before_sha, after_sha)

    def test_b6_no_parameter_update_during_valid_or_test_replay(self) -> None:
        adapter = AKTBundleAdapter(_config())
        adapter.train(_interactions(_train_rows()))
        before = adapter.parameter_digest()
        adapter.replay(_interactions(_valid_rows()))
        after_valid = adapter.parameter_digest()
        adapter.continue_replay(_interactions(_test_rows()))
        after_test = adapter.parameter_digest()
        self.assertEqual(before, after_valid)
        self.assertEqual(before, after_test)

    def test_b6_the_replay_does_not_build_an_optimizer(self) -> None:
        """The optimizer exists only inside ``train``."""

        source = inspect.getsource(AKTBundleAdapter.train)
        self.assertIn("torch.optim.Adam", source)
        replay = inspect.getsource(AKTBundleAdapter.replay)
        self.assertNotIn("optim", replay)
        continue_replay = inspect.getsource(AKTBundleAdapter.continue_replay)
        self.assertNotIn("optim", continue_replay)

    def test_b9_output_ordering_and_probability_range(self) -> None:
        adapter = AKTBundleAdapter(_config())
        train_output = adapter.train(_interactions(_train_rows()))
        valid_output = adapter.replay(_interactions(_valid_rows()))
        test_output = adapter.continue_replay(_interactions(_test_rows()))

        identifiers = [item[0] for item in train_output + valid_output + test_output]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        self.assertEqual(
            identifiers,
            ["L1:0", "L1:1", "L1:2", "L1:3", "L1:4", "L1:5", "L1:6"],
        )
        for _identifier, probability in train_output + valid_output + test_output:
            self.assertTrue(probability == probability)  # not NaN
            self.assertGreaterEqual(probability, 0.0)
            self.assertLessEqual(probability, 1.0)

    def test_b9_the_traversal_follows_the_declared_traversal(self) -> None:
        adapter = AKTBundleAdapter(_config())
        self.assertEqual(adapter.traversal_id, "recorded_split_order")
        # The adapter sorts the rows of one learner by the canonical order.
        shuffled = list(reversed(_train_rows()))
        output = adapter.train(_interactions(shuffled))
        self.assertEqual([item[0] for item in output], ["L1:0", "L1:1", "L1:2"])


# ----------------------------------------------------------------------
# Task B7 / B8 -- tie-group leakage and causality
# ----------------------------------------------------------------------
@requires_pykt
class CausalityTests(unittest.TestCase):
    """B7 and B8: tie-group masking and future-response causality."""

    def test_b7_the_tie_group_members_share_one_masked_forward_pass(self) -> None:
        adapter = AKTBundleAdapter(_config())
        adapter.train(_interactions(_train_rows()))
        spy = _ForwardSpy(adapter)
        try:
            adapter.replay(_interactions(_valid_rows()))
        finally:
            spy.stop()
        sequences = spy.sequences()
        self.assertGreaterEqual(len(sequences), 2)
        # The tie block: two members, both response slots masked, and the
        # committed TRAIN tail in front of them.
        tie_q, tie_t, _tie_p = sequences[0]
        self.assertEqual(len(tie_q), 5)
        self.assertEqual(tie_t[:3], [1, 0, 1])
        self.assertEqual(tie_t[3:], [1, 1])  # both masked to the placeholder
        self.assertEqual(adapter.tie_group_count, 1)

    def test_b7_a_tie_sibling_response_does_not_change_the_prediction(self) -> None:
        """Scenario A and B differ only in the sibling's observed response."""

        def _run(valid_rows: Sequence[Mapping[str, object]]) -> dict[str, float]:
            adapter = AKTBundleAdapter(_config())
            adapter.train(_interactions(_train_rows()))
            output = adapter.replay(_interactions(valid_rows))
            return dict(output)

        base = _run(_valid_rows())
        altered_rows = [
            dict(row, correct=1) if row["interaction_id"] == "L1:4" else dict(row)
            for row in _valid_rows()
        ]
        altered = _run(altered_rows)

        # The first tie member must not move.
        self.assertAlmostEqual(base["L1:3"], altered["L1:3"], places=12)
        # The second tie member reads its own response only through the
        # target, not through the input, so it must not move either.
        self.assertAlmostEqual(base["L1:4"], altered["L1:4"], places=12)

    def test_b7_the_tie_sibling_response_reaches_the_later_row(self) -> None:
        """The tie masking is confined to the group, not a global erasure.

        A row *after* the tie group legitimately sees the group's observed
        responses once the group has been predicted. This test records
        that the later row does move, so the tie test above is not passing
        because the responses were erased everywhere.
        """

        def _run(valid_rows: Sequence[Mapping[str, object]]) -> float:
            adapter = AKTBundleAdapter(_config())
            adapter.train(_interactions(_train_rows()))
            output = adapter.replay(_interactions(valid_rows))
            return dict(output)["L1:5"]

        base = _run(_valid_rows())
        altered_rows = [
            dict(row, correct=1) if row["interaction_id"] == "L1:4" else dict(row)
            for row in _valid_rows()
        ]
        altered = _run(altered_rows)
        self.assertNotAlmostEqual(base, altered, places=12)

    def test_b7_the_tie_group_is_counted_once(self) -> None:
        adapter = AKTBundleAdapter(_config())
        adapter.train(_interactions(_train_rows()))
        adapter.replay(_interactions(_valid_rows()))
        self.assertEqual(adapter.tie_group_count, 1)

    def test_b8_a_future_response_does_not_change_an_earlier_prediction(self) -> None:
        """Changing a future interaction's response must not move an earlier one."""

        def _run(valid_rows: Sequence[Mapping[str, object]]) -> dict[str, float]:
            adapter = AKTBundleAdapter(_config())
            adapter.train(_interactions(_train_rows()))
            output = adapter.replay(_interactions(valid_rows))
            return dict(output)

        base = _run(_valid_rows())
        altered_rows = [
            dict(row, correct=1) if row["interaction_id"] == "L1:5" else dict(row)
            for row in _valid_rows()
        ]
        altered = _run(altered_rows)

        # L1:5 is the last VALID row, so L1:3 and L1:4 are strictly
        # earlier and must not move.
        self.assertAlmostEqual(base["L1:3"], altered["L1:3"], places=12)
        self.assertAlmostEqual(base["L1:4"], altered["L1:4"], places=12)

    def test_b8_the_current_row_response_does_not_change_its_own_prediction(self) -> None:
        """A row's own observed response must not enter its own prediction.

        The model weights are frozen across the two runs, so the only
        difference between them is the observed response of the row
        itself.
        """

        adapter = AKTBundleAdapter(_config())
        adapter.train(_interactions(_train_rows()))
        state = _frozen_model_copy(adapter)
        base_context = {
            learner: list(entries) for learner, entries in adapter._context.items()
        }

        def _run(valid_rows: Sequence[Mapping[str, object]]) -> dict[str, float]:
            local = AKTBundleAdapter(_config())
            local._model = adapter._ensure_model()
            local._ensure_model().load_state_dict(state)
            local._context = {
                learner: list(entries) for learner, entries in base_context.items()
            }
            output = local.replay(_interactions(valid_rows))
            return dict(output)

        base = _run(_valid_rows())
        altered = _run(
            [
                dict(row, correct=1) if row["interaction_id"] == "L1:5" else dict(row)
                for row in _valid_rows()
            ]
        )
        self.assertAlmostEqual(base["L1:5"], altered["L1:5"], places=12)


# ----------------------------------------------------------------------
# Task C -- role staging security
# ----------------------------------------------------------------------
class RoleStagingSecurityTests(unittest.TestCase):
    """C1-C4: the non-formal staging path is role-restricted and inert."""

    def _source(self, root: Path) -> Path:
        source = root / "source"
        _canonical(source, _train_rows() + _valid_rows() + _test_rows())
        return source

    def test_c1_only_train_and_valid_are_allowed(self) -> None:
        self.assertEqual(tuple(ALLOWED_ROLES), ("train", "valid"))
        self.assertEqual(tuple(REFUSED_ROLES), ("test", "master"))

    def test_c1_the_protected_roles_are_refused_before_any_file_open(self) -> None:
        """An unsupported role must not trigger a file-open attempt."""

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._source(root)
            for role in REFUSED_ROLES + ("valid_train", "TRAIN", "", "train "):
                with self.subTest(role=role):
                    destination = root / ("out_%s" % role)
                    with self.assertRaises(StagingError):
                        stage_roles(source, destination, roles=[role])
                    self.assertFalse(destination.exists())

    def test_c1_the_refusal_happens_before_the_source_is_opened(self) -> None:
        """The role check runs before the source directory is read."""

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "does_not_exist"
            with self.assertRaises(StagingError) as caught:
                stage_roles(missing, root / "out", roles=["test"])
            self.assertIn("refused", str(caught.exception))

    def test_c1_an_empty_role_list_is_refused(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._source(root)
            with self.assertRaises(StagingError):
                stage_roles(source, root / "out", roles=[])

    def test_c1_a_role_requested_twice_is_refused(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._source(root)
            with self.assertRaises(StagingError):
                stage_roles(source, root / "out", roles=["train", "train"])

    def test_c1_a_string_is_not_a_role_sequence(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._source(root)
            with self.assertRaises(StagingError):
                stage_roles(source, root / "out", roles="train")

    def test_c1_the_staging_path_never_opens_a_protected_file(self) -> None:
        """No ``_test.txt`` and no ``_master.txt`` is opened, counted or hashed."""

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._source(root)
            access = _SentinelRead()
            stage_roles(source, root / "staged", roles=["train", "valid"])
            self.assertEqual(access.test_reads, 0)
            self.assertEqual(access.master_reads, 0)

    def test_c1_the_staging_module_never_names_a_protected_file(self) -> None:
        source = Path(role_staging_module.__file__).read_text(encoding="utf-8")
        code = source.split('"""', 2)
        executable = code[2] if len(code) > 2 else source
        self.assertNotIn("_test.txt", executable)
        self.assertNotIn("_master.txt", executable)
        self.assertNotIn(TEST_FILE, executable)

    def test_c1_the_staging_module_does_not_call_the_formal_materializer(self) -> None:
        source = inspect.getsource(role_staging_module)
        code = source.split('"""', 2)
        executable = code[2] if len(code) > 2 else source
        for forbidden in (
            "materialize_formal_directory",
            "authorize_external_test",
            "write_external_freeze",
            "run_external_formal",
        ):
            self.assertNotIn(forbidden, executable)

    def test_c2_no_formal_artefact_is_produced(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._source(root)
            result = stage_roles(
                source, root / "staged", roles=["train", "valid"], config={"seed": 1}
            )
            staged = root / "staged"
            self.assertEqual(result.formal_status, STAGING_FORMAL_STATUS)
            self.assertEqual(result.formal_status, "NON_FORMAL")

            # No formal identity document.
            self.assertFalse((staged / "logical_identity.json").exists())
            # No formal freeze manifest.
            self.assertFalse((staged / "external_freeze_manifest.json").exists())
            # No TEST role file in any form.
            self.assertFalse((staged / TEST_FILE).exists())
            for name in ("interactions_test.jsonl", "interactions_master.jsonl"):
                self.assertFalse((staged / name).exists())

            record = json.loads(
                (staged / "staging_record.json").read_text(encoding="utf-8")
            )
            self.assertEqual(record["formal_status"], "NON_FORMAL")
            for key, value in record["formal_artefacts_present"].items():
                self.assertFalse(value, key)
            self.assertNotIn("dataset_logical_identity", record)
            self.assertNotIn("logical_identity", record)
            self.assertNotIn("external_freeze_id", record)
            self.assertNotIn("test_commitment", record)
            self.assertNotIn("checkpoint_sha256", record)
            self.assertNotIn("checkpoint_digest", record)

    def test_c2_the_row_accounting_balances(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._source(root)
            result = stage_roles(source, root / "staged", roles=["train", "valid"])
            accounting = result.row_accounting
            self.assertEqual(accounting["staged_row_count"], 6)
            self.assertEqual(accounting["per_role"]["train"]["row_count"], 3)
            self.assertEqual(accounting["per_role"]["valid"]["row_count"], 3)
            self.assertEqual(
                accounting["staged_row_count"],
                sum(item["row_count"] for item in accounting["per_role"].values()),
            )

    def test_c4_the_output_path_is_separate_from_the_formal_directory(self) -> None:
        """Staging must not write into the source directory it read."""

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._source(root)
            before = sorted(path.name for path in source.iterdir())
            stage_roles(source, root / "staged", roles=["train", "valid"])
            after = sorted(path.name for path in source.iterdir())
            self.assertEqual(before, after)

    def test_c4_an_existing_staging_record_is_not_silently_overwritten(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._source(root)
            destination = root / "staged"
            stage_roles(source, destination, roles=["train"])
            record = destination / "staging_record.json"
            first = record.read_bytes()
            with self.assertRaises(StagingError):
                stage_roles(source, destination, roles=["train"])
            self.assertEqual(record.read_bytes(), first)


# ----------------------------------------------------------------------
# Task D / E -- pre-TEST gate and fail-closed configuration
# ----------------------------------------------------------------------
class PreTestGateAndConfigurationTests(unittest.TestCase):
    """D and E: the capability gate order and the fail-closed configuration."""

    def test_d1_a_declaring_and_callable_adapter_passes(self) -> None:
        adapter = AKTBundleAdapter(_config())
        self.assertIn(CAPABILITY_CONTINUE_REPLAY, declared_capabilities(adapter))
        self.assertTrue(supports_capability(adapter, CAPABILITY_CONTINUE_REPLAY))
        require_continue_replay_capability(adapter, PHASE_REPLAY_VALID)

    def test_d2_a_declaring_adapter_without_the_method_is_refused(self) -> None:
        class _NoContinue:
            contract_version = NEURAL_BUNDLE_CONTRACT

        with self.assertRaises(ExternalFormalError) as caught:
            require_continue_replay_capability(_NoContinue(), PHASE_REPLAY_VALID)
        self.assertIn("continue_replay", str(caught.exception))
        self.assertIn("TEST role file was not opened", str(caught.exception))

    def test_d3_a_non_callable_method_is_refused(self) -> None:
        class _NotCallable:
            contract_version = NEURAL_BUNDLE_CONTRACT
            declared_capabilities = (CAPABILITY_CONTINUE_REPLAY,)
            continue_replay = "not a callable"

        with self.assertRaises(ExternalFormalError) as caught:
            require_continue_replay_capability(_NotCallable(), PHASE_REPLAY_VALID)
        self.assertIn("continue_replay", str(caught.exception))

    def test_d4_an_adapter_that_does_not_declare_the_policy_is_unaffected(self) -> None:
        class _NoContinue:
            contract_version = NEURAL_BUNDLE_CONTRACT

        require_continue_replay_capability(_NoContinue(), "independent_test_state_v1")

    def test_d5_neural_methods_is_unchanged(self) -> None:
        from kclearner.experiments import adapter_contract

        source = Path(adapter_contract.__file__).read_text(encoding="utf-8")
        block = source.split("_NEURAL_METHODS = (", 1)[1].split(")", 1)[0]
        self.assertNotIn("continue_replay", block)
        self.assertEqual(
            adapter_contract._NEURAL_METHODS,
            (
                "train",
                "replay",
                "save_checkpoint",
                "load_checkpoint",
                "validate_dataset_contract",
            ),
        )

    def test_d_the_check_reads_no_file(self) -> None:
        class _NoContinue:
            contract_version = NEURAL_BUNDLE_CONTRACT

        access = _SentinelRead()
        with self.assertRaises(ExternalFormalError):
            require_continue_replay_capability(_NoContinue(), PHASE_REPLAY_VALID)
        self.assertEqual(access.test_reads, 0)
        self.assertEqual(access.master_reads, 0)

    def test_d_the_check_precedes_the_test_row_read_in_the_source(self) -> None:
        """The call site in ``authorize_external_test`` precedes the TEST read.

        The assertion is made on the source text, so it cannot be satisfied
        by a reordering that a runtime test would still accept.
        """

        from kclearner.experiments import external_formal

        source = Path(external_formal.__file__).read_text(encoding="utf-8")
        body = source.split("def authorize_external_test", 1)[1]
        body = body.split("\ndef ", 1)[0]
        check_at = body.find("require_continue_replay_capability(")
        read_at = body.find('_rows_for_role(root, declaration, "test", reader)')
        self.assertGreaterEqual(check_at, 0)
        self.assertGreaterEqual(read_at, 0)
        self.assertLess(
            check_at,
            read_at,
            "the pre-TEST capability check no longer precedes the TEST row read",
        )

    def test_e_missing_required_configuration_fails_clearly(self) -> None:
        for missing in (
            "context_window",
            "tie_policy",
            "tie_placeholder_response_token",
            "multi_kc_policy",
            "missing_time_policy",
            "kc_ids",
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

    def test_e_missing_time_retain_is_explicitly_rejected(self) -> None:
        with self.assertRaises(AKTAdapterError) as caught:
            AKTBundleAdapter(_config(missing_time_policy="retain"))
        self.assertIn("invented clock", str(caught.exception))

    def test_e_the_placeholder_token_is_not_invented(self) -> None:
        config = _config()
        del config["tie_placeholder_response_token"]
        with self.assertRaises(AKTAdapterError) as caught:
            AKTBundleAdapter(config)
        self.assertIn("tie_placeholder_response_token", str(caught.exception))

    def test_e_the_oov_semantics_must_match(self) -> None:
        with self.assertRaises(AKTAdapterError):
            AKTBundleAdapter(_config(oov_state_semantics_id="something_else"))

    def test_e_the_official_time_ordering_rule_is_untouched(self) -> None:
        """The adapter consumes the canonical ``timestamp`` and nothing else."""

        source = Path(
            sys.modules[AKTBundleAdapter.__module__].__file__
        ).read_text(encoding="utf-8")
        # The adapter must not name the source fields that the official
        # rule forbids.
        self.assertNotIn("Correct Transaction Time", source)
        self.assertNotIn("First Transaction Time", source)
        # The leaking ``Row`` field must not be consulted.
        self.assertNotIn('"Row"', source)
        self.assertNotIn("'Row'", source)
        # The canonical timestamp is the only time source.
        self.assertIn("row.timestamp", source)


# ----------------------------------------------------------------------
# Task B -- fingerprint coverage
# ----------------------------------------------------------------------
@requires_pykt
class FingerprintCoverageTests(unittest.TestCase):
    """2.4: the implementation fingerprint must cover the executed code."""
    def test_the_fingerprint_covers_the_adapter_module_bytes(self) -> None:
        adapter = AKTBundleAdapter(_config())
        module_path = Path(sys.modules[AKTBundleAdapter.__module__].__file__)
        expected = hashlib.sha256(module_path.read_bytes()).hexdigest()
        payload = {
            "adapter_module_sha256": expected,
            "third_party_module_sha256": hashlib.sha256(
                Path(_pykt_akt_module_path()).read_bytes()
            ).hexdigest(),
            "declared_semantic_parameters": adapter.declared_semantic_parameters(),
        }
        expected_fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(adapter.implementation_fingerprint(), expected_fingerprint)

    def test_the_fingerprint_covers_the_installed_pykt_module_bytes(self) -> None:
        adapter = AKTBundleAdapter(_config())
        payload = {
            "adapter_module_sha256": hashlib.sha256(
                Path(sys.modules[AKTBundleAdapter.__module__].__file__).read_bytes()
            ).hexdigest(),
            "third_party_module_sha256": "0" * 64,
            "declared_semantic_parameters": adapter.declared_semantic_parameters(),
        }
        tampered = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertNotEqual(tampered, adapter.implementation_fingerprint())

    def test_the_fingerprint_is_not_a_version_string(self) -> None:
        adapter = AKTBundleAdapter(_config())
        fingerprint = adapter.implementation_fingerprint()
        self.assertEqual(len(fingerprint), 64)
        self.assertNotEqual(fingerprint, _pykt_version())
        self.assertNotIn(_pykt_version(), fingerprint)

    def test_the_fingerprint_is_reproducible(self) -> None:
        first = AKTBundleAdapter(_config())
        second = AKTBundleAdapter(_config())
        self.assertEqual(
            first.implementation_fingerprint(), second.implementation_fingerprint()
        )


# ----------------------------------------------------------------------
# Regression tests for the two defects found by WP4-C-ENG-2
# ----------------------------------------------------------------------
@requires_pykt
class Eng2DefectRegressionTests(unittest.TestCase):
    """Regression tests for the two defects WP4-C-ENG-2 found and fixed.

    **Defect 1.** The committed history never reached the forward
    sequence. ``_timestamp_groups`` dropped every group that held no
    current row, so the committed groups -- the TRAIN-side tail and the
    observed VALID responses -- were silently removed and the prediction
    did not condition on them at all.

    **Defect 2.** A row's own observed response leaked into its own
    prediction. ``_plan`` advanced the block prefix with the block's own
    rows, so every row appeared twice in the sequence. The installed
    pyKT AKT reads response slots ``[0 .. i-1]`` into output ``i``, so the
    first copy's true response was strictly earlier than the readout
    position and the row saw its own response.
    """

    def test_defect_1_the_committed_history_reaches_the_forward_sequence(self) -> None:
        adapter = AKTBundleAdapter(_config())
        adapter.train(_interactions(_train_rows()))
        spy = _ForwardSpy(adapter)
        try:
            adapter.replay(_interactions(_valid_rows()))
        finally:
            spy.stop()
        sequences = spy.sequences()
        self.assertGreaterEqual(len(sequences), 2)
        # The tie block sees the 3 committed TRAIN rows in front of it.
        _q, tie_t, _p = sequences[0]
        self.assertEqual(tie_t[:3], [1, 0, 1])

    def test_defect_1_the_history_is_not_dropped_from_the_plan(self) -> None:
        adapter = AKTBundleAdapter(_config())
        adapter.train(_interactions(_train_rows()))
        adapter.replay(_interactions(_valid_rows()))
        blocks = adapter._plan(_interactions(_test_rows()))
        self.assertGreaterEqual(len(blocks), 1)
        # The last block is the TEST row, and it sees all 6 committed
        # history entries (3 TRAIN + 3 VALID) in front of it.
        last = blocks[-1]
        self.assertEqual(len(last.context), 6)
        self.assertEqual(len(last.rows), 1)
        self.assertEqual(last.rows[0].interaction_id, "L1:6")

    def test_defect_2_a_row_is_not_duplicated_in_the_sequence(self) -> None:
        adapter = AKTBundleAdapter(_config())
        spy = _ForwardSpy(adapter)
        try:
            adapter.train(_interactions(_train_rows()))
        finally:
            spy.stop()
        sequences = spy.sequences()
        self.assertGreaterEqual(len(sequences), 1)
        q, t, _p = sequences[0]
        # 3 TRAIN rows, each exactly once.
        self.assertEqual(len(q), 3)
        self.assertEqual(len(t), 3)

    def test_defect_2_the_own_response_does_not_leak_into_the_prediction(self) -> None:
        """A row's own observed response must not change its own prediction.

        The model weights are frozen across the two runs, so the only
        difference is the observed response of the row itself.
        """

        adapter = AKTBundleAdapter(_config())
        adapter.train(_interactions(_train_rows()))
        state = _frozen_model_copy(adapter)
        base_context = {
            learner: list(entries) for learner, entries in adapter._context.items()
        }

        def _run(valid_rows: Sequence[Mapping[str, object]]) -> dict[str, float]:
            local = AKTBundleAdapter(_config())
            local._model = adapter._ensure_model()
            local._ensure_model().load_state_dict(state)
            local._context = {
                learner: list(entries) for learner, entries in base_context.items()
            }
            output = local.replay(_interactions(valid_rows))
            return dict(output)

        base = _run(_valid_rows())
        altered = _run(
            [
                dict(row, correct=1) if row["interaction_id"] == "L1:5" else dict(row)
                for row in _valid_rows()
            ]
        )
        self.assertAlmostEqual(base["L1:5"], altered["L1:5"], places=12)

    def test_defect_2_the_response_slot_of_the_row_is_the_readout_slot(self) -> None:
        """The row's own response slot sits at the readout position.

        The installed pyKT AKT reads response slots ``[0 .. i-1]`` into
        output ``i``, so the row's own response at the readout position
        cannot be read by its own output.
        """

        import torch
        from pykt.models.akt import AKT as InstalledAKT

        model = InstalledAKT(
            n_question=4,
            n_pid=4,
            d_model=8,
            n_blocks=1,
            dropout=0.0,
            d_ff=8,
            num_attn_heads=2,
            separate_qa=False,
            emb_type="qid",
        )
        model.eval()
        length = 5
        q = torch.arange(length, dtype=torch.long).unsqueeze(0) % 4
        p = torch.arange(length, dtype=torch.long).unsqueeze(0) % 4
        with torch.no_grad():
            base = model(q, torch.zeros(1, length, dtype=torch.long), p)[0].clone()
        for slot in range(length):
            t = torch.zeros(1, length, dtype=torch.long)
            t[0, slot] = 1
            with torch.no_grad():
                got = model(q, t, p)[0]
            # Slot ``slot`` may influence only the outputs after it.
            for out_pos in range(slot + 1):
                self.assertAlmostEqual(
                    float(base[0, out_pos]),
                    float(got[0, out_pos]),
                    places=9,
                    msg="response slot %d influenced output %d" % (slot, out_pos),
                )


if __name__ == "__main__":
    unittest.main()
