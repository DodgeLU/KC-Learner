"""Real bundled IRT streaming adapter. No real student data.

The adapter wraps :class:`kclearner.models.irt.IRTModel`. These tests use
the WP2.2 synthetic generator and independent minimal rows. No TRAIN,
VALID, or TEST split of any real dataset is read.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from kclearner.data.canonical_dataset import load_canonical_dataset
from kclearner.data.schema import Interaction
from kclearner.examples.irt_streaming_adapter import (
    CHECKPOINT_FORMAT_ID,
    EXECUTION_SEMANTICS_ID,
    OOV_STATE_SEMANTICS_ID,
    TRAVERSAL_ID,
    IRTAdapterError,
    IRTStreamingAdapter,
)
from kclearner.examples.synthetic_dataset import (
    DEFAULT_SEED,
    generate_synthetic_canonical_dataset,
)
from kclearner.experiments.adapter_contract import (
    FINGERPRINT_KIND_DISTRIBUTION,
    FINGERPRINT_KIND_SUPPLIED,
    FINGERPRINT_SCOPE_COMPLETE,
    FINGERPRINT_SCOPE_DISTRIBUTION,
    PSYCHOMETRIC_STREAMING_CONTRACT,
    AdapterContractError,
    _accepted_fingerprint,
    adapter_provenance,
    freeze_eligible,
    load_adapter,
    require_psychometric_streaming_adapter,
)
from kclearner.models.irt import IRTModel
from kclearner.models.streaming import StreamingRow

ADAPTER_SPEC = "kclearner.examples.irt_streaming_adapter:IRTStreamingAdapter"


class _NoFingerprintAdapter:
    """An adapter without fingerprint coverage, for the fallback path."""

    fingerprint_coverage = None


def _row(
    interaction_id: str,
    learner_id: str,
    item_id: str,
    correct: int,
    order: int,
    bundle_id: str,
    *,
    kc_ids: tuple[int, ...] = (0,),
    timestamp: float | None = 0.0,
    metric_mask: bool = True,
    split: str | None = "split",
) -> Interaction:
    return Interaction(
        interaction_id=interaction_id,
        learner_id=learner_id,
        item_id=item_id,
        correct=correct,
        kc_ids=kc_ids,
        order=order,
        timestamp=timestamp,
        bundle_id=bundle_id,
        split=split,
        metric_mask=metric_mask,
    )


def _config(
    learners: list[str] | None = None,
    items: list[str] | None = None,
    kcs: list[str] | None = None,
    **extra: object,
) -> dict[str, object]:
    config: dict[str, object] = {
        "oov_state_semantics_id": OOV_STATE_SEMANTICS_ID,
        "learner_ids": learners if learners is not None else ["L1"],
        "item_ids": items if items is not None else ["Q1"],
        "kc_ids": kcs if kcs is not None else ["0"],
    }
    config.update(extra)
    return config


class AdapterConstructionTests(unittest.TestCase):
    """The adapter is built from a config and uses the real IRT model."""

    def test_adapter_is_constructed_from_a_config(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        self.assertIsInstance(adapter.model, IRTModel)

    def test_contract_strings_are_declared(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        self.assertEqual(adapter.contract_version, PSYCHOMETRIC_STREAMING_CONTRACT)
        self.assertEqual(adapter.implementation_id, "irt_streaming_bundled_v1")
        self.assertEqual(adapter.checkpoint_format_id, CHECKPOINT_FORMAT_ID)
        self.assertEqual(adapter.traversal_id, TRAVERSAL_ID)
        self.assertEqual(adapter.execution_semantics_id, EXECUTION_SEMANTICS_ID)
        self.assertEqual(adapter.oov_state_semantics_id, OOV_STATE_SEMANTICS_ID)

    def test_the_psychometric_contract_is_satisfied(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        require_psychometric_streaming_adapter(adapter)

    def test_load_adapter_accepts_the_adapter(self) -> None:
        adapter = load_adapter(ADAPTER_SPEC, _config())
        self.assertIsInstance(adapter, IRTStreamingAdapter)

    def test_missing_oov_state_semantics_is_rejected_by_the_loader(self) -> None:
        config = _config()
        del config["oov_state_semantics_id"]
        with self.assertRaises(AdapterContractError):
            load_adapter(ADAPTER_SPEC, config)

    def test_missing_vocabulary_is_rejected_with_a_clear_error(self) -> None:
        for key in ("learner_ids", "item_ids", "kc_ids"):
            with self.subTest(key=key):
                config = _config()
                del config[key]
                with self.assertRaises(IRTAdapterError) as caught:
                    IRTStreamingAdapter(config)
                self.assertIn(key, str(caught.exception))

    def test_an_unknown_oov_state_semantics_is_rejected(self) -> None:
        config = _config(oov_state_semantics_id="something_else_v1")
        with self.assertRaises(IRTAdapterError):
            IRTStreamingAdapter(config)

    def test_model_dimensions_follow_the_vocabulary(self) -> None:
        adapter = IRTStreamingAdapter(
            _config(learners=["L1", "L2", "L3"], items=["Q1", "Q2"], kcs=["0", "1", "2"])
        )
        self.assertEqual(adapter.model._core.n_students, 3)
        self.assertEqual(adapter.model._core.n_problems, 2)
        self.assertEqual(adapter.model._core.n_skills, 3)

    def test_default_hyperparameters_match_the_bundled_irt(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        reference = IRTModel(1, 1, 1)
        self.assertEqual(
            adapter.hyperparameters["theta_lr"], reference._core.theta_lr
        )
        self.assertEqual(adapter.hyperparameters["b_lr"], reference._core.b_lr)
        self.assertEqual(
            adapter.hyperparameters["theta_l2"], reference._core.theta_l2
        )
        self.assertEqual(adapter.hyperparameters["b_l2"], reference._core.b_l2)
        self.assertTrue(adapter.hyperparameters["learn_b"])
        self.assertTrue(adapter.hyperparameters["freeze_global_in_eval"])

    def test_an_explicit_hyperparameter_reaches_the_model(self) -> None:
        adapter = IRTStreamingAdapter(_config(theta_lr=0.5, learn_b=False))
        self.assertEqual(adapter.model._core.theta_lr, 0.5)
        self.assertFalse(adapter.model._core.learn_b)

    def test_irt_uses_no_residual(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        self.assertFalse(adapter.model._core.use_residual)
        self.assertEqual(adapter.model._core.eta_r, 0.0)


class VocabularyMappingTests(unittest.TestCase):
    """The dense index space follows the canonical vocabulary order."""

    def test_learner_and_item_indices_follow_the_configured_order(self) -> None:
        adapter = IRTStreamingAdapter(
            _config(learners=["L3", "L1", "L2"], items=["Q9", "Q2"])
        )
        self.assertEqual(
            adapter.learner_index, {"L3": 0, "L1": 1, "L2": 2}
        )
        self.assertEqual(adapter.item_index, {"Q9": 0, "Q2": 1})

    def test_knowledge_component_indices_follow_the_configured_order(self) -> None:
        adapter = IRTStreamingAdapter(_config(kcs=["2", "0", "5"]))
        self.assertEqual(adapter.kc_index, {2: 0, 0: 1, 5: 2})

    def test_knowledge_components_are_not_renumbered(self) -> None:
        # The dense index is the position in the vocabulary. The canonical
        # value itself is what a row carries.
        adapter = IRTStreamingAdapter(_config(kcs=["7", "3"]))
        self.assertEqual(adapter.kc_index[7], 0)
        self.assertEqual(adapter.kc_index[3], 1)
        self.assertNotIn(0, adapter.kc_index)

    def test_multi_knowledge_component_row_maps_to_every_tag(self) -> None:
        adapter = IRTStreamingAdapter(_config(kcs=["0", "1", "2"]))
        self.assertEqual(
            adapter._tag_indexes(_row("r", "L1", "Q1", 1, 0, "B", kc_ids=(0, 2))), (0, 2)
        )
        self.assertEqual(
            adapter._tag_indexes(_row("r", "L1", "Q1", 1, 0, "B", kc_ids=(1,))), (1,)
        )
        self.assertEqual(
            adapter._tag_indexes(_row("r", "L1", "Q1", 1, 0, "B", kc_ids=())), ()
        )

    def test_an_unknown_learner_is_rejected(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        row = _row("r", "UNKNOWN", "Q1", 1, 0, "B")
        with self.assertRaises(IRTAdapterError) as caught:
            adapter.execute_phase([row], phase="train")
        self.assertIn("UNKNOWN", str(caught.exception))

    def test_an_unknown_item_is_rejected(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        row = _row("r", "L1", "UNKNOWN", 1, 0, "B")
        with self.assertRaises(IRTAdapterError) as caught:
            adapter.execute_phase([row], phase="train")
        self.assertIn("UNKNOWN", str(caught.exception))

    def test_an_unknown_knowledge_component_is_rejected(self) -> None:
        adapter = IRTStreamingAdapter(_config(kcs=["0", "1"]))
        row = _row("r", "L1", "Q1", 1, 0, "B", kc_ids=(0, 9))
        with self.assertRaises(IRTAdapterError) as caught:
            adapter.execute_phase([row], phase="train")
        self.assertIn("9", str(caught.exception))

    def test_a_duplicate_vocabulary_entry_is_rejected(self) -> None:
        with self.assertRaises(IRTAdapterError):
            IRTStreamingAdapter(_config(learners=["L1", "L1"]))

    def test_a_non_canonical_knowledge_component_token_is_rejected(self) -> None:
        for token in ("01", "x", ""):
            with self.subTest(token=token):
                with self.assertRaises(IRTAdapterError):
                    IRTStreamingAdapter(_config(kcs=[token]))

    def test_the_dataset_vocabulary_must_match_the_configured_one(self) -> None:
        adapter = IRTStreamingAdapter(_config(learners=["L1", "L2"]))
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            dataset = load_canonical_dataset(root)
        with self.assertRaises(IRTAdapterError):
            adapter.validate_dataset_contract(dataset)


class DatasetContractTests(unittest.TestCase):
    """The adapter checks the dataset before any execution."""

    def test_a_matching_dataset_passes_the_contract_check(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            dataset = load_canonical_dataset(root)
        adapter = IRTStreamingAdapter(
            _config(
                learners=list(dataset.learner_ids),
                items=list(dataset.item_ids),
                kcs=list(dataset.kc_ids),
            )
        )
        adapter.validate_dataset_contract(dataset)

    def test_an_unsupported_oov_representation_is_rejected(self) -> None:
        class _View:
            oov_representation_semantics_id = "some_other_representation_v1"

        adapter = IRTStreamingAdapter(_config())
        with self.assertRaises(IRTAdapterError):
            adapter.validate_dataset_contract(_View())

    def test_the_dataset_representation_and_the_adapter_state_are_separate(self) -> None:
        # The dataset declares an OOV representation. The adapter declares
        # an OOV state policy. The adapter does not require them to be
        # equal, and it does not treat them as one field.
        adapter = IRTStreamingAdapter(_config())
        self.assertNotEqual(
            adapter.oov_state_semantics_id,
            "row_retained_in_canonical_sequence_v1",
        )


class BundleSemanticsTests(unittest.TestCase):
    """One bundle predicts from the pre-state and commits once."""

    def _repeated_correct_bundle(self) -> list[Interaction]:
        # Two bundles on one learner, one item, all correct responses.
        # The repeated response makes the mean gradient non-zero, so the
        # state change is deterministic and observable.
        return [
            _row("a", "L1", "Q1", 1, 0, "B1"),
            _row("b", "L1", "Q1", 1, 1, "B1"),
            _row("c", "L1", "Q1", 1, 2, "B2"),
            _row("d", "L1", "Q1", 1, 3, "B2"),
        ]

    def test_rows_in_one_bundle_share_the_pre_bundle_probability(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        output = adapter.execute_phase(self._repeated_correct_bundle(), phase="train")
        probabilities = [probability for _id, probability in output]
        self.assertEqual(probabilities[0], probabilities[1])
        self.assertEqual(probabilities[2], probabilities[3])
        self.assertNotEqual(probabilities[0], probabilities[2])

    def test_the_state_changes_after_the_bundle_is_committed(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        adapter.execute_phase(self._repeated_correct_bundle(), phase="train")
        self.assertNotEqual(adapter.model.theta[0], 0.0)
        self.assertNotEqual(adapter.model.b[0], 0.0)

    def test_the_next_bundle_uses_the_updated_state(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        output = adapter.execute_phase(self._repeated_correct_bundle(), phase="train")
        self.assertGreater(output[2][1], output[0][1])

    def test_two_bundles_of_one_learner_are_not_merged(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        rows = [
            _row("a", "L1", "Q1", 1, 0, "B1"),
            _row("b", "L1", "Q1", 1, 1, "B2"),
        ]
        output = adapter.execute_phase(rows, phase="train")
        self.assertNotEqual(output[0][1], output[1][1])

    def test_two_learners_with_the_same_bundle_id_are_not_merged(self) -> None:
        adapter = IRTStreamingAdapter(_config(learners=["L1", "L2"]))
        rows = [
            _row("a", "L1", "Q1", 1, 0, "SHARED"),
            _row("b", "L2", "Q1", 1, 0, "SHARED"),
        ]
        output = adapter.execute_phase(rows, phase="train")
        self.assertEqual(len(output), 2)
        # The two learners form two separate runs, so the second learner's
        # bundle is not folded into the first learner's bundle. The
        # learner-major traversal means L1 commits before L2 is predicted,
        # so L2 sees the updated item parameter.
        self.assertEqual(output[0][1], 0.5)
        self.assertGreater(output[1][1], output[0][1])

    def test_two_learners_with_the_same_bundle_id_keep_separate_state(self) -> None:
        adapter = IRTStreamingAdapter(_config(learners=["L1", "L2"]))
        rows = [
            _row("a", "L1", "Q1", 1, 0, "SHARED"),
            _row("b", "L2", "Q1", 1, 0, "SHARED"),
        ]
        adapter.execute_phase(rows, phase="train")
        # A merged bundle would have produced a single run and one learner
        # state. Two runs mean two learner-local theta values.
        self.assertNotEqual(adapter.model.theta[0], adapter.model.theta[1])

    def test_the_group_id_is_derived_from_the_learner_and_bundle_pair(self) -> None:
        adapter = IRTStreamingAdapter(_config(learners=["L1", "L2"]))
        rows = [
            _row("a", "L1", "Q1", 1, 0, "SHARED"),
            _row("b", "L2", "Q1", 1, 0, "SHARED"),
        ]
        adapter.execute_phase(rows, phase="train")
        # Two distinct (learner, bundle) pairs must have two distinct
        # group ids, otherwise the streamer would flush them as one run.
        self.assertEqual(len(set(adapter._group_ids.values())), 2)

    def test_the_adapter_matches_a_direct_irt_model_call(self) -> None:
        rows = self._repeated_correct_bundle()
        adapter = IRTStreamingAdapter(_config())
        output = adapter.execute_phase(rows, phase="train")

        reference = IRTModel(1, 1, 1)
        streaming = [
            StreamingRow(
                student_idx=0,
                problem_idx=0,
                group_id=0 if row.bundle_id == "B1" else 1,
                correct=row.correct,
                tag_idxs=(0,),
                interaction_id=row.interaction_id,
                timestamp_ms=int(row.timestamp or 0),
                group_last_timestamp_ms=int(row.timestamp or 0),
            )
            for row in rows
        ]
        result = reference.run_streaming(streaming, phase="train")
        expected = [trace.probability for trace in result.rows]
        self.assertEqual([p for _id, p in output], expected)
        self.assertEqual(adapter.model.theta[0], reference.theta[0])
        self.assertEqual(adapter.model.b[0], reference.b[0])


class RowOrderingTests(unittest.TestCase):
    """Traversal is learner-major and the output stays aligned."""

    def test_interleaved_learners_are_traversed_learner_major(self) -> None:
        adapter = IRTStreamingAdapter(_config(learners=["L1", "L2"]))
        rows = [
            _row("a1", "L1", "Q1", 1, 0, "B1"),
            _row("b1", "L2", "Q1", 1, 0, "B1"),
            _row("a2", "L1", "Q1", 1, 1, "B2"),
            _row("b2", "L2", "Q1", 1, 1, "B2"),
        ]
        output = adapter.execute_phase(rows, phase="train")
        # The output stays in the input order, because the generic runner
        # aligns the rows positionally.
        self.assertEqual(
            [interaction_id for interaction_id, _p in output],
            ["a1", "b1", "a2", "b2"],
        )
        # The internal traversal is learner-major, so the group ids are
        # assigned in learner-major order.
        self.assertEqual(
            sorted(adapter._group_ids),
            [("L1", "B1"), ("L1", "B2"), ("L2", "B1"), ("L2", "B2")],
        )
        self.assertEqual(
            [adapter._group_ids[key] for key in sorted(adapter._group_ids)],
            [0, 1, 2, 3],
        )

    def test_the_internal_traversal_is_learner_major(self) -> None:
        from kclearner.examples.irt_streaming_adapter import _traversal

        rows = [
            _row("b1", "L2", "Q1", 1, 0, "B1"),
            _row("a2", "L1", "Q1", 1, 1, "B2"),
            _row("a1", "L1", "Q1", 1, 0, "B1"),
            _row("b2", "L2", "Q1", 1, 1, "B2"),
        ]
        ordered = _traversal(rows)
        self.assertEqual(
            [row.interaction_id for _index, row in ordered],
            ["a1", "a2", "b1", "b2"],
        )

    def test_the_output_is_realigned_to_the_input_order(self) -> None:
        adapter = IRTStreamingAdapter(_config(learners=["L1", "L2"]))
        rows = [
            _row("b1", "L2", "Q1", 1, 0, "B1"),
            _row("a1", "L1", "Q1", 1, 0, "B1"),
        ]
        output = adapter.execute_phase(rows, phase="train")
        self.assertEqual(
            [interaction_id for interaction_id, _p in output],
            ["b1", "a1"],
        )

    def test_a_bundle_is_not_split_by_the_traversal(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        rows = [
            _row("a", "L1", "Q1", 1, 0, "B1"),
            _row("b", "L1", "Q1", 1, 1, "B1"),
        ]
        output = adapter.execute_phase(rows, phase="train")
        self.assertEqual(output[0][1], output[1][1])

    def test_the_learner_local_order_is_respected(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        rows = [
            _row("a", "L1", "Q1", 0, 5, "B2"),
            _row("b", "L1", "Q1", 1, 2, "B1"),
        ]
        output = adapter.execute_phase(rows, phase="train")
        # Row "b" has the lower learner-local order, so it is traversed
        # first and the output keeps the input positions.
        self.assertEqual(
            [interaction_id for interaction_id, _p in output], ["a", "b"]
        )

    def test_an_empty_phase_returns_no_rows(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        self.assertEqual(adapter.execute_phase([], phase="train"), ())

    def test_an_unknown_phase_is_rejected(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        with self.assertRaises(IRTAdapterError):
            adapter.execute_phase([], phase="test")


class PhaseMappingTests(unittest.TestCase):
    """TRAIN uses the train phase and VALID uses the eval phase."""

    def test_train_uses_the_train_phase(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        rows = [_row("a", "L1", "Q1", 1, 0, "B1")]
        adapter.execute_phase(rows, phase="train")
        self.assertNotEqual(adapter.model.b[0], 0.0)

    def test_valid_freezes_the_global_parameter_and_updates_the_learner(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        rows = [_row("a", "L1", "Q1", 1, 0, "B1")]
        adapter.execute_phase(rows, phase="valid")
        # The eval phase freezes b and still updates theta.
        self.assertEqual(adapter.model.b[0], 0.0)
        self.assertNotEqual(adapter.model.theta[0], 0.0)

    def test_valid_uses_the_same_probability_as_the_eval_phase(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        rows = [_row("a", "L1", "Q1", 1, 0, "B1")]
        output = adapter.execute_phase(rows, phase="valid")
        reference = IRTModel(1, 1, 1)
        result = reference.run_streaming(
            [
                StreamingRow(0, 0, 0, 1, (0,), "a", 0, 0),
            ],
            phase="eval",
        )
        self.assertEqual(output[0][1], result.rows[0].probability)


class MetricMaskTests(unittest.TestCase):
    """The adapter keeps every executable row."""

    def test_a_metric_ineligible_row_is_not_dropped(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        rows = [
            _row("a", "L1", "Q1", 1, 0, "B1"),
            _row("b", "L1", "Q1", 0, 1, "B2", metric_mask=False),
            _row("c", "L1", "Q1", 1, 2, "B3"),
        ]
        output = adapter.execute_phase(rows, phase="train")
        self.assertEqual(len(output), 3)
        self.assertEqual(
            [interaction_id for interaction_id, _p in output], ["a", "b", "c"]
        )

    def test_a_metric_ineligible_row_still_updates_the_state(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        rows = [
            _row("a", "L1", "Q1", 1, 0, "B1", metric_mask=False),
        ]
        adapter.execute_phase(rows, phase="train")
        self.assertNotEqual(adapter.model.theta[0], 0.0)
        self.assertNotEqual(adapter.model.b[0], 0.0)

    def test_a_masked_row_matches_the_unmasked_model_behavior(self) -> None:
        masked = IRTStreamingAdapter(_config())
        unmasked = IRTStreamingAdapter(_config())
        masked_rows = [
            _row("a", "L1", "Q1", 1, 0, "B1", metric_mask=False),
        ]
        unmasked_rows = [
            _row("a", "L1", "Q1", 1, 0, "B1", metric_mask=True),
        ]
        masked.execute_phase(masked_rows, phase="train")
        unmasked.execute_phase(unmasked_rows, phase="train")
        self.assertEqual(masked.model.theta[0], unmasked.model.theta[0])
        self.assertEqual(masked.model.b[0], unmasked.model.b[0])


class CheckpointTests(unittest.TestCase):
    """The checkpoint is the native IRT state file."""

    def _trained_adapter(self) -> IRTStreamingAdapter:
        adapter = IRTStreamingAdapter(_config(learners=["L1", "L2"], kcs=["0", "1"]))
        adapter.execute_phase(
            [
                _row("a", "L1", "Q1", 1, 0, "B1"),
                _row("b", "L2", "Q1", 0, 0, "B1"),
                _row("c", "L1", "Q1", 1, 1, "B2", kc_ids=(0, 1)),
            ],
            phase="train",
        )
        return adapter

    def test_save_and_load_round_trip_preserves_every_array(self) -> None:
        adapter = self._trained_adapter()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter_state.json"
            adapter.save_state(path)
            self.assertTrue(path.is_file())
            restored = IRTStreamingAdapter(_config(learners=["L1", "L2"], kcs=["0", "1"]))
            restored.load_state(path)
        self.assertTrue(np.array_equal(adapter.model.theta, restored.model.theta))
        self.assertTrue(np.array_equal(adapter.model.b, restored.model.b))
        self.assertTrue(np.array_equal(adapter.model.r_post, restored.model.r_post))
        self.assertTrue(np.array_equal(adapter.model.r_seen, restored.model.r_seen))
        self.assertTrue(
            np.array_equal(
                adapter.model.last_r_update_ts, restored.model.last_r_update_ts
            )
        )

    def test_the_checkpoint_is_the_native_irt_state_file(self) -> None:
        adapter = self._trained_adapter()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter_state.json"
            adapter.save_state(path)
            with np.load(str(path), allow_pickle=False) as saved:
                self.assertIn("theta", saved.files)
                self.assertIn("b", saved.files)
                self.assertIn("r_post", saved.files)
                self.assertIn("r_seen", saved.files)
                self.assertIn("last_r_update_ts", saved.files)
                self.assertEqual(str(saved["model_kind"]), "irt")
                self.assertEqual(str(saved["format_id"]), CHECKPOINT_FORMAT_ID)

    def test_the_restored_model_continues_identically(self) -> None:
        adapter = self._trained_adapter()
        rows = [_row("d", "L1", "Q1", 1, 2, "B3")]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "state"
            adapter.save_state(path)
            restored = IRTStreamingAdapter(_config(learners=["L1", "L2"], kcs=["0", "1"]))
            restored.load_state(path)
        first = adapter.execute_phase(rows, phase="train")
        second = restored.execute_phase(rows, phase="train")
        self.assertEqual(first, second)

    def test_no_extra_file_is_left_next_to_the_checkpoint(self) -> None:
        adapter = self._trained_adapter()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter_state.json"
            adapter.save_state(path)
            names = sorted(entry.name for entry in Path(tmp).iterdir())
        self.assertEqual(names, ["adapter_state.json"])

    def test_a_checkpoint_with_a_different_vocabulary_is_rejected(self) -> None:
        adapter = self._trained_adapter()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "state"
            adapter.save_state(path)
            other = IRTStreamingAdapter(_config(learners=["L1", "L2", "L3"]))
            with self.assertRaises(IRTAdapterError):
                other.load_state(path)


class FingerprintTests(unittest.TestCase):
    """The fingerprint covers the whole implementation."""

    def test_the_provenance_uses_the_supplied_complete_fingerprint(self) -> None:
        """A complete supplied fingerprint wins in every source mode.

        ``_accepted_fingerprint`` documents and implements this precedence:
        when the adapter declares ``complete_implementation`` coverage and
        supplies a value, that content fingerprint describes the
        implementation, and the version-only triple is only the fallback.
        This holds for a non-editable installed distribution too.
        """

        config = _config()
        adapter = load_adapter(ADAPTER_SPEC, config)
        provenance = adapter_provenance(adapter, config)
        self.assertIn(
            provenance.source_mode,
            {"editable", "local", "unversioned", "versioned_non_editable"},
        )
        self.assertEqual(
            provenance.identity["implementation_fingerprint_kind"],
            FINGERPRINT_KIND_SUPPLIED,
        )
        self.assertEqual(
            provenance.identity["implementation_fingerprint_scope"],
            FINGERPRINT_SCOPE_COMPLETE,
        )
        self.assertEqual(
            provenance.identity["implementation_fingerprint_value"],
            adapter.implementation_fingerprint(),
        )
        self.assertTrue(provenance.formal_freeze_eligible)

    def test_the_version_triple_is_the_fallback_without_a_supplied_fingerprint(
        self,
    ) -> None:
        """The installed-distribution fallback stays covered separately.

        The precedence rules themselves are exercised deterministically
        against a simulated installed distribution in
        ``test_implementation_identity``. Here the production function is
        called directly: an adapter without complete coverage, in a
        non-editable installed source, falls back to the version triple.
        """

        kind, scope, value = _accepted_fingerprint(
            _NoFingerprintAdapter(),
            source_mode="versioned_non_editable",
            distribution_version="0.3.0",
            observed_module_sha256=None,
        )
        self.assertEqual(kind, FINGERPRINT_KIND_DISTRIBUTION)
        self.assertEqual(scope, FINGERPRINT_SCOPE_DISTRIBUTION)
        self.assertIsNone(value)
        self.assertFalse(
            freeze_eligible(
                source_mode="versioned_non_editable",
                distribution_version="0.3.0",
                fingerprint_kind=kind,
                fingerprint_scope=scope,
                fingerprint_value=value,
            )
        )

    def test_the_adapter_declares_complete_fingerprint_coverage(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        self.assertEqual(adapter.fingerprint_coverage, FINGERPRINT_SCOPE_COMPLETE)

    def test_the_fingerprint_is_stable_across_calls(self) -> None:
        adapter = IRTStreamingAdapter(_config())
        self.assertEqual(
            adapter.implementation_fingerprint(), adapter.implementation_fingerprint()
        )

    def test_the_fingerprint_is_independent_of_the_output_directory(self) -> None:
        first = IRTStreamingAdapter(_config())
        second = IRTStreamingAdapter(_config())
        self.assertEqual(
            first.implementation_fingerprint(), second.implementation_fingerprint()
        )

    def test_the_fingerprint_covers_the_bundled_model_modules(self) -> None:
        import hashlib
        import importlib
        from pathlib import Path

        adapter = IRTStreamingAdapter(_config())
        entries = {
            "kclearner.examples.irt_streaming_adapter",
            "kclearner.models.irt",
            "kclearner.models.streaming",
            "kclearner.models.state",
            "kclearner.data.schema",
        }
        expected = hashlib.sha256(
            json.dumps(
                {
                    name: hashlib.sha256(
                        Path(importlib.import_module(name).__file__).read_bytes()
                    ).hexdigest()
                    for name in entries
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self.assertEqual(adapter.implementation_fingerprint(), expected)

    def test_the_fingerprint_is_not_the_adapter_module_hash_alone(self) -> None:
        import hashlib
        from pathlib import Path

        import kclearner.examples.irt_streaming_adapter as module

        adapter = IRTStreamingAdapter(_config())
        module_hash = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        self.assertNotEqual(adapter.implementation_fingerprint(), module_hash)

    def test_the_provenance_identity_has_no_extra_fields(self) -> None:
        config = _config()
        adapter = load_adapter(ADAPTER_SPEC, config)
        provenance = adapter_provenance(adapter, config)
        # The identity carries exactly the contract's identity fields and
        # nothing else.
        self.assertEqual(len(provenance.identity), 15)
        self.assertEqual(
            sorted(provenance.identity),
            [
                "adapter_contract_version",
                "checkpoint_format_id",
                "class_name",
                "config_hash",
                "distribution_name",
                "distribution_version",
                "execution_semantics_id",
                "implementation_fingerprint_kind",
                "implementation_fingerprint_scope",
                "implementation_fingerprint_value",
                "implementation_id",
                "module_name",
                "oov_state_semantics_id",
                "provenance_identity_version",
                "traversal_id",
            ],
        )


class GeneratorDataTests(unittest.TestCase):
    """The adapter runs on the WP2.2 synthetic dataset."""

    def _dataset(self, tmp: str) -> object:
        root = Path(tmp) / "synthetic"
        generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
        return load_canonical_dataset(root)

    def test_the_adapter_runs_on_the_synthetic_train_split(self) -> None:
        with TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            adapter = IRTStreamingAdapter(
                _config(
                    learners=list(dataset.learner_ids),
                    items=list(dataset.item_ids),
                    kcs=list(dataset.kc_ids),
                )
            )
            train = tuple(
                row for row in dataset.interactions if row.split == "synthetic_train_v1"
            )
            output = adapter.execute_phase(train, phase="train")
        self.assertEqual(len(output), len(train))
        self.assertEqual(
            [interaction_id for interaction_id, _p in output],
            [row.interaction_id for row in train],
        )

    def test_the_valid_split_freezes_the_global_parameter(self) -> None:
        with TemporaryDirectory() as tmp:
            dataset = self._dataset(tmp)
            adapter = IRTStreamingAdapter(
                _config(
                    learners=list(dataset.learner_ids),
                    items=list(dataset.item_ids),
                    kcs=list(dataset.kc_ids),
                )
            )
            train = tuple(
                row for row in dataset.interactions if row.split == "synthetic_train_v1"
            )
            valid = tuple(
                row for row in dataset.interactions if row.split == "synthetic_valid_v1"
            )
            adapter.execute_phase(train, phase="train")
            b_before = adapter.model.b.copy()
            adapter.execute_phase(valid, phase="valid")
            self.assertTrue(np.array_equal(b_before, adapter.model.b))


if __name__ == "__main__":
    unittest.main()
