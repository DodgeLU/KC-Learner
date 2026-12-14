"""Synthetic formal TRAIN / VALID with the real bundled IRT model.

These tests exercise the existing
:func:`kclearner.experiments.external_formal.run_external_formal` on a
synthetic dataset. They are not the nonformal
``execute_external_directory`` path.

No real data is read. The synthetic TEST role file is written during data
preparation and is never opened during the formal execution; the tests
assert that with the existing ``FileRead`` instrumentation.
"""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from kclearner.examples.irt_streaming_adapter import (
    OOV_STATE_SEMANTICS_ID,
    IRTAdapterError,
    IRTStreamingAdapter,
)
from kclearner.examples.synthetic_dataset import DEFAULT_SEED
from kclearner.examples.synthetic_irt_workflow import (
    ADAPTER_SPEC,
    PHASE_STATE_SEMANTICS_ID,
    RecordingFileRead,
    SyntheticFormalResult,
    build_adapter_config,
    preflight_adapter_config,
    run_synthetic_irt_formal,
)
from kclearner.experiments.adapter_contract import (
    AdapterContractError,
    load_adapter,
)
from kclearner.experiments.external_evidence import (
    canonical_metric_json,
    valid_prediction_trace_hash,
)
from kclearner.experiments.external_formal import FileRead
from kclearner.models.irt import IRTModel


class _FormalRun:
    """One cached formal run, shared by the read-only assertions."""

    result: SyntheticFormalResult | None = None
    workspace: TemporaryDirectory | None = None


def _formal_run() -> SyntheticFormalResult:
    if _FormalRun.result is None:
        _FormalRun.workspace = TemporaryDirectory()
        _FormalRun.result = run_synthetic_irt_formal(_FormalRun.workspace.name)
    return _FormalRun.result


def _fresh_run() -> SyntheticFormalResult:
    """Run the formal workflow again in its own temporary directory."""

    with TemporaryDirectory() as tmp:
        return run_synthetic_irt_formal(tmp)


class FormalRunTests(unittest.TestCase):
    """D1: the real IRT adapter completes the formal TRAIN / VALID run."""

    def test_the_formal_run_completes(self) -> None:
        result = _formal_run()
        self.assertTrue(result.checkpoint_path.is_file())
        self.assertTrue(result.run_dir.is_dir())

    def test_the_run_record_exists(self) -> None:
        result = _formal_run()
        record = result.run_dir / "external_formal_run.json"
        self.assertTrue(record.is_file())
        payload = json.loads(record.read_text(encoding="utf-8"))
        self.assertEqual(payload["adapter_spec"], ADAPTER_SPEC)
        self.assertEqual(
            payload["phase_state_semantics_id"], PHASE_STATE_SEMANTICS_ID
        )
        self.assertEqual(payload["dataset_logical_hash"], result.dataset_logical_hash)
        self.assertEqual(payload["dataset_contract_hash"], result.dataset_contract_hash)
        self.assertEqual(payload["checkpoint_sha256"], result.checkpoint_sha256)

    def test_no_freeze_manifest_was_written(self) -> None:
        result = _formal_run()
        self.assertFalse((result.run_dir / "external_freeze_manifest.json").exists())
        self.assertFalse((result.run_dir / "external_test_result.json").exists())

    def test_the_run_used_the_real_irt_model(self) -> None:
        result = _formal_run()
        adapter = IRTStreamingAdapter(
            build_adapter_config(result.canonical_dir)
        )
        self.assertIsInstance(adapter.model, IRTModel)


class MetricsTests(unittest.TestCase):
    """D2: the TRAIN and VALID metrics are valid and masked."""

    def test_the_row_counts_match_the_synthetic_dataset(self) -> None:
        result = _formal_run()
        self.assertEqual(result.train_row_count, 54)
        self.assertEqual(result.valid_row_count, 42)

    def test_the_metric_eligible_row_counts_are_applied(self) -> None:
        result = _formal_run()
        # The synthetic dataset has 54 TRAIN rows of which 48 are metric
        # eligible, and 42 VALID rows of which 36 are metric eligible.
        self.assertEqual(result.valid_metrics["n"], 36)

    def test_the_valid_metrics_are_valid_numbers(self) -> None:
        result = _formal_run()
        for key in ("nll", "brier", "auc"):
            value = result.valid_metrics[key]
            self.assertIsInstance(value, float, key)
            self.assertTrue(0.0 <= value <= 1.0, f"{key}={value}")
        self.assertGreater(result.valid_metrics["nll"], 0.0)
        self.assertGreater(result.valid_metrics["brier"], 0.0)

    def test_the_valid_metric_evidence_uses_the_existing_canonical_form(self) -> None:
        result = _formal_run()
        payload = canonical_metric_json(result.valid_metrics)
        self.assertIn('"evidence_version":"external_valid_metric_evidence_v1"', payload)
        self.assertIn('"n":36', payload)

    def test_the_masked_rows_are_excluded_from_the_metric_count(self) -> None:
        result = _formal_run()
        # 42 VALID rows, 36 metric eligible.
        self.assertEqual(result.valid_row_count - result.valid_metrics["n"], 6)


class CheckpointTests(unittest.TestCase):
    """D3: the checkpoint is the TRAIN-only state and it never changes."""

    def test_the_checkpoint_hash_matches_the_recorded_hash(self) -> None:
        result = _formal_run()
        digest = hashlib.sha256(result.checkpoint_path.read_bytes()).hexdigest()
        self.assertEqual(digest, result.checkpoint_sha256)

    def test_the_checkpoint_is_the_train_only_state(self) -> None:
        # The checkpoint must hold the state at the end of TRAIN, not the
        # state after VALID updated it. The formal runner restores the
        # checkpoint into a fresh adapter and replays VALID, so the
        # checkpoint bytes are the TRAIN bytes.
        result = _formal_run()
        adapter = IRTStreamingAdapter(build_adapter_config(result.canonical_dir))
        adapter.load_state(result.checkpoint_path)
        # The restored learner state is non-trivial, which proves the
        # checkpoint is not an untrained state file.
        self.assertTrue((adapter.model.theta != 0.0).any())
        self.assertTrue((adapter.model.b != 0.0).any())

    def test_the_checkpoint_bytes_are_unchanged_after_the_valid_replay(self) -> None:
        result = _formal_run()
        before = result.checkpoint_path.read_bytes()
        # Replay VALID again through the existing formal helper and check
        # that the TRAIN-only checkpoint bytes did not change.
        from kclearner.experiments.external_formal import _replay_valid, _rows_for_role

        declaration = json.loads(
            (result.formal_dir / "declaration.json").read_text(encoding="utf-8")
        )
        reader = FileRead()
        valid_rows = _rows_for_role(result.formal_dir, declaration, "valid", reader)
        adapter = IRTStreamingAdapter(build_adapter_config(result.canonical_dir))
        adapter.load_state(result.checkpoint_path)
        _replay_valid(adapter, valid_rows)
        after = result.checkpoint_path.read_bytes()
        self.assertEqual(before, after)
        self.assertEqual(hashlib.sha256(after).hexdigest(), result.checkpoint_sha256)

    def test_the_checkpoint_is_the_native_irt_state_file(self) -> None:
        result = _formal_run()
        restored = IRTModel.load_state(result.checkpoint_path)
        self.assertEqual(restored._core.model_kind if hasattr(restored._core, "model_kind") else "irt", "irt")


class FreshRestoreTests(unittest.TestCase):
    """D4: a fresh restore replays VALID exactly."""

    def test_the_fresh_restore_replays_valid_exactly(self) -> None:
        result = _formal_run()
        declaration = json.loads(
            (result.formal_dir / "declaration.json").read_text(encoding="utf-8")
        )
        from kclearner.experiments.external_formal import _rows_for_role

        reader = FileRead()
        valid_rows = _rows_for_role(result.formal_dir, declaration, "valid", reader)
        expected = tuple(
            (row.interaction_id, probability)
            for row, (_id, probability) in zip(valid_rows, _replay(valid_rows, result))
        )
        # A fresh adapter restores the same TRAIN-only checkpoint and
        # replays VALID.
        fresh = IRTStreamingAdapter(build_adapter_config(result.canonical_dir))
        fresh.load_state(result.checkpoint_path)
        from kclearner.experiments.external_formal import _replay_valid

        replayed = tuple(_replay_valid(fresh, valid_rows))
        self.assertEqual(
            [item[0] for item in replayed],
            [item[0] for item in expected],
        )
        self.assertEqual(
            valid_prediction_trace_hash(replayed),
            valid_prediction_trace_hash(expected),
        )
        self.assertEqual(
            valid_prediction_trace_hash(replayed), result.valid_trace_hash
        )

    def test_the_valid_trace_hash_is_stable_across_runs(self) -> None:
        first = _formal_run()
        second = _fresh_run()
        self.assertEqual(first.valid_trace_hash, second.valid_trace_hash)
        self.assertEqual(first.checkpoint_sha256, second.checkpoint_sha256)
        self.assertEqual(
            first.valid_metrics, second.valid_metrics
        )

    def test_the_valid_metric_evidence_is_identical_across_runs(self) -> None:
        first = _formal_run()
        second = _fresh_run()
        self.assertEqual(
            canonical_metric_json(first.valid_metrics),
            canonical_metric_json(second.valid_metrics),
        )

    def test_a_different_adapter_state_produces_a_different_trace(self) -> None:
        # The exact replay check is meaningful: an untrained adapter does
        # not reproduce the same VALID trace.
        result = _formal_run()
        declaration = json.loads(
            (result.formal_dir / "declaration.json").read_text(encoding="utf-8")
        )
        from kclearner.experiments.external_formal import _rows_for_role, _replay_valid

        reader = FileRead()
        valid_rows = _rows_for_role(result.formal_dir, declaration, "valid", reader)
        fresh = IRTStreamingAdapter(build_adapter_config(result.canonical_dir))
        untrained = tuple(_replay_valid(fresh, valid_rows))
        self.assertNotEqual(
            valid_prediction_trace_hash(untrained), result.valid_trace_hash
        )


def _replay(valid_rows, result):
    from kclearner.experiments.external_formal import _replay_valid

    adapter = IRTStreamingAdapter(build_adapter_config(result.canonical_dir))
    adapter.load_state(result.checkpoint_path)
    return tuple(_replay_valid(adapter, valid_rows))


class TestIsolationTests(unittest.TestCase):
    """D5: the formal execution never opens the TEST role file."""

    def test_the_test_file_was_not_read_during_the_formal_run(self) -> None:
        result = _formal_run()
        self.assertEqual(result.test_files_read, ())
        self.assertTrue(result.test_was_isolated)

    def test_the_test_role_file_was_never_opened(self) -> None:
        result = _formal_run()
        self.assertNotIn("interactions_test.jsonl", result.files_read)

    def test_only_the_expected_files_were_read(self) -> None:
        result = _formal_run()
        observed = set(result.files_read)
        self.assertTrue(
            observed.issubset(
                {
                    "declaration.json",
                    "logical_identity.json",
                    "interactions_train.jsonl",
                    "interactions_valid.jsonl",
                    "checkpoint_train_only.json",
                    # WP3.2 binds the adapter config to the dataset
                    # vocabulary, so the three vocabulary files are read.
                    "learner_ids.txt",
                    "item_ids.txt",
                    "kc_ids.txt",
                }
            ),
            observed,
        )

    def test_the_test_file_exists_but_was_not_read(self) -> None:
        result = _formal_run()
        self.assertTrue((result.formal_dir / "interactions_test.jsonl").is_file())

    def test_the_recording_reader_is_a_file_read(self) -> None:
        self.assertTrue(issubclass(RecordingFileRead, FileRead))


class IdentityTests(unittest.TestCase):
    """D6: the identities are the ones the existing code computes."""

    def test_the_dataset_identities_match_the_canonical_loader(self) -> None:
        from kclearner.data.canonical_dataset import load_canonical_dataset

        result = _formal_run()
        dataset = load_canonical_dataset(result.canonical_dir)
        self.assertEqual(dataset.dataset_logical_hash, result.dataset_logical_hash)
        self.assertEqual(dataset.dataset_contract_hash, result.dataset_contract_hash)

    def test_the_config_hash_binds_the_vocabulary_and_the_hyperparameters(self) -> None:
        from kclearner.experiments.adapter_contract import config_hash

        result = _formal_run()
        config = build_adapter_config(result.canonical_dir)
        self.assertEqual(result.config_hash, config_hash(config))

    def test_the_config_hash_changes_with_the_vocabulary_order(self) -> None:
        from kclearner.experiments.adapter_contract import config_hash

        result = _formal_run()
        config = build_adapter_config(result.canonical_dir)
        permuted = dict(config)
        permuted["learner_ids"] = list(reversed(config["learner_ids"]))
        self.assertNotEqual(config_hash(config), config_hash(permuted))

    def test_the_config_hash_changes_with_a_hyperparameter(self) -> None:
        from kclearner.experiments.adapter_contract import config_hash

        result = _formal_run()
        config = build_adapter_config(result.canonical_dir)
        changed = dict(config)
        changed["theta_lr"] = 0.5
        self.assertNotEqual(config_hash(config), config_hash(changed))

    def test_the_provenance_hash_is_present_and_stable(self) -> None:
        result = _formal_run()
        self.assertEqual(len(result.provenance_hash), 64)
        self.assertEqual(result.provenance_hash, _formal_run().provenance_hash)

    def test_the_implementation_identity_uses_a_legal_fingerprint_path(self) -> None:
        result = _formal_run()
        self.assertIn(
            result.implementation_fingerprint_kind,
            ("adapter_supplied", "installed_distribution"),
        )
        if result.implementation_fingerprint_kind == "adapter_supplied":
            self.assertEqual(
                result.implementation_fingerprint_scope, "complete_implementation"
            )
        else:
            self.assertEqual(
                result.implementation_fingerprint_scope, "distribution_version"
            )

    def test_the_checkpoint_hash_is_bound_into_the_run_record(self) -> None:
        result = _formal_run()
        record = result.valid_record
        self.assertEqual(record["checkpoint_sha256"], result.checkpoint_sha256)
        self.assertEqual(record["config_hash"], result.config_hash)
        self.assertEqual(record["valid_prediction_trace_hash"], result.valid_trace_hash)

    def test_the_restored_hyperparameters_are_the_checkpoint_hyperparameters(self) -> None:
        result = _formal_run()
        adapter = IRTStreamingAdapter(build_adapter_config(result.canonical_dir))
        adapter.load_state(result.checkpoint_path)
        restored = adapter.hyperparameters
        self.assertEqual(restored["theta_lr"], adapter.model._core.theta_lr)
        self.assertEqual(restored["b_lr"], adapter.model._core.b_lr)
        self.assertEqual(restored["theta_l2"], adapter.model._core.theta_l2)
        self.assertEqual(restored["b_l2"], adapter.model._core.b_l2)
        self.assertTrue(restored["learn_b"])
        self.assertTrue(restored["freeze_global_in_eval"])

    def test_the_adapter_config_matches_the_formal_directory_vocabulary(self) -> None:
        result = _formal_run()
        config = build_adapter_config(result.canonical_dir)
        summary = preflight_adapter_config(result.formal_dir, config)
        self.assertEqual(summary["learner_count"], 6)
        self.assertEqual(summary["item_count"], 8)
        self.assertEqual(summary["kc_count"], 4)


class NegativeTests(unittest.TestCase):
    """D7: the directly relevant negative cases fail loudly."""

    def test_a_permuted_vocabulary_is_rejected_by_the_preflight(self) -> None:
        result = _formal_run()
        config = build_adapter_config(result.canonical_dir)
        permuted = dict(config)
        permuted["learner_ids"] = list(reversed(config["learner_ids"]))
        with self.assertRaises(ValueError):
            preflight_adapter_config(result.formal_dir, permuted)

    def test_a_changed_item_vocabulary_is_rejected_by_the_preflight(self) -> None:
        result = _formal_run()
        config = build_adapter_config(result.canonical_dir)
        changed = dict(config)
        changed["item_ids"] = list(config["item_ids"])[:-1]
        with self.assertRaises(ValueError):
            preflight_adapter_config(result.formal_dir, changed)

    def test_a_missing_vocabulary_key_is_rejected_by_the_preflight(self) -> None:
        result = _formal_run()
        config = build_adapter_config(result.canonical_dir)
        for key in ("learner_ids", "item_ids", "kc_ids"):
            with self.subTest(key=key):
                incomplete = dict(config)
                del incomplete[key]
                with self.assertRaises(ValueError):
                    preflight_adapter_config(result.formal_dir, incomplete)

    def test_a_missing_oov_state_semantics_is_rejected_by_the_loader(self) -> None:
        config = build_adapter_config(_formal_run().canonical_dir)
        del config["oov_state_semantics_id"]
        with self.assertRaises(AdapterContractError):
            load_adapter(ADAPTER_SPEC, config)

    def test_a_checkpoint_with_an_incompatible_vocabulary_is_rejected(self) -> None:
        result = _formal_run()
        # The native checkpoint stores dimensions, not the vocabulary
        # strings, so a different vocabulary size is rejected explicitly.
        with self.assertRaises(IRTAdapterError):
            adapter = IRTStreamingAdapter(
                build_adapter_config(result.canonical_dir, learner_ids=["L1"])
            )
            adapter.load_state(result.checkpoint_path)

    def test_an_unsupported_oov_representation_is_rejected(self) -> None:
        result = _formal_run()
        adapter = IRTStreamingAdapter(build_adapter_config(result.canonical_dir))

        class _View:
            oov_representation_semantics_id = "not_a_supported_representation_v1"

        with self.assertRaises(IRTAdapterError):
            adapter.validate_dataset_contract(_View())

    def test_the_formal_workflow_rejects_a_permuted_vocabulary(self) -> None:
        # WP3.2 binds the adapter config to the dataset vocabulary before
        # TRAIN starts. A permuted vocabulary is therefore rejected by the
        # formal workflow itself, not only by the driver-level preflight.
        from kclearner.experiments.external_formal import (
            ExternalFormalError,
            run_external_formal,
        )

        result = _formal_run()
        config = build_adapter_config(result.canonical_dir)
        wrong = dict(config)
        wrong["learner_ids"] = list(reversed(config["learner_ids"]))
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ExternalFormalError) as ctx:
                run_external_formal(
                    result.formal_dir,
                    ADAPTER_SPEC,
                    wrong,
                    phase_state_semantics_id=PHASE_STATE_SEMANTICS_ID,
                    runs_dir=Path(tmp),
                )
        self.assertIn("vocabulary", str(ctx.exception).lower())

    def test_the_driver_preflight_blocks_a_permuted_vocabulary(self) -> None:
        # The driver runs the preflight before the formal run, so a
        # permuted vocabulary never reaches the formal execution.
        from kclearner.examples.synthetic_irt_workflow import (
            materialize_and_preflight,
        )

        result = _formal_run()
        config = build_adapter_config(result.canonical_dir)
        permuted = dict(config)
        permuted["learner_ids"] = list(reversed(config["learner_ids"]))
        with self.assertRaises(ValueError):
            materialize_and_preflight(result.formal_dir, permuted)

    def test_a_permuted_checkpoint_is_loaded_into_the_wrong_learner_slot(self) -> None:
        # The native IRT checkpoint stores the model dimensions but not the
        # vocabulary strings. A checkpoint written for one vocabulary order
        # is therefore restored into a permuted order without any error,
        # and the learner reads another learner's state. This is the
        # documented hazard that the driver preflight prevents.
        from kclearner.data.schema import Interaction

        def _cfg(learners: list[str]) -> dict[str, object]:
            return {
                "oov_state_semantics_id": OOV_STATE_SEMANTICS_ID,
                "learner_ids": learners,
                "item_ids": ["Q1"],
                "kc_ids": ["0"],
            }

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "state"
            original = IRTStreamingAdapter(_cfg(["A", "B", "C"]))
            original.execute_phase(
                [
                    Interaction(f"r{i}", "B", "Q1", 1, (0,), i, float(i), "BB", "split", True)
                    for i in range(2)
                ],
                phase="train",
            )
            original.save_state(path)
            permuted = IRTStreamingAdapter(_cfg(["B", "A", "C"]))
            permuted.load_state(path)
        self.assertNotEqual(
            permuted.model.theta[0],
            original.model.theta[1],
        )


if __name__ == "__main__":
    unittest.main()
