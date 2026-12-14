"""Synthetic formal freeze with the real bundled IRT model.

These tests exercise the existing
:func:`kclearner.experiments.external_formal.write_external_freeze` on a
synthetic dataset, through the WP2.4A driver.

No real data is read. The synthetic TEST role file is written during data
preparation and is never opened during the formal run, the VALID replay, or
the freeze; the tests assert that with the existing ``FileRead``
instrumentation.

The negative cases use the real API. Nothing is monkeypatched and no
provenance is fabricated.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import source_mode_support

from kclearner.examples.irt_streaming_adapter import IRTStreamingAdapter
from kclearner.examples.synthetic_irt_workflow import (
    PHASE_STATE_SEMANTICS_ID,
    TEST_ROLE_FILE,
    SyntheticFormalResult,
    build_adapter_config,
    check_restored_hyperparameters,
    effective_hyperparameters,
    freeze_synthetic_irt,
    preflight_adapter_config,
    run_synthetic_irt_formal,
)
from kclearner.experiments.external_formal import (
    ExternalFormalError,
    _canonical_identity_json,
    write_external_freeze,
)
from kclearner.models.irt import IRTModel


class _Frozen:
    """One cached formal run plus its freeze, shared by the read-only cases."""

    result: SyntheticFormalResult | None = None
    freeze: dict | None = None
    workspace: TemporaryDirectory | None = None


def _frozen():
    if _Frozen.result is None:
        _Frozen.workspace = TemporaryDirectory()
        _Frozen.result = run_synthetic_irt_formal(_Frozen.workspace.name)
        _Frozen.freeze = freeze_synthetic_irt(_Frozen.result)
    return _Frozen.result, _Frozen.freeze


class _Fresh:
    """One disposable formal run whose temporary directory stays alive."""

    result: SyntheticFormalResult | None = None
    workspace: TemporaryDirectory | None = None


def _fresh_run() -> SyntheticFormalResult:
    """Run the formal workflow again in its own temporary directory.

    The temporary directory is kept alive for the lifetime of the test
    process. The negative cases tamper with the files on disk, so the
    directory must still exist when the assertions run.
    """

    if _Fresh.result is None:
        _Fresh.workspace = TemporaryDirectory()
        _Fresh.result = run_synthetic_irt_formal(_Fresh.workspace.name)
    return _Fresh.result


class _IsolatedRunCase(unittest.TestCase):
    """A base case that gives each test its own disposable formal run.

    The negative cases tamper with the checkpoint, the run record, and the
    configuration on disk. Each test therefore needs a directory that no
    other test shares.
    """

    def setUp(self) -> None:
        self._workspace = TemporaryDirectory()
        self.addCleanup(self._workspace.cleanup)
        self.result = run_synthetic_irt_formal(self._workspace.name)


class FormalFreezePositiveTests(unittest.TestCase):
    """D1: the real IRT formal run freezes and the freeze is verifiable."""

    def test_freeze_manifest_is_written(self) -> None:
        result, freeze = _frozen()
        self.assertTrue(freeze.manifest_path.is_file())
        self.assertEqual(freeze.manifest_path.name, "external_freeze_manifest.json")
        self.assertEqual(freeze.manifest_path.parent, result.run_dir)

    def test_freeze_identity_is_present_and_bound(self) -> None:
        _result, freeze = _frozen()
        manifest = freeze.manifest
        self.assertEqual(freeze.identity_version, "external_experiment_identity_v1")
        self.assertEqual(len(freeze.freeze_id), 64)
        self.assertEqual(manifest["external_freeze_id"], freeze.freeze_id)

    def test_manifest_reloads_and_matches_the_recorded_freeze_id(self) -> None:
        _result, freeze = _frozen()
        reloaded = json.loads(freeze.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(reloaded["external_freeze_id"], freeze.freeze_id)
        self.assertEqual(reloaded["identity_version"], freeze.identity_version)

    def test_the_freeze_id_recomputes_from_the_manifest_identity(self) -> None:
        _result, freeze = _frozen()
        manifest = freeze.manifest
        identity = {
            key: value
            for key, value in manifest.items()
            if key not in ("external_freeze_id", "descriptive_provenance")
        }
        recomputed = hashlib.sha256(
            _canonical_identity_json(identity).encode("utf-8")
        ).hexdigest()
        self.assertEqual(recomputed, freeze.freeze_id)

    def test_the_frozen_checkpoint_matches_the_manifest_digest(self) -> None:
        result, freeze = _frozen()
        digest = hashlib.sha256(result.checkpoint_path.read_bytes()).hexdigest()
        self.assertEqual(digest, freeze.manifest["checkpoint_sha256"])

    def test_manifest_binds_the_formal_run_identities(self) -> None:
        result, freeze = _frozen()
        manifest = freeze.manifest
        self.assertEqual(manifest["dataset_logical_hash"], result.dataset_logical_hash)
        self.assertEqual(manifest["dataset_contract_hash"], result.dataset_contract_hash)
        self.assertEqual(manifest["config_hash"], result.config_hash)
        self.assertEqual(manifest["checkpoint_sha256"], result.checkpoint_sha256)
        self.assertEqual(
            manifest["implementation_hash"],
            result.valid_record["implementation_hash"],
        )

    def test_manifest_uses_the_existing_phase_and_verification_policies(self) -> None:
        _result, freeze = _frozen()
        manifest = freeze.manifest
        self.assertEqual(manifest["phase_state_semantics_id"], PHASE_STATE_SEMANTICS_ID)
        self.assertEqual(manifest["validation_verification_semantics_id"], "exact_replay_v1")

    def test_valid_evidence_matches_the_wp23b_evidence(self) -> None:
        result, freeze = _frozen()
        manifest = freeze.manifest
        self.assertEqual(manifest["valid_prediction_trace_hash"], result.valid_trace_hash)
        self.assertEqual(
            manifest["valid_metric_evidence"],
            result.valid_record["valid_metric_evidence"],
        )

    def test_checkpoint_bytes_are_unchanged_by_the_freeze(self) -> None:
        result, freeze = _frozen()
        self.assertTrue(freeze.checkpoint_bytes_unchanged)
        digest = hashlib.sha256(result.checkpoint_path.read_bytes()).hexdigest()
        self.assertEqual(digest, result.checkpoint_sha256)
        self.assertEqual(freeze.checkpoint_sha256, result.checkpoint_sha256)

    def test_restored_hyperparameters_match_the_effective_config(self) -> None:
        result, freeze = _frozen()
        restored = freeze.restored_hyperparameters
        self.assertIn("theta_lr", restored)
        reference = IRTModel(
            len(result.valid_record["config"]["learner_ids"]),
            len(result.valid_record["config"]["item_ids"]),
            len(result.valid_record["config"]["kc_ids"]),
        )
        self.assertEqual(restored["theta_lr"], reference._core.theta_lr)
        self.assertEqual(restored["b_lr"], reference._core.b_lr)
        self.assertEqual(restored["learn_b"], reference._core.learn_b)

    def test_implementation_fingerprint_covers_the_execution_source(self) -> None:
        result, _freeze = _frozen()
        # The mode is a property of this installation, not of the workflow.
        # It must be exactly the mode the environment facts imply, and it
        # must be one of the modes the contract defines.
        self.assertIn(result.source_mode, source_mode_support.VALID_SOURCE_MODES)
        self.assertEqual(
            result.source_mode,
            source_mode_support.expected_source_mode(
                "kclearner.examples.irt_streaming_adapter"
            ),
        )
        self.assertEqual(
            result.implementation_fingerprint_kind, "adapter_supplied"
        )
        self.assertEqual(
            result.implementation_fingerprint_scope, "complete_implementation"
        )
        self.assertTrue(result.formal_freeze_eligible)
        self.assertIsNotNone(result.implementation_fingerprint_value)

    def test_freeze_does_not_open_the_test_role_file(self) -> None:
        _result, freeze = _frozen()
        self.assertEqual(freeze.test_files_read, ())
        self.assertTrue(freeze.test_was_isolated)

    def test_freeze_reads_only_the_expected_files(self) -> None:
        _result, freeze = _frozen()
        self.assertNotIn("interactions_test.jsonl", freeze.files_read)
        for name in (
            "declaration.json",
            "logical_identity.json",
            "interactions_train.jsonl",
            "interactions_valid.jsonl",
            "checkpoint_train_only.json",
        ):
            self.assertIn(name, freeze.files_read)

    def test_a_second_freeze_on_the_same_run_is_refused(self) -> None:
        result, _freeze = _frozen()
        with self.assertRaises(ExternalFormalError):
            freeze_synthetic_irt(result)


class FormalFreezeNegativeTests(_IsolatedRunCase):
    """D2: the freeze rejects tampered evidence and identity."""

    def test_tampered_checkpoint_bytes_are_rejected(self) -> None:
        result = self.result
        data = bytearray(result.checkpoint_path.read_bytes())
        data[-1] ^= 0xFF
        result.checkpoint_path.write_bytes(bytes(data))
        with self.assertRaises(ExternalFormalError) as ctx:
            freeze_synthetic_irt(result)
        self.assertIn("checkpoint", str(ctx.exception).lower())

    def test_tampered_config_hash_is_rejected(self) -> None:
        result = self.result
        result.formal_run.provenance.identity["config_hash"] = "0" * 64
        with self.assertRaises(ValueError) as ctx:
            freeze_synthetic_irt(result)
        self.assertIn("config hash", str(ctx.exception).lower())

    def test_a_config_that_differs_from_the_formal_run_is_rejected(self) -> None:
        result = self.result
        config = dict(result.valid_record["config"])
        config["theta_lr"] = 0.5
        with self.assertRaises(ValueError) as ctx:
            freeze_synthetic_irt(result, config=config)
        self.assertIn("configuration", str(ctx.exception).lower())

    def test_permuted_vocabulary_order_is_rejected_by_the_preflight(self) -> None:
        result = self.result
        config = dict(result.valid_record["config"])
        config["learner_ids"] = list(reversed(config["learner_ids"]))
        with self.assertRaises(ValueError):
            preflight_adapter_config(result.formal_dir, config)

    def test_a_permuted_vocabulary_is_rejected_by_the_freeze(self) -> None:
        result = self.result
        config = dict(result.valid_record["config"])
        config["learner_ids"] = list(reversed(config["learner_ids"]))
        with self.assertRaises(ValueError):
            freeze_synthetic_irt(result, config=config)

    def test_a_changed_vocabulary_is_rejected_by_the_freeze(self) -> None:
        result = self.result
        config = dict(result.valid_record["config"])
        config["item_ids"] = list(reversed(config["item_ids"]))
        with self.assertRaises(ValueError):
            freeze_synthetic_irt(result, config=config)

    def test_tampered_valid_trace_hash_is_rejected(self) -> None:
        result = self.result
        result.formal_run.valid_trace_hash = "0" * 64
        with self.assertRaises(ExternalFormalError) as ctx:
            freeze_synthetic_irt(result)
        self.assertIn("evidence", str(ctx.exception).lower())

    def test_tampered_valid_metric_evidence_is_rejected(self) -> None:
        result = self.result
        result.formal_run.valid_metrics = {
            "nll": 0.0,
            "brier": 0.0,
            "auc": 0.0,
            "n": 36,
        }
        with self.assertRaises(ExternalFormalError) as ctx:
            freeze_synthetic_irt(result)
        self.assertIn("evidence", str(ctx.exception).lower())

    def test_tampered_dataset_identity_is_rejected(self) -> None:
        result = self.result
        result.formal_run.dataset_logical_hash = "0" * 64
        with self.assertRaises(ExternalFormalError) as ctx:
            freeze_synthetic_irt(result)
        self.assertIn("dataset", str(ctx.exception).lower())

    def test_tampered_implementation_identity_is_rejected(self) -> None:
        result = self.result
        result.formal_run.provenance.identity["implementation_fingerprint_value"] = "0" * 64
        with self.assertRaises(ExternalFormalError) as ctx:
            freeze_synthetic_irt(result)
        self.assertIn("implementation", str(ctx.exception).lower())


class RestoredHyperparameterTests(_IsolatedRunCase):
    """D3: the restored model runs with the effective configuration."""

    def test_restored_hyperparameters_equal_the_bundled_defaults(self) -> None:
        result = self.result
        restored = effective_hyperparameters(
            result.formal_dir,
            dict(result.valid_record["config"]),
            result.checkpoint_path,
        )
        self.assertEqual(restored["theta_lr"], 0.05)
        self.assertEqual(restored["b_lr"], 0.02)

    def test_a_configured_hyperparameter_must_match_the_restored_one(self) -> None:
        result = self.result
        config = dict(result.valid_record["config"])
        config["theta_lr"] = 0.5
        with self.assertRaises(ValueError) as ctx:
            check_restored_hyperparameters(result.formal_dir, config, result.checkpoint_path)
        self.assertIn("theta_lr", str(ctx.exception))

    def test_a_matching_configured_hyperparameter_is_accepted(self) -> None:
        result = self.result
        config = dict(result.valid_record["config"])
        config["theta_lr"] = 0.05
        restored = check_restored_hyperparameters(
            result.formal_dir, config, result.checkpoint_path
        )
        self.assertEqual(restored["theta_lr"], 0.05)

    def test_a_checkpoint_overwrites_the_configured_hyperparameter(self) -> None:
        """The native restore replaces the configured learning rate.

        This is the reason the driver checks the restored model instead of
        trusting the config alone.
        """

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {
                "oov_state_semantics_id": "reject_unknown_vocabulary_v1",
                "learner_ids": ["L1"],
                "item_ids": ["Q1"],
                "kc_ids": ["0"],
                "theta_lr": 0.05,
            }
            saved = IRTStreamingAdapter(dict(config))
            saved.save_state(root / "state")
            loaded = IRTStreamingAdapter({**config, "theta_lr": 0.5})
            loaded.load_state(root / "state")
            self.assertEqual(loaded.hyperparameters["theta_lr"], 0.05)


class TestIsolationAuditTests(unittest.TestCase):
    """D4: the TEST role file is not opened by any code path.

    The ``RecordingFileRead`` covers the reads that the formal workflow
    performs through the ``FileRead`` interface. This case additionally
    installs a ``sys`` audit hook, so it observes the ``open`` calls of
    every code path, including any path that bypasses ``FileRead``.

    The audit hook is process-wide and cannot be removed. It is therefore
    installed only inside this module, and it records rather than blocks.
    """

    def test_the_test_role_file_is_never_opened(self) -> None:
        opened: list[tuple[str, str]] = []

        def _hook(event: str, args: tuple) -> None:
            if event == "open" and args:
                name = args[0]
                mode = args[1] if len(args) > 1 else "?"
                if isinstance(name, (str, bytes)):
                    text = name.decode("utf-8", "replace") if isinstance(name, bytes) else name
                    opened.append((text, str(mode)))

        sys.addaudithook(_hook)

        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        result = run_synthetic_irt_formal(workspace.name)
        freeze = freeze_synthetic_irt(result)

        reads = [
            (name, mode)
            for name, mode in opened
            if TEST_ROLE_FILE in name and "r" in mode and "+" not in mode
        ]
        self.assertEqual(
            reads,
            [],
            "the TEST role file was read during the formal execution",
        )
        self.assertTrue(freeze.test_was_isolated)
        self.assertEqual(result.test_files_read, ())

    def test_the_test_role_file_exists_after_data_preparation(self) -> None:
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        result = run_synthetic_irt_formal(workspace.name)
        test_file = result.formal_dir / TEST_ROLE_FILE
        self.assertTrue(test_file.is_file())
        self.assertGreater(test_file.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
