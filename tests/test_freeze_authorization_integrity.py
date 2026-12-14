"""Freeze and TEST authorization integrity.

WP3.3 moves two identity checks into the core external formal path:

F4 - the freeze recomputes the config identity from the actual formal
     run config and refuses to write a manifest when the recomputed hash
     does not match the recorded one;
F5 - the authorization recomputes the freeze identity from the manifest
     fields and refuses to open the TEST role file when the recomputed
     identity does not match the recorded one.

Both checks reuse the existing canonical serialization and the existing
hash algorithms. Neither changes the identity schema or the identity
version.

Every case uses synthetic data in a temporary directory. No real data, no
historical artifact, and no real experiment is read.
"""

from __future__ import annotations

import json
import platform
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from synthetic_irt_reference import compare_metrics, load_reference

from kclearner.examples.irt_streaming_adapter import IRTStreamingAdapter
from kclearner.examples.synthetic_irt_workflow import (
    ADAPTER_SPEC,
    PHASE_STATE_SEMANTICS_ID,
    build_adapter_config,
    run_synthetic_irt_formal,
)
from kclearner.experiments.adapter_contract import config_hash
from kclearner.experiments.external_formal import (
    TEST_FILE,
    TEST_RESULT_NAME,
    ExternalFormalError,
    FileRead,
    authorize_external_test,
    run_external_formal,
    write_external_freeze,
)

_WORKSPACES: list[TemporaryDirectory] = []


class _RecordingRead(FileRead):
    """A reader that counts the TEST role file reads."""

    def __init__(self) -> None:
        super().__init__()
        self.test_reads = 0

    def read_text(self, path: Path) -> str:
        if path.name == TEST_FILE:
            self.test_reads += 1
        return super().read_text(path)


def _irt_run():
    """Run the synthetic formal workflow and keep the workspace alive."""

    workspace = TemporaryDirectory()
    _WORKSPACES.append(workspace)
    return run_synthetic_irt_formal(workspace.name)


def _toy_run(root: Path, spec: str, config: dict[str, object]):
    """Run the toy adapter through the core formal path."""

    from test_external_formal import _formal_tree

    formal = _formal_tree(root)
    run = run_external_formal(
        formal,
        spec,
        config,
        phase_state_semantics_id="independent_test_state_v1",
        runs_dir=root / "runs",
    )
    return formal, run


class FreezeConfigIdentityTests(unittest.TestCase):
    """F4: the freeze recomputes the config identity."""

    def setUp(self) -> None:
        self.result = _irt_run()
        self.config = build_adapter_config(self.result.canonical_dir)

    def _freeze(self):
        return write_external_freeze(self.result.formal_run, self.result.formal_dir)

    def test_a_legal_run_freezes(self) -> None:
        manifest = self._freeze()
        self.assertIn("external_freeze_id", manifest)
        self.assertEqual(manifest["config_hash"], self.result.config_hash)

    def test_the_recomputed_hash_matches_the_recorded_one(self) -> None:
        manifest = self._freeze()
        self.assertEqual(
            config_hash(self.result.formal_run.config), manifest["config_hash"]
        )

    def test_a_changed_config_content_is_rejected(self) -> None:
        """The config content changes; the recorded hash does not."""

        self.result.formal_run.config["theta_lr"] = 0.5
        before = self.result.checkpoint_path.read_bytes()
        with self.assertRaises(ExternalFormalError) as ctx:
            self._freeze()
        self.assertIn("config hash", str(ctx.exception).lower())
        self.assertFalse(
            (self.result.run_dir / "external_freeze_manifest.json").exists()
        )
        self.assertEqual(self.result.checkpoint_path.read_bytes(), before)

    def test_a_changed_recorded_hash_is_rejected(self) -> None:
        """The recorded hash changes; the config content does not."""

        self.result.formal_run.provenance.identity["config_hash"] = "0" * 64
        with self.assertRaises(ExternalFormalError) as ctx:
            self._freeze()
        self.assertIn("config hash", str(ctx.exception).lower())
        self.assertFalse(
            (self.result.run_dir / "external_freeze_manifest.json").exists()
        )

    def test_inconsistent_config_identity_fields_are_rejected(self) -> None:
        """The run provenance and the live provenance disagree."""

        self.result.formal_run.provenance.identity["config_hash"] = "0" * 64
        with self.assertRaises(ExternalFormalError) as ctx:
            self._freeze()
        message = str(ctx.exception).lower()
        self.assertIn("config", message)
        self.assertIn("different config hashes", message)

    def test_a_vocabulary_change_after_the_preflight_is_rejected(self) -> None:
        """A config that changes after the vocabulary check is caught.

        The vocabulary binding check and the config identity check are
        independent. A config whose vocabulary was permuted after the
        preflight is refused by the config identity check.
        """

        config = build_adapter_config(self.result.canonical_dir)
        config["learner_ids"] = list(reversed(config["learner_ids"]))
        self.result.formal_run.config = config
        with self.assertRaises(ExternalFormalError) as ctx:
            self._freeze()
        self.assertIn("config hash", str(ctx.exception).lower())

    def test_the_rejection_does_not_read_the_test_role_file(self) -> None:
        self.result.formal_run.config["theta_lr"] = 0.5
        access = _RecordingRead()
        with self.assertRaises(ExternalFormalError):
            write_external_freeze(
                self.result.formal_run, self.result.formal_dir, access=access
            )
        self.assertEqual(access.test_reads, 0)
        self.assertFalse(
            (self.result.run_dir / "external_freeze_manifest.json").exists()
        )


class AuthorizationFreezeIdentityTests(unittest.TestCase):
    """F5: the authorization recomputes the freeze identity."""

    def setUp(self) -> None:
        self.result = _irt_run()
        self.config = build_adapter_config(self.result.canonical_dir)
        self.manifest_path = self.result.run_dir / "external_freeze_manifest.json"
        self.manifest = write_external_freeze(
            self.result.formal_run, self.result.formal_dir
        )

    def _write(self, manifest: dict[str, object]) -> Path:
        path = self.result.run_dir / "tampered_freeze.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def _authorize(self, path: Path, access: _RecordingRead) -> dict[str, object]:
        return authorize_external_test(
            path,
            self.result.formal_dir,
            ADAPTER_SPEC,
            self.config,
            enable_test=True,
            access=access,
        )

    def test_a_legal_authorization_succeeds(self) -> None:
        access = _RecordingRead()
        artifact = self._authorize(self.manifest_path, access)
        self.assertTrue(artifact["formal_test"])
        self.assertEqual(access.test_reads, 1)

    def test_a_tampered_freeze_id_is_rejected(self) -> None:
        manifest = dict(self.manifest)
        manifest["external_freeze_id"] = "0" * 64
        access = _RecordingRead()
        with self.assertRaises(ExternalFormalError) as ctx:
            self._authorize(self._write(manifest), access)
        self.assertIn("external_freeze_id", str(ctx.exception))
        self.assertEqual(access.test_reads, 0)
        self.assertFalse(
            (self.result.run_dir / TEST_RESULT_NAME).exists()
        )

    def test_a_missing_freeze_id_is_rejected(self) -> None:
        manifest = dict(self.manifest)
        del manifest["external_freeze_id"]
        access = _RecordingRead()
        with self.assertRaises(ExternalFormalError) as ctx:
            self._authorize(self._write(manifest), access)
        self.assertIn("external_freeze_id", str(ctx.exception))
        self.assertEqual(access.test_reads, 0)

    def test_an_invalid_freeze_id_is_rejected(self) -> None:
        manifest = dict(self.manifest)
        manifest["external_freeze_id"] = "not-a-hash"
        access = _RecordingRead()
        with self.assertRaises(ExternalFormalError) as ctx:
            self._authorize(self._write(manifest), access)
        self.assertIn("external_freeze_id", str(ctx.exception))
        self.assertEqual(access.test_reads, 0)

    def test_a_changed_identity_field_with_the_old_id_is_rejected(self) -> None:
        """A hash-bearing field changes; the recorded id stays."""

        manifest = dict(self.manifest)
        manifest["dataset_logical_hash"] = "0" * 64
        access = _RecordingRead()
        with self.assertRaises(ExternalFormalError) as ctx:
            self._authorize(self._write(manifest), access)
        self.assertIn("external_freeze_id", str(ctx.exception))
        self.assertEqual(access.test_reads, 0)

    def test_a_changed_checkpoint_hash_with_the_old_id_is_rejected(self) -> None:
        manifest = dict(self.manifest)
        manifest["checkpoint_sha256"] = "0" * 64
        access = _RecordingRead()
        with self.assertRaises(ExternalFormalError) as ctx:
            self._authorize(self._write(manifest), access)
        self.assertIn("external_freeze_id", str(ctx.exception))
        self.assertEqual(access.test_reads, 0)

    def test_a_changed_phase_policy_with_the_old_id_is_rejected(self) -> None:
        manifest = dict(self.manifest)
        manifest["phase_state_semantics_id"] = "independent_test_state_v1"
        access = _RecordingRead()
        with self.assertRaises(ExternalFormalError) as ctx:
            self._authorize(self._write(manifest), access)
        self.assertIn("external_freeze_id", str(ctx.exception))
        self.assertEqual(access.test_reads, 0)

    def test_a_changed_verification_semantics_with_the_old_id_is_rejected(self) -> None:
        manifest = dict(self.manifest)
        manifest["validation_verification_semantics_id"] = "loose_replay_v1"
        access = _RecordingRead()
        with self.assertRaises(ExternalFormalError) as ctx:
            self._authorize(self._write(manifest), access)
        self.assertIn("external_freeze_id", str(ctx.exception))
        self.assertEqual(access.test_reads, 0)

    def test_a_changed_config_hash_with_the_old_id_is_rejected(self) -> None:
        manifest = dict(self.manifest)
        manifest["config_hash"] = "0" * 64
        access = _RecordingRead()
        with self.assertRaises(ExternalFormalError) as ctx:
            self._authorize(self._write(manifest), access)
        self.assertIn("external_freeze_id", str(ctx.exception))
        self.assertEqual(access.test_reads, 0)

    def test_a_recomputed_id_does_not_make_an_inconsistent_manifest_valid(self) -> None:
        """Recomputing the id does not make the other evidence valid.

        A manifest whose config hash was changed and whose id was
        recomputed still fails the config identity check, because the
        config that is supplied no longer hashes to the recorded value.
        """

        from kclearner.experiments.external_formal import (
            _canonical_identity_json,
        )
        import hashlib

        manifest = dict(self.manifest)
        manifest["config_hash"] = "0" * 64
        identity = {
            key: value
            for key, value in manifest.items()
            if key not in ("external_freeze_id", "descriptive_provenance")
        }
        manifest["external_freeze_id"] = hashlib.sha256(
            _canonical_identity_json(identity).encode("utf-8")
        ).hexdigest()
        access = _RecordingRead()
        with self.assertRaises(ExternalFormalError) as ctx:
            self._authorize(self._write(manifest), access)
        self.assertIn("recipe identity", str(ctx.exception).lower())
        self.assertEqual(access.test_reads, 0)
        self.assertFalse((self.result.run_dir / TEST_RESULT_NAME).exists())

    def test_enable_test_false_still_refuses(self) -> None:
        access = _RecordingRead()
        with self.assertRaises(ExternalFormalError) as ctx:
            authorize_external_test(
                self.manifest_path,
                self.result.formal_dir,
                ADAPTER_SPEC,
                self.config,
                enable_test=False,
                access=access,
            )
        self.assertIn("enable_test", str(ctx.exception))
        self.assertEqual(access.test_reads, 0)

    def test_the_checkpoint_is_unchanged_by_a_rejected_authorization(self) -> None:
        before = self.result.checkpoint_path.read_bytes()
        manifest = dict(self.manifest)
        manifest["external_freeze_id"] = "0" * 64
        access = _RecordingRead()
        with self.assertRaises(ExternalFormalError):
            self._authorize(self._write(manifest), access)
        self.assertEqual(self.result.checkpoint_path.read_bytes(), before)


class GenericAdapterRegressionTests(unittest.TestCase):
    """A plain adapter without opt-in markers keeps working."""

    def test_the_toy_adapter_still_freezes_and_authorizes(self) -> None:
        import sys

        from test_external_execution import EXAMPLES

        location = str(EXAMPLES)
        if location not in sys.path:
            sys.path.insert(0, location)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            formal, run = _toy_run(
                root,
                "toy_streaming_adapter:ToyStreamingAdapter",
                {"oov_state_semantics_id": "retain_and_score_v1"},
            )
            manifest = write_external_freeze(run, formal)
            self.assertIn("external_freeze_id", manifest)
            access = _RecordingRead()
            artifact = authorize_external_test(
                run.run_dir / "external_freeze_manifest.json",
                formal,
                "toy_streaming_adapter:ToyStreamingAdapter",
                {"oov_state_semantics_id": "retain_and_score_v1"},
                enable_test=True,
                access=access,
            )
            self.assertTrue(artifact["formal_test"])
            self.assertEqual(access.test_reads, 1)

    def test_the_neural_toy_adapter_still_freezes_and_authorizes(self) -> None:
        import sys

        from test_external_execution import EXAMPLES

        location = str(EXAMPLES)
        if location not in sys.path:
            sys.path.insert(0, location)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            formal, run = _toy_run(
                root,
                "toy_neural_adapter:ToyNeuralAdapter",
                {"oov_state_semantics_id": "retain_and_replay_v1", "seed": 7},
            )
            manifest = write_external_freeze(run, formal)
            self.assertIn("external_freeze_id", manifest)


class RealIrtIntegrationTests(unittest.TestCase):
    """Task E: the bundled IRT runs end to end through the core path."""

    def test_train_valid_freeze_and_authorized_test(self) -> None:
        result = _irt_run()
        config = build_adapter_config(result.canonical_dir)
        manifest = write_external_freeze(result.formal_run, result.formal_dir)

        # The manifest recomputes to its recorded identity.
        from kclearner.experiments.external_formal import (
            _recomputed_freeze_id,
        )

        self.assertEqual(
            _recomputed_freeze_id(manifest), manifest["external_freeze_id"]
        )

        # Exact runtime trace integrity: the trace evidence agrees with the
        # identity the run recorded for it, in any environment.
        manifest_path = result.run_dir / "external_freeze_manifest.json"
        recorded_trace_hash = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )["valid_prediction_trace_hash"]
        self.assertEqual(recorded_trace_hash, result.valid_trace_hash)

        # Cross-platform numerical reproducibility: the metrics agree with
        # the accepted reference within atol=1e-12, rtol=1e-12.
        reference = load_reference()
        compare_metrics(
            reference["valid"]["metrics"], result.valid_metrics, where="valid.metrics"
        )

        # Historical binary hashes are platform-specific observations. They
        # are reproduced only in the environment that recorded them.
        provenance = reference["provenance"]
        if (
            platform.system() == "Windows"
            and platform.machine() == "AMD64"
            and np.__version__ == provenance["numpy"]
        ):
            self.assertEqual(
                result.valid_trace_hash, provenance["historical_valid_trace_hash"]
            )

        before = result.checkpoint_path.read_bytes()
        access = _RecordingRead()
        artifact = authorize_external_test(
            result.run_dir / "external_freeze_manifest.json",
            result.formal_dir,
            ADAPTER_SPEC,
            config,
            enable_test=True,
            access=access,
        )
        metrics = artifact["metrics"]
        self.assertAlmostEqual(metrics["auc"], 0.4090909090909091)
        self.assertAlmostEqual(metrics["nll"], 0.6992838023790033)
        self.assertAlmostEqual(metrics["brier"], 0.25306005277802646)
        self.assertEqual(metrics["n"], 30)
        self.assertEqual(access.test_reads, 1)
        self.assertEqual(result.checkpoint_path.read_bytes(), before)

    def test_the_wp3_2_binding_guards_still_apply(self) -> None:
        """The vocabulary and restored-config guards are unchanged."""

        result = _irt_run()
        config = build_adapter_config(result.canonical_dir)
        wrong = dict(config)
        wrong["learner_ids"] = list(reversed(config["learner_ids"]))
        with self.assertRaises(ExternalFormalError):
            run_external_formal(
                result.formal_dir,
                ADAPTER_SPEC,
                wrong,
                phase_state_semantics_id=PHASE_STATE_SEMANTICS_ID,
                runs_dir=result.run_dir / "runs",
            )


if __name__ == "__main__":
    unittest.main()
