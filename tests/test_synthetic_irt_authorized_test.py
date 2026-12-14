"""Authorized synthetic TEST evaluation with the real bundled IRT model.

These tests exercise the existing
:func:`kclearner.experiments.external_formal.authorize_external_test` on a
synthetic dataset, through the WP2.4B driver.

No real data is read. The synthetic TEST role file is written during data
preparation. It is opened only after an explicit authorization, and the
negative cases assert that the file is not opened when the authorization
refuses.

The negative cases use the real API. Nothing is monkeypatched and no
provenance is fabricated.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from kclearner.examples.irt_streaming_adapter import IRTStreamingAdapter
from kclearner.examples.synthetic_irt_workflow import (
    ADAPTER_SPEC,
    PHASE_STATE_SEMANTICS_ID,
    TEST_ROLE_FILE,
    SyntheticFormalResult,
    authorize_synthetic_test,
    freeze_synthetic_irt,
    preflight_adapter_config,
    run_synthetic_irt_formal,
)
from kclearner.experiments.external_evidence import (
    canonical_metric_json,
    valid_prediction_trace_hash,
)
from kclearner.experiments.external_formal import (
    ExternalFormalError,
    _align_and_score,
    _replay_valid,
    _rows_for_role,
    _score_test,
    authorize_external_test,
)


class _Authorized:
    """One cached formal run, its freeze, and its authorized TEST."""

    result: SyntheticFormalResult | None = None
    test: object | None = None
    workspace: TemporaryDirectory | None = None


def _authorized():
    if _Authorized.result is None:
        _Authorized.workspace = TemporaryDirectory()
        _Authorized.result = run_synthetic_irt_formal(_Authorized.workspace.name)
        freeze_synthetic_irt(_Authorized.result)
        _Authorized.test = authorize_synthetic_test(_Authorized.result, enable_test=True)
    return _Authorized.result, _Authorized.test


class _IsolatedRunCase(unittest.TestCase):
    """A base case that gives each test its own disposable formal run.

    The negative cases tamper with the checkpoint, the freeze manifest, and
    the TEST role file on disk. Each test therefore needs a directory that
    no other test shares.
    """

    def setUp(self) -> None:
        self._workspace = TemporaryDirectory()
        self.addCleanup(self._workspace.cleanup)
        self.result = run_synthetic_irt_formal(self._workspace.name)
        freeze_synthetic_irt(self.result)


def _copy_for_tampering(case: _IsolatedRunCase) -> tuple[Path, Path, Path]:
    """Copy the formal directory and run directory into a scratch area.

    The persistent WP2.4A artifacts are never modified. The copy's freeze
    manifest is repointed at the copied checkpoint so the copy is what the
    authorization actually checks.
    """

    scratch = Path(case._workspace.name) / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    work_formal = scratch / "formal"
    work_run = scratch / "run"
    shutil.copytree(case.result.formal_dir, work_formal)
    shutil.copytree(case.result.run_dir, work_run)
    freeze_path = work_run / "external_freeze_manifest.json"
    manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
    manifest["checkpoint_path"] = str(work_run / "checkpoint_train_only.json")
    freeze_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return work_formal, work_run, freeze_path


class AuthorizedTestPositiveTests(unittest.TestCase):
    """D1: an authorized synthetic TEST evaluation completes."""

    def test_the_default_refuses_to_authorize(self) -> None:
        result, _test = _authorized()
        with self.assertRaises(ExternalFormalError) as ctx:
            authorize_synthetic_test(result)
        self.assertIn("enable_test", str(ctx.exception))

    def test_the_test_result_artifact_is_written(self) -> None:
        _result, test = _authorized()
        self.assertTrue(test.artifact_path.is_file())
        self.assertEqual(test.artifact_path.name, "external_test_result.json")

    def test_the_test_result_binds_the_freeze_identity(self) -> None:
        result, test = _authorized()
        manifest = json.loads(
            (result.run_dir / "external_freeze_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(test.freeze_id, manifest["external_freeze_id"])
        self.assertEqual(test.artifact["external_freeze_id"], manifest["external_freeze_id"])

    def test_the_test_result_declares_the_phase_policy(self) -> None:
        _result, test = _authorized()
        self.assertEqual(test.phase_state_semantics_id, PHASE_STATE_SEMANTICS_ID)
        self.assertEqual(test.artifact["phase_state_semantics_id"], PHASE_STATE_SEMANTICS_ID)

    def test_the_test_result_is_not_a_publication(self) -> None:
        _result, test = _authorized()
        self.assertFalse(test.artifact["publication"])
        self.assertTrue(test.artifact["formal_test"])

    def test_the_test_row_counts_are_reported(self) -> None:
        _result, test = _authorized()
        self.assertEqual(test.total_rows, 36)
        self.assertEqual(test.metric_eligible_rows, 30)
        self.assertEqual(test.metric_ineligible_rows, 6)
        self.assertEqual(test.artifact["prediction_count"], 36)

    def test_the_test_metrics_are_present(self) -> None:
        _result, test = _authorized()
        for key in ("auc", "nll", "brier"):
            self.assertIn(key, test.metrics)
            self.assertIsNotNone(test.metrics[key])
        self.assertEqual(test.metrics["n"], 30)

    def test_the_test_metrics_are_reproducible_across_runs(self) -> None:
        _first, first = _authorized()
        with TemporaryDirectory() as tmp:
            second_result = run_synthetic_irt_formal(tmp)
            freeze_synthetic_irt(second_result)
            second = authorize_synthetic_test(second_result, enable_test=True)
        self.assertEqual(first.metrics, second.metrics)
        self.assertEqual(first.total_rows, second.total_rows)

    def test_the_train_only_checkpoint_is_not_overwritten(self) -> None:
        result, test = _authorized()
        self.assertTrue(test.checkpoint_bytes_unchanged)
        digest = hashlib.sha256(result.checkpoint_path.read_bytes()).hexdigest()
        self.assertEqual(digest, result.checkpoint_sha256)
        self.assertEqual(test.checkpoint_sha256, result.checkpoint_sha256)

    def test_the_test_role_file_is_opened_only_after_authorization(self) -> None:
        _result, test = _authorized()
        self.assertIn(TEST_ROLE_FILE, test.test_files_read)


class PhaseStatePolicyTests(unittest.TestCase):
    """D2: the TEST phase starts from the state the policy declares."""

    def setUp(self) -> None:
        self._workspace = TemporaryDirectory()
        self.addCleanup(self._workspace.cleanup)
        self.result = run_synthetic_irt_formal(self._workspace.name)
        self.freeze = freeze_synthetic_irt(self.result)
        self.config = dict(self.result.valid_record["config"])
        self.declaration = json.loads(
            (self.result.formal_dir / "declaration.json").read_text(encoding="utf-8")
        )

    def _rows(self, role):
        from kclearner.experiments.external_formal import FileRead

        return _rows_for_role(self.result.formal_dir, self.declaration, role, FileRead())

    def test_the_train_only_restore_reproduces_the_frozen_state(self) -> None:
        """The restore must give the state the frozen run produced.

        The checkpoint holds the TRAIN-only parameters. The restore must
        reproduce them exactly, so the frozen VALID evidence can be
        reproduced from it. The item difficulty is non-zero because TRAIN
        updates it; the restore must keep those TRAIN-time values.
        """

        adapter = IRTStreamingAdapter(dict(self.config))
        adapter.load_state(self.result.checkpoint_path)
        self.assertEqual(adapter.model.theta.shape, (6,))
        self.assertEqual(adapter.model.b.shape, (8,))
        self.assertEqual(adapter.model.r_post.shape, (6, 4))
        # TRAIN updated the global item difficulty. The restore keeps it.
        self.assertFalse((adapter.model.b == 0).all())

    def test_the_valid_replay_matches_the_frozen_evidence(self) -> None:
        adapter = IRTStreamingAdapter(dict(self.config))
        adapter.load_state(self.result.checkpoint_path)
        valid_rows = self._rows("valid")
        aligned, metrics = _align_and_score(valid_rows, _replay_valid(adapter, valid_rows))
        trace_hash = valid_prediction_trace_hash(
            tuple((row["interaction_id"], float(row["probability"])) for row in aligned)
        )
        self.assertEqual(trace_hash, self.freeze.manifest["valid_prediction_trace_hash"])
        self.assertEqual(
            canonical_metric_json(metrics),
            self.freeze.manifest["valid_metric_evidence"],
        )

    def test_the_valid_replay_changes_the_learner_state(self) -> None:
        """The state must actually move, or the policy would not be testable."""

        adapter = IRTStreamingAdapter(dict(self.config))
        adapter.load_state(self.result.checkpoint_path)
        before = adapter.model.theta.copy()
        _replay_valid(adapter, self._rows("valid"))
        after = adapter.model.theta
        self.assertFalse((before == after).all())
        self.assertGreater(float(abs(after - before).max()), 0.0)

    def test_the_two_phase_policies_give_different_test_predictions(self) -> None:
        """A minimal case that distinguishes the two declared policies.

        The point is that the TEST evaluation cannot pass merely because the
        VALID state happened not to change. The two policies must differ.
        """

        test_rows = self._rows("test")

        # Policy A: replay_valid_before_test_v1. Continue from post-VALID.
        adapter_a = IRTStreamingAdapter(dict(self.config))
        adapter_a.load_state(self.result.checkpoint_path)
        _replay_valid(adapter_a, self._rows("valid"))
        predictions_a = _score_test(adapter_a, test_rows)

        # Policy B: independent_test_state_v1. Restore TRAIN-only, no VALID.
        adapter_b = IRTStreamingAdapter(dict(self.config))
        adapter_b.load_state(self.result.checkpoint_path)
        predictions_b = _score_test(adapter_b, test_rows)

        self.assertNotEqual(predictions_a, predictions_b)

    def test_the_authorized_test_matches_the_declared_policy_execution(self) -> None:
        """The authorized artifact must match a direct model execution.

        The direct execution restores the TRAIN-only checkpoint, performs
        the exact VALID replay, and then scores TEST from that state.
        """

        test_rows = self._rows("test")
        adapter = IRTStreamingAdapter(dict(self.config))
        adapter.load_state(self.result.checkpoint_path)
        _replay_valid(adapter, self._rows("valid"))
        aligned, metrics = _align_and_score(test_rows, _score_test(adapter, test_rows))

        authorized = authorize_synthetic_test(self.result, enable_test=True)
        self.assertEqual(authorized.metrics, metrics)
        self.assertEqual(
            authorized.artifact["first_probability"], aligned[0]["probability"]
        )

    def test_the_test_phase_does_not_update_the_global_item_difficulty(self) -> None:
        adapter = IRTStreamingAdapter(dict(self.config))
        adapter.load_state(self.result.checkpoint_path)
        _replay_valid(adapter, self._rows("valid"))
        b_before = adapter.model.b.copy()
        _score_test(adapter, self._rows("test"))
        self.assertTrue((b_before == adapter.model.b).all())

    def test_the_valid_phase_does_not_update_the_global_item_difficulty(self) -> None:
        adapter = IRTStreamingAdapter(dict(self.config))
        adapter.load_state(self.result.checkpoint_path)
        b_before = adapter.model.b.copy()
        _replay_valid(adapter, self._rows("valid"))
        self.assertTrue((b_before == adapter.model.b).all())

    def test_the_metric_ineligible_rows_still_participate_in_execution(self) -> None:
        """Ineligible rows must be executed, not skipped."""

        test_rows = self._rows("test")
        ineligible = [row for row in test_rows if not row.metric_mask]
        self.assertEqual(len(ineligible), 6)
        adapter = IRTStreamingAdapter(dict(self.config))
        adapter.load_state(self.result.checkpoint_path)
        _replay_valid(adapter, self._rows("valid"))
        predictions = _score_test(adapter, test_rows)
        self.assertEqual(len(predictions), len(test_rows))


class AuthorizedTestNegativeTests(_IsolatedRunCase):
    """D3: the authorization refuses every invalid state."""

    def test_the_missing_enable_test_flag_is_refused(self) -> None:
        with self.assertRaises(ExternalFormalError) as ctx:
            authorize_synthetic_test(self.result)
        self.assertIn("enable_test", str(ctx.exception))

    def test_a_tampered_freeze_identity_is_refused(self) -> None:
        freeze_path = self.result.run_dir / "external_freeze_manifest.json"
        manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
        manifest["external_freeze_id"] = "0" * 64
        freeze_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with self.assertRaises(ExternalFormalError) as ctx:
            authorize_synthetic_test(self.result, enable_test=True)
        self.assertIn("freeze_id", str(ctx.exception).lower())

    def test_a_tampered_checkpoint_is_refused(self) -> None:
        work_formal, work_run, freeze_path = _copy_for_tampering(self)
        data = bytearray((work_run / "checkpoint_train_only.json").read_bytes())
        data[-1] ^= 0xFF
        (work_run / "checkpoint_train_only.json").write_bytes(bytes(data))
        with self.assertRaises(ExternalFormalError) as ctx:
            authorize_external_test(
                freeze_path,
                work_formal,
                ADAPTER_SPEC,
                dict(self.result.valid_record["config"]),
                enable_test=True,
            )
        self.assertIn("checkpoint", str(ctx.exception).lower())

    def test_a_config_that_differs_from_the_recorded_hash_is_refused(self) -> None:
        config = dict(self.result.valid_record["config"])
        config["theta_lr"] = 0.5
        with self.assertRaises(ValueError) as ctx:
            authorize_synthetic_test(self.result, enable_test=True, config=config)
        self.assertIn("config hash", str(ctx.exception).lower())

    def test_a_permuted_vocabulary_is_refused_by_the_preflight(self) -> None:
        config = dict(self.result.valid_record["config"])
        config["learner_ids"] = list(reversed(config["learner_ids"]))
        with self.assertRaises(ValueError):
            preflight_adapter_config(self.result.formal_dir, config)

    def test_a_permuted_vocabulary_is_refused_by_the_authorization(self) -> None:
        config = dict(self.result.valid_record["config"])
        config["learner_ids"] = list(reversed(config["learner_ids"]))
        with self.assertRaises(ValueError):
            authorize_synthetic_test(self.result, enable_test=True, config=config)

    def test_a_changed_implementation_identity_is_refused(self) -> None:
        work_formal, work_run, freeze_path = _copy_for_tampering(self)
        manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
        manifest["implementation_hash"] = "0" * 64
        freeze_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with self.assertRaises(ExternalFormalError) as ctx:
            authorize_external_test(
                freeze_path,
                work_formal,
                ADAPTER_SPEC,
                dict(self.result.valid_record["config"]),
                enable_test=True,
            )
        message = str(ctx.exception).lower()
        # WP3.3 added the freeze identity recomputation, which now stops
        # the tampered manifest before the per-field evidence check.
        self.assertTrue(
            "external_freeze_id" in message or "implementation" in message,
            message,
        )

    def test_a_changed_valid_trace_hash_is_refused(self) -> None:
        work_formal, work_run, freeze_path = _copy_for_tampering(self)
        manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
        manifest["valid_prediction_trace_hash"] = "0" * 64
        freeze_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with self.assertRaises(ExternalFormalError) as ctx:
            authorize_external_test(
                freeze_path,
                work_formal,
                ADAPTER_SPEC,
                dict(self.result.valid_record["config"]),
                enable_test=True,
            )
        message = str(ctx.exception).lower()
        # WP3.3 added the freeze identity recomputation, which now stops
        # the tampered manifest before the per-field evidence check.
        self.assertTrue(
            "external_freeze_id" in message or "trace" in message,
            message,
        )

    def test_a_changed_valid_metric_evidence_is_refused(self) -> None:
        work_formal, work_run, freeze_path = _copy_for_tampering(self)
        manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
        manifest["valid_metric_evidence"] = json.dumps(
            {
                "evidence_version": "external_valid_metric_evidence_v1",
                "nll": 0.0,
                "brier": 0.0,
                "auc": 0.0,
                "n": 36,
            },
            sort_keys=True,
        )
        freeze_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with self.assertRaises(ExternalFormalError) as ctx:
            authorize_external_test(
                freeze_path,
                work_formal,
                ADAPTER_SPEC,
                dict(self.result.valid_record["config"]),
                enable_test=True,
            )
        message = str(ctx.exception).lower()
        # WP3.3 added the freeze identity recomputation, which now stops
        # the tampered manifest before the per-field evidence check.
        self.assertTrue(
            "external_freeze_id" in message or "metric evidence" in message,
            message,
        )

    def test_a_changed_test_commitment_is_refused(self) -> None:
        work_formal, work_run, freeze_path = _copy_for_tampering(self)
        path = work_formal / TEST_ROLE_FILE
        lines = path.read_text(encoding="utf-8").splitlines()
        row = json.loads(lines[0])
        row["correct"] = 1 - int(row["correct"])
        lines[0] = json.dumps(row, sort_keys=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaises(ExternalFormalError) as ctx:
            authorize_external_test(
                freeze_path,
                work_formal,
                ADAPTER_SPEC,
                dict(self.result.valid_record["config"]),
                enable_test=True,
            )
        self.assertIn("TEST split content mismatch", str(ctx.exception))

    def test_a_changed_dataset_identity_is_refused(self) -> None:
        work_formal, work_run, freeze_path = _copy_for_tampering(self)
        manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
        manifest["dataset_logical_hash"] = "0" * 64
        freeze_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with self.assertRaises(ExternalFormalError) as ctx:
            authorize_external_test(
                freeze_path,
                work_formal,
                ADAPTER_SPEC,
                dict(self.result.valid_record["config"]),
                enable_test=True,
            )
        message = str(ctx.exception).lower()
        # WP3.3 added the freeze identity recomputation. The tampered field
        # is hash-bearing, so the manifest no longer recomputes to its
        # recorded identity and the authorization stops there.
        self.assertTrue(
            "external_freeze_id" in message or "dataset" in message,
            message,
        )

    def test_a_changed_config_hash_is_refused_by_the_core_api(self) -> None:
        """The core API does compare the config hash with the freeze.

        This is the answer to the WP2.4A question: the authorization
        *does* reject a configuration whose content does not match the
        recorded config hash.

        WP3.3 added the freeze identity recomputation. The tampered
        ``config_hash`` is hash-bearing, so the manifest no longer
        recomputes to its recorded ``external_freeze_id`` and the
        authorization stops at that check. The independent config identity
        check still refuses it when the identity is recomputed.
        """

        work_formal, work_run, freeze_path = _copy_for_tampering(self)
        manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
        manifest["config_hash"] = "0" * 64
        freeze_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        with self.assertRaises(ExternalFormalError) as ctx:
            authorize_external_test(
                freeze_path,
                work_formal,
                ADAPTER_SPEC,
                dict(self.result.valid_record["config"]),
                enable_test=True,
            )
        message = str(ctx.exception).lower()
        self.assertTrue(
            "external_freeze_id" in message or "recipe identity" in message,
            message,
        )

    def test_a_permuted_vocabulary_is_refused_by_the_core_api(self) -> None:
        """The core API rejects a permuted vocabulary through the config hash."""

        work_formal, work_run, freeze_path = _copy_for_tampering(self)
        config = dict(self.result.valid_record["config"])
        config["learner_ids"] = list(reversed(config["learner_ids"]))
        with self.assertRaises(ExternalFormalError) as ctx:
            authorize_external_test(
                freeze_path, work_formal, ADAPTER_SPEC, config, enable_test=True
            )
        self.assertIn("recipe identity", str(ctx.exception))


class TestAccessControlTests(_IsolatedRunCase):
    """D4: the TEST rows are not read before the authorization succeeds."""

    def test_an_unauthorized_call_does_not_read_the_test_rows(self) -> None:
        from kclearner.experiments.external_formal import FileRead

        reader = _CountingRead(FileRead())
        with self.assertRaises(ExternalFormalError):
            authorize_external_test(
                self.result.run_dir / "external_freeze_manifest.json",
                self.result.formal_dir,
                ADAPTER_SPEC,
                dict(self.result.valid_record["config"]),
                enable_test=False,
                access=reader,
            )
        self.assertEqual(reader.test_reads, 0)

    def test_an_invalid_checkpoint_is_refused_before_the_test_rows_are_read(self) -> None:
        from kclearner.experiments.external_formal import FileRead

        work_formal, work_run, freeze_path = _copy_for_tampering(self)
        data = bytearray((work_run / "checkpoint_train_only.json").read_bytes())
        data[-1] ^= 0xFF
        (work_run / "checkpoint_train_only.json").write_bytes(bytes(data))
        reader = _CountingRead(FileRead())
        with self.assertRaises(ExternalFormalError):
            authorize_external_test(
                freeze_path,
                work_formal,
                ADAPTER_SPEC,
                dict(self.result.valid_record["config"]),
                enable_test=True,
                access=reader,
            )
        self.assertEqual(reader.test_reads, 0)

    def test_an_invalid_config_is_refused_before_the_test_rows_are_read(self) -> None:
        from kclearner.experiments.external_formal import FileRead

        work_formal, work_run, freeze_path = _copy_for_tampering(self)
        manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
        manifest["config_hash"] = "0" * 64
        freeze_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        reader = _CountingRead(FileRead())
        with self.assertRaises(ExternalFormalError):
            authorize_external_test(
                freeze_path,
                work_formal,
                ADAPTER_SPEC,
                dict(self.result.valid_record["config"]),
                enable_test=True,
                access=reader,
            )
        self.assertEqual(reader.test_reads, 0)

    def test_an_invalid_valid_evidence_is_refused_before_the_test_rows_are_read(self) -> None:
        from kclearner.experiments.external_formal import FileRead

        work_formal, work_run, freeze_path = _copy_for_tampering(self)
        manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
        manifest["valid_prediction_trace_hash"] = "0" * 64
        freeze_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        reader = _CountingRead(FileRead())
        with self.assertRaises(ExternalFormalError):
            authorize_external_test(
                freeze_path,
                work_formal,
                ADAPTER_SPEC,
                dict(self.result.valid_record["config"]),
                enable_test=True,
                access=reader,
            )
        self.assertEqual(reader.test_reads, 0)

    def test_a_broken_test_commitment_reads_the_rows_but_scores_nothing(self) -> None:
        """The commitment check needs the rows, so they may be read.

        The evaluation must not proceed past the commitment check.
        """

        from kclearner.experiments.external_formal import FileRead

        work_formal, work_run, freeze_path = _copy_for_tampering(self)
        path = work_formal / TEST_ROLE_FILE
        lines = path.read_text(encoding="utf-8").splitlines()
        row = json.loads(lines[0])
        row["correct"] = 1 - int(row["correct"])
        lines[0] = json.dumps(row, sort_keys=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        reader = _CountingRead(FileRead())
        with self.assertRaises(ExternalFormalError):
            authorize_external_test(
                freeze_path,
                work_formal,
                ADAPTER_SPEC,
                dict(self.result.valid_record["config"]),
                enable_test=True,
                access=reader,
            )
        self.assertGreater(reader.test_reads, 0)
        self.assertFalse((work_run / "external_test_result.json").exists())

    def test_an_authorized_run_produces_the_test_result(self) -> None:
        result = authorize_synthetic_test(self.result, enable_test=True)
        self.assertTrue(result.artifact_path.is_file())
        self.assertIn(TEST_ROLE_FILE, result.test_files_read)


class _CountingRead:
    """A ``FileRead`` that counts the TEST role file reads."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.test_reads = 0

    def read_text(self, path: Path) -> str:
        if Path(path).name == TEST_ROLE_FILE:
            self.test_reads += 1
        return self._inner.read_text(path)

    def read_bytes(self, path: Path) -> bytes:
        if Path(path).name == TEST_ROLE_FILE:
            self.test_reads += 1
        return self._inner.read_bytes(path)


if __name__ == "__main__":
    unittest.main()
