"""Task F -- protocol identity and actual execution integration.

This module verifies that the corrected problem-OOV execution semantics are
reachable through the **actual public entry points**, and that the
applicable identity chain distinguishes the historical and the corrected
semantics.

The checks are:

* protocol selection through the packaged protocol resources;
* run-config resolution and the resulting config hash;
* freeze identity binding of the problem-OOV semantics;
* TEST authorization rejection when the requested semantics do not match
  the frozen semantics, with no TEST read and no TEST result;
* checkpoint continuation across the two semantics, with an unchanged
  native checkpoint format.

No real dataset, no real checkpoint, and no private historical asset is
read here. Every artifact is a small synthetic temporary file.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kclearner.experiments.config import (
    RunConfig,
    resolve_run,
    validate_protocol,
)
from kclearner.experiments.evaluate import EvaluateError, run_evaluation
from kclearner.experiments.freeze import (
    FreezeError,
    freeze_id_for,
    load_freeze_manifest,
    make_identity,
)
from kclearner.models.irt import IRTModel
from kclearner.problem_oov_semantics import (
    LEGACY_PROBLEM_OOV_SEMANTICS_ID,
    NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
    ProblemOOVSemanticsError,
    resolve_problem_oov_semantics_id,
)
from kclearner.protocols import ALL_PROTOCOL_RESOURCE_PATHS, protocol_text


# --------------------------------------------------------------------------
# Protocol selection
# --------------------------------------------------------------------------

class TestProtocolSelection(unittest.TestCase):
    def test_historical_protocol_resource_is_present_and_unchanged(self) -> None:
        self.assertIn("assistments2017", ALL_PROTOCOL_RESOURCE_PATHS)
        payload = json.loads(protocol_text("assistments2017"))
        self.assertEqual(payload["protocol_id"], "ASSISTMENTS2017_MAIN_V1")

    def test_corrected_protocol_resource_is_present(self) -> None:
        self.assertIn("assistments2017_oov_neutral", ALL_PROTOCOL_RESOURCE_PATHS)
        payload = json.loads(protocol_text("assistments2017_oov_neutral"))
        self.assertEqual(
            payload["protocol_id"], "ASSISTMENTS2017_MAIN_V1_OOV_NEUTRAL_V1"
        )

    def test_corrected_protocol_declares_the_corrected_semantics(self) -> None:
        payload = json.loads(protocol_text("assistments2017_oov_neutral"))
        semantics = payload["execution_semantics"]["problem_oov_semantics_id"]
        self.assertEqual(semantics, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)

    def test_historical_protocol_keeps_the_historical_semantics(self) -> None:
        payload = json.loads(protocol_text("assistments2017"))
        block = payload.get("execution_semantics") or {}
        self.assertNotEqual(
            block.get("problem_oov_semantics_id"), NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )

    def test_the_two_protocol_resources_are_different_documents(self) -> None:
        historical = protocol_text("assistments2017")
        corrected = protocol_text("assistments2017_oov_neutral")
        self.assertNotEqual(historical, corrected)

    def test_both_protocols_validate(self) -> None:
        for key in ("assistments2017", "assistments2017_oov_neutral"):
            with self.subTest(key=key):
                payload = json.loads(protocol_text(key))
                validate_protocol(payload, dataset="assistments2017")

    def test_unknown_semantics_identifier_is_rejected(self) -> None:
        payload = json.loads(protocol_text("assistments2017"))
        payload["execution_semantics"] = {"problem_oov_semantics_id": "bogus_v9"}
        with self.assertRaises(Exception) as ctx:
            validate_protocol(payload, dataset="assistments2017")
        self.assertIn("bogus_v9", str(ctx.exception))


# --------------------------------------------------------------------------
# Run-config resolution
# --------------------------------------------------------------------------

class TestRunConfigResolution(unittest.TestCase):
    def _protocol(self, key: str) -> dict:
        return json.loads(protocol_text(key))

    def test_historical_protocol_resolves_to_the_historical_semantics(self) -> None:
        config = resolve_run(self._protocol("assistments2017"), "irt")
        self.assertEqual(
            config.problem_oov_semantics_id, LEGACY_PROBLEM_OOV_SEMANTICS_ID
        )

    def test_corrected_protocol_resolves_to_the_corrected_semantics(self) -> None:
        config = resolve_run(self._protocol("assistments2017_oov_neutral"), "irt")
        self.assertEqual(
            config.problem_oov_semantics_id, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )

    def test_the_two_protocols_produce_different_run_ids(self) -> None:
        historical = resolve_run(self._protocol("assistments2017"), "irt")
        corrected = resolve_run(self._protocol("assistments2017_oov_neutral"), "irt")
        self.assertNotEqual(historical.run_id, corrected.run_id)

    def test_the_two_protocols_produce_different_config_hashes(self) -> None:
        historical = resolve_run(self._protocol("assistments2017"), "irt")
        corrected = resolve_run(self._protocol("assistments2017_oov_neutral"), "irt")
        self.assertNotEqual(historical.config_hash(), corrected.config_hash())

    def test_the_semantics_identifier_is_part_of_the_config_dict(self) -> None:
        config = resolve_run(self._protocol("assistments2017_oov_neutral"), "irt")
        payload = config.to_dict()
        self.assertIn("problem_oov_semantics_id", payload)
        self.assertEqual(
            payload["problem_oov_semantics_id"], NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )

    def test_an_explicit_override_selects_the_semantics(self) -> None:
        config = resolve_run(
            self._protocol("assistments2017"),
            "irt",
            problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
        )
        self.assertEqual(
            config.problem_oov_semantics_id, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )

    def test_an_unknown_override_is_rejected(self) -> None:
        with self.assertRaises(ProblemOOVSemanticsError):
            resolve_run(
                self._protocol("assistments2017"),
                "irt",
                problem_oov_semantics_id="bogus_v9",
            )

    def test_the_config_hash_covers_the_semantics(self) -> None:
        base = resolve_run(self._protocol("assistments2017"), "irt")
        overridden = resolve_run(
            self._protocol("assistments2017"),
            "irt",
            problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
        )
        self.assertNotEqual(base.config_hash(), overridden.config_hash())


# --------------------------------------------------------------------------
# Freeze identity binding
# --------------------------------------------------------------------------

def _identity(semantics: str) -> dict:
    return make_identity(
        dataset_id="assistments2017",
        protocol_id="ASSISTMENTS2017_MAIN_V1",
        preprocessing_version="assistments_main_v1",
        dataset_logical_hash="d" * 64,
        cohort_hash="c" * 64,
        item_vocabulary_hash="i" * 64,
        kc_vocabulary_hash="k" * 64,
        model="irt",
        family="psychometric",
        kc_aware=False,
        recipe_hash_value="r" * 64,
        seed=42,
        seed_role="single",
        checkpoint_sha256="s" * 64,
        checkpoint_format="native_state_v1",
        valid_metrics={"nll": 0.5, "brier": 0.25, "auc": 0.6},
        valid_global_metrics={"nll": 0.5, "brier": 0.25, "auc": 0.6},
        replay_required=True,
        tolerance=1e-9,
        problem_oov_semantics_id=semantics,
    )


class TestFreezeIdentityBinding(unittest.TestCase):
    def test_the_identity_records_the_semantics(self) -> None:
        identity = _identity(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        self.assertEqual(
            identity["problem_oov_semantics_id"], NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )

    def test_the_identity_defaults_to_the_historical_semantics(self) -> None:
        identity = make_identity(
            dataset_id="assistments2017",
            protocol_id="ASSISTMENTS2017_MAIN_V1",
            preprocessing_version="assistments_main_v1",
            dataset_logical_hash="d" * 64,
            cohort_hash="c" * 64,
            item_vocabulary_hash="i" * 64,
            kc_vocabulary_hash="k" * 64,
            model="irt",
            family="psychometric",
            kc_aware=False,
            recipe_hash_value="r" * 64,
            seed=42,
            seed_role="single",
            checkpoint_sha256="s" * 64,
            checkpoint_format="native_state_v1",
            valid_metrics=None,
            valid_global_metrics=None,
            replay_required=False,
            tolerance=None,
        )
        self.assertEqual(
            identity["problem_oov_semantics_id"], LEGACY_PROBLEM_OOV_SEMANTICS_ID
        )

    def test_the_two_semantics_produce_different_freeze_ids(self) -> None:
        historical = freeze_id_for(_identity(LEGACY_PROBLEM_OOV_SEMANTICS_ID))
        corrected = freeze_id_for(_identity(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID))
        self.assertNotEqual(historical, corrected)

    def test_a_tampered_semantics_field_changes_the_freeze_id(self) -> None:
        identity = _identity(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        before = freeze_id_for(identity)
        identity["problem_oov_semantics_id"] = LEGACY_PROBLEM_OOV_SEMANTICS_ID
        self.assertNotEqual(before, freeze_id_for(identity))

    def test_a_freeze_without_the_semantics_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "freeze_manifest.json"
            document = {
                "status": "complete",
                "identity": {
                    key: value
                    for key, value in _identity(
                        NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
                    ).items()
                    if key != "problem_oov_semantics_id"
                },
                "freeze_id": "0" * 64,
                "provenance": {},
            }
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(FreezeError) as ctx:
                load_freeze_manifest(path)
            self.assertIn("problem_oov_semantics_id", str(ctx.exception))

    def test_an_unknown_frozen_semantics_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "freeze_manifest.json"
            document = {
                "status": "complete",
                "identity": {
                    key: value
                    for key, value in _identity(
                        NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
                    ).items()
                    if key != "problem_oov_semantics_id"
                },
                "freeze_id": "0" * 64,
                "provenance": {},
            }
            document["identity"]["problem_oov_semantics_id"] = "bogus_v9"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(FreezeError):
                load_freeze_manifest(path)


# --------------------------------------------------------------------------
# TEST authorization
# --------------------------------------------------------------------------

class _RecordingRows:
    """A row provider that records whether TEST rows were requested."""

    def __init__(self) -> None:
        self.test_calls = 0

    def valid(self):
        return [], []

    def test(self):
        self.test_calls += 1
        return [], []


def _freeze_document(
    semantics: str,
    checkpoint_sha256: str,
) -> dict:
    identity = _identity(semantics)
    identity["checkpoint_sha256"] = checkpoint_sha256
    return {
        "status": "complete",
        "identity": identity,
        "freeze_id": freeze_id_for(identity),
        "provenance": {},
    }


class TestEvaluationAuthorization(unittest.TestCase):
    def _write(self, folder: Path, document: dict) -> Path:
        path = folder / "freeze_manifest.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def _checkpoint(self, folder: Path) -> tuple[Path, str]:
        from kclearner.data.ednet_corrected import file_sha256

        path = folder / "state.npz"
        model = IRTModel(n_students=1, n_problems=2, n_skills=1)
        model.save_state(path)
        return path, file_sha256(path)

    def _evaluate(self, freeze: Path, checkpoint: Path, semantics, rows) -> dict:
        identity = json.loads(freeze.read_text(encoding="utf-8"))["identity"]

        def replay(_rows, _masks):
            class _Score:
                headline = {"nll": 0.5, "brier": 0.25, "auc": 0.6}
                global_metrics = {"nll": 0.5, "brier": 0.25, "auc": 0.6}

                def __call__(self, _r, _m):
                    return {
                        "nll": 0.5,
                        "brier": 0.25,
                        "auc": 0.6,
                        "n": 0,
                        "global_metrics": self.global_metrics,
                    }

            return _Score()

        return run_evaluation(
            freeze,
            enable_test=True,
            dataset_logical_hash=identity["dataset_logical_hash"],
            checkpoint_path=checkpoint,
            recipe_hash_value=identity["recipe_hash"],
            seed=int(identity["seed"]),
            output_dir=freeze.parent / "out",
            valid_rows=rows.valid,
            test_rows=rows.test,
            replay=replay,
            neural_context=lambda: (lambda _r, _m: None),
            requested_oov_semantics_id=semantics,
        )

    def test_a_matching_semantics_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint, digest = self._checkpoint(root)
            freeze = self._write(
                root, _freeze_document(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID, digest)
            )
            rows = _RecordingRows()
            report = self._evaluate(
                freeze,
                checkpoint,
                NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
                rows,
            )
            self.assertIn("freeze_id", report)

    def test_a_mismatching_semantics_is_rejected(self) -> None:
        """A historical freeze must not authorize a corrected execution."""

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint, digest = self._checkpoint(root)
            freeze = self._write(
                root, _freeze_document(LEGACY_PROBLEM_OOV_SEMANTICS_ID, digest)
            )
            rows = _RecordingRows()
            with self.assertRaises(EvaluateError) as ctx:
                self._evaluate(
                    freeze,
                    checkpoint,
                    NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
                    rows,
                )
            self.assertIn("problem-OOV", str(ctx.exception))
            self.assertEqual(rows.test_calls, 0)

    def test_a_corrected_freeze_must_not_authorize_a_historical_execution(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint, digest = self._checkpoint(root)
            freeze = self._write(
                root, _freeze_document(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID, digest)
            )
            rows = _RecordingRows()
            with self.assertRaises(EvaluateError):
                self._evaluate(
                    freeze,
                    checkpoint,
                    LEGACY_PROBLEM_OOV_SEMANTICS_ID,
                    rows,
                )
            self.assertEqual(rows.test_calls, 0)

    def test_an_unknown_requested_semantics_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint, digest = self._checkpoint(root)
            freeze = self._write(
                root, _freeze_document(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID, digest)
            )
            rows = _RecordingRows()
            with self.assertRaises(ProblemOOVSemanticsError):
                self._evaluate(freeze, checkpoint, "bogus_v9", rows)
            self.assertEqual(rows.test_calls, 0)

    def test_the_rejection_produces_no_test_result(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint, digest = self._checkpoint(root)
            freeze = self._write(
                root, _freeze_document(LEGACY_PROBLEM_OOV_SEMANTICS_ID, digest)
            )
            rows = _RecordingRows()
            with self.assertRaises(EvaluateError):
                self._evaluate(
                    freeze,
                    checkpoint,
                    NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
                    rows,
                )
            self.assertEqual(rows.test_calls, 0)
            results = list((root / "out").rglob("test_result.json"))
            self.assertEqual(results, [])


# --------------------------------------------------------------------------
# Checkpoint continuation and native format
# --------------------------------------------------------------------------

class TestCheckpointContinuation(unittest.TestCase):
    def test_the_native_checkpoint_format_is_unchanged(self) -> None:
        """The native state file carries no new field for the semantics."""

        from kclearner.models.state import read_native_state

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.npz"
            IRTModel(n_students=1, n_problems=2, n_skills=1).save_state(path)
            payload = read_native_state(path)
            self.assertNotIn("problem_oov_semantics_id", payload)
            self.assertEqual(payload["model_kind"], "irt")

    def test_a_checkpoint_continues_under_both_semantics(self) -> None:
        """The same native file loads under both conventions."""

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.npz"
            source = IRTModel(n_students=1, n_problems=2, n_skills=1)
            source.b[0] = 0.5
            source.save_state(path)

            historical = IRTModel.load_state(path)
            corrected = IRTModel.load_state(
                path, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
            )
            self.assertEqual(
                historical.problem_oov_semantics_id, LEGACY_PROBLEM_OOV_SEMANTICS_ID
            )
            self.assertEqual(
                corrected.problem_oov_semantics_id, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
            )
            # The restored numeric state is identical.
            self.assertEqual(float(historical.b[0]), float(corrected.b[0]))

    def test_the_continuation_behaviour_differs_only_in_the_oov_prediction(self) -> None:
        from kclearner.models.streaming import StreamingRow

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.npz"
            source = IRTModel(n_students=1, n_problems=2, n_skills=1)
            source.b[0] = 0.5
            source.save_state(path)

            row = StreamingRow(
                student_idx=0,
                problem_idx=0,
                group_id=0,
                correct=1,
                is_problem_oov=True,
            )
            historical = IRTModel.load_state(path)
            corrected = IRTModel.load_state(
                path, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
            )
            legacy_p = historical.run_streaming([row], phase="eval").rows[0].p_global
            corrected_p = corrected.run_streaming([row], phase="eval").rows[0].p_global
            self.assertAlmostEqual(legacy_p, 0.3775406687981454, delta=1e-12)
            self.assertAlmostEqual(corrected_p, 0.5, delta=1e-12)

    def test_an_unknown_semantics_is_rejected_on_load(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.npz"
            IRTModel(n_students=1, n_problems=2, n_skills=1).save_state(path)
            with self.assertRaises(ProblemOOVSemanticsError):
                IRTModel.load_state(path, problem_oov_semantics_id="bogus_v9")


# --------------------------------------------------------------------------
# Public CLI reachability
# --------------------------------------------------------------------------

class TestCliReachability(unittest.TestCase):
    def _parser(self):
        import argparse

        from kclearner.experiments import cli

        parser = argparse.ArgumentParser(prog="kclearner")
        sub = parser.add_subparsers(dest="command", required=True)
        cli._add_run(sub)
        cli._add_evaluate(sub)
        return parser

    def test_the_run_command_exposes_the_semantics_flag(self) -> None:
        args = self._parser().parse_args(
            [
                "run",
                "--model",
                "irt",
                "--problem-oov-semantics",
                NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
            ]
        )
        self.assertEqual(
            args.problem_oov_semantics, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )

    def test_the_evaluate_command_exposes_the_semantics_flag(self) -> None:
        args = self._parser().parse_args(
            [
                "evaluate",
                "--dataset",
                "assistments2017",
                "--model",
                "irt",
                "--freeze",
                "f.json",
                "--dataset-dir",
                "d",
                "--checkpoint",
                "c.npz",
                "--output-dir",
                "o",
                "--problem-oov-semantics",
                NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
            ]
        )
        self.assertEqual(
            args.problem_oov_semantics, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )

    def test_the_cli_rejects_an_unknown_semantics_value(self) -> None:
        with self.assertRaises(SystemExit):
            self._parser().parse_args(
                [
                    "run",
                    "--model",
                    "irt",
                    "--problem-oov-semantics",
                    "bogus_v9",
                ]
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
