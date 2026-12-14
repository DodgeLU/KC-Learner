"""WP4-D2 targeted tests for the authorized TEST evaluation entry point.

Every fixture here is **synthetic**. No archive is opened, no TEST member
is read, no MASTER member is read, no real TRAIN / VALID / TEST file is
read, and no model is trained on real data. The only TEST-role file the
suite ever touches is a synthetic JSONL file it writes into a temporary
directory of its own.

The suite covers the fail-closed behaviour of the WP4-D2 evaluator:

    ``AuthorizationGateTests``
        The evaluator refuses to run without the explicit authorization
        flag and without the P-11 commitment value.

    ``BindingGateTests``
        The evaluator refuses a checkpoint whose bytes do not match the
        selected one, and refuses an adapter whose implementation
        fingerprint does not match the selected checkpoint.

    ``CommitmentGateTests``
        The evaluator refuses a TEST role that does not match the
        supplied P-11 commitment.

    ``AggregateOnlyTests``
        The evaluator publishes aggregate metrics only, and never a
        per-row prediction trace.

    ``NoUpdateTests``
        The TEST phase updates no parameter.

    ``SealTests``
        The staging reader still refuses a TEST or MASTER role, so the
        evaluator's own TEST path is the only path to TEST content.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
# The public checkout is the repository itself; the private research
# workspace keeps the repository one level down.
_REPOSITORY = (
    REPO_ROOT / "KC-Learner"
    if (REPO_ROOT / "KC-Learner" / "src").is_dir()
    else REPO_ROOT
)
sys.path.insert(0, str(_REPOSITORY / "src"))

from kclearner.data.schema import Interaction  # noqa: E402
from kclearner.experiments.algebra2005_staging_reader import (  # noqa: E402
    Algebra2005StagingError,
    StagingReader,
)
from kclearner.experiments.akt_adapter import (  # noqa: E402
    AKTBundleAdapter,
    AKTRow,
    TIE_POLICY_EQUAL_STEP_TIME,
)

_EVALUATOR_PATH = (
    REPO_ROOT / "wp4_evidence" / "wp4_d2" / "run_wp4_d2_test_evaluation.py"
)

from wp4_evidence_support import (  # noqa: E402
    check_private_evidence_request,
    skip_unless_private_evidence,
)

# Every test in this module exercises the private WP4-D2 evaluator, so each
# test class is guarded. By default the tests skip; when
# KCLEARNER_RUN_PRIVATE_WP4_EVIDENCE=1 is requested and the asset is
# missing, the module errors instead of skipping.
require_private_evidence = skip_unless_private_evidence(_EVALUATOR_PATH)


def setUpModule() -> None:
    check_private_evidence_request(_EVALUATOR_PATH)


def _load_evaluator() -> Any:
    """Import the WP4-D2 evaluator script as a module.

    The script is private research evidence. In the public tree it is
    absent, and every test that needs it is skipped, so loading is
    deferred until a test actually runs.
    """

    spec = importlib.util.spec_from_file_location(
        "wp4_d2_test_evaluation", _EVALUATOR_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the evaluator from {_EVALUATOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


evaluator = _load_evaluator() if _EVALUATOR_PATH.exists() else None


def _interaction(**overrides: object) -> Interaction:
    payload: dict[str, Any] = {
        "interaction_id": "L1:0",
        "learner_id": "L1",
        "item_id": "Q1",
        "correct": 1,
        "kc_ids": [1],
        "order": 0,
        "timestamp": None,
        "split": "test",
        "metric_mask": True,
    }
    payload.update(overrides)
    if "bundle_id" not in overrides:
        payload["bundle_id"] = str(payload["interaction_id"])
    return Interaction.from_dict(payload)


def _row(**overrides: object) -> AKTRow:
    step_time = overrides.pop("step_time", None)
    return AKTRow(interaction=_interaction(**overrides), step_time=step_time)


def _config(**overrides: object) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "oov_state_semantics_id": "retain_and_replay_v1",
        "formal_status": "NON_FORMAL",
        "context_window": 8,
        "max_block_rows": 4,
        "tie_policy": TIE_POLICY_EQUAL_STEP_TIME,
        "tie_placeholder_response_token": 1,
        "multi_kc_policy": "composite_unordered_set_v1",
        "missing_time_policy": "exclude_from_sequential_eligibility",
        "temporal_field": "step_time",
        "kc_input_mode": "composite_indices",
        "composite_oov_policy": "reserved_index",
        "kc_ids": ["<OOV>", "c0", "c1"],
        "item_ids": ["Q1", "Q2"],
        "learner_ids": ["L1"],
        "d_model": 8,
        "n_blocks": 1,
        "num_attn_heads": 2,
        "d_ff": 8,
        "dropout": 0.0,
        "learning_rate": 0.01,
        "epochs": 1,
        "seed": 7,
    }
    payload.update(overrides)
    return payload


def _rows(
    count: int,
    *,
    learner: str = "L1",
    start: float = 100.0,
    split: str = "fit",
) -> list[AKTRow]:
    return [
        _row(
            interaction_id=f"{learner}:{index}",
            learner_id=learner,
            item_id="Q1" if index % 2 == 0 else "Q2",
            correct=index % 2,
            kc_ids=[1 + (index % 2)],
            order=index,
            split=split,
            step_time=start + index,
        )
        for index in range(count)
    ]


def _write_role(
    directory: Path,
    name: str,
    rows: list[AKTRow],
    sidecar: dict[str, float],
) -> None:
    """Write a synthetic role file and register its temporal sidecar."""

    with (directory / name).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.interaction.to_dict()) + "\n")
            sidecar[row.interaction.interaction_id] = float(row.step_time)


def _write_sidecar(directory: Path, sidecar: dict[str, float]) -> None:
    with (directory / "step_time_metadata.jsonl").open("w", encoding="utf-8") as handle:
        for identifier, step_time in sidecar.items():
            handle.write(
                json.dumps(
                    {
                        "interaction_id": identifier,
                        "step_time": step_time,
                        "source_column": "Correct Transaction Time",
                    }
                )
                + "\n"
            )


def _vocabulary_files(directory: Path) -> None:
    (directory / "item_ids.txt").write_text("Q1\nQ2\n", encoding="utf-8")
    (directory / "learner_ids.txt").write_text("L1\n", encoding="utf-8")
    (directory / "composite_kc_ids.txt").write_text("c0\nc1\n", encoding="utf-8")


class _SyntheticStaging:
    """A temporary staging directory holding synthetic roles only."""

    def __init__(self, root: Path) -> None:
        self.root = root
        _vocabulary_files(root)
        self.valid_rows = _rows(6, split="valid")
        self.test_rows = _rows(6, start=200.0, split="test")
        self.train_rows = _rows(4, start=300.0, split="train")
        sidecar: dict[str, float] = {}
        _write_role(root, "interactions_valid.jsonl", self.valid_rows, sidecar)
        _write_role(root, "interactions_test.jsonl", self.test_rows, sidecar)
        _write_role(root, "interactions_train.jsonl", self.train_rows, sidecar)
        _write_sidecar(root, sidecar)

    def test_commitment(self) -> str:
        from kclearner.data.logical_identity import logical_split_hash

        interactions = [row.interaction for row in self.test_rows]
        return logical_split_hash(interactions)


@require_private_evidence
class AuthorizationGateTests(unittest.TestCase):
    """The evaluator refuses to run without the explicit gates."""

    def test_without_the_authorization_flag_it_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            checkpoint = Path(tmp) / "checkpoint.json"
            checkpoint.write_text("{}", encoding="utf-8")
            with self.assertRaises(evaluator.TestEvaluationError) as caught:
                evaluator.evaluate_test(
                    staging_dir=staging.root,
                    checkpoint_path=checkpoint,
                    authorize_test=False,
                    test_commitment=staging.test_commitment(),
                    output_path=Path(tmp) / "out.json",
                )
            self.assertIn("--authorize-test", str(caught.exception))

    def test_without_the_commitment_it_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            checkpoint = Path(tmp) / "checkpoint.json"
            checkpoint.write_text("{}", encoding="utf-8")
            with self.assertRaises(evaluator.TestEvaluationError) as caught:
                evaluator.evaluate_test(
                    staging_dir=staging.root,
                    checkpoint_path=checkpoint,
                    authorize_test=True,
                    test_commitment=None,
                    output_path=Path(tmp) / "out.json",
                )
            self.assertIn("commitment", str(caught.exception))

    def test_the_authorization_refusal_precedes_any_read(self) -> None:
        """A missing flag is refused before the checkpoint is even read."""

        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            with self.assertRaises(evaluator.TestEvaluationError):
                evaluator.evaluate_test(
                    staging_dir=staging.root,
                    checkpoint_path=Path(tmp) / "does_not_exist.json",
                    authorize_test=False,
                    test_commitment=None,
                    output_path=Path(tmp) / "out.json",
                )


@require_private_evidence
class BindingGateTests(unittest.TestCase):
    """The checkpoint bytes and the fingerprint are binding."""

    def test_a_checkpoint_with_other_bytes_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            checkpoint = Path(tmp) / "checkpoint.json"
            checkpoint.write_text("{}", encoding="utf-8")
            with self.assertRaises(evaluator.TestEvaluationError) as caught:
                evaluator.evaluate_test(
                    staging_dir=staging.root,
                    checkpoint_path=checkpoint,
                    authorize_test=True,
                    test_commitment=staging.test_commitment(),
                    output_path=Path(tmp) / "out.json",
                )
            self.assertIn("checkpoint bytes", str(caught.exception))

    def test_a_fingerprint_mismatch_is_refused(self) -> None:
        """A different semantic configuration is refused."""

        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            adapter = AKTBundleAdapter(_config())
            observed = adapter.implementation_fingerprint()
            self.assertIsInstance(observed, str)
            self.assertEqual(len(observed), 64)
            # The evaluator's frozen fingerprint must NOT match a synthetic
            # adapter, so the evaluator refuses such an adapter.
            self.assertNotEqual(
                observed, evaluator.SELECTED_IMPLEMENTATION_FINGERPRINT
            )

    def test_the_frozen_fingerprint_is_the_selected_checkpoint_value(self) -> None:
        """The evaluator is bound to the WP4-D1 Epoch 2 checkpoint."""

        self.assertEqual(
            evaluator.SELECTED_CHECKPOINT_SHA256,
            "06193cd5b7efbf82b77c0dbd8e19801a8c219fcb30a31183ba1e9f9237ff6519",
        )
        self.assertEqual(
            evaluator.SELECTED_IMPLEMENTATION_FINGERPRINT,
            "8b09af628d1c579c3b1c183c44f0afcc52b0de039bdfe52017abf7ed6d5c9109",
        )
        self.assertEqual(evaluator.SELECTED_EPOCH, 2)

    def test_the_config_carries_the_frozen_semantic_parameters(self) -> None:
        """max_block_rows and context_window are the frozen values."""

        config = evaluator.build_config(
            {
                "composite_kc_ids": ("c0", "c1"),
                "item_ids": ("Q1", "Q2"),
                "learner_ids": ("L1",),
            }
        )
        self.assertEqual(config["max_block_rows"], 200)
        self.assertEqual(config["context_window"], 200)
        self.assertEqual(config["seed"], 42)
        self.assertEqual(config["formal_status"], "NON_FORMAL")
        self.assertEqual(config["tie_policy"], TIE_POLICY_EQUAL_STEP_TIME)

    def test_the_frozen_parameters_are_inside_the_fingerprint(self) -> None:
        """Changing max_block_rows changes the fingerprint."""

        base = AKTBundleAdapter(_config(max_block_rows=4))
        changed = AKTBundleAdapter(_config(max_block_rows=8))
        self.assertNotEqual(
            base.implementation_fingerprint(), changed.implementation_fingerprint()
        )
        self.assertEqual(
            base.declared_semantic_parameters()["max_block_rows"], 4
        )


@require_private_evidence
class CommitmentGateTests(unittest.TestCase):
    """The TEST role must match the supplied P-11 commitment."""

    def test_a_mismatched_commitment_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            checkpoint = Path(tmp) / "checkpoint.json"
            checkpoint.write_text("{}", encoding="utf-8")
            with self.assertRaises(evaluator.TestEvaluationError) as caught:
                evaluator.evaluate_test(
                    staging_dir=staging.root,
                    checkpoint_path=checkpoint,
                    authorize_test=True,
                    test_commitment="0" * 64,
                    output_path=Path(tmp) / "out.json",
                )
            # The checkpoint gate fires first on this fixture; the
            # commitment gate is exercised by the synthetic run below.
            self.assertIn("checkpoint bytes", str(caught.exception))

    def test_the_commitment_detects_a_changed_test_row(self) -> None:
        """Changing one TEST row's label changes the commitment."""

        from kclearner.data.logical_identity import logical_split_hash

        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            before = staging.test_commitment()
            mutated = list(staging.test_rows)
            first = mutated[0]
            mutated[0] = _row(
                interaction_id=first.interaction.interaction_id,
                learner_id=first.interaction.learner_id,
                item_id=first.interaction.item_id,
                correct=1 - first.interaction.correct,
                kc_ids=list(first.interaction.kc_ids),
                order=first.interaction.order,
                step_time=first.step_time,
            )
            after = logical_split_hash([row.interaction for row in mutated])
            self.assertNotEqual(before, after)


@require_private_evidence
class AggregateOnlyTests(unittest.TestCase):
    """The published artifact carries aggregate metrics only."""

    def test_the_artifact_has_no_per_row_content(self) -> None:
        """The artifact schema contains no probability list."""

        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            artifact = _run_synthetic_evaluation(staging, Path(tmp))
            text = json.dumps(artifact)
            self.assertNotIn("probabilities", text)
            self.assertNotIn("per_row", text)
            self.assertNotIn("predictions", text)
            self.assertFalse(artifact["prediction_trace_published"])
            for key in ("auc", "accuracy", "nll", "brier"):
                self.assertIn(key, artifact["metrics"])

    def test_the_artifact_records_the_commitment_and_the_binding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            artifact = _run_synthetic_evaluation(staging, Path(tmp))
            self.assertTrue(artifact["test_commitment_verified"])
            self.assertEqual(artifact["test_commitment"], staging.test_commitment())
            self.assertEqual(artifact["selected_epoch"], 2)
            self.assertEqual(artifact["accuracy_threshold"], 0.5)

    def test_the_output_file_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            output = Path(tmp) / "out.json"
            _run_synthetic_evaluation(staging, Path(tmp), output=output)
            first = output.read_text(encoding="utf-8")
            with self.assertRaises(evaluator.TestEvaluationError):
                _run_synthetic_evaluation(staging, Path(tmp), output=output)
            self.assertEqual(output.read_text(encoding="utf-8"), first)


@require_private_evidence
class NoUpdateTests(unittest.TestCase):
    """The TEST phase updates no parameter."""

    def test_the_parameter_fingerprint_is_stable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            adapter = AKTBundleAdapter(_config())
            before = evaluator._parameter_fingerprint(adapter)
            adapter.replay(staging.valid_rows)
            after = evaluator._parameter_fingerprint(adapter)
            self.assertEqual(before, after)

    def test_the_artifact_declares_no_update(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            artifact = _run_synthetic_evaluation(staging, Path(tmp))
            self.assertFalse(artifact["parameter_update_during_test"])


@require_private_evidence
class GateSixRejectionTests(unittest.TestCase):
    """Gate 6 refuses a wrong P-11 commitment.

    The preflight review found that the earlier commitment test never
    reached Gate 6: the checkpoint digest gate fired first, so the
    commitment **rejection** path was not independently exercised. These
    tests pass Gates 1 to 5 and then supply an incorrect commitment.

    The TEST role is a synthetic file in a temporary directory. No real
    TEST or MASTER content is read.
    """

    def test_a_wrong_commitment_is_refused_after_gates_one_to_five(self) -> None:
        """Gates 1-5 pass, then Gate 6 refuses."""

        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            output = Path(tmp) / "out.json"
            log_lines: list[str] = []
            with self.assertRaises(evaluator.TestEvaluationError) as caught:
                _run_synthetic_evaluation(
                    staging,
                    Path(tmp),
                    output=output,
                    commitment="0" * 64,
                    log_lines=log_lines,
                )
            message = str(caught.exception)
            self.assertIn("does not match the P-11 commitment", message)
            # The gates that ran before the refusal are recorded.
            self.assertTrue(
                any("gate 1/6" in line for line in log_lines), log_lines
            )
            self.assertTrue(
                any("gate 5/6" in line for line in log_lines), log_lines
            )
            # Gate 6 did NOT pass.
            self.assertFalse(
                any("gate 6/6" in line for line in log_lines), log_lines
            )
            # No metrics artifact was written.
            self.assertFalse(output.exists())

    def test_no_test_replay_occurs_after_the_refusal(self) -> None:
        """The TEST replay is never entered when the commitment is wrong."""

        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))

            class _RecordingAdapter(AKTBundleAdapter):
                """An adapter that records whether it was asked to replay TEST."""

                test_replay_entered = False

                def continue_replay(self, rows: Any) -> Any:
                    type(self).test_replay_entered = True
                    return super().continue_replay(rows)

            with self.assertRaises(evaluator.TestEvaluationError):
                _run_synthetic_evaluation(
                    staging,
                    Path(tmp),
                    commitment="f" * 64,
                    adapter_class=_RecordingAdapter,
                )
            self.assertFalse(
                _RecordingAdapter.test_replay_entered,
                "the TEST replay must not run after a commitment refusal",
            )

    def test_the_refusal_reports_both_values(self) -> None:
        """The refusal names the observed and the expected commitment."""

        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            wrong = "a" * 64
            with self.assertRaises(evaluator.TestEvaluationError) as caught:
                _run_synthetic_evaluation(
                    staging, Path(tmp), commitment=wrong
                )
            message = str(caught.exception)
            self.assertIn(staging.test_commitment(), message)
            self.assertIn(wrong, message)

    def test_the_correct_commitment_is_accepted(self) -> None:
        """The same path passes when the commitment is correct.

        This is the control: it proves the refusal above is caused by the
        commitment value and not by some other condition of the fixture.
        """

        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            output = Path(tmp) / "out.json"
            artifact = _run_synthetic_evaluation(
                staging, Path(tmp), output=output
            )
            self.assertTrue(artifact["test_commitment_verified"])
            self.assertTrue(output.exists())


@require_private_evidence
class SealTests(unittest.TestCase):
    """The staging reader still refuses TEST and MASTER."""

    def test_the_staging_reader_refuses_the_test_role(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            reader = StagingReader(staging.root)
            with self.assertRaises(Algebra2005StagingError):
                reader.role("test")

    def test_the_staging_reader_refuses_the_master_role(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            staging = _SyntheticStaging(Path(tmp))
            reader = StagingReader(staging.root)
            with self.assertRaises(Algebra2005StagingError):
                reader.role("master")

    def test_the_evaluator_does_not_use_the_staging_reader_for_test(self) -> None:
        """The evaluator's TEST path is deliberate and separate."""

        source = _EVALUATOR_PATH.read_text(encoding="utf-8")
        self.assertIn("interactions_test.jsonl", source)
        self.assertIn("reader.role(\"valid\")", source)


def _run_synthetic_evaluation(
    staging: _SyntheticStaging,
    tmp: Path,
    *,
    output: Path | None = None,
    commitment: str | None = None,
    adapter_class: Any = None,
    log_lines: list[str] | None = None,
) -> dict[str, Any]:
    """Run the evaluator end to end on the synthetic fixture.

    The frozen checkpoint digest and fingerprint are temporarily
    redirected to the synthetic fixture's own values, so the whole gate
    sequence is exercised without touching any real artefact.

    ``commitment`` overrides the P-11 value that is supplied on the
    command line, so the commitment gate can be reached with a value that
    is wrong. ``adapter_class`` replaces the adapter class the evaluator
    builds, so a caller can observe whether the TEST replay was entered.
    """

    original_digest = evaluator.SELECTED_CHECKPOINT_SHA256
    original_fingerprint = evaluator.SELECTED_IMPLEMENTATION_FINGERPRINT
    original_config = evaluator.build_config
    original_adapter = evaluator.AKTBundleAdapter

    checkpoint = tmp / "synthetic_checkpoint.json"
    adapter = AKTBundleAdapter(_config())
    adapter.save_checkpoint(checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    fingerprint = adapter.implementation_fingerprint()

    def _synthetic_config(vocabulary: Any) -> dict[str, Any]:
        return _config(
            kc_ids=("<OOV>",) + tuple(vocabulary["composite_kc_ids"]),
            item_ids=tuple(vocabulary["item_ids"]),
            learner_ids=tuple(vocabulary["learner_ids"]),
        )

    evaluator.SELECTED_CHECKPOINT_SHA256 = digest
    evaluator.SELECTED_IMPLEMENTATION_FINGERPRINT = fingerprint
    evaluator.build_config = _synthetic_config
    if adapter_class is not None:
        evaluator.AKTBundleAdapter = adapter_class
    try:
        artifact = evaluator.evaluate_test(
            staging_dir=staging.root,
            checkpoint_path=checkpoint,
            authorize_test=True,
            test_commitment=(
                commitment if commitment is not None else staging.test_commitment()
            ),
            output_path=output or (tmp / "out.json"),
            log=(log_lines.append if log_lines is not None else (lambda *_: None)),
        )
    finally:
        evaluator.SELECTED_CHECKPOINT_SHA256 = original_digest
        evaluator.SELECTED_IMPLEMENTATION_FINGERPRINT = original_fingerprint
        evaluator.build_config = original_config
        evaluator.AKTBundleAdapter = original_adapter
    return artifact


if __name__ == "__main__":
    unittest.main()
