"""Extended synthetic checks for the OOV-01 comparison toolkit.

Every fixture is a tiny temporary file. No real dataset, checkpoint, or
trace is read, and no training is executed.

These checks cover the evidence the plan
(``docs/oov_sensitivity_analysis_plan.md`` sections 3.1-3.4) requires on top
of the basic paired comparison:

* structural counts that follow execution order, not file key order;
* the exact non-zero count next to the tolerance count;
* identity evidence that fails closed when the arms are not distinguishable;
* a checkpoint comparator that compares numbers with a tolerance, includes
  the residual bookkeeping, and never treats bytes as equivalence;
* the minimal native private trace export.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

_TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "oov_sensitivity_pair_compare.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "oov_sensitivity_pair_compare_ext", _TOOL_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


TOOL = _load_tool()
LEGACY = "legacy_problem_oov_sentinel_aliasing_v1"
NEUTRAL = "problem_oov_neutral_difficulty_v1"


def _record(
    index,
    *,
    oov=False,
    split="valid",
    phase="eval",
    mask=True,
    learner="L1",
    group=None,
    row_index=None,
    p_global=0.5,
    theta_pre=0.0,
    theta_post=0.1,
    b_pre=0.2,
    b_post=0.2,
    p_art=None,
    kc_ids=(0, 1),
    r_pre=(0.0, 0.0),
    r_post=(0.0, 0.0),
):
    record = {
        "interaction_id": f"assist17:{index}",
        "split": split,
        "phase": phase,
        "learner_id": learner,
        "problem_idx": 0 if oov else index % 2,
        "group_id": index if group is None else group,
        "correct": index % 2,
        "metric_mask": mask,
        "is_problem_oov": oov,
        "p_global": p_global,
        "theta_pre": theta_pre,
        "theta_post": theta_post,
        "b_pre": b_pre,
        "b_post": b_post,
    }
    if p_art is not None:
        record.update(
            {
                "p_art": p_art,
                "kc_ids": list(kc_ids),
                "r_post_pre": list(r_pre),
                "r_post_post": list(r_post),
            }
        )
    if row_index is not None:
        record["row_index"] = row_index
    return record


def _metrics(n):
    return {"auc": 0.6, "nll": 0.5, "brier": 0.25, "n": n}


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestStructuralExecutionOrder(unittest.TestCase):
    def test_row_index_not_dict_insertion_order_decides_after_last_oov(self) -> None:
        # The file order puts the eligible row first, but row_index says it
        # is executed before the OOV row, so nothing follows the OOV row.
        records = [
            _record(0, mask=True, row_index=0),
            _record(1, oov=True, mask=False, row_index=1),
        ]
        report = TOOL._structural({r["interaction_id"]: r for r in records})
        self.assertEqual(report["learners_with_eligible_rows_after_last_oov"], 0)
        self.assertEqual(report["eligible_rows_after_last_oov"], 0)

    def test_an_eligible_row_after_the_oov_row_is_counted(self) -> None:
        records = [
            _record(0, oov=True, mask=False, row_index=0),
            _record(1, mask=True, row_index=1),
            _record(2, mask=True, row_index=2),
        ]
        report = TOOL._structural({r["interaction_id"]: r for r in records})
        self.assertEqual(report["learners_with_eligible_rows_after_last_oov"], 1)
        self.assertEqual(report["eligible_rows_after_last_oov"], 2)
        self.assertEqual(report["affected_learners"], 1)

    def test_counts_are_split_by_split_and_phase(self) -> None:
        records = [
            _record(0, split="train", phase="train", oov=True, mask=False, row_index=0),
            _record(1, split="valid", phase="eval", oov=True, mask=False, row_index=0),
            _record(2, split="valid", phase="eval", oov=True, mask=False, row_index=1),
        ]
        report = TOOL._structural({r["interaction_id"]: r for r in records})
        self.assertEqual(report["oov_rows_total"], 3)
        self.assertEqual(
            report["oov_rows_by_split_and_phase"]["train"]["train"]["problem_oov_rows"],
            1,
        )
        self.assertEqual(
            report["oov_rows_by_split_and_phase"]["valid"]["eval"]["problem_oov_rows"],
            2,
        )

    def test_duplicate_row_index_in_one_block_fails_closed(self) -> None:
        records = [_record(0, row_index=0), _record(1, row_index=0)]
        with self.assertRaises(TOOL.ComparisonError):
            TOOL._structural({r["interaction_id"]: r for r in records})


class TestExactAndToleranceCounts(unittest.TestCase):
    def _pair(self, neutral):
        return TOOL.compare(
            {"assist17:0": _record(0), "assist17:1": _record(1)},
            {record["interaction_id"]: record for record in neutral},
            _metrics(2),
            _metrics(2),
        )

    def test_the_irt_headline_is_the_global_prediction(self) -> None:
        report = self._pair([_record(0, p_global=0.4), _record(1, p_global=0.7)])
        self.assertEqual(report["headline_field"], "p_global")
        self.assertEqual(report["headline"]["negative_count"], 1)
        self.assertEqual(report["headline"]["positive_count"], 1)

    def test_a_tiny_exact_difference_is_not_above_the_tolerance(self) -> None:
        legacy = [_record(0), _record(1)]
        neutral = [_record(0, p_global=0.5 + 1e-13), _record(1, p_global=0.75)]
        report = TOOL.compare(
            {r["interaction_id"]: r for r in legacy},
            {r["interaction_id"]: r for r in neutral},
            _metrics(2),
            _metrics(2),
        )
        headline = report["headline"]
        self.assertEqual(headline["exact_nonzero_count"], 2)
        self.assertEqual(headline["exceeding_tolerance_count"], 1)
        self.assertEqual(headline["exact_nonzero_but_within_tolerance_count"], 1)

    def test_sign_counts_are_reported(self) -> None:
        neutral = [_record(0, p_global=0.4), _record(1, p_global=0.7)]
        report = self._pair(neutral)
        headline = report["headline"]
        self.assertEqual(report["headline_field"], "p_global")
        self.assertEqual(headline["negative_count"], 1)
        self.assertEqual(headline["positive_count"], 1)
        self.assertEqual(headline["zero_count"], 0)
        self.assertEqual(headline["exact_nonzero_count"], 2)


def _identity(semantics, protocol, model="irt", checkpoint="a" * 64):
    return {
        "config_hash": "c" * 64,
        "freeze_id": "f" * 64,
        "checkpoint_sha256": checkpoint,
        "problem_oov_semantics_id": semantics,
        "protocol_id": protocol,
        "model": model,
    }


class TestIdentityFailClosed(unittest.TestCase):
    def _compare(self, legacy_identity, neutral_identity):
        return TOOL.compare(
            {"assist17:0": _record(0)},
            {"assist17:0": _record(0)},
            _metrics(1),
            _metrics(1),
            legacy_identity=legacy_identity,
            neutral_identity=neutral_identity,
        )

    def test_a_shared_config_hash_fails_closed(self) -> None:
        with self.assertRaises(TOOL.ComparisonError):
            self._compare(
                _identity(LEGACY, "ASSISTMENTS2017_MAIN_V1"),
                _identity(NEUTRAL, "ASSISTMENTS2017_MAIN_V1_OOV_NEUTRAL_V1"),
            )

    def test_a_shared_freeze_id_fails_closed(self) -> None:
        legacy = _identity(LEGACY, "P1")
        neutral = _identity(NEUTRAL, "P2")
        legacy["config_hash"] = "1" * 64
        neutral["config_hash"] = "2" * 64
        with self.assertRaises(TOOL.ComparisonError):
            self._compare(legacy, neutral)

    def test_distinct_identities_are_accepted_and_checkpoints_are_independent(self) -> None:
        legacy = _identity(LEGACY, "P1", checkpoint="a" * 64)
        neutral = _identity(NEUTRAL, "P2", checkpoint="b" * 64)
        legacy["config_hash"] = "1" * 64
        neutral["config_hash"] = "2" * 64
        legacy["freeze_id"] = "3" * 64
        neutral["freeze_id"] = "4" * 64
        report = self._compare(legacy, neutral)
        self.assertTrue(report["identity"]["independent_checkpoints"])
        self.assertIsNone(report["identity"]["shared_checkpoint_note"])

    def test_a_shared_checkpoint_is_reported_not_rejected(self) -> None:
        legacy = _identity(LEGACY, "P1", checkpoint="a" * 64)
        neutral = _identity(NEUTRAL, "P2", checkpoint="a" * 64)
        legacy["config_hash"] = "1" * 64
        neutral["config_hash"] = "2" * 64
        legacy["freeze_id"] = "3" * 64
        neutral["freeze_id"] = "4" * 64
        report = self._compare(legacy, neutral)
        self.assertFalse(report["identity"]["independent_checkpoints"])
        self.assertIsNotNone(report["identity"]["shared_checkpoint_note"])

    def test_a_missing_identity_field_fails_closed(self) -> None:
        legacy = _identity(LEGACY, "P1")
        del legacy["config_hash"]
        with self.assertRaises(TOOL.ComparisonError):
            self._compare(legacy, _identity(NEUTRAL, "P2"))


def _state(path, *, theta, r_post=None, r_seen=None, ts=None, eta=0.2, b=None):
    np.savez_compressed(
        path,
        theta=np.asarray(theta, dtype=np.float64),
        b=np.asarray([0.1, -0.2] if b is None else b, dtype=np.float64),
        r_post=np.asarray([[0.5]] if r_post is None else r_post, dtype=np.float64),
        r_seen=np.asarray([[True]] if r_seen is None else r_seen, dtype=np.bool_),
        last_r_update_ts=np.asarray([[7]] if ts is None else ts, dtype=np.int64),
        eta_r=np.float64(eta),
    )
    return path


class TestCheckpointNumericComparison(unittest.TestCase):
    def test_byte_difference_with_equal_numbers_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.savez(root / "a.npz", theta=np.array([0.1, 0.2]))
            np.savez_compressed(root / "b.npz", theta=np.array([0.1, 0.2]))
            report = TOOL.compare_checkpoints(root / "a.npz", root / "b.npz")
            self.assertTrue(report["byte_sha256_is_not_equivalence_proof"])
            self.assertTrue(report["all_arrays_within_tolerance"])
            self.assertFalse(report["byte_equivalence_required"])

    def test_a_small_float_difference_is_within_tolerance(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _state(root / "a.npz", theta=[0.1, 0.2])
            _state(root / "b.npz", theta=[0.1, 0.2 + 1e-13])
            report = TOOL.compare_checkpoints(root / "a.npz", root / "b.npz")
            self.assertTrue(report["all_arrays_within_tolerance"])
            self.assertFalse(report["all_arrays_exactly_equal"])
            self.assertGreater(report["arrays"]["theta"]["max_abs_difference"], 0.0)

    def test_a_large_float_difference_is_outside_tolerance(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _state(root / "a.npz", theta=[0.1, 0.2])
            _state(root / "b.npz", theta=[0.1, 0.3])
            report = TOOL.compare_checkpoints(root / "a.npz", root / "b.npz")
            self.assertFalse(report["all_arrays_within_tolerance"])
            self.assertEqual(report["arrays"]["theta"]["mismatch_count"], 1)

    def test_the_residual_bookkeeping_is_compared(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _state(root / "a.npz", theta=[0.0], r_post=[[0.5]], ts=[[7]])
            _state(root / "b.npz", theta=[0.0], r_post=[[0.6]], ts=[[8]])
            report = TOOL.compare_checkpoints(root / "a.npz", root / "b.npz")
            self.assertEqual(
                report["bookkeeping"]["residual_keys_compared"],
                ["r_post", "r_seen", "last_r_update_ts"],
            )
            self.assertFalse(report["arrays"]["r_post"]["within_tolerance"])
            self.assertFalse(report["arrays"]["last_r_update_ts"]["within_tolerance"])

    def test_a_nonfinite_value_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _state(root / "a.npz", theta=[0.0])
            _state(root / "b.npz", theta=[float("nan")])
            with self.assertRaises(TOOL.ComparisonError):
                TOOL.compare_checkpoints(root / "a.npz", root / "b.npz")

    def test_a_shape_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _state(root / "a.npz", theta=[0.0, 0.1])
            _state(root / "b.npz", theta=[0.0])
            with self.assertRaises(TOOL.ComparisonError):
                TOOL.compare_checkpoints(root / "a.npz", root / "b.npz")


class TestPrivateTraceExport(unittest.TestCase):
    def _result(self):
        from kclearner.models.streaming import StreamingRow
        from kclearner.models.irt import IRTModel

        model = IRTModel(n_students=2, n_problems=2, n_skills=2)
        model._core.b[0] = 0.5
        rows = [
            StreamingRow(
                student_idx=0,
                problem_idx=0,
                group_id=0,
                correct=1,
                tag_idxs=(0, 1),
                interaction_id="i0",
                timestamp_ms=1,
                group_last_timestamp_ms=1,
            ),
            StreamingRow(
                student_idx=0,
                problem_idx=0,
                group_id=1,
                correct=0,
                tag_idxs=(0,),
                interaction_id="i1",
                timestamp_ms=2,
                group_last_timestamp_ms=2,
                is_problem_oov=True,
            ),
        ]
        return model.run_streaming(rows, phase="eval")

    def test_every_bundle_quantity_is_exported(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "trace.jsonl"
            summary = TOOL.export_streaming_trace_jsonl(
                self._result(),
                destination,
                split="valid",
                phase="eval",
                metric_mask_by_interaction={"i0": True, "i1": False},
                problem_oov_interaction_ids=["i1"],
            )
            self.assertEqual(summary["rows"], 2)
            self.assertEqual(summary["problem_oov_rows"], 1)
            self.assertEqual(summary["metric_eligible_rows"], 1)
            records = [
                json.loads(line)
                for line in destination.read_text(encoding="utf-8").splitlines()
            ]
            for name in (
                "p_global",
                "p_art",
                "theta_pre",
                "theta_post",
                "b_pre",
                "b_post",
                "r_post_pre",
                "r_post_post",
                "k_c",
                "kc_ids",
            ):
                self.assertIn(name, records[0])
            self.assertTrue(records[1]["is_problem_oov"])
            self.assertFalse(records[1]["metric_mask"])
            # The exported trace feeds the structural counter unchanged.
            self.assertEqual(TOOL._structural({r["interaction_id"]: r for r in records})["affected_learners"], 1)

    def test_the_export_refuses_to_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "trace.jsonl"
            destination.write_text("existing\n", encoding="utf-8")
            with self.assertRaises(TOOL.ComparisonError):
                TOOL.export_streaming_trace_jsonl(
                    self._result(), destination, split="valid", phase="eval"
                )

    def test_a_missing_metric_mask_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(TOOL.ComparisonError):
                TOOL.export_streaming_trace_jsonl(
                    self._result(),
                    Path(folder) / "trace.jsonl",
                    split="valid",
                    phase="eval",
                    metric_mask_by_interaction={"i0": True},
                )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
