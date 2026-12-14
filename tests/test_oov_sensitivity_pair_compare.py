"""Synthetic tests for the paired OOV comparison tool and checkpoint check.

Every fixture is a tiny temporary file. No real dataset, checkpoint, or
trace is read.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

_TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "oov_sensitivity_pair_compare.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "oov_sensitivity_pair_compare", _TOOL_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


TOOL = _load_tool()
LEGACY = "legacy_problem_oov_sentinel_aliasing_v1"
NEUTRAL = "problem_oov_neutral_difficulty_v1"


def _record(index, *, oov=False, split="valid", phase="eval", mask=True,
            learner="L1", group=None, p_global=0.5, theta_pre=0.0,
            theta_post=0.1, b_pre=0.2, b_post=0.2, p_art=None,
            kc_ids=(0, 1), r_pre=(0.0, 0.0), r_post=(0.0, 0.0)):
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
        record.update({"p_art": p_art, "kc_ids": list(kc_ids),
                       "r_post_pre": list(r_pre), "r_post_post": list(r_post)})
    return record


def _write_trace(path, records):
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def _metrics(n):
    return {"auc": 0.6, "nll": 0.5, "brier": 0.25, "n": n}


def _identity(semantics, protocol, model="irt", checkpoint="a" * 64):
    # Each arm carries its own configuration and freeze identity. They are
    # derived from the arm's own semantics and protocol so that two distinct
    # arms never share one identity by accident.
    tag = hashlib.sha256(f"{semantics}|{protocol}".encode("utf-8")).hexdigest()
    return {
        "config_hash": tag,
        "freeze_id": hashlib.sha256(tag.encode("utf-8")).hexdigest(),
        "checkpoint_sha256": checkpoint,
        "problem_oov_semantics_id": semantics,
        "protocol_id": protocol,
        "model": model,
    }


class TestPairedComparison(unittest.TestCase):
    def _base(self):
        legacy = [
            _record(0),
            _record(1, oov=True, mask=False),
            _record(2, group=2),
            _record(3, group=3),
        ]
        neutral = [
            _record(0),
            _record(1, oov=True, mask=False, p_global=0.7, theta_post=0.3),
            _record(2, group=2, p_global=0.6),
            _record(3, group=3, p_global=0.6),
        ]
        return legacy, neutral

    def test_structural_counts_and_distributions(self):
        legacy, neutral = self._base()
        report = TOOL.compare(
            {r["interaction_id"]: r for r in legacy},
            {r["interaction_id"]: r for r in neutral},
            _metrics(3),
            _metrics(3),
        )
        structural = report["structural_counts"]
        self.assertEqual(structural["oov_rows_total"], 1)
        self.assertEqual(structural["affected_learners"], 1)
        self.assertEqual(structural["learners_with_eligible_rows_after_last_oov"], 1)
        self.assertEqual(structural["eligible_rows_after_last_oov"], 2)
        headline = report["headline"]
        self.assertEqual(headline["n"], 3)
        self.assertEqual(headline["exact_nonzero_count"], 2)
        self.assertEqual(headline["exceeding_tolerance_count"], 2)
        self.assertAlmostEqual(headline["max_abs"], 0.1, delta=1e-15)

    def test_zero_difference_is_reported_as_exact_zero(self):
        legacy = [_record(0), _record(1)]
        neutral = [_record(0), _record(1)]
        report = TOOL.compare(
            {r["interaction_id"]: r for r in legacy},
            {r["interaction_id"]: r for r in neutral},
            _metrics(2),
            _metrics(2),
        )
        self.assertEqual(report["headline"]["exact_nonzero_count"], 0)
        self.assertEqual(report["headline"]["exceeding_tolerance_count"], 0)

    def test_population_mismatch_fails_closed(self):
        legacy = [_record(0), _record(1)]
        neutral = [_record(0)]
        with self.assertRaises(TOOL.ComparisonError):
            TOOL.compare(
                {r["interaction_id"]: r for r in legacy},
                {r["interaction_id"]: r for r in neutral},
                _metrics(2),
                _metrics(1),
            )

    def test_eligible_n_mismatch_fails_closed(self):
        legacy = [_record(0), _record(1)]
        neutral = [_record(0), _record(1)]
        with self.assertRaises(TOOL.ComparisonError):
            TOOL.compare(
                {r["interaction_id"]: r for r in legacy},
                {r["interaction_id"]: r for r in neutral},
                _metrics(2),
                _metrics(1),
            )

    def test_label_mismatch_fails_closed(self):
        legacy = [_record(0)]
        neutral = [_record(0)]
        neutral[0]["correct"] = 1 - neutral[0]["correct"]
        with self.assertRaises(TOOL.ComparisonError):
            TOOL.compare(
                {r["interaction_id"]: r for r in legacy},
                {r["interaction_id"]: r for r in neutral},
                _metrics(1),
                _metrics(1),
            )

    def test_missing_required_field_fails_closed(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl"
            broken = _record(0)
            del broken["theta_post"]
            _write_trace(path, [broken])
            with self.assertRaises(TOOL.ComparisonError):
                TOOL._read_trace(path, TOOL.REQUIRED_COMMON)

    def test_non_finite_value_fails_closed(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl"
            _write_trace(path, [_record(0, p_global=float("nan"))])
            with self.assertRaises(TOOL.ComparisonError):
                TOOL._read_trace(path, TOOL.REQUIRED_COMMON)

    def test_ar_kt_residual_fields_are_compared_before_and_after(self):
        legacy = [_record(0, p_art=0.4, r_pre=(0.1, 0.2), r_post=(0.2, 0.3))]
        neutral = [_record(0, p_art=0.6, r_pre=(0.1, 0.5), r_post=(0.2, 0.9))]
        report = TOOL.compare(
            {r["interaction_id"]: r for r in legacy},
            {r["interaction_id"]: r for r in neutral},
            _metrics(1),
            _metrics(1),
            legacy_identity=_identity(LEGACY, "ASSISTMENTS2017_MAIN_V1", model="ar_kt"),
            neutral_identity=_identity(
                NEUTRAL, "ASSISTMENTS2017_MAIN_V1_OOV_NEUTRAL_V1", model="ar_kt",
                checkpoint="b" * 64,
            ),
        )
        self.assertEqual(report["headline_field"], "p_art")
        self.assertIn("r_post_pre_1", report["residual_fields"])
        self.assertIn("r_post_post_1", report["residual_fields"])
        self.assertEqual(report["residual_fields"]["r_post_pre_1"]["max_abs"], 0.3)
        self.assertTrue(report["identity"]["independent_checkpoints"])
        self.assertTrue(report["identity"]["byte_sha256_is_not_equivalence_proof"])

    def test_residual_width_must_match_kc_ids(self):
        legacy = [_record(0, p_art=0.4, r_pre=(0.1,))]
        neutral = [_record(0, p_art=0.4, r_pre=(0.1,))]
        with self.assertRaises(TOOL.ComparisonError):
            TOOL.compare(
                {r["interaction_id"]: r for r in legacy},
                {r["interaction_id"]: r for r in neutral},
                _metrics(1),
                _metrics(1),
                legacy_identity=_identity(LEGACY, "P1", model="ar_kt"),
                neutral_identity=_identity(NEUTRAL, "P2", model="ar_kt"),
            )

    def test_same_semantics_is_refused(self):
        legacy = [_record(0)]
        neutral = [_record(0)]
        with self.assertRaises(TOOL.ComparisonError):
            TOOL.compare(
                {r["interaction_id"]: r for r in legacy},
                {r["interaction_id"]: r for r in neutral},
                _metrics(1),
                _metrics(1),
                legacy_identity=_identity(LEGACY, "P1"),
                neutral_identity=_identity(LEGACY, "P2"),
            )

    def test_cli_refuses_to_overwrite(self):
        legacy, neutral = self._base()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            _write_trace(root / "legacy.jsonl", legacy)
            _write_trace(root / "neutral.jsonl", neutral)
            (root / "legacy_metrics.json").write_text(json.dumps(_metrics(3)))
            (root / "neutral_metrics.json").write_text(json.dumps(_metrics(3)))
            output = root / "report.json"
            output.write_text("{}")
            argv = [
                "--legacy-trace", str(root / "legacy.jsonl"),
                "--neutral-trace", str(root / "neutral.jsonl"),
                "--legacy-metrics", str(root / "legacy_metrics.json"),
                "--neutral-metrics", str(root / "neutral_metrics.json"),
                "--output", str(output),
            ]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(TOOL.main(argv), 2)
                argv.remove(str(output))
                argv.remove("--output")
                self.assertEqual(TOOL.main(argv), 0)


class TestCheckpointComparison(unittest.TestCase):
    def test_numeric_equivalence_does_not_require_identical_bytes(self):
        with TemporaryDirectory() as folder:
            left = Path(folder) / "left.npz"
            right = Path(folder) / "right.npz"
            np.savez(
                left,
                theta=np.array([0.1, 0.2]),
                b=np.array([0.3, -0.4]),
                r_post=np.array([0.5, 0.6]),
                r_seen=np.array([1, 0]),
                last_r_update_ts=np.array([10, 20], dtype=np.int64),
            )
            np.savez(
                right,
                theta=np.array([0.1, 0.2]),
                b=np.array([0.3, -0.4]),
                r_post=np.array([0.5, 0.6]),
                r_seen=np.array([1, 0]),
                last_r_update_ts=np.array([10, 20], dtype=np.int64),
            )
            report = TOOL.compare_checkpoints(left, right)
            self.assertTrue(report["all_arrays_exactly_equal"])
            self.assertIn("last_r_update_ts", report["arrays"])

    def test_numeric_difference_is_reported(self):
        with TemporaryDirectory() as folder:
            left = Path(folder) / "left.npz"
            right = Path(folder) / "right.npz"
            np.savez(left, theta=np.array([0.1, 0.2]))
            np.savez(right, theta=np.array([0.1, 0.25]))
            report = TOOL.compare_checkpoints(left, right)
            self.assertFalse(report["all_arrays_exactly_equal"])
            self.assertAlmostEqual(report["arrays"]["theta"]["max_abs_difference"], 0.05)
            self.assertEqual(report["arrays"]["theta"]["nonzero_entries"], 1)

    def test_key_mismatch_fails_closed(self):
        with TemporaryDirectory() as folder:
            left = Path(folder) / "left.npz"
            right = Path(folder) / "right.npz"
            np.savez(left, theta=np.array([0.1]), b=np.array([0.2]))
            np.savez(right, theta=np.array([0.1]))
            with self.assertRaises(TOOL.ComparisonError):
                TOOL.compare_checkpoints(left, right)

    def test_non_finite_checkpoint_fails_closed(self):
        with TemporaryDirectory() as folder:
            left = Path(folder) / "left.npz"
            right = Path(folder) / "right.npz"
            np.savez(left, theta=np.array([float("nan")]))
            np.savez(right, theta=np.array([0.1]))
            with self.assertRaises(TOOL.ComparisonError):
                TOOL.compare_checkpoints(left, right)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
