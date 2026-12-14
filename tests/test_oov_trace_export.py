"""Synthetic producer-to-consumer check of the private trace export.

The producer is the native ``StreamingResult`` of the real IRT model on a
tiny synthetic sequence, serialised by
``kclearner.experiments.oov_trace_export.export_private_trace``. The
consumer is the accepted comparator in
``tools/oov_sensitivity_pair_compare.py``. No real data or checkpoint is
read.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kclearner.experiments.oov_trace_export import (
    TRACE_FILE_NAME,
    TraceExportError,
    export_private_trace,
)
from kclearner.models.irt import IRTModel
from kclearner.models.streaming import StreamingRow

from tests.test_oov_sensitivity_pair_compare import TOOL


def _result():
    model = IRTModel(n_students=1, n_problems=2, n_skills=1)
    model._core.b[0] = 0.5
    rows = [
        StreamingRow(
            student_idx=0, problem_idx=0, group_id=0, correct=1,
            tag_idxs=(0,), interaction_id="known-0",
            timestamp_ms=1, group_last_timestamp_ms=1,
        ),
        StreamingRow(
            student_idx=0, problem_idx=0, group_id=1, correct=0,
            tag_idxs=(0,), interaction_id="problem-oov-1",
            timestamp_ms=2, group_last_timestamp_ms=2, is_problem_oov=True,
        ),
        StreamingRow(
            student_idx=0, problem_idx=1, group_id=2, correct=1,
            tag_idxs=(0,), interaction_id="known-2",
            timestamp_ms=3, group_last_timestamp_ms=3,
        ),
    ]
    return model.run_streaming(rows, phase="eval")


def _identity(**overrides):
    identity = {
        "config_hash": "c" * 64,
        "freeze_id": "f" * 64,
        "checkpoint_sha256": "a" * 64,
        "problem_oov_semantics_id": "legacy_problem_oov_sentinel_aliasing_v1",
        "protocol_id": "ASSISTMENTS2017_MAIN_V1",
        "model": "irt",
    }
    identity.update(overrides)
    return identity


class TestPrivateTraceExport(unittest.TestCase):
    def test_the_export_is_off_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "trace"
            summary = export_private_trace(
                destination,
                enabled=False,
                result=_result(),
                split="test",
                phase="eval",
                metric_mask_by_interaction={},
                problem_oov_interaction_ids=(),
                identity=_identity(),
            )
            self.assertIsNone(summary)
            self.assertFalse(destination.exists())

    def test_producer_output_satisfies_the_consumer_contract(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "trace"
            masks = {"known-0": True, "problem-oov-1": False, "known-2": True}
            summary = export_private_trace(
                destination,
                enabled=True,
                result=_result(),
                split="test",
                phase="eval",
                metric_mask_by_interaction=masks,
                problem_oov_interaction_ids=["problem-oov-1"],
                identity=_identity(),
            )
            self.assertEqual(summary["rows"], 3)
            self.assertEqual(summary["problem_oov_rows"], 1)
            self.assertEqual(summary["metric_eligible_rows"], 2)
            trace_path = destination / TRACE_FILE_NAME
            rows = TOOL._read_trace(trace_path, TOOL.REQUIRED_COMMON)
            self.assertEqual(set(rows), set(masks))
            self.assertTrue(rows["problem-oov-1"]["is_problem_oov"])
            self.assertFalse(rows["problem-oov-1"]["metric_mask"])
            identity_path = destination / "oov_arm_identity.json"
            self.assertEqual(
                json.loads(identity_path.read_text())["freeze_id"], "f" * 64
            )
            # The consumer's structural counter runs on the producer output.
            structural = TOOL._structural(rows)
            self.assertEqual(structural["oov_rows_total"], 1)
            self.assertEqual(structural["eligible_rows_after_last_oov"], 1)

    def test_a_missing_metric_mask_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(TraceExportError):
                export_private_trace(
                    Path(folder) / "trace",
                    enabled=True,
                    result=_result(),
                    split="test",
                    phase="eval",
                    metric_mask_by_interaction={"known-0": True},
                    problem_oov_interaction_ids=(),
                    identity=_identity(),
                )

    def test_an_incomplete_identity_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            identity = _identity()
            del identity["freeze_id"]
            with self.assertRaises(TraceExportError):
                export_private_trace(
                    Path(folder) / "trace",
                    enabled=True,
                    result=_result(),
                    split="test",
                    phase="eval",
                    metric_mask_by_interaction={"known-0": True},
                    problem_oov_interaction_ids=(),
                    identity=identity,
                )

    def test_an_existing_destination_is_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "trace"
            destination.mkdir()
            with self.assertRaises(TraceExportError):
                export_private_trace(
                    destination,
                    enabled=True,
                    result=_result(),
                    split="test",
                    phase="eval",
                    metric_mask_by_interaction={},
                    problem_oov_interaction_ids=(),
                    identity=_identity(),
                )

    def test_an_enabled_export_without_destination_fails_closed(self) -> None:
        with self.assertRaises(TraceExportError):
            export_private_trace(
                None,
                enabled=True,
                result=_result(),
                split="test",
                phase="eval",
                metric_mask_by_interaction={},
                problem_oov_interaction_ids=(),
                identity=_identity(),
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
