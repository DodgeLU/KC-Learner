"""Synthetic tests for the TRAIN/VALID problem-OOV diagnostic tool.

These tests build a tiny synthetic staging in a temporary directory. They
never read real ASSISTments data, and they never touch the real staging.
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

from optional_dependencies import requires_pyarrow

_TOOL_PATH = (
    Path(__file__).resolve().parents[1] / "tools" / "assistments_train_oov_diagnostic.py"
)


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "assistments_train_oov_diagnostic", _TOOL_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_staging(root: Path, *, train_rows, valid_rows, item_ids, learner_ids):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root.mkdir(parents=True, exist_ok=True)

    def _table(rows):
        return pa.table(
            {
                "interaction_id": [r["interaction_id"] for r in rows],
                "learner_id": [r["learner_id"] for r in rows],
                "item_id": [r["item_id"] for r in rows],
                "kc_ids": [r["kc_ids"] for r in rows],
                "metric_mask": [r["metric_mask"] for r in rows],
            }
        )

    for name, rows in (("train", train_rows), ("valid", valid_rows)):
        pq.write_table(_table(rows), root / f"{name}.parquet")

    # A TEST file that must never be opened. Its content is deliberately
    # not valid parquet so that any accidental read fails loudly.
    (root / "test.parquet").write_bytes(b"THIS FILE MUST NEVER BE READ")

    vocabulary = {
        "vocab_id": "assist17_train_valid_problem_skill_v1",
        "item_ids": list(item_ids),
        "item_count": len(item_ids),
        "learner_ids": list(learner_ids),
        "learner_count": len(learner_ids),
        "kc_ids": ["kc_a", "kc_b"],
        "kc_count": 2,
        "kc_ids_sha256": "synthetic",
        "item_ids_sha256": "synthetic",
        "learner_ids_sha256": "synthetic",
        "source_partitions": ["train", "valid"],
        "test_included": False,
    }
    (root / "vocabulary.json").write_text(json.dumps(vocabulary), encoding="utf-8")

    manifest = {
        "dataset_id": "assistments2017",
        "protocol_id": "ASSISTMENTS2017_MAIN_V1",
        "preprocessing_version": "assist17_primary_v1",
        "dataset_logical_hash": "synthetic-logical-hash",
        "row_counts": {
            "train": len(train_rows),
            "valid": len(valid_rows),
            "test": 0,
            "eligible": len(train_rows) + len(valid_rows),
        },
        "files_sha256": {
            "train": _sha256(root / "train.parquet"),
            "valid": _sha256(root / "valid.parquet"),
            "test": _sha256(root / "test.parquet"),
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


@requires_pyarrow
class TestTrainValidOovDiagnostic(unittest.TestCase):
    def setUp(self) -> None:
        self.tool = _load_tool()
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "staging"

    def _rows(self, prefix, specs):
        return [
            {
                "interaction_id": f"{prefix}-{index}",
                "learner_id": spec["learner_id"],
                "item_id": spec["item_id"],
                "kc_ids": [0],
                "metric_mask": spec.get("metric_mask", True),
            }
            for index, spec in enumerate(specs)
        ]

    def _run(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = self.tool.main(["--dataset-dir", str(self.root)])
        return code, json.loads(buffer.getvalue())

    def test_it_counts_problem_oov_rows_in_both_train_and_valid(self) -> None:
        _write_staging(
            self.root,
            train_rows=self._rows(
                "t",
                [
                    {"learner_id": "L1", "item_id": "10"},
                    {"learner_id": "L1", "item_id": "11"},
                    {"learner_id": "L2", "item_id": "999"},
                    {"learner_id": "L2", "item_id": "12"},
                ],
            ),
            valid_rows=self._rows(
                "v",
                [
                    {"learner_id": "L3", "item_id": "13"},
                    {"learner_id": "L3", "item_id": "888"},
                ],
            ),
            item_ids=["10", "11", "12", "13"],
            learner_ids=["L1", "L2", "L3"],
        )

        code, report = self._run()
        self.assertEqual(code, 0)

        self.assertEqual(report["counts"]["train"]["rows"], 4)
        self.assertEqual(report["counts"]["train"]["problem_oov_rows"], 1)
        self.assertEqual(report["counts"]["train"]["problem_oov_learners"], 1)
        self.assertEqual(report["counts"]["train"]["metric_eligible_rows"], 4)

        self.assertEqual(report["counts"]["valid"]["rows"], 2)
        self.assertEqual(report["counts"]["valid"]["problem_oov_rows"], 1)
        self.assertEqual(report["counts"]["valid"]["problem_oov_learners"], 1)
        self.assertEqual(report["counts"]["valid"]["metric_eligible_rows"], 2)

        self.assertEqual(report["counts"]["total"]["rows"], 6)
        self.assertEqual(report["counts"]["total"]["problem_oov_rows"], 2)

    def test_it_measures_the_learner_and_kc_dimensions_separately(self) -> None:
        _write_staging(
            self.root,
            train_rows=self._rows(
                "t",
                [
                    {"learner_id": "L1", "item_id": "10"},
                    {"learner_id": "OUTSIDE", "item_id": "11"},
                ],
            ),
            valid_rows=self._rows(
                "v", [{"learner_id": "L1", "item_id": "10"}]
            ),
            item_ids=["10", "11"],
            learner_ids=["L1"],
        )

        _, report = self._run()
        train = report["counts"]["train"]
        self.assertEqual(train["problem_oov_item_rows"], 0)
        self.assertEqual(train["problem_oov_learner_rows"], 1)
        self.assertEqual(train["problem_oov_kc_rows"], 0)
        self.assertEqual(train["problem_oov_rows"], 1)

    def test_it_verifies_the_input_digests_against_the_staging_manifest(self) -> None:
        _write_staging(
            self.root,
            train_rows=self._rows("t", [{"learner_id": "L1", "item_id": "10"}]),
            valid_rows=self._rows("v", [{"learner_id": "L1", "item_id": "10"}]),
            item_ids=["10"],
            learner_ids=["L1"],
        )

        _, report = self._run()
        self.assertTrue(
            report["input_provenance"]["train.parquet"][
                "matches_staging_recorded_sha256"
            ]
        )
        self.assertTrue(
            report["input_provenance"]["valid.parquet"][
                "matches_staging_recorded_sha256"
            ]
        )

    def test_it_never_opens_the_test_file(self) -> None:
        _write_staging(
            self.root,
            train_rows=self._rows("t", [{"learner_id": "L1", "item_id": "10"}]),
            valid_rows=self._rows("v", [{"learner_id": "L1", "item_id": "10"}]),
            item_ids=["10"],
            learner_ids=["L1"],
        )

        opened: list[str] = []
        original_open = Path.open

        def _tracking_open(self, *args, **kwargs):
            opened.append(str(self))
            return original_open(self, *args, **kwargs)

        Path.open = _tracking_open
        try:
            _, report = self._run()
        finally:
            Path.open = original_open

        self.assertNotIn(str(self.root / "test.parquet"), opened)
        self.assertIn(str(self.root / "train.parquet"), opened)
        self.assertIn(str(self.root / "valid.parquet"), opened)

        self.assertFalse(report["access_boundary"]["test_content_accessed"])
        self.assertFalse(report["access_boundary"]["all_role_loader_used"])
        self.assertFalse(report["access_boundary"]["logical_hash_recomputed"])
        self.assertEqual(report["access_boundary"]["files_not_read"], ["test.parquet"])

    def test_it_refuses_to_overwrite_an_existing_report(self) -> None:
        _write_staging(
            self.root,
            train_rows=self._rows("t", [{"learner_id": "L1", "item_id": "10"}]),
            valid_rows=self._rows("v", [{"learner_id": "L1", "item_id": "10"}]),
            item_ids=["10"],
            learner_ids=["L1"],
        )
        destination = self.root / "report.json"
        destination.write_text("{}", encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.tool.main(
                ["--dataset-dir", str(self.root), "--output", str(destination)]
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
