"""Synthetic tests for the WP4-B1 Algebra 2005 preparation infrastructure.

No real dataset row is read here. Every fixture is generated in
memory, and the archive fixtures are built in a temporary directory.
"""

from __future__ import annotations

import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from kclearner.data.algebra2005_access import (
    AUTHORIZED_TRAIN_MEMBER,
    SEALED_MEMBER_NAMES,
    AccessLedger,
    Algebra2005AccessError,
    RoleRestrictedArchiveReader,
)
from kclearner.data.algebra2005_prepare import (
    REQUIRED_COLUMNS,
    Algebra2005ParseError,
    atomic_kc_set,
    composite_token,
    parse_algebra2005_rows,
    parse_kc_label,
    resolve_step_time,
    row_accounting,
)

_HEADER = "\t".join(REQUIRED_COLUMNS) + "\n"


def _row(
    *,
    learner: str = "L1",
    hierarchy: str = "Algebra I",
    problem: str = "P1",
    step: str = "S1",
    view: str = "1",
    kc: str = "Addition",
    correct: str = "1",
    ctt: str = "2006-01-01 10:00:00.000",
    set_: str = "2006-01-01 10:00:01.000",
) -> str:
    return "\t".join(
        [
            learner,
            hierarchy,
            problem,
            view,
            step,
            ctt,
            set_,
            correct,
            kc,
        ]
    )
def _synthetic_text(rows: list[str]) -> str:
    return _HEADER + "\n".join(rows) + "\n"


def _build_archive(directory: Path, *, train: str, extra: dict[str, str]) -> Path:
    archive_path = directory / "algebra_2005_2006.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(AUTHORIZED_TRAIN_MEMBER, train)
        for name, content in extra.items():
            archive.writestr(name, content)
    return archive_path


class AccessBoundaryTests(unittest.TestCase):
    """Cases 1-4: the access guard."""

    def test_train_member_access_succeeds(self) -> None:
        with TemporaryDirectory() as raw:
            directory = Path(raw)
            archive_path = _build_archive(
                directory,
                train=_synthetic_text([_row()]),
                extra={name: "sealed\n" for name in SEALED_MEMBER_NAMES},
            )
            reader = RoleRestrictedArchiveReader(archive_path)
            with reader.open_train_member() as handle:
                self.assertIn("Anon Student Id", handle.readline())

    def test_test_member_access_is_rejected_before_opening(self) -> None:
        with TemporaryDirectory() as raw:
            directory = Path(raw)
            archive_path = _build_archive(
                directory,
                train=_synthetic_text([_row()]),
                extra={name: "sealed\n" for name in SEALED_MEMBER_NAMES},
            )
            ledger = AccessLedger()
            reader = RoleRestrictedArchiveReader(archive_path, ledger=ledger)
            with self.assertRaises(Algebra2005AccessError):
                reader._authorize("algebra_2005_2006_test.txt")
            self.assertEqual(ledger.opened_member_names, ())
            self.assertEqual(
                ledger.content_access_count("algebra_2005_2006_test.txt"), 0
            )

    def test_master_member_access_is_rejected_before_opening(self) -> None:
        with TemporaryDirectory() as raw:
            directory = Path(raw)
            archive_path = _build_archive(
                directory,
                train=_synthetic_text([_row()]),
                extra={name: "sealed\n" for name in SEALED_MEMBER_NAMES},
            )
            ledger = AccessLedger()
            reader = RoleRestrictedArchiveReader(archive_path, ledger=ledger)
            with self.assertRaises(Algebra2005AccessError):
                reader._authorize("algebra_2005_2006_master.txt")
            self.assertEqual(ledger.opened_member_names, ())

    def test_unexpected_archive_member_access_is_rejected(self) -> None:
        with TemporaryDirectory() as raw:
            directory = Path(raw)
            archive_path = _build_archive(
                directory,
                train=_synthetic_text([_row()]),
                extra={"extra_member.txt": "x\n"},
            )
            ledger = AccessLedger()
            reader = RoleRestrictedArchiveReader(archive_path, ledger=ledger)
            with self.assertRaises(Algebra2005AccessError):
                reader._authorize("extra_member.txt")
            self.assertEqual(ledger.opened_member_names, ())

    def test_ledger_records_only_the_opened_member(self) -> None:
        with TemporaryDirectory() as raw:
            directory = Path(raw)
            archive_path = _build_archive(
                directory,
                train=_synthetic_text([_row()]),
                extra={name: "sealed\n" for name in SEALED_MEMBER_NAMES},
            )
            ledger = AccessLedger()
            reader = RoleRestrictedArchiveReader(archive_path, ledger=ledger)
            reader.train_member_sha256()
            with self.assertRaises(Algebra2005AccessError):
                reader._authorize("algebra_2005_2006_test.txt")
            summary = ledger.to_dict()
            self.assertEqual(
                summary["opened_member_names"], [AUTHORIZED_TRAIN_MEMBER]
            )
            self.assertEqual(
                summary["sealed_member_content_access_counters"],
                {"algebra_2005_2006_test.txt": 0, "algebra_2005_2006_master.txt": 0},
            )


class SchemaTests(unittest.TestCase):
    """Cases 5-7: schema, KC parsing and duplicate accounting."""

    def test_missing_required_column_is_reported(self) -> None:
        text = _HEADER.replace("\tProblem View", "")
        with self.assertRaises(Algebra2005ParseError) as caught:
            parse_algebra2005_rows(text.splitlines())
        self.assertIn("Problem View", str(caught.exception))

    def test_multi_kc_source_labels_are_preserved(self) -> None:
        rows, _ = parse_algebra2005_rows(
            _synthetic_text([_row(kc="Addition~~Subtraction")]).splitlines()
        )
        self.assertEqual(rows[0].kc_atomic, ("Addition", "Subtraction"))
        self.assertEqual(rows[0].kc_set, ("Addition", "Subtraction"))

    def test_duplicate_kc_labels_are_accounted_for(self) -> None:
        rows, _ = parse_algebra2005_rows(
            _synthetic_text([_row(kc="Addition~~Addition")]).splitlines()
        )
        self.assertEqual(rows[0].kc_atomic, ("Addition", "Addition"))
        self.assertEqual(rows[0].kc_set, ("Addition",))
        accounting = row_accounting(rows)
        self.assertEqual(accounting.validly_parsed_rows, 1)
        self.assertTrue(accounting.accounting_exact)

    def test_parse_kc_label_splits_and_keeps_source_order(self) -> None:
        self.assertEqual(parse_kc_label("A~~B~~C"), ("A", "B", "C"))
        self.assertEqual(parse_kc_label(""), ())
        self.assertEqual(parse_kc_label(None), ())


class CompositeEncodingTests(unittest.TestCase):
    """Case 8: deterministic, collision-free composite encoding."""

    def test_composite_encoding_is_deterministic_and_collision_free(self) -> None:
        first = composite_token(atomic_kc_set("Addition~~Subtraction"))
        second = composite_token(atomic_kc_set("Subtraction~~Addition"))
        self.assertEqual(first, second)
        # Unordered-set semantics: a repeated atomic label collapses into
        # the same set, so it must produce the same composite token.
        deduped = composite_token(atomic_kc_set("Addition~~Addition~~Subtraction"))
        self.assertEqual(first, deduped)
        # A genuinely different set must produce a different token.
        self.assertNotEqual(first, composite_token(atomic_kc_set("Addition")))
        # Length prefixing prevents an ambiguous split.
        self.assertNotEqual(
            composite_token(("A", "BC")), composite_token(("AB", "C"))
        )


class TimeResolutionTests(unittest.TestCase):
    """Cases 9-12: the official step_time rule and tie detection."""

    def test_correct_transaction_time_takes_precedence(self) -> None:
        resolved = resolve_step_time(
            "2006-01-01 10:00:00.000", "2006-01-01 09:00:00.000"
        )
        self.assertTrue(resolved.resolved)
        self.assertEqual(resolved.source_field, "Correct Transaction Time")
        self.assertEqual(resolved.value.hour, 10)

    def test_step_end_time_is_the_only_approved_fallback(self) -> None:
        resolved = resolve_step_time("", "2006-01-01 09:00:00.000")
        self.assertTrue(resolved.resolved)
        self.assertEqual(resolved.source_field, "Step End Time")

    def test_missing_both_time_fields_does_not_trigger_a_fallback(self) -> None:
        resolved = resolve_step_time("", "")
        self.assertFalse(resolved.resolved)
        self.assertIsNone(resolved.source_field)
        self.assertEqual(resolved.status, "missing")

    def test_equal_timestamps_are_detected_without_inventing_bundles(self) -> None:
        from kclearner.data.algebra2005_prepare import time_diagnostics

        rows, _ = parse_algebra2005_rows(
            _synthetic_text(
                [
                    _row(problem="P1", ctt="2006-01-01 10:00:00.000"),
                    _row(problem="P2", ctt="2006-01-01 10:00:00.000"),
                ]
            ).splitlines()
        )
        report = time_diagnostics(rows)
        self.assertEqual(report["equal_step_time_within_learner_group_count"], 1)
        self.assertEqual(report["equal_step_time_across_different_problems_group_count"], 1)
        self.assertFalse(report["bundles_constructed"])
        self.assertFalse(report["first_transaction_time_used_as_fallback"])


class DuplicateStepKeyTests(unittest.TestCase):
    """Case 13: duplicate documented step keys are reported."""

    def test_duplicate_documented_step_keys_are_reported(self) -> None:
        from kclearner.data.algebra2005_prepare import time_diagnostics

        rows, _ = parse_algebra2005_rows(
            _synthetic_text(
                [
                    _row(ctt="2006-01-01 10:00:00.000"),
                    _row(ctt="2006-01-01 11:00:00.000"),
                ]
            ).splitlines()
        )
        report = time_diagnostics(rows)
        self.assertEqual(report["duplicate_documented_step_key_count"], 1)
        self.assertEqual(report["duplicate_documented_step_key_extra_row_count"], 1)
        self.assertEqual(len(rows), 2)


class RowAccountingTests(unittest.TestCase):
    """Case 14: the row accounting is exact."""

    def test_row_accounting_is_exact(self) -> None:
        rows, _ = parse_algebra2005_rows(
            _synthetic_text(
                [
                    _row(),
                    _row(learner="", ctt="2006-01-01 10:00:00.000"),
                    _row(problem="P2", ctt="", set_=""),
                    _row(problem="P3", ctt="2006-01-01 10:00:00.000", correct=""),
                ]
            ).splitlines()
        )
        accounting = row_accounting(rows)
        self.assertTrue(accounting.accounting_exact)
        self.assertEqual(accounting.observed_source_rows, 4)
        self.assertEqual(accounting.validly_parsed_rows, 1)
        self.assertEqual(accounting.excluded_missing_learner, 1)
        self.assertEqual(accounting.excluded_missing_step_time, 1)
        self.assertEqual(accounting.excluded_missing_response, 1)
        payload = accounting.to_dict()
        self.assertEqual(
            payload["observed_train_source_rows"], payload["observed_source_rows"]
        )
        self.assertIsNone(payload["official_discarded_tail_rows"])


class DeterminismTests(unittest.TestCase):
    """Case 15: repeated diagnostics are deterministic."""

    def test_repeated_diagnostics_are_deterministic(self) -> None:
        from kclearner.data.algebra2005_prepare import (
            history_length_diagnostics,
            kc_diagnostics,
            time_diagnostics,
            valid_split_feasibility,
        )

        text = _synthetic_text(
            [
                _row(problem="P1", ctt="2006-01-01 10:00:00.000"),
                _row(problem="P2", ctt="2006-01-01 11:00:00.000"),
                _row(
                    problem="P3",
                    ctt="2006-01-01 12:00:00.000",
                    kc="Addition~~Subtraction",
                ),
            ]
        )
        first_rows, _ = parse_algebra2005_rows(text.splitlines())
        second_rows, _ = parse_algebra2005_rows(text.splitlines())
        for report in (
            kc_diagnostics,
            time_diagnostics,
            valid_split_feasibility,
            history_length_diagnostics,
        ):
            self.assertEqual(
                report(first_rows), report(second_rows), msg=report.__name__
            )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
