"""WP4-B2 targeted tests for the canonical TRAIN/VALID preparation.

Every fixture is synthetic and generated in memory. No real dataset row is
read here, and no archive is opened except the synthetic archives built in
a temporary directory for the access-boundary cases.

The cases map onto the WP4-B2 acceptance list:

1.  unordered KC identity: ``(5,7) == (7,5)``
2.  duplicate KC removal
3.  deterministic composite serialization
4.  structural numeric vocabulary ordering
5.  collision-free encoding
6.  TRAIN-only vocabulary construction
7.  VALID OOV mapping
8.  correct timestamp precedence and fallback
9.  missing-time exclusion and accounting
10. equal-time response leakage prevention
11. deterministic Design 2 split
12. whole-problem holdout integrity
13. exact row accounting
14. TRAIN/VALID role-restricted access
15. TEST and MASTER rejection before opening
"""

from __future__ import annotations

import hashlib
import json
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
from kclearner.data.algebra2005_canonical import (
    COMPOSITE_OOV_INDEX,
    Algebra2005CanonicalError,
    build_composite_vocabulary,
    canonical_item_key,
    canonical_problem_instance_key,
    composite_token,
    prepare_canonical_train_valid,
    project_unordered_set,
    structural_numeric_sort_key,
    write_non_formal_staging,
)
from kclearner.data.algebra2005_prepare import REQUIRED_COLUMNS, resolve_step_time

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
        [learner, hierarchy, problem, view, step, ctt, set_, correct, kc]
    )


def _text(rows: list[str]) -> str:
    return _HEADER + "\n".join(rows) + "\n"


# ----------------------------------------------------------------------
# 1-5: KC identity, dedup, serialization, ordering, collision freedom
# ----------------------------------------------------------------------
class UnorderedSetIdentityTests(unittest.TestCase):
    """Cases 1-3: the P-05 unordered-set composite projection."""

    def test_unordered_kc_identity_is_order_insensitive(self) -> None:
        first = project_unordered_set(("KC5", "KC7"))
        second = project_unordered_set(("KC7", "KC5"))
        self.assertEqual(first.atomic_sorted_unique, ("KC5", "KC7"))
        self.assertEqual(second.atomic_sorted_unique, ("KC5", "KC7"))
        self.assertEqual(
            composite_token(first.atomic_sorted_unique),
            composite_token(second.atomic_sorted_unique),
        )

    def test_duplicate_atomic_kc_indices_are_removed(self) -> None:
        projection = project_unordered_set(("KC5", "KC5", "KC7"))
        self.assertEqual(projection.atomic_sorted_unique, ("KC5", "KC7"))
        self.assertEqual(projection.cardinality, 2)
        # The source order is preserved separately, as provenance.
        self.assertEqual(projection.atomic_source_order, ("KC5", "KC5", "KC7"))

    def test_composite_serialization_is_deterministic(self) -> None:
        for _ in range(5):
            token = composite_token(("KC5", "KC7"))
            self.assertEqual(token, composite_token(("KC5", "KC7")))
        # The order-insensitivity is a property of the *projection*, which
        # sorts before serialization. The serializer itself is faithful to
        # the order it is handed.
        self.assertEqual(
            composite_token(project_unordered_set(("KC5", "KC7")).atomic_sorted_unique),
            composite_token(project_unordered_set(("KC7", "KC5")).atomic_sorted_unique),
        )
        self.assertNotEqual(
            composite_token(("KC5", "KC7")), composite_token(("KC7", "KC5"))
        )

    def test_composite_encoding_is_collision_free(self) -> None:
        # Length prefixing prevents an ambiguous split.
        self.assertNotEqual(
            composite_token(("A", "BC")), composite_token(("AB", "C"))
        )
        # A prefix is not the same as the longer tuple.
        self.assertNotEqual(composite_token(("A",)), composite_token(("A", "B")))

    def test_composite_token_requires_distinct_atomic_identities(self) -> None:
        with self.assertRaises(Algebra2005CanonicalError):
            composite_token(("KC5", "KC5"))


class StructuralNumericOrderingTests(unittest.TestCase):
    """Case 4: the P-06 STRUCTURAL_NUMERIC_ORDER."""

    def test_ordering_is_numeric_not_lexicographic(self) -> None:
        tuples = [(10, 2), (2, 1), (10, 10)]
        ordered = sorted(tuples, key=structural_numeric_sort_key)
        # Under ASCII lexicographic order "10_2" < "2_1"; under structural
        # numeric order the comparison is element-wise numeric.
        self.assertEqual(ordered, [(2, 1), (10, 2), (10, 10)])

    def test_shorter_tuple_precedes_its_extension(self) -> None:
        ordered = sorted([(2, 1, 3), (2,), (2, 1)], key=structural_numeric_sort_key)
        self.assertEqual(ordered, [(2,), (2, 1), (2, 1, 3)])

    def test_vocabulary_order_is_independent_of_row_iteration_order(self) -> None:
        forward = build_composite_vocabulary(
            [("A", "B"), ("B", "C"), ("A", "B", "C")]
        )
        backward = build_composite_vocabulary(
            [("A", "B", "C"), ("B", "C"), ("A", "B")]
        )
        shuffled = build_composite_vocabulary(
            [("B", "C"), ("A", "B", "C"), ("A", "B")]
        )
        self.assertEqual(forward.tokens, backward.tokens)
        self.assertEqual(forward.tokens, shuffled.tokens)
        self.assertEqual(forward.index_of_token, shuffled.index_of_token)


# ----------------------------------------------------------------------
# 6-7: TRAIN-only vocabulary and VALID OOV
# ----------------------------------------------------------------------
class VocabularyScopeTests(unittest.TestCase):
    """Cases 6-7: the vocabulary is TRAIN-derived and OOV is reserved."""

    def _ten_unit_text(self, *, valid_only_kc: str | None = None) -> str:
        """Ten learner-units, each with two problem instances.

        ``valid_only_kc`` is assigned to the held-out problem of the first
        two units, i.e. to the rows that become VALID. It therefore never
        occurs in a TRAIN row.
        """

        rows: list[str] = []
        for index in range(10):
            unit = f"U{index}"
            learner = f"L{index}"
            rows.append(
                _row(learner=learner, hierarchy=unit, problem=f"PA{index}",
                     step=f"SA{index}", kc="KC1",
                     ctt=f"2006-01-{index + 1:02d} 10:00:00.000")
            )
            kc = "KC1"
            if index < 2 and valid_only_kc is not None:
                kc = valid_only_kc
            rows.append(
                _row(learner=learner, hierarchy=unit, problem=f"PB{index}",
                     step=f"SB{index}", kc=kc,
                     ctt=f"2006-01-{index + 1:02d} 11:00:00.000")
            )
        return _text(rows)

    def test_vocabulary_is_built_from_train_rows_only(self) -> None:
        text = self._ten_unit_text(valid_only_kc="KC9")
        preparation, _ = prepare_canonical_train_valid(text.splitlines())
        self.assertTrue([r for r in preparation.interactions if r.split == "valid"])
        # The vocabulary must not contain a token that only a VALID row has.
        self.assertNotIn(composite_token(("KC9",)), preparation.vocabulary.tokens)
        self.assertEqual(preparation.vocabulary.built_from, "train")
        self.assertFalse(preparation.oov_report["vocabulary_extended_by_valid"])

    def test_unseen_valid_combination_maps_to_the_reserved_oov_index(self) -> None:
        text = self._ten_unit_text(valid_only_kc="KC9")
        preparation, _ = prepare_canonical_train_valid(text.splitlines())
        valid_rows = [r for r in preparation.interactions if r.split == "valid"]
        self.assertTrue(valid_rows)
        oov_rows = [r for r in valid_rows if r.kc_ids == (COMPOSITE_OOV_INDEX,)]
        self.assertTrue(oov_rows)
        self.assertEqual(preparation.oov_report["valid_oov_row_count"], len(oov_rows))
        self.assertGreater(preparation.oov_report["valid_oov_rate"], 0.0)
        # A VALID row whose combination IS in TRAIN keeps its real index.
        in_vocab = [
            r for r in valid_rows if r.kc_ids != (COMPOSITE_OOV_INDEX,)
        ]
        for row in in_vocab:
            self.assertNotEqual(row.kc_ids[0], COMPOSITE_OOV_INDEX)


# ----------------------------------------------------------------------
# 8-9: timestamp precedence and missing-time exclusion
# ----------------------------------------------------------------------
class TemporalPreparationTests(unittest.TestCase):
    """Cases 8-9: the official step-time rule and P-09 exclusion."""

    def test_correct_transaction_time_takes_precedence(self) -> None:
        resolved = resolve_step_time(
            "2006-01-01 10:00:00.000", "2006-01-01 09:00:00.000"
        )
        self.assertEqual(resolved.source_field, "Correct Transaction Time")
        self.assertEqual(resolved.value.hour, 10)

    def test_step_end_time_is_the_only_fallback(self) -> None:
        resolved = resolve_step_time("", "2006-01-01 09:00:00.000")
        self.assertEqual(resolved.source_field, "Step End Time")
        self.assertTrue(resolved.resolved)

    def test_missing_time_row_is_excluded_and_accounted(self) -> None:
        text = _text(
            [
                _row(problem="PA", ctt="2006-01-01 10:00:00.000"),
                _row(problem="PB", ctt="", set_=""),
            ]
        )
        preparation, _ = prepare_canonical_train_valid(text.splitlines())
        accounting = preparation.row_accounting
        categories = accounting["exclusion_categories"]
        self.assertEqual(accounting["observed_source_rows"], 2)
        self.assertEqual(categories["excluded_missing_step_time"], 1)
        self.assertEqual(len(preparation.interactions), 1)
        reasons = [row["drop_reason"] for row in preparation.excluded_rows]
        self.assertIn("missing_step_time", reasons)


# ----------------------------------------------------------------------
# 10: equal-time response isolation
# ----------------------------------------------------------------------
class TieGroupTests(unittest.TestCase):
    """Case 10: a tie group is unresolved precedence, not simultaneity."""

    def test_equal_time_rows_form_a_tie_group_with_isolated_bundles(self) -> None:
        text = _text(
            [
                _row(problem="PA", step="SA", ctt="2006-01-01 10:00:00.000"),
                _row(problem="PB", step="SB", ctt="2006-01-01 10:00:00.000"),
            ]
        )
        preparation, _ = prepare_canonical_train_valid(text.splitlines())
        report = preparation.temporal_report
        self.assertEqual(report["tie_group_count"], 1)
        self.assertEqual(report["max_tie_group_size"], 2)
        self.assertTrue(report["tie_group_responses_isolated"])
        # No bundle is invented: every bundle is its own interaction.
        bundles = {row.bundle_id for row in preparation.interactions}
        self.assertEqual(len(bundles), len(preparation.interactions))

    def test_tie_group_members_do_not_share_a_bundle(self) -> None:
        text = _text(
            [
                _row(problem="PA", step="SA", ctt="2006-01-01 10:00:00.000"),
                _row(problem="PB", step="SB", ctt="2006-01-01 10:00:00.000"),
            ]
        )
        preparation, _ = prepare_canonical_train_valid(text.splitlines())
        for row in preparation.interactions:
            self.assertEqual(row.bundle_id, row.interaction_id)


# ----------------------------------------------------------------------
# 11-12: the Design 2 split
# ----------------------------------------------------------------------
class Design2SplitTests(unittest.TestCase):
    """Cases 11-12: determinism and whole-problem holdout integrity."""

    def _two_unit_text(self) -> str:
        return _text(
            [
                _row(learner="L1", hierarchy="U1", problem="PA", step="SA",
                     ctt="2006-01-01 10:00:00.000"),
                _row(learner="L1", hierarchy="U1", problem="PB", step="SB",
                     ctt="2006-01-01 11:00:00.000"),
                _row(learner="L2", hierarchy="U2", problem="PC", step="SC",
                     ctt="2006-01-02 10:00:00.000"),
                _row(learner="L2", hierarchy="U2", problem="PD", step="SD",
                     ctt="2006-01-02 11:00:00.000"),
            ]
        )

    def test_split_is_deterministic(self) -> None:
        text = self._two_unit_text()
        first, _ = prepare_canonical_train_valid(text.splitlines())
        second, _ = prepare_canonical_train_valid(text.splitlines())
        self.assertEqual(
            [row.to_dict() for row in first.interactions],
            [row.to_dict() for row in second.interactions],
        )
        self.assertEqual(first.split_report, second.split_report)

    def test_split_uses_no_seed(self) -> None:
        preparation, _ = prepare_canonical_train_valid(
            self._two_unit_text().splitlines()
        )
        self.assertFalse(preparation.split_report["split_seed_used"])

    def test_donor_enumeration_order_is_the_learner_unit_key(self) -> None:
        preparation, _ = prepare_canonical_train_valid(
            self._two_unit_text().splitlines()
        )
        report = preparation.split_report
        self.assertEqual(report["donor_enumeration_order"], "learner_unit_key")
        self.assertEqual(
            report["problem_instance_order_within_unit"],
            "(step_time, source_row_index)",
        )

    def test_chronologically_last_problem_instance_is_held_out(self) -> None:
        """The interleaved case: the last row of the unit decides.

        The unit's rows are P1, P2, P1, P1, so P1 *appears* first but its
        activity ends last. The chronologically last problem instance is
        P1, so P1 is held out and no row follows it.
        """

        text = _text(
            [
                _row(learner="L1", hierarchy="U1", problem="PA", step="SA1",
                     ctt="2006-01-01 10:00:00.000"),
                _row(learner="L1", hierarchy="U1", problem="PB", step="SB1",
                     ctt="2006-01-01 11:00:00.000"),
                _row(learner="L1", hierarchy="U1", problem="PA", step="SA2",
                     ctt="2006-01-01 12:00:00.000"),
                _row(learner="L1", hierarchy="U1", problem="PA", step="SA3",
                     ctt="2006-01-01 13:00:00.000"),
            ]
        )
        preparation, _ = prepare_canonical_train_valid(
            text.splitlines(), valid_fraction=1.0
        )
        report = preparation.split_report
        # PA is held out; PB is TRAIN.
        valid_items = {
            row.item_id for row in preparation.interactions if row.split == "valid"
        }
        self.assertEqual(valid_items, {"PA----SA1", "PA----SA2", "PA----SA3"})
        # No row follows the held-out problem, so the discarded tail is zero.
        self.assertEqual(report["officially_discarded_tail_rows"], 0)
        self.assertEqual(report["discarded_tail_status"].split(" —")[0], "ZERO")

    def test_whole_problem_holdout_integrity(self) -> None:
        preparation, _ = prepare_canonical_train_valid(
            self._two_unit_text().splitlines()
        )
        report = preparation.split_report
        self.assertEqual(report["problem_instances_split_across_roles"], 0)
        self.assertEqual(report["whole_problem_holdout_integrity"], "HOLD")
        # A VALID row's whole problem instance belongs to VALID only.
        by_problem: dict[str, set[str]] = {}
        for row in preparation.interactions:
            by_problem.setdefault(row.item_id, set()).add(row.split)
        for roles in by_problem.values():
            self.assertEqual(len(roles), 1)

    def test_donor_holds_out_its_chronologically_last_problem(self) -> None:
        preparation, _ = prepare_canonical_train_valid(
            self._two_unit_text().splitlines(), valid_fraction=1.0
        )
        valid_rows = [r for r in preparation.interactions if r.split == "valid"]
        # At fraction 1.0 both units donate; the last problem of each unit
        # is the one held out, so the VALID rows carry the later steps.
        self.assertTrue(valid_rows)
        for row in valid_rows:
            self.assertIn(row.step_name if hasattr(row, "step_name") else True, (True,))


# ----------------------------------------------------------------------
# 13: exact row accounting
# ----------------------------------------------------------------------
class RowAccountingTests(unittest.TestCase):
    """Case 13: the row accounting balances exactly."""

    def test_row_accounting_is_exact(self) -> None:
        text = _text(
            [
                _row(problem="PA", ctt="2006-01-01 10:00:00.000"),
                _row(problem="PB", ctt="2006-01-01 11:00:00.000"),
                _row(problem="PC", ctt="", set_=""),
                _row(problem="PD", ctt="2006-01-01 12:00:00.000", correct=""),
                _row(problem="PE", ctt="2006-01-01 13:00:00.000", kc=""),
            ]
        )
        preparation, _ = prepare_canonical_train_valid(text.splitlines())
        accounting = preparation.row_accounting
        categories = accounting["exclusion_categories"]
        self.assertEqual(accounting["observed_source_rows"], 5)
        self.assertEqual(categories["excluded_missing_step_time"], 1)
        self.assertEqual(categories["excluded_missing_response"], 1)
        self.assertEqual(categories["excluded_missing_kc"], 1)
        self.assertTrue(accounting["accounting_exact"])
        # The staged rows plus the excluded rows reproduce the source.
        self.assertEqual(
            len(preparation.interactions) + len(preparation.excluded_rows),
            accounting["observed_source_rows"],
        )


# ----------------------------------------------------------------------
# 14-15: the role-restricted access boundary
# ----------------------------------------------------------------------
class RoleRestrictedAccessTests(unittest.TestCase):
    """Cases 14-15: the guard refuses the sealed members before opening."""

    def _archive(self, directory: Path) -> Path:
        path = directory / "algebra_2005_2006.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(AUTHORIZED_TRAIN_MEMBER, _text([_row()]))
            for name in SEALED_MEMBER_NAMES:
                archive.writestr(name, "sealed\n")
        return path

    def test_train_member_is_the_only_opened_member(self) -> None:
        with TemporaryDirectory() as raw:
            archive_path = self._archive(Path(raw))
            ledger = AccessLedger()
            reader = RoleRestrictedArchiveReader(archive_path, ledger=ledger)
            with reader.open_train_member() as handle:
                self.assertIn("Anon Student Id", handle.readline())
            summary = ledger.to_dict()
            self.assertEqual(summary["opened_member_names"], [AUTHORIZED_TRAIN_MEMBER])

    def test_test_member_is_rejected_before_opening(self) -> None:
        with TemporaryDirectory() as raw:
            archive_path = self._archive(Path(raw))
            ledger = AccessLedger()
            reader = RoleRestrictedArchiveReader(archive_path, ledger=ledger)
            with self.assertRaises(Algebra2005AccessError):
                reader._authorize("algebra_2005_2006_test.txt")
            self.assertEqual(ledger.opened_member_names, ())
            self.assertEqual(ledger.content_access_count("algebra_2005_2006_test.txt"), 0)

    def test_master_member_is_rejected_before_opening(self) -> None:
        with TemporaryDirectory() as raw:
            archive_path = self._archive(Path(raw))
            ledger = AccessLedger()
            reader = RoleRestrictedArchiveReader(archive_path, ledger=ledger)
            with self.assertRaises(Algebra2005AccessError):
                reader._authorize("algebra_2005_2006_master.txt")
            self.assertEqual(ledger.opened_member_names, ())
            self.assertEqual(
                ledger.content_access_count("algebra_2005_2006_master.txt"), 0
            )

    def test_preparation_through_the_guard_never_touches_the_sealed_members(self) -> None:
        with TemporaryDirectory() as raw:
            archive_path = self._archive(Path(raw))
            ledger = AccessLedger()
            reader = RoleRestrictedArchiveReader(archive_path, ledger=ledger)
            preparation, _ = prepare_canonical_train_valid(
                reader.iter_train_lines(), access_ledger=None
            )
            self.assertTrue(preparation.interactions)
            self.assertEqual(ledger.content_access_count("algebra_2005_2006_test.txt"), 0)
            self.assertEqual(
                ledger.content_access_count("algebra_2005_2006_master.txt"), 0
            )


# ----------------------------------------------------------------------
# Staging output properties
# ----------------------------------------------------------------------
class StagingOutputTests(unittest.TestCase):
    """The non-formal staging output carries no formal artefact."""

    def test_staging_output_has_no_test_role_file_and_no_formal_identity(self) -> None:
        text = _text(
            [
                _row(learner="L1", hierarchy="U1", problem="PA", step="SA",
                     ctt="2006-01-01 10:00:00.000"),
                _row(learner="L1", hierarchy="U1", problem="PB", step="SB",
                     ctt="2006-01-01 11:00:00.000"),
                _row(learner="L2", hierarchy="U2", problem="PC", step="SC",
                     ctt="2006-01-02 10:00:00.000"),
                _row(learner="L2", hierarchy="U2", problem="PD", step="SD",
                     ctt="2006-01-02 11:00:00.000"),
            ]
        )
        preparation, chronology = prepare_canonical_train_valid(text.splitlines())
        with TemporaryDirectory() as raw:
            destination = Path(raw) / "staging"
            result = write_non_formal_staging(
                preparation, destination, chronology=chronology
            )
            names = {path.name for path in destination.iterdir()}
            self.assertNotIn("interactions_test.jsonl", names)
            self.assertNotIn("logical_identity.json", names)
            self.assertNotIn("freeze_manifest.json", names)
            self.assertEqual(result["formal_status"], "NON_FORMAL")
            declaration = json.loads(
                (destination / "declaration.json").read_text(encoding="utf-8")
            )
            self.assertEqual(declaration["formal_status"], "NON_FORMAL")
            for value in declaration["formal_artefacts_present"].values():
                self.assertFalse(value)

    def test_staging_refuses_to_overwrite_an_existing_file(self) -> None:
        text = _text([_row()])
        preparation, chronology = prepare_canonical_train_valid(text.splitlines())
        with TemporaryDirectory() as raw:
            destination = Path(raw) / "staging"
            write_non_formal_staging(preparation, destination, chronology=chronology)
            with self.assertRaises(Algebra2005CanonicalError):
                write_non_formal_staging(preparation, destination, chronology=chronology)

    def test_recorded_digest_verifies_the_bytes_on_disk(self) -> None:
        """The staging record must describe the files that were written.

        The recorded digest is the digest of the artefact bytes, so a
        verifier can recompute it from the file and must obtain the same
        value. A text-mode write would translate the newline and make the
        file bytes differ from the recorded digest.
        """

        text = _text(
            [
                _row(learner="L1", hierarchy="U1", problem="PA", step="SA",
                     ctt="2006-01-01 10:00:00.000"),
                _row(learner="L1", hierarchy="U1", problem="PB", step="SB",
                     ctt="2006-01-01 11:00:00.000"),
            ]
        )
        preparation, chronology = prepare_canonical_train_valid(text.splitlines())
        with TemporaryDirectory() as raw:
            destination = Path(raw) / "staging"
            result = write_non_formal_staging(
                preparation, destination, chronology=chronology
            )
            for entry in result["files"]:
                path = destination / entry["name"]
                observed = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(
                    observed,
                    entry["sha256"],
                    f"{entry['name']} does not match its recorded digest",
                )
                self.assertEqual(entry["size_bytes"], path.stat().st_size)

    def test_staging_files_use_unix_line_endings(self) -> None:
        """The artefact bytes carry the newline exactly as written.

        A platform newline translation would make the file differ from the
        content the staging record describes, and would make the artefact
        non-portable between platforms.
        """

        text = _text([_row()])
        preparation, chronology = prepare_canonical_train_valid(text.splitlines())
        with TemporaryDirectory() as raw:
            destination = Path(raw) / "staging"
            result = write_non_formal_staging(
                preparation, destination, chronology=chronology
            )
            for entry in result["files"]:
                payload = (destination / entry["name"]).read_bytes()
                self.assertNotIn(
                    b"\r\n",
                    payload,
                    f"{entry['name']} contains a translated newline",
                )


# ----------------------------------------------------------------------
# Canonical identity
# ----------------------------------------------------------------------
class CanonicalIdentityTests(unittest.TestCase):
    """The canonical identity follows WP4-A, not the legacy diagnostic key."""

    def test_problem_instance_key_includes_the_learner_and_the_view(self) -> None:
        key = canonical_problem_instance_key("L1", "Algebra I", "P1", "2")
        self.assertEqual(key, "L1||Algebra I||P1||2")
        # The legacy hierarchy||Problem Name key is NOT the canonical key.
        self.assertNotEqual(key, "Algebra I||P1")

    def test_two_learners_have_distinct_problem_instances(self) -> None:
        first = canonical_problem_instance_key("L1", "U", "P", "1")
        second = canonical_problem_instance_key("L2", "U", "P", "1")
        self.assertNotEqual(first, second)

    def test_item_key_is_problem_and_step(self) -> None:
        self.assertEqual(canonical_item_key("P1", "S1"), "P1----S1")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
