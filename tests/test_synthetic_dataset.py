"""Synthetic canonical dataset generator. No real student data.

The generator writes the plain canonical layout. The formal role layout
is obtained through the existing
``kclearner.experiments.external_formal.materialize_formal_directory``.
No identity hash is computed by the generator itself.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from kclearner.data.canonical_dataset import (
    DECLARATION_NAME,
    INTERACTIONS_NAME,
    ITEM_IDS_NAME,
    KC_IDS_NAME,
    LEARNER_IDS_NAME,
    CanonicalDatasetError,
    load_canonical_dataset,
)
from kclearner.data.logical_identity import hash_ordered_ids
from kclearner.data.publish import PublishError
from kclearner.examples.synthetic_dataset import (
    DATASET_ID,
    DEFAULT_SEED,
    METRIC_MASK_SEMANTICS,
    OOV_REPRESENTATION_SEMANTICS_ID,
    PREPROCESSING_VERSION,
    PROTOCOL_ID,
    build_synthetic_dataset,
    generate_synthetic_canonical_dataset,
)


def _groups(dataset) -> dict[tuple[str, str], list]:
    groups: dict[tuple[str, str], list] = {}
    for row in dataset.interactions:
        groups.setdefault((row.learner_id, row.bundle_id), []).append(row)
    return groups


class GeneratorOutputTests(unittest.TestCase):
    """The generated directory is complete and self-consistent."""

    def test_directory_contains_the_canonical_files(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            for name in (
                DECLARATION_NAME,
                INTERACTIONS_NAME,
                LEARNER_IDS_NAME,
                ITEM_IDS_NAME,
                KC_IDS_NAME,
            ):
                self.assertTrue((root / name).is_file(), f"missing {name}")

    def test_declaration_uses_the_contract_version_tokens(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            declaration = json.loads(
                (root / DECLARATION_NAME).read_text(encoding="utf-8")
            )
        self.assertEqual(declaration["dataset_id"], DATASET_ID)
        self.assertEqual(declaration["protocol_id"], PROTOCOL_ID)
        self.assertEqual(declaration["preprocessing_version"], PREPROCESSING_VERSION)
        self.assertEqual(
            declaration["oov_representation_semantics_id"],
            OOV_REPRESENTATION_SEMANTICS_ID,
        )
        self.assertEqual(declaration["metric_mask_semantics"], METRIC_MASK_SEMANTICS)
        self.assertTrue(declaration["provenance"]["synthetic"])
        self.assertEqual(
            declaration["provenance"]["kind"], "synthetic_demonstration"
        )

    def test_report_counts_match_the_written_rows(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            report = generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            dataset = load_canonical_dataset(root)
        self.assertEqual(report.learner_count, len(dataset.learner_ids))
        self.assertEqual(report.item_count, len(dataset.item_ids))
        self.assertEqual(report.kc_count, len(dataset.kc_ids))
        self.assertEqual(sum(report.row_counts.values()), len(dataset.interactions))
        self.assertEqual(
            report.metric_eligible_count + report.metric_ineligible_count,
            len(dataset.interactions),
        )

    def test_knowledge_component_ids_are_canonical_decimal_integers(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            tokens = (root / KC_IDS_NAME).read_text(encoding="utf-8").splitlines()
        for token in tokens:
            self.assertTrue(token.isdigit(), f"{token!r} is not a decimal integer")
            self.assertFalse(token.startswith("0") and len(token) > 1)


class CanonicalValidationTests(unittest.TestCase):
    """The existing canonical loader accepts the generated directory."""

    def test_canonical_loader_accepts_the_generated_directory(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            dataset = load_canonical_dataset(root)
        self.assertEqual(dataset.dataset_id, DATASET_ID)
        self.assertEqual(dataset.protocol_id, PROTOCOL_ID)
        self.assertEqual(len(dataset.dataset_logical_hash), 64)
        self.assertEqual(len(dataset.dataset_contract_hash), 64)

    def test_split_roles_are_train_valid_and_test(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            dataset = load_canonical_dataset(root)
        roles = dict(dataset.split_roles)
        self.assertEqual(sorted(roles.values()), ["test", "train", "valid"])
        self.assertEqual(len(dataset.split_roles), 3)

    def test_every_row_belongs_to_a_declared_split(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            dataset = load_canonical_dataset(root)
        declared = {split_id for split_id, _role in dataset.split_roles}
        for row in dataset.interactions:
            self.assertIn(row.split, declared)


class DeterminismTests(unittest.TestCase):
    """The same seed reproduces the same bytes and the same identity."""

    def test_same_seed_reproduces_identical_files(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "a"
            second = root / "b"
            generate_synthetic_canonical_dataset(first, seed=4242)
            generate_synthetic_canonical_dataset(second, seed=4242)
            for name in (
                DECLARATION_NAME,
                INTERACTIONS_NAME,
                LEARNER_IDS_NAME,
                ITEM_IDS_NAME,
                KC_IDS_NAME,
            ):
                self.assertEqual(
                    (first / name).read_bytes(),
                    (second / name).read_bytes(),
                    f"{name} differs between two runs with the same seed",
                )

    def test_same_seed_reproduces_the_same_identity(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = generate_synthetic_canonical_dataset(root / "a", seed=4242)
            second = generate_synthetic_canonical_dataset(root / "b", seed=4242)
        self.assertEqual(first.dataset_logical_hash, second.dataset_logical_hash)
        self.assertEqual(first.dataset_contract_hash, second.dataset_contract_hash)

    def test_identity_does_not_depend_on_the_output_path(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shallow = generate_synthetic_canonical_dataset(
                root / "one", seed=99
            )
            deep = generate_synthetic_canonical_dataset(
                root / "x" / "y" / "two", seed=99
            )
        self.assertEqual(shallow.dataset_logical_hash, deep.dataset_logical_hash)
        self.assertEqual(shallow.dataset_contract_hash, deep.dataset_contract_hash)

    def test_different_seed_changes_the_content_and_the_logical_identity(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = generate_synthetic_canonical_dataset(root / "a", seed=1)
            second = generate_synthetic_canonical_dataset(root / "b", seed=2)
            first_bytes = (root / "a" / INTERACTIONS_NAME).read_bytes()
            second_bytes = (root / "b" / INTERACTIONS_NAME).read_bytes()
        self.assertNotEqual(first_bytes, second_bytes)
        self.assertNotEqual(first.dataset_logical_hash, second.dataset_logical_hash)

    def test_global_random_state_is_not_consumed(self) -> None:
        import random

        random.seed(1234)
        expected = random.random()
        random.seed(1234)
        build_synthetic_dataset(seed=7)
        observed = random.random()
        self.assertEqual(expected, observed)

    def test_contract_identity_binds_the_logical_identity_and_the_contract_fields(
        self,
    ) -> None:
        # The contract identity binds the dataset logical hash together
        # with the declared contract fields: canonical schema version,
        # bundle semantics, OOV representation, metric mask semantics and
        # the split roles. Because the logical hash changes with the seed,
        # the contract identity changes with the seed as well.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = generate_synthetic_canonical_dataset(root / "a", seed=1)
            second = generate_synthetic_canonical_dataset(root / "b", seed=2)
        self.assertNotEqual(first.dataset_logical_hash, second.dataset_logical_hash)
        self.assertNotEqual(first.dataset_contract_hash, second.dataset_contract_hash)

    def test_contract_identity_is_stable_for_unchanged_contract_and_content(
        self,
    ) -> None:
        # The contract identity is a pure function of the logical identity
        # and the declared contract fields. It is reproducible and it does
        # not depend on the output path.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = generate_synthetic_canonical_dataset(root / "a", seed=1)
            second = generate_synthetic_canonical_dataset(root / "b", seed=1)
        self.assertEqual(first.dataset_contract_hash, second.dataset_contract_hash)

    def test_changed_content_changes_the_logical_identity(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            before = load_canonical_dataset(root).dataset_logical_hash
            path = root / INTERACTIONS_NAME
            lines = path.read_text(encoding="utf-8").splitlines()
            first = json.loads(lines[0])
            first["correct"] = 1 - int(first["correct"])
            lines[0] = json.dumps(first, sort_keys=True)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            after = load_canonical_dataset(root).dataset_logical_hash
        self.assertNotEqual(before, after)


class VocabularyTests(unittest.TestCase):
    """The vocabulary is ordered, unique, and stable."""

    def test_vocabulary_is_ordered_and_unique(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            dataset = load_canonical_dataset(root)
        for ids in (dataset.learner_ids, dataset.item_ids, dataset.kc_ids):
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue(all(value != "" for value in ids))

    def test_vocabulary_order_is_the_file_order(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            dataset = load_canonical_dataset(root)
            learners = (root / LEARNER_IDS_NAME).read_text(encoding="utf-8").splitlines()
            items = (root / ITEM_IDS_NAME).read_text(encoding="utf-8").splitlines()
        self.assertEqual(dataset.learner_ids, tuple(learners))
        self.assertEqual(dataset.item_ids, tuple(items))

    def test_cohort_and_vocabulary_hashes_match_the_ordered_ids(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            dataset = load_canonical_dataset(root)
        self.assertEqual(
            dataset.logical_identity.cohort_hash,
            hash_ordered_ids(dataset.learner_ids),
        )
        self.assertEqual(
            dataset.logical_identity.item_vocabulary_hash,
            hash_ordered_ids(dataset.item_ids),
        )
        self.assertEqual(
            dataset.logical_identity.kc_vocabulary_hash,
            hash_ordered_ids(dataset.kc_ids),
        )


class SemanticCoverageTests(unittest.TestCase):
    """The generated rows cover the semantics the workflow needs."""

    def test_interaction_ids_are_unique(self) -> None:
        dataset = build_synthetic_dataset(seed=DEFAULT_SEED)
        ids = [row.interaction_id for row in dataset.interactions]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(value.strip() != "" for value in ids))

    def test_learner_local_order_is_contiguous_and_unique(self) -> None:
        dataset = build_synthetic_dataset(seed=DEFAULT_SEED)
        by_learner: dict[str, list[int]] = {}
        for row in dataset.interactions:
            by_learner.setdefault(row.learner_id, []).append(row.order)
        for learner_id, orders in by_learner.items():
            self.assertEqual(
                sorted(orders), list(range(len(orders))), f"learner {learner_id}"
            )

    def test_bundles_do_not_cross_a_split_or_a_learner(self) -> None:
        dataset = build_synthetic_dataset(seed=DEFAULT_SEED)
        learners: dict[str, set[str]] = {}
        splits: dict[str, set[str]] = {}
        for row in dataset.interactions:
            learners.setdefault(row.bundle_id, set()).add(row.learner_id)
            splits.setdefault(row.bundle_id, set()).add(str(row.split))
        for bundle_id, found in learners.items():
            self.assertEqual(len(found), 1, f"bundle {bundle_id} spans learners")
        for bundle_id, found in splits.items():
            self.assertEqual(len(found), 1, f"bundle {bundle_id} spans splits")

    def test_bundles_are_contiguous_inside_one_learner(self) -> None:
        dataset = build_synthetic_dataset(seed=DEFAULT_SEED)
        by_learner: dict[str, list] = {}
        for row in dataset.interactions:
            by_learner.setdefault(row.learner_id, []).append(row)
        for learner_id, rows in by_learner.items():
            ordered = sorted(rows, key=lambda row: row.order)
            closed: set[str] = set()
            open_bundle: str | None = None
            for row in ordered:
                if row.bundle_id == open_bundle:
                    continue
                if open_bundle is not None:
                    closed.add(open_bundle)
                self.assertNotIn(
                    row.bundle_id,
                    closed,
                    f"learner {learner_id} revisits a closed bundle",
                )
                open_bundle = row.bundle_id

    def test_there_is_a_single_row_bundle_and_a_multi_row_bundle(self) -> None:
        dataset = build_synthetic_dataset(seed=DEFAULT_SEED)
        sizes = [len(rows) for rows in _groups(dataset).values()]
        self.assertIn(1, sizes)
        self.assertTrue(any(size > 1 for size in sizes))

    def test_a_multi_row_bundle_repeats_one_response_value(self) -> None:
        # A repeated response value across the bundle is what makes the
        # mean-gradient update non-zero.
        dataset = build_synthetic_dataset(seed=DEFAULT_SEED)
        found = False
        for rows in _groups(dataset).values():
            if len(rows) > 1 and len({row.correct for row in rows}) == 1:
                found = True
                break
        self.assertTrue(found)

    def test_at_least_one_interaction_carries_multiple_knowledge_components(self) -> None:
        dataset = build_synthetic_dataset(seed=DEFAULT_SEED)
        self.assertTrue(
            any(len(row.kc_ids) >= 2 for row in dataset.interactions)
        )

    def test_a_single_row_bundle_may_carry_no_knowledge_component(self) -> None:
        dataset = build_synthetic_dataset(seed=DEFAULT_SEED)
        self.assertTrue(
            any(
                len(rows) == 1 and len(rows[0].kc_ids) == 0
                for rows in _groups(dataset).values()
            )
        )

    def test_a_metric_ineligible_row_is_kept_in_the_execution_sequence(self) -> None:
        dataset = build_synthetic_dataset(seed=DEFAULT_SEED)
        ineligible = [row for row in dataset.interactions if not row.metric_mask]
        self.assertTrue(ineligible)
        for row in ineligible:
            self.assertTrue(row.interaction_id)
            self.assertGreaterEqual(row.order, 0)
            self.assertIsNotNone(row.split)

    def test_valid_and_test_hold_both_response_classes(self) -> None:
        dataset = build_synthetic_dataset(seed=DEFAULT_SEED)
        for split_id in ("synthetic_valid_v1", "synthetic_test_v1"):
            eligible = [
                row
                for row in dataset.interactions
                if row.split == split_id and row.metric_mask
            ]
            self.assertTrue(eligible, split_id)
            self.assertEqual({row.correct for row in eligible}, {0, 1}, split_id)

    def test_a_single_bundle_id_is_not_reused_across_learners(self) -> None:
        # The canonical contract rejects a bundle that spans learners, so
        # the generator scopes every bundle identifier to one learner.
        dataset = build_synthetic_dataset(seed=DEFAULT_SEED)
        by_bundle: dict[str, set[str]] = {}
        for row in dataset.interactions:
            by_bundle.setdefault(row.bundle_id, set()).add(row.learner_id)
        self.assertTrue(all(len(found) == 1 for found in by_bundle.values()))

    def test_no_real_dataset_identifier_is_used(self) -> None:
        dataset = build_synthetic_dataset(seed=DEFAULT_SEED)
        self.assertNotIn("ednet", dataset.dataset_id.lower())
        self.assertNotIn("assist", dataset.dataset_id.lower())
        for identifier in dataset.learner_ids + dataset.item_ids:
            self.assertTrue(identifier.startswith("synthetic_"))

    def test_timestamps_do_not_regress_inside_a_learner(self) -> None:
        dataset = build_synthetic_dataset(seed=DEFAULT_SEED)
        by_learner: dict[str, list] = {}
        for row in dataset.interactions:
            by_learner.setdefault(row.learner_id, []).append(row)
        for learner_id, rows in by_learner.items():
            ordered = sorted(rows, key=lambda row: row.order)
            stamps = [row.timestamp for row in ordered]
            self.assertEqual(stamps, sorted(stamps), learner_id)


class PublicationTests(unittest.TestCase):
    """The generator never silently overwrites existing user data."""

    def test_an_existing_identical_directory_is_reused(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            first = generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            second = generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
        self.assertFalse(first.reused)
        self.assertTrue(second.reused)
        self.assertEqual(first.dataset_logical_hash, second.dataset_logical_hash)

    def test_a_different_dataset_does_not_overwrite_the_existing_directory(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            before = (root / INTERACTIONS_NAME).read_bytes()
            with self.assertRaises(PublishError):
                generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED + 1)
            after = (root / INTERACTIONS_NAME).read_bytes()
        self.assertEqual(before, after)

    def test_rebuild_replaces_the_existing_directory(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            report = generate_synthetic_canonical_dataset(
                root, seed=DEFAULT_SEED + 1, rebuild=True
            )
        self.assertFalse(report.reused)

    def test_a_non_empty_destination_is_not_touched_on_failure(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            root.mkdir(parents=True)
            marker = root / "user-file.txt"
            marker.write_text("keep me", encoding="utf-8")
            with self.assertRaises(Exception):
                generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            self.assertTrue(marker.is_file())
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep me")

    def test_no_staging_directory_is_left_behind(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "synthetic"
            generate_synthetic_canonical_dataset(target, seed=DEFAULT_SEED)
            leftovers = [
                entry.name
                for entry in root.iterdir()
                if ".incomplete." in entry.name
            ]
        self.assertEqual(leftovers, [])


class FormalInputLayoutTests(unittest.TestCase):
    """The generated directory can be turned into formal role files."""

    def test_materialize_produces_the_role_layout(self) -> None:
        from kclearner.experiments.external_formal import (
            materialize_formal_directory,
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic = root / "synthetic"
            report = generate_synthetic_canonical_dataset(
                synthetic, seed=DEFAULT_SEED
            )
            formal = root / "formal"
            materialize_formal_directory(synthetic, formal)
            for name in (
                "interactions_train.jsonl",
                "interactions_valid.jsonl",
                "interactions_test.jsonl",
                "logical_identity.json",
                DECLARATION_NAME,
            ):
                self.assertTrue((formal / name).is_file(), f"missing {name}")

    def test_role_files_preserve_the_dataset_identity(self) -> None:
        from kclearner.experiments.external_formal import (
            materialize_formal_directory,
            rebuild_identity_from_role_files,
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic = root / "synthetic"
            report = generate_synthetic_canonical_dataset(
                synthetic, seed=DEFAULT_SEED
            )
            formal = root / "formal"
            materialize_formal_directory(synthetic, formal)
            logical, contract = rebuild_identity_from_role_files(formal)
        self.assertEqual(logical, report.dataset_logical_hash)
        self.assertEqual(contract, report.dataset_contract_hash)

    def test_the_sealed_identity_carries_the_test_split_commitment(self) -> None:
        from kclearner.experiments.external_formal import (
            materialize_formal_directory,
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic = root / "synthetic"
            report = generate_synthetic_canonical_dataset(
                synthetic, seed=DEFAULT_SEED
            )
            formal = root / "formal"
            materialize_formal_directory(synthetic, formal)
            sealed = json.loads(
                (formal / "logical_identity.json").read_text(encoding="utf-8")
            )
        self.assertEqual(
            sealed["dataset_logical_hash"], report.dataset_logical_hash
        )
        self.assertEqual(
            sealed["dataset_contract_hash"], report.dataset_contract_hash
        )
        splits = {
            entry["split_id"]: entry
            for entry in sealed["dataset_logical_identity"]["splits"]
        }
        self.assertIn("synthetic_test_v1", splits)
        self.assertEqual(
            splits["synthetic_test_v1"]["row_count"],
            report.row_counts["synthetic_test_v1"],
        )
        self.assertEqual(len(splits["synthetic_test_v1"]["logical_hash"]), 64)


class GeneratorContractTests(unittest.TestCase):
    """The generator refuses invalid shapes."""

    def test_invalid_shapes_are_rejected(self) -> None:
        for kwargs in (
            {"seed": -1},
            {"learner_count": 0},
            {"item_count": 1},
            {"kc_count": 0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    build_synthetic_dataset(**kwargs)

    def test_the_generator_does_not_register_a_frozen_dataset(self) -> None:
        from kclearner.experiments.config import DATASET_PROTOCOL_IDS

        self.assertNotIn(DATASET_ID, DATASET_PROTOCOL_IDS)
        self.assertNotIn(PROTOCOL_ID, DATASET_PROTOCOL_IDS.values())

    def test_the_generated_dataset_is_not_a_frozen_protocol(self) -> None:
        from kclearner.experiments.config import validate_protocol
        from kclearner.experiments.config import ConfigError

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            declaration = json.loads(
                (root / DECLARATION_NAME).read_text(encoding="utf-8")
            )
        with self.assertRaises(ConfigError):
            validate_protocol(declaration, dataset="ednet_kt1")

    def test_an_undeclared_split_is_rejected_by_the_loader(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "synthetic"
            generate_synthetic_canonical_dataset(root, seed=DEFAULT_SEED)
            lines = (root / INTERACTIONS_NAME).read_text(encoding="utf-8").splitlines()
            row = json.loads(lines[0])
            row["split"] = "not_declared"
            lines[0] = json.dumps(row, sort_keys=True)
            (root / INTERACTIONS_NAME).write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            with self.assertRaises(CanonicalDatasetError):
                load_canonical_dataset(root)


if __name__ == "__main__":
    unittest.main()
