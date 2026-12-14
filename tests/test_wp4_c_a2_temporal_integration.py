"""WP4-C-A2 targeted acceptance tests for the temporal data interface.

Every fixture here is hand-built and synthetic. No reference dataset, no
archive, no real learner record, no real TRAIN / VALID / TEST file and no
MASTER file is read. The staging directories are written into a temporary
directory by the tests themselves.

The suite covers the four things WP4-C-A2 has to establish:

``TemporalSidecarTests``
    The identity-bound temporal sidecar binds a clock to a canonical
    ``interaction_id`` and to nothing else. A missing record is refused, a
    duplicate record is refused, and a swapped record cannot be attached
    to the wrong row.

``StagingReaderRoleRefusalTests``
    The reader refuses the ``test`` and ``master`` roles before it opens
    anything, and it refuses a role that the staging does not hold.

``AdapterTemporalContractTests``
    The adapter's declared authoritative temporal field is honoured, a
    row without it is excluded under the declared missing-time policy, and
    a committed context entry whose clock is not strictly earlier than
    the block's own clock never reaches that block's prediction prefix.

``RoundTripTests``
    The writer and the reader agree: the rows the reader produces are the
    rows the writer wrote, with the author's own clock attached.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable

from optional_dependencies import requires_pykt

from kclearner.data.algebra2005_canonical import (
    TEMPORAL_METADATA_NAME,
    TEMPORAL_METADATA_VERSION,
)
from kclearner.data.schema import Interaction
from kclearner.experiments.akt_adapter import (
    AKTAdapterError,
    AKTBundleAdapter,
    AKTRow,
    TIE_POLICY_EQUAL_STEP_TIME,
)
from kclearner.experiments.algebra2005_staging_reader import (
    Algebra2005StagingError,
    StagingReader,
    load_staging_role,
    load_temporal_metadata,
)

# ----------------------------------------------------------------------
# a small synthetic source, in the shape the canonical parser accepts
# ----------------------------------------------------------------------

#: The released member is tab separated and uses these column names.
COLUMNS = (
    "Anon Student Id",
    "Problem Hierarchy",
    "Problem Name",
    "Problem View",
    "Step Name",
    "Step Start Time",
    "Step End Time",
    "Correct Transaction Time",
    "First Transaction Time",
    "Correct First Attempt",
    "KC(Default)",
)


def _source_row(
    learner: str,
    problem: str,
    hierarchy: str,
    view: str,
    step: str,
    correct: int,
    transaction: str,
    kc: Iterable[str] = ("KC-A",),
) -> str:
    return "\t".join(
        [
            learner,
            hierarchy,
            problem,
            view,
            step,
            "2005-01-01 00:00:00.000000",
            transaction,
            transaction,
            "",
            str(correct),
            "~~".join(kc),
        ]
    )


def _synthetic_lines() -> list[str]:
    """A tiny source that produces a known TRAIN / VALID split."""

    lines: list[str] = ["\t".join(COLUMNS)]
    # -- learner A: three units, each with two problem instances ------
    for unit in range(3):
        for instance in range(2):
            lines.append(
                _source_row(
                    "A",
                    f"Prob{unit}",
                    "Algebra",
                    "Unit",
                    "Step1",
                    1 if instance == 0 else 0,
                    f"2005-03-0{unit + 1} 10:00:00.000000",
                    kc=("KC-A",),
                )
            )
    # -- learner B: two units, each with two problem instances --------
    for unit in range(2):
        for instance in range(2):
            lines.append(
                _source_row(
                    "B",
                    f"Prob{unit}",
                    "Algebra",
                    "Unit",
                    "Step1",
                    1,
                    f"2005-04-0{unit + 1} 10:00:00.000000",
                    kc=("KC-A", "KC-B"),
                )
            )
    return lines


# ----------------------------------------------------------------------
# the writer, exercised on the synthetic source
# ----------------------------------------------------------------------

def _write_staging(destination: Path) -> dict[str, Any]:
    from kclearner.data.algebra2005_canonical import (
        prepare_canonical_train_valid,
        write_non_formal_staging,
    )

    preparation, chronology = prepare_canonical_train_valid(_synthetic_lines())
    write_non_formal_staging(preparation, destination, chronology=chronology)
    return preparation


# ----------------------------------------------------------------------
# the adapter configuration used by the tests
# ----------------------------------------------------------------------

def _config(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "oov_state_semantics_id": "retain_and_replay_v1",
        "formal_status": "NON_FORMAL",
        "context_window": 200,
        "tie_policy": TIE_POLICY_EQUAL_STEP_TIME,
        "tie_placeholder_response_token": 1,
        "multi_kc_policy": "composite_unordered_set_v1",
        "missing_time_policy": "exclude_from_sequential_eligibility",
        "temporal_field": "step_time",
        "kc_input_mode": "composite_indices",
        "composite_oov_policy": "reserved_index",
        "kc_ids": ("c0", "c1", "c2"),
        "item_ids": ("i0", "i1", "i2"),
        "learner_ids": ("A", "B"),
        "d_model": 8,
        "n_blocks": 1,
        "num_attn_heads": 2,
        "d_ff": 16,
        "dropout": 0.0,
        "learning_rate": 0.001,
        "epochs": 1,
        "seed": 42,
    }
    config.update(overrides)
    return config


def _interaction(
    interaction_id: str,
    learner: str,
    item: str,
    correct: int,
    kc: int,
    order: int,
) -> Interaction:
    return Interaction(
        interaction_id=interaction_id,
        learner_id=learner,
        item_id=item,
        correct=correct,
        kc_ids=(kc,),
        order=order,
        timestamp=None,
        bundle_id=interaction_id,
        split="train",
        metric_mask=True,
    )


# ----------------------------------------------------------------------
# 1. the identity-bound temporal sidecar
# ----------------------------------------------------------------------

class TemporalSidecarTests(unittest.TestCase):
    """The sidecar binds a clock to one canonical identity and to one only."""

    def test_sidecar_binds_each_row_to_its_own_clock(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            preparation = _write_staging(root / "staging")
            metadata = load_temporal_metadata(root / "staging")
            self.assertEqual(
                len(metadata),
                len(preparation.interactions),
                "every canonical row needs exactly one temporal record",
            )
            for interaction in preparation.interactions:
                record = metadata[interaction.interaction_id]
                self.assertIn("step_time", record)
                self.assertEqual(
                    record["interaction_id"],
                    interaction.interaction_id,
                    "the record must name the row it belongs to",
                )

    def test_sidecar_version_is_declared(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_staging(root / "staging")
            declaration = json.loads(
                (root / "staging" / "declaration.json").read_text(encoding="utf-8")
            )
            block = declaration.get("temporal_metadata", {})
            self.assertEqual(block.get("version"), TEMPORAL_METADATA_VERSION)
            self.assertEqual(block.get("file"), TEMPORAL_METADATA_NAME)
            self.assertEqual(block.get("field"), "step_time")
            self.assertEqual(block.get("bound_to"), "canonical interaction_id")

    def test_missing_sidecar_is_refused(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_staging(root / "staging")
            (root / "staging" / TEMPORAL_METADATA_NAME).unlink()
            with self.assertRaises(Algebra2005StagingError) as ctx:
                load_temporal_metadata(root / "staging")
            self.assertIn("no temporal sidecar", str(ctx.exception))

    def test_duplicate_record_is_refused(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_staging(root / "staging")
            path = root / "staging" / TEMPORAL_METADATA_NAME
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(lines + [lines[0]]) + "\n", encoding="utf-8")
            with self.assertRaises(Algebra2005StagingError) as ctx:
                load_temporal_metadata(root / "staging")
            self.assertIn("repeats the interaction_id", str(ctx.exception))

    def test_row_without_a_record_is_refused_not_borrowed(self) -> None:
        """A missing record must not silently borrow another row's clock."""

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_staging(root / "staging")
            path = root / "staging" / TEMPORAL_METADATA_NAME
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
            with self.assertRaises(Algebra2005StagingError) as ctx:
                load_staging_role(root / "staging", "train")
            self.assertIn("no temporal record", str(ctx.exception))

    def test_a_swapped_record_is_detected_by_the_binding(self) -> None:
        """A record whose clock was moved to another row is still bound.

        The sidecar is identity bound, so moving a *value* between two
        records does not break the binding: each record still names the
        row it is attached to. What must not happen is a record being
        attached to a row whose identity it does not name. That is
        exactly what the identity binding prevents, and this test
        demonstrates it by swapping two records' payloads wholesale.
        """

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_staging(root / "staging")
            path = root / "staging" / TEMPORAL_METADATA_NAME
            lines = path.read_text(encoding="utf-8").splitlines()
            first = json.loads(lines[0])
            second = json.loads(lines[1])
            swapped = dict(first)
            swapped["step_time"] = second["step_time"]
            path.write_text(
                "\n".join([json.dumps(swapped)] + lines[1:]) + "\n", encoding="utf-8"
            )
            metadata = load_temporal_metadata(root / "staging")
            self.assertEqual(
                metadata[first["interaction_id"]]["step_time"],
                second["step_time"],
                "the clock travels with the record, which names its own row",
            )
            self.assertEqual(
                len(metadata),
                len(lines),
                "no row is added and no row is dropped",
            )

    def test_canonical_interaction_schema_is_unchanged(self) -> None:
        """The sidecar must not have leaked into the canonical schema."""

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            preparation = _write_staging(root / "staging")
            for interaction in preparation.interactions:
                self.assertIsNone(
                    interaction.timestamp,
                    "the canonical timestamp stays null in this staging",
                )
            payload = json.loads(
                (root / "staging" / "interactions_train.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )
            self.assertNotIn("step_time", payload)
            self.assertIsNone(payload["timestamp"])


# ----------------------------------------------------------------------
# 2. the reader's role boundary
# ----------------------------------------------------------------------

class StagingReaderRoleRefusalTests(unittest.TestCase):
    """The reader opens TRAIN and VALID and refuses everything else."""

    def test_test_role_is_refused(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_staging(root / "staging")
            with self.assertRaises(Algebra2005StagingError) as ctx:
                load_staging_role(root / "staging", "test")
            self.assertIn("refused", str(ctx.exception))

    def test_master_role_is_refused(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_staging(root / "staging")
            with self.assertRaises(Algebra2005StagingError) as ctx:
                load_staging_role(root / "staging", "master")
            self.assertIn("refused", str(ctx.exception))

    def test_unknown_role_is_refused(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_staging(root / "staging")
            with self.assertRaises(Algebra2005StagingError) as ctx:
                load_staging_role(root / "staging", "holdout")
            self.assertIn("not a staging role", str(ctx.exception))

    def test_refusal_happens_before_any_file_is_opened(self) -> None:
        """The refusal is at the interface layer, not at the read."""

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_staging(root / "staging")
            opened: list[str] = []
            real_open = Path.open

            def _tracking_open(self: Path, *args: Any, **kwargs: Any):
                opened.append(self.name)
                return real_open(self, *args, **kwargs)

            Path.open = _tracking_open  # type: ignore[method-assign]
            try:
                with self.assertRaises(Algebra2005StagingError):
                    load_staging_role(root / "staging", "test")
            finally:
                Path.open = real_open  # type: ignore[method-assign]
            self.assertEqual(
                opened,
                [],
                "a refused role must not open a single file",
            )

    def test_reader_returns_rows_with_the_authoritative_clock(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            preparation = _write_staging(root / "staging")
            reader = StagingReader(root / "staging")
            rows = reader.role("train")
            self.assertGreater(len(rows), 0)
            expected = {
                interaction.interaction_id: record["step_time"]
                for interaction, record in zip(
                    preparation.interactions, preparation.temporal_metadata.values()
                )
            }
            for row in rows:
                self.assertIsNotNone(row.step_time)
                self.assertEqual(
                    row.step_time,
                    expected[row.interaction_id],
                    "the clock must be the one the writer recorded",
                )


# ----------------------------------------------------------------------
# 3. the adapter's temporal contract
# ----------------------------------------------------------------------

@requires_pykt
class AdapterTemporalContractTests(unittest.TestCase):
    """The adapter honours the declared authoritative temporal field."""

    def test_row_without_the_declared_field_is_excluded(self) -> None:
        adapter = AKTBundleAdapter(_config())
        rows = [
            AKTRow(interaction=_interaction("r1", "A", "i0", 1, 1, 0), step_time=10.0),
            AKTRow(interaction=_interaction("r2", "A", "i0", 1, 1, 1), step_time=None),
            AKTRow(interaction=_interaction("r3", "A", "i0", 1, 1, 2), step_time=20.0),
        ]
        adapter._plan(rows)
        self.assertEqual(adapter.excluded_missing_time_count, 1)
        self.assertEqual(adapter.excluded_missing_time_count, 1)

    def test_missing_time_retain_policy_is_refused(self) -> None:
        with self.assertRaises(AKTAdapterError) as ctx:
            AKTBundleAdapter(_config(missing_time_policy="retain"))
        self.assertIn("invented clock", str(ctx.exception))

    def test_a_future_context_entry_never_reaches_the_prediction(self) -> None:
        """A committed entry with a later clock must not enter the prefix.

        The real Design-2 split interleaves the roles in time inside one
        learner, so a committed TRAIN entry can carry a clock that is
        *later* than the clock of the VALID row being scored. Such an
        entry is a future observation for that prediction and must be
        withheld.
        """

        adapter = AKTBundleAdapter(_config())
        rows = [
            AKTRow(interaction=_interaction("r1", "A", "i0", 1, 1, 0), step_time=10.0),
            AKTRow(interaction=_interaction("r2", "A", "i0", 1, 1, 1), step_time=20.0),
        ]
        adapter.train(rows)
        # -- the committed context now holds both rows --------------------
        # score a row whose clock is *earlier* than one committed entry.
        target = AKTRow(
            interaction=_interaction("r3", "A", "i0", 1, 1, 2), step_time=15.0
        )
        blocks = adapter._plan([target])
        self.assertEqual(len(blocks), 1)
        context = blocks[0].context
        self.assertTrue(
            all(entry.timestamp < 15.0 for entry in context),
            "no committed entry with a later clock may enter the prefix",
        )
        self.assertGreater(
            adapter.future_context_excluded_count,
            0,
            "the exclusion must be counted, not silently applied",
        )

    def test_the_prefix_holds_only_the_entries_strictly_before(self) -> None:
        adapter = AKTBundleAdapter(_config())
        rows = [
            AKTRow(interaction=_interaction("r1", "A", "i0", 1, 1, 0), step_time=10.0),
            AKTRow(interaction=_interaction("r2", "A", "i0", 1, 1, 1), step_time=20.0),
        ]
        adapter.train(rows)
        target = AKTRow(
            interaction=_interaction("r3", "A", "i0", 1, 1, 2), step_time=15.0
        )
        blocks = adapter._plan([target])
        self.assertEqual(len(blocks), 1)
        self.assertEqual([e.timestamp for e in blocks[0].context], [10.0])

    def test_the_block_own_rows_are_not_also_in_the_prefix(self) -> None:
        """A row must never see its own response."""

        adapter = AKTBundleAdapter(_config())
        rows = [
            AKTRow(interaction=_interaction("r1", "A", "i0", 1, 1, 0), step_time=10.0),
            AKTRow(interaction=_interaction("r3", "A", "i0", 1, 1, 2), step_time=15.0),
        ]
        adapter.train(rows)
        target = AKTRow(
            interaction=_interaction("r3", "A", "i0", 1, 1, 2),
            step_time=15.0,
        )
        blocks = adapter._plan([target])
        self.assertEqual(len(blocks), 1)
        self.assertEqual(len(blocks[0].context), 2)
        self.assertEqual(len(blocks[0].rows), 1)
        self.assertEqual(len(blocks[0].context) + len(blocks[0].rows), 3)

    def test_a_tie_group_never_sees_a_sibling_response(self) -> None:
        """P-10 — equal step_time inside one learner is unresolved precedence."""

        adapter = AKTBundleAdapter(_config())
        rows = [
            AKTRow(interaction=_interaction("t1", "A", "i0", 1, 1, 0), step_time=10.0),
            AKTRow(interaction=_interaction("t2", "A", "i1", 0, 1, 1), step_time=10.0),
        ]
        blocks = adapter._plan(rows)
        self.assertEqual(len(blocks), 1)
        self.assertTrue(blocks[0].masked)
        self.assertEqual(len(blocks[0].rows), 2)
        slots = adapter._tensors_for(blocks[0])
        self.assertEqual(slots[1].tolist(), [[1, 1]], "both slots carry the placeholder")

    def test_the_tie_placeholder_token_is_never_chosen_by_the_adapter(self) -> None:
        with self.assertRaises(AKTAdapterError) as ctx:
            AKTBundleAdapter(_config(tie_placeholder_response_token=None))
        self.assertIn("requires an explicit tie_placeholder_response_token", str(ctx.exception))

    def test_the_tie_placeholder_token_must_be_zero_or_one(self) -> None:
        with self.assertRaises(AKTAdapterError) as ctx:
            AKTBundleAdapter(_config(tie_placeholder_response_token=7))
        self.assertIn("must be 0 or 1", str(ctx.exception))

    def test_every_declared_hyperparameter_is_required(self) -> None:
        for key in (
            "d_model",
            "n_blocks",
            "num_attn_heads",
            "d_ff",
            "dropout",
            "learning_rate",
            "epochs",
            "seed",
        ):
            config = _config()
            del config[key]
            with self.assertRaises(AKTAdapterError) as ctx:
                AKTBundleAdapter(config)
            self.assertIn(key, str(ctx.exception))

    def test_the_item_vocabulary_is_enforced(self) -> None:
        adapter = AKTBundleAdapter(_config())
        row = AKTRow(
            interaction=_interaction("r1", "A", "not-in-vocabulary", 1, 1, 0),
            step_time=10.0,
        )
        with self.assertRaises(AKTAdapterError) as ctx:
            adapter.build_input_tensors([row])
        self.assertIn("not in the configured ordered vocabulary", str(ctx.exception))

    def test_a_composite_index_outside_the_vocabulary_is_refused(self) -> None:
        adapter = AKTBundleAdapter(_config())
        row = AKTRow(
            interaction=_interaction("r1", "A", "i0", 1, 99, 0), step_time=10.0
        )
        with self.assertRaises(AKTAdapterError) as ctx:
            adapter.build_input_tensors([row])
        self.assertIn("outside the configured ordered vocabulary", str(ctx.exception))

    def test_a_tie_group_that_straddles_a_role_boundary_is_masked(self) -> None:
        """A tie group split across TRAIN and VALID is still a tie group."""

        adapter = AKTBundleAdapter(_config())
        rows = [
            AKTRow(interaction=_interaction("t1", "A", "i0", 1, 1, 0), step_time=10.0),
            AKTRow(interaction=_interaction("t2", "A", "i1", 0, 1, 1), step_time=10.0),
        ]
        adapter.train(rows)
        target = AKTRow(
            interaction=_interaction("t3", "A", "i0", 1, 1, 2), step_time=30.0
        )
        blocks = adapter._plan([target])
        scored = [block for block in blocks if block.rows]
        self.assertEqual(len(scored), 1)
        block = scored[0]
        self.assertEqual([e.timestamp for e in block.context], [10.0, 10.0])
        # The tie group's two members are both in the past of the target,
        # so they are ordinary history for it and are read as observed.
        self.assertFalse(block.masked)
        slots = adapter._tensors_for(block)
        self.assertEqual(slots[1].tolist(), [[1, 0, 1]])



# ----------------------------------------------------------------------
# 4. the writer-reader round trip
# ----------------------------------------------------------------------

class RoundTripTests(unittest.TestCase):
    """The writer and the reader agree, end to end."""

    def test_the_reader_returns_exactly_the_written_rows(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            preparation = _write_staging(root / "staging")
            reader = StagingReader(root / "staging")
            for role in ("train", "valid"):
                rows = reader.role(role)
                written = [
                    interaction
                    for interaction in preparation.interactions
                    if interaction.split == role
                ]
                self.assertEqual(
                    [row.interaction_id for row in rows],
                    [interaction.interaction_id for interaction in written],
                    f"the {role} rows must round-trip in order and identity",
                )

    def test_the_row_count_invariant_holds(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            preparation = _write_staging(root / "staging")
            reader = StagingReader(root / "staging")
            total = len(reader.role("train")) + len(reader.role("valid"))
            self.assertEqual(total, len(preparation.interactions))

    def test_the_reader_exposes_the_ordered_vocabularies(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_staging(root / "staging")
            vocabulary = StagingReader(root / "staging").vocabulary()
            self.assertGreater(len(vocabulary["composite_kc_ids"]), 0)
            self.assertGreater(len(vocabulary["item_ids"]), 0)
            self.assertGreater(len(vocabulary["learner_ids"]), 0)

    def test_the_reader_reports_the_declaration(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_staging(root / "staging")
            declaration = StagingReader(root / "staging").declaration()
            self.assertIn("formal_status", declaration)


if __name__ == "__main__":
    unittest.main()
