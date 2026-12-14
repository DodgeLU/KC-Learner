"""WP4-D2-P1 — TEST label materialization and commitment generation.

This module implements the **commitment-only pass** of the WP4-D2-P1
authorization. It is a data-commitment operation, not a model
experiment.

What it does
------------

1. Opens the release's TEST member and its MASTER member **once each**,
   through the role-restricted, audited access infrastructure
   (:mod:`kclearner.data.algebra2005_access`). The MASTER read exists
   solely to materialize the true TEST responses and clocks.
2. Joins the TEST rows onto the MASTER rows with **two independent
   keys**: the release-global ``Row`` identifier as the primary key, and
   the 5-tuple ``(Anon Student Id, Problem Hierarchy, Problem Name,
   Problem View, Step Name)`` as an independent corroboration key. Both
   must agree, or the run refuses.
3. Materializes the canonical TEST role into a **separate private
   staging directory**. The frozen WP4-D1 staging directory is not
   written to.
4. Applies the approved known-item population restriction: the
   evaluation population is the official TEST rows whose item identity
   already exists in the frozen TRAIN item vocabulary.
5. Computes the P11-D commitment (the ``logical_split_hash`` of the
   canonical TEST role) and writes a **public commitment manifest** that
   carries aggregate counts and cryptographic bindings only.

What it never does
------------------

* it never loads the AKT model, the checkpoint or any model code;
* it never computes a predictive metric;
* it never extends the frozen vocabularies;
* it never writes raw TEST rows, learner identifiers or individual
  labels into a public evidence directory;
* it never reopens a member it has already opened in this pass.

The amended TEST interaction identity is ``kdd05:test:<source_row_index>``.
The frozen TRAIN/VALID identity scheme ``kdd05:<source_row_index>`` is
unchanged, and the two cannot collide.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

from kclearner.data.algebra2005_access import (
    AccessLedger,
    MASTER_MEMBER_NAME,
    RoleRestrictedArchiveReader,
    TEST_MEMBER_NAME,
)
from kclearner.data.algebra2005_canonical import (
    COMPOSITE_OOV_INDEX,
    canonical_item_key,
    composite_token,
    project_unordered_set,
    step_time_seconds,
)
from kclearner.data.algebra2005_prepare import (
    ResolvedStepTime,
    atomic_kc_set,
    parse_kc_label,
    resolve_step_time,
)
from kclearner.data.logical_identity import logical_split_hash
from kclearner.data.schema import Interaction

__all__ = [
    "TEST_INTERACTION_ID_PREFIX",
    "MaterializationError",
    "SourceRow",
    "JoinOutcome",
    "build_canonical_test_rows",
    "create_new",
    "join_test_to_master",
    "parse_source_rows",
    "sha256_of_file",
]

#: The amended canonical identity of a TEST row.
TEST_INTERACTION_ID_PREFIX = "kdd05:test:"

#: The source columns the materializer reads.
SOURCE_COLUMNS = (
    "Row",
    "Anon Student Id",
    "Problem Hierarchy",
    "Problem Name",
    "Problem View",
    "Step Name",
    "Correct Transaction Time",
    "Step End Time",
    "Correct First Attempt",
    "KC(Default)",
)


class MaterializationError(RuntimeError):
    """The TEST materialization cannot be completed."""


# ----------------------------------------------------------------------
# Source rows
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class SourceRow:
    """One row of a release member, with the fields the join needs."""

    source_row_index: int
    release_row: str
    learner_id: str
    problem_hierarchy: str
    problem_name: str
    problem_view: str
    step_name: str
    kc_atomic: tuple[str, ...]
    kc_set: tuple[str, ...]
    correct: int | None
    correct_status: str
    step_time: ResolvedStepTime

    @property
    def corroboration_key(self) -> tuple[str, ...]:
        """The independent corroboration key of the row."""

        return (
            self.learner_id,
            self.problem_hierarchy,
            self.problem_name,
            self.problem_view,
            self.step_name,
        )

    @property
    def item_id(self) -> str:
        """The frozen canonical item key of the row."""

        return canonical_item_key(self.problem_name, self.step_name)


def _cell(record: dict[str, str | None], name: str) -> str:
    value = record.get(name)
    if value is None:
        return ""
    return value.strip()


def _parse_correct(raw: str) -> tuple[int | None, str]:
    """Parse the ``Correct First Attempt`` cell under the frozen rule."""

    if raw == "":
        return None, "missing_response"
    if raw == "1":
        return 1, None
    if raw == "0":
        return 0, None
    return None, "invalid_response"


def parse_source_rows(lines: Iterable[str], *, label: str) -> list[SourceRow]:
    """Parse a release member into :class:`SourceRow` records.

    The release is a tab separated file with no quoting, so quoting is
    disabled in the reader: a cell that happens to contain a double
    quote is taken literally, and no cell is ever split or joined by a
    quote character.
    """

    csv.field_size_limit(10 << 20)
    reader = csv.DictReader(
        lines, delimiter="\t", quotechar=None, quoting=csv.QUOTE_NONE
    )
    fieldnames = reader.fieldnames or []
    header = tuple((name or "").strip() for name in fieldnames)
    if not header:
        raise MaterializationError(f"{label} member has no header row")
    missing = [name for name in SOURCE_COLUMNS if name not in header]
    if missing:
        raise MaterializationError(
            f"{label} member is missing required columns: {sorted(missing)}; "
            f"observed header: {list(header)}"
        )
    rows: list[SourceRow] = []
    for index, record in enumerate(reader):
        record = {
            (key or "").strip(): value for key, value in record.items() if key is not None
        }
        kc_raw = record.get("KC(Default)")
        correct, correct_status = _parse_correct(
            _cell(record, "Correct First Attempt")
        )
        rows.append(
            SourceRow(
                source_row_index=index,
                release_row=_cell(record, "Row"),
                learner_id=_cell(record, "Anon Student Id"),
                problem_hierarchy=_cell(record, "Problem Hierarchy"),
                problem_name=_cell(record, "Problem Name"),
                problem_view=_cell(record, "Problem View"),
                step_name=_cell(record, "Step Name"),
                kc_atomic=parse_kc_label(kc_raw),
                kc_set=atomic_kc_set(kc_raw),
                correct=correct,
                correct_status=correct_status,
                step_time=resolve_step_time(
                    record.get("Correct Transaction Time"),
                    record.get("Step End Time"),
                ),
            )
        )
    return rows


# ----------------------------------------------------------------------
# The two-key join
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class JoinOutcome:
    """The result of the two-key TEST-to-MASTER join."""

    test_rows: tuple[SourceRow, ...]
    matched: tuple[tuple[SourceRow, SourceRow], ...]
    master_rows_without_test_counterpart: int
    master_row_count: int
    duplicate_test_rows: tuple[str, ...]
    duplicate_master_rows: tuple[str, ...]
    missing_master_match: tuple[str, ...]
    corroboration_disagreements: tuple[str, ...]

    @property
    def test_row_count(self) -> int:
        return len(self.test_rows)


def join_test_to_master(
    test_rows: Sequence[SourceRow],
    master_rows: Sequence[SourceRow],
) -> JoinOutcome:
    """Join the TEST rows onto the MASTER rows with two independent keys.

    Every disagreement is a hard failure. Nothing is skipped silently
    and no unmatched row is dropped.
    """

    test_by_row: dict[str, SourceRow] = {}
    duplicate_test: list[str] = []
    for row in test_rows:
        if row.release_row == "":
            raise MaterializationError(
                "a TEST row carries an empty Row identifier; the primary join "
                "key is unusable"
            )
        if row.release_row in test_by_row:
            duplicate_test.append(row.release_row)
            continue
        test_by_row[row.release_row] = row
    if duplicate_test:
        raise MaterializationError(
            "the TEST member repeats Row identifiers; the primary join key "
            f"is not unique ({len(duplicate_test)} repeats)"
        )

    master_by_row: dict[str, SourceRow] = {}
    duplicate_master: list[str] = []
    for row in master_rows:
        if row.release_row == "":
            raise MaterializationError(
                "a MASTER row carries an empty Row identifier; the primary "
                "join key is unusable"
            )
        if row.release_row in master_by_row:
            duplicate_master.append(row.release_row)
            continue
        master_by_row[row.release_row] = row
    if duplicate_master:
        raise MaterializationError(
            "the MASTER member repeats Row identifiers; the primary join key "
            f"is not unique ({len(duplicate_master)} repeats)"
        )

    missing: list[str] = []
    disagreements: list[str] = []
    matched: list[tuple[SourceRow, SourceRow]] = []
    for release_row, test_row in test_by_row.items():
        master_row = master_by_row.get(release_row)
        if master_row is None:
            missing.append(release_row)
            continue
        if master_row.corroboration_key != test_row.corroboration_key:
            disagreements.append(release_row)
            continue
        matched.append((test_row, master_row))

    if missing:
        raise MaterializationError(
            f"{len(missing)} of {len(test_by_row)} official TEST rows have no "
            "MASTER match; the join does not cover the official TEST "
            "population and the run refuses"
        )
    if disagreements:
        raise MaterializationError(
            f"{len(disagreements)} official TEST rows have a MASTER match "
            "whose 5-tuple corroboration key disagrees; the join is not "
            "trustworthy and the run refuses"
        )

    return JoinOutcome(
        test_rows=tuple(test_rows),
        matched=tuple(matched),
        master_rows_without_test_counterpart=len(master_by_row) - len(matched),
        master_row_count=len(master_rows),
        duplicate_test_rows=(),
        duplicate_master_rows=(),
        missing_master_match=(),
        corroboration_disagreements=(),
    )


# ----------------------------------------------------------------------
# Canonical TEST interactions
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class CanonicalTestRow:
    """One canonical TEST interaction and its provenance.

    Only an **eligible** row is materialized: a row with a true label, a
    resolved ``step_time`` and a knowledge component. An ineligible row
    is reported by reason and never receives a fabricated label, a
    fabricated clock or a fabricated concept.
    """

    interaction: Interaction
    source_row_index: int
    release_row: str
    item_known: bool
    step_time: float
    step_time_source_field: str | None


@dataclass(frozen=True)
class ExcludedTestRow:
    """One official TEST row that is not materialized."""

    source_row_index: int
    release_row: str
    reason: str
    item_known: bool


def build_canonical_test_rows(
    matched: Sequence[tuple[SourceRow, SourceRow]],
    *,
    composite_tokens: Sequence[str],
    known_item_ids: frozenset[str],
) -> tuple[list[CanonicalTestRow], list[ExcludedTestRow]]:
    """Build the canonical TEST rows of the joined population.

    The composite KC vocabulary is the **frozen TRAIN-derived** one; an
    unseen combination maps onto the reserved OOV index and the
    vocabulary is never extended. The item vocabulary is likewise never
    extended: an unseen item is an explicit exclusion, not an OOV code.

    The canonical order inside one learner is ``(step_time,
    source_row_index)``, and ``order`` is the dense position of the row
    inside the learner's sequence — the same rule the TRAIN/VALID roles
    use.

    Returns the materialized rows and the excluded rows. The excluded
    rows carry their reason and no label.
    """

    token_index = {token: index + 1 for index, token in enumerate(composite_tokens)}

    by_learner: dict[str, list[tuple[SourceRow, SourceRow]]] = {}
    for test_row, master_row in matched:
        by_learner.setdefault(test_row.learner_id, []).append((test_row, master_row))

    canonical: list[CanonicalTestRow] = []
    excluded: list[ExcludedTestRow] = []
    for learner_id in sorted(by_learner):
        learner_rows = sorted(
            by_learner[learner_id],
            key=lambda pair: (
                pair[1].step_time.value,  # type: ignore[union-attr]
                pair[0].source_row_index,
            ),
        )
        eligible: list[tuple[SourceRow, SourceRow]] = []
        for test_row, master_row in learner_rows:
            reason: str | None = None
            if master_row.correct is None:
                reason = master_row.correct_status or "invalid_response"
            elif not master_row.step_time.resolved:
                reason = "missing_step_time"
            elif test_row.kc_set == ():
                reason = "missing_kc"
            if reason is not None:
                excluded.append(
                    ExcludedTestRow(
                        source_row_index=test_row.source_row_index,
                        release_row=test_row.release_row,
                        reason=reason,
                        item_known=test_row.item_id in known_item_ids,
                    )
                )
                continue
            eligible.append((test_row, master_row))

        for order, (test_row, master_row) in enumerate(eligible):
            projection = project_unordered_set(test_row.kc_atomic)
            token = composite_token(projection.atomic_sorted_unique)
            kc_index = token_index.get(token, COMPOSITE_OOV_INDEX)
            identity = f"{TEST_INTERACTION_ID_PREFIX}{test_row.source_row_index}"
            canonical.append(
                CanonicalTestRow(
                    interaction=Interaction(
                        interaction_id=identity,
                        learner_id=learner_id,
                        item_id=test_row.item_id,
                        correct=int(master_row.correct),  # type: ignore[arg-type]
                        kc_ids=(kc_index,),
                        order=order,
                        timestamp=None,
                        bundle_id=identity,
                        split="test",
                        metric_mask=True,
                    ),
                    source_row_index=test_row.source_row_index,
                    release_row=test_row.release_row,
                    item_known=test_row.item_id in known_item_ids,
                    step_time=step_time_seconds(master_row.step_time.value),  # type: ignore[arg-type]
                    step_time_source_field=master_row.step_time.source_field,
                )
            )
    return canonical, excluded


def renumber_orders(rows: Sequence[CanonicalTestRow]) -> list[CanonicalTestRow]:
    """Renumber the ``order`` field densely inside each learner.

    The canonical order inside one learner is ``(step_time,
    source_row_index)``. When a population is a restriction of a larger
    canonical role, the restricted population is renumbered densely so
    that its own sequence is the dense position of the row inside that
    population's learner sequence.
    """

    by_learner: dict[str, list[CanonicalTestRow]] = {}
    for row in rows:
        by_learner.setdefault(row.interaction.learner_id, []).append(row)
    renumbered: list[CanonicalTestRow] = []
    for learner_id in sorted(by_learner):
        learner_rows = sorted(
            by_learner[learner_id],
            key=lambda row: (row.step_time, row.source_row_index),
        )
        for order, row in enumerate(learner_rows):
            renumbered.append(
                CanonicalTestRow(
                    interaction=Interaction(
                        interaction_id=row.interaction.interaction_id,
                        learner_id=row.interaction.learner_id,
                        item_id=row.interaction.item_id,
                        correct=row.interaction.correct,
                        kc_ids=row.interaction.kc_ids,
                        order=order,
                        timestamp=row.interaction.timestamp,
                        bundle_id=row.interaction.bundle_id,
                        split=row.interaction.split,
                        metric_mask=row.interaction.metric_mask,
                    ),
                    source_row_index=row.source_row_index,
                    release_row=row.release_row,
                    item_known=row.item_known,
                    step_time=row.step_time,
                    step_time_source_field=row.step_time_source_field,
                )
            )
    return renumbered


# ----------------------------------------------------------------------
# Private staging writer
# ----------------------------------------------------------------------
def create_new(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` and refuse to overwrite an existing file.

    The bytes are written in binary mode, so the file content is exactly
    the UTF-8 encoding of ``text``.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.incomplete.{uuid.uuid4().hex}")
    payload = text.encode("utf-8")
    temporary.write_bytes(payload)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        temporary.unlink(missing_ok=True)
        raise MaterializationError(f"staging artifact already exists: {path}") from exc
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
    finally:
        temporary.unlink(missing_ok=True)


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
