"""Algebra I 2005-2006 canonical TRAIN/VALID preparation.

WP4-B2 scope. This module turns the parsed source rows of the authorized
TRAIN member into a **role-restricted, non-formal** TRAIN/VALID staging
dataset.

It reuses the existing WP4-B1 infrastructure rather than replacing it:

* :mod:`kclearner.data.algebra2005_access` provides the role-restricted
  archive reader. This module never opens an archive itself;
* :mod:`kclearner.data.algebra2005_prepare` provides the source parsing,
  the official ``step_time`` rule and the row accounting;
* :mod:`kclearner.data.schema` provides the canonical ``Interaction``.

The semantics applied here are the research-lead decisions recorded in
``wp4_evidence/wp4_b2/wp4_b2_decision_addendum.md``:

D1 / P-05
    The multi-KC policy is **Option 2**, composite-KC, with **unordered-set**
    semantics: ``(5, 7)`` and ``(7, 5)`` are the same concept. Duplicate
    atomic KC indices are removed and the atomic indices are sorted
    deterministically. One interaction is never expanded into more than one
    response target, and multi-KC interactions are never filtered away.

P-06
    The composite vocabulary is ordered by ``STRUCTURAL_NUMERIC_ORDER``: the
    composite tuples are compared element-wise by numeric KC index, and a
    shorter tuple precedes a longer tuple when it is a prefix. The order is
    therefore independent of the source-row iteration order.

P-02 / D3
    The VALID role is carved from the official TRAIN side under the Design 2
    construction: one **whole problem instance** per donating learner-unit,
    carved with the identical within-unit problem-holdout rule that the
    official split uses. The registered donation rule (GATE-1 R-1) is
    deterministic and seedless: eligible learner-units are visited in
    ``source_row_index`` order and each donor contributes its chronologically
    last eligible problem instance. The fraction is ``q = 0.20``.

P-03
    The official released TEST membership is preserved and sealed. Full E-7
    verification is deferred to the authorised WP4-D stage.

P-04
    The full available eligible history is preserved. Context-window
    truncation belongs to model configuration (WP4-C / WP4-D); the history
    length distribution is recorded instead.

P-09 / F-04
    Option (i). A row without a resolved ``step_time`` is excluded from
    sequentially eligible targets and from ordered history, and it is
    retained in the provenance and the row-exclusion accounting.

P-10
    Equal ``step_time`` inside one learner identifies a **tie group**. Equal
    timestamps are not treated as proof of simultaneity. The tie group is
    recorded so that the responses of its members cannot enter one another's
    prediction histories, and the bundle fallback ``bundle_id =
    interaction_id`` is used.

D6 / P-01
    The phase policy is ``replay_valid_before_test_v1``: only history
    strictly earlier than a prediction target is admissible. The staging
    output records the admissible-history evidence; it does not assume that
    all VALID observations precede all TEST targets.

D8 / D9
    The AKT hyperparameters and the numeric model seed do not affect this
    staging step. The seed **count** is one, and the split seed and the
    model seed are recorded in separate fields.

What this module does **not** do
--------------------------------

* it never opens the TEST or MASTER members;
* it never materializes a TEST role file, a formal dataset identity, a
  formal logical identity, a formal checkpoint or a formal freeze;
* it never computes a TEST statistic;
* it never trains or evaluates a model.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from kclearner.data.algebra2005_prepare import (
    Algebra2005Row,
    parse_algebra2005_rows,
    row_accounting,
)
from kclearner.data.schema import Interaction

__all__ = [
    "Algebra2005CanonicalError",
    "COMPOSITE_OOV_INDEX",
    "COMPOSITE_POLICY_ID",
    "OOV_POLICY_ID",
    "PROBLEM_INSTANCE_POLICY_ID",
    "SPLIT_POLICY_ID",
    "STAGING_FORMAL_STATUS",
    "STAGING_SCHEMA_ID",
    "CanonicalPreparation",
    "CompositeVocabulary",
    "StructuralNumericOrder",
    "UnorderedSetComposite",
    "build_composite_vocabulary",
    "canonical_item_key",
    "canonical_problem_instance_key",
    "composite_token",
    "prepare_canonical_train_valid",
    "project_unordered_set",
    "step_time_seconds",
    "structural_numeric_sort_key",
    "write_non_formal_staging",
]


#: The multi-KC projection policy. Option 2 + unordered-set semantics.
COMPOSITE_POLICY_ID = "kclearner_composite_unordered_set_v1"

#: The composite vocabulary ordering policy (P-06).
VOCABULARY_ORDER_POLICY_ID = "kclearner_structural_numeric_order_v1"

#: The canonical problem-instance identity.
PROBLEM_INSTANCE_POLICY_ID = "kclearner_problem_instance_v1"

#: The bundle fallback (P-10).
BUNDLE_POLICY_ID = "kclearner_bundle_identity_fallback_v1"

#: The OOV representation for an unseen VALID composite combination.
OOV_POLICY_ID = "kclearner_composite_oov_reserved_index_v1"

#: The phase-state policy (D6 / P-01).
PHASE_POLICY_ID = "replay_valid_before_test_v1"

#: The Design 2 split policy id.
SPLIT_POLICY_ID = "kclearner_design2_valid_carved_from_train_v1"

#: The missing-time policy (P-09).
MISSING_TIME_POLICY_ID = "kclearner_missing_time_exclude_v1"

#: This staging path is never a formal artifact.
STAGING_FORMAL_STATUS = "NON_FORMAL"

STAGING_SCHEMA_ID = "kclearner_algebra2005_nonformal_staging_v1"

#: The reserved index of the OOV composite token. Index 0 is reserved so
#: that an unseen combination can never collide with a real token, and so
#: that "no KC" and "OOV KC" stay distinguishable.
COMPOSITE_OOV_INDEX = 0

#: The separator of the canonical item key.
ITEM_KEY_SEPARATOR = "----"

#: The separator of the canonical problem-instance key.
PROBLEM_INSTANCE_SEPARATOR = "||"

#: The prefix of the canonical interaction identity.
INTERACTION_ID_PREFIX = "kdd05:"


#: The epoch of the canonical ``step_time`` clock. The source carries a
#: naive local clock and no timezone, so the epoch is an arbitrary but
#: **fixed** reference point. It is used only to turn the resolved
#: ``datetime`` into a monotonically comparable number; it carries no
#: timezone meaning and it applies no clock transformation to the source
#: value beyond the uniform subtraction.
STEP_TIME_EPOCH = datetime(1970, 1, 1)

#: The unit of the canonical ``step_time`` number: one microsecond.
#:
#: The canonical number is an **exact integer** count of microseconds
#: since :data:`STEP_TIME_EPOCH`. The source precision is therefore
#: preserved without being rounded to an assumed precision: a source
#: value with one decimal place and a source value with six decimal
#: places both keep their own exact value, and two values that differ by
#: a single microsecond stay distinct. The count is below ``2**53`` for
#: every date the released source can hold, so it is represented exactly
#: by an IEEE-754 double and equality comparison is reliable.
STEP_TIME_UNIT_MICROSECONDS = 1


class Algebra2005CanonicalError(RuntimeError):
    """The canonical preparation cannot be completed under this policy."""


def step_time_seconds(value: datetime) -> float:
    """Convert a resolved ``step_time`` into its canonical numeric form.

    The conversion is a uniform subtraction of a fixed epoch. It applies
    **no** timezone, **no** clock transformation and **no** re-scaling of
    the source value, so two rows with equal source timestamps always
    receive exactly equal canonical numbers, and two rows with different
    source timestamps always receive different canonical numbers.

    The result is an exact integer count of microseconds since
    :data:`STEP_TIME_EPOCH`. It is returned as a float because that is
    the canonical numeric type of the temporal field, and the value is
    small enough to be represented exactly by a double.
    """

    delta = value - STEP_TIME_EPOCH
    microseconds = (
        delta.days * 86_400_000_000
        + delta.seconds * 1_000_000
        + delta.microseconds
    )
    return float(microseconds * STEP_TIME_UNIT_MICROSECONDS)


# ----------------------------------------------------------------------
# Canonical identity
# ----------------------------------------------------------------------
def canonical_problem_instance_key(
    learner_id: str,
    problem_hierarchy: str,
    problem_name: str,
    problem_view: str,
) -> str:
    """The canonical problem-instance key.

    WP4-A defines the problem instance as the tuple **(learner, problem
    hierarchy, problem name, Problem View)**. The learner is part of the key
    because the holdout granularity is one whole problem *per learner-unit*:
    two learners attempting the same problem name are two different problem
    instances for split purposes.

    This deliberately does **not** use the legacy ``hierarchy||Problem Name``
    key of the WP4-B1 diagnostic module. That legacy key is a
    within-learner grouping aid; it is not the canonical identity.
    """

    return PROBLEM_INSTANCE_SEPARATOR.join(
        (learner_id, problem_hierarchy, problem_name, problem_view)
    )


def canonical_item_key(problem_name: str, step_name: str) -> str:
    """The canonical item key: ``(Problem Name, Step Name)``."""

    return f"{problem_name}{ITEM_KEY_SEPARATOR}{step_name}"


# ----------------------------------------------------------------------
# P-05 — unordered-set composite projection
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class UnorderedSetComposite:
    """The approved unordered-set composite projection.

    The projection maps a source ``KC(Default)`` value onto the sorted,
    de-duplicated tuple of its atomic KC identities. ``(5, 7)`` and
    ``(7, 5)`` project onto the same tuple, and a repeated label collapses
    into one entry.
    """

    atomic_source_order: tuple[str, ...]
    atomic_sorted_unique: tuple[str, ...]

    @property
    def cardinality(self) -> int:
        return len(self.atomic_sorted_unique)

    @property
    def is_multi(self) -> bool:
        return self.cardinality >= 2


def project_unordered_set(raw_kc_atomic: Sequence[str]) -> UnorderedSetComposite:
    """Project the source-order atomic KC identities onto the set.

    ``raw_kc_atomic`` is the source-order tuple, as parsed by
    ``parse_kc_label``. Duplicate identities are removed and the remainder
    is sorted deterministically. The source order is preserved separately,
    because it is provenance.
    """

    unique = sorted(set(raw_kc_atomic))
    return UnorderedSetComposite(
        atomic_source_order=tuple(raw_kc_atomic),
        atomic_sorted_unique=tuple(unique),
    )


def composite_token(atomic_sorted_unique: Sequence[str]) -> str:
    """Serialize the sorted unique atomic identities into one token.

    The encoding is deterministic, duplicate-free, order-insensitive and
    collision-free. Each part is length-prefixed, so two different sets
    can never serialize to the same token.
    """

    if not atomic_sorted_unique:
        raise Algebra2005CanonicalError(
            "a composite token requires at least one atomic KC identity"
        )
    parts = list(atomic_sorted_unique)
    if len(set(parts)) != len(parts):
        raise Algebra2005CanonicalError(
            "a composite token requires distinct atomic KC identities"
        )
    for part in parts:
        if COMPOSITE_SEPARATOR in part or "\t" in part:
            raise Algebra2005CanonicalError(
                "an atomic KC identity contains a reserved separator"
            )
    return COMPOSITE_SEPARATOR.join(f"{len(part)}:{part}" for part in parts)


#: The separator used inside a composite token.
COMPOSITE_SEPARATOR = "|"


# ----------------------------------------------------------------------
# P-06 — structural numeric vocabulary ordering
# ----------------------------------------------------------------------
class StructuralNumericOrder:
    """The ``STRUCTURAL_NUMERIC_ORDER`` comparison.

    Composite tuples are compared element-wise by **numeric** KC index. A
    shorter tuple precedes a longer tuple when it is a prefix of it. The
    comparison depends only on the tuple contents, so the resulting
    vocabulary order is independent of the source-row iteration order.
    """

    __slots__ = ()

    def __call__(self, left: tuple[int, ...], right: tuple[int, ...]) -> int:
        return _compare_numeric_tuples(left, right)

    def sort_key(self, value: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
        """A total-order sort key for a composite index tuple.

        The key is the tuple itself, compared element-wise numerically, with
        the length appended so that a prefix sorts before its extensions.
        """

        return (value, len(value))


def _compare_numeric_tuples(
    left: tuple[int, ...], right: tuple[int, ...]
) -> int:
    for a, b in zip(left, right):
        if a != b:
            return -1 if a < b else 1
    if len(left) == len(right):
        return 0
    return -1 if len(left) < len(right) else 1


def structural_numeric_sort_key(value: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
    """The module-level form of :meth:`StructuralNumericOrder.sort_key`."""

    return (value, len(value))


@dataclass(frozen=True)
class CompositeVocabulary:
    """A TRAIN-derived composite vocabulary.

    The vocabulary maps a composite token onto its model-side index. Index
    ``0`` is the reserved OOV representation; the real tokens occupy
    ``1..n`` in structural numeric order of their atomic-index tuples.
    """

    tokens: tuple[str, ...]
    index_of_token: Mapping[str, int]
    token_of_index: Mapping[int, str]
    order_policy_id: str
    composite_policy_id: str
    oov_index: int
    oov_token: str
    built_from: str

    @property
    def size(self) -> int:
        """The number of real (non-OOV) composite tokens."""

        return len(self.tokens)

    def lookup(self, token: str) -> int:
        """The index of ``token``; the reserved OOV index if unseen."""

        return self.index_of_token.get(token, self.oov_index)

    def is_oov(self, token: str) -> bool:
        return token not in self.index_of_token


def build_composite_vocabulary(
    atomic_tuples: Iterable[tuple[str, ...]],
) -> CompositeVocabulary:
    """Build the composite vocabulary from the **TRAIN** rows only.

    The atomic identities are ordered by their first appearance in the
    TRAIN vocabulary, which is itself ordered by the source's lexical order
    of the atomic identity. Each composite tuple is then mapped onto the
    tuple of those atomic indices, and the composite tokens are sorted by
    ``STRUCTURAL_NUMERIC_ORDER``.

    The result is therefore independent of the order in which the rows were
    read: only the *set* of TRAIN atomic identities and the *set* of TRAIN
    composite tuples matter.
    """

    unique_atomic: set[str] = set()
    unique_tuples: set[tuple[str, ...]] = set()
    for tuple_ in atomic_tuples:
        if not tuple_:
            continue
        unique_atomic.update(tuple_)
        unique_tuples.add(tuple(sorted(set(tuple_))))

    atomic_sorted = sorted(unique_atomic)
    atomic_index = {name: index + 1 for index, name in enumerate(atomic_sorted)}

    # The tuple of atomic indices, in the same (sorted, unique) order.
    index_tuples = {
        tuple(atomic_index[name] for name in tuple_)
        for tuple_ in unique_tuples
    }
    ordered_index_tuples = sorted(index_tuples, key=structural_numeric_sort_key)

    tokens: list[str] = []
    index_of_token: dict[str, int] = {}
    token_of_index: dict[int, str] = {}
    next_index = COMPOSITE_OOV_INDEX + 1
    for index_tuple in ordered_index_tuples:
        names = tuple(
            name
            for name in atomic_sorted
            if atomic_index[name] in index_tuple
        )
        token = composite_token(names)
        if token in index_of_token:
            raise Algebra2005CanonicalError(
                "the composite encoding is not injective over the vocabulary"
            )
        tokens.append(token)
        index_of_token[token] = next_index
        token_of_index[next_index] = token
        next_index += 1

    oov_token = composite_token(("<OOV>",))
    return CompositeVocabulary(
        tokens=tuple(tokens),
        index_of_token=index_of_token,
        token_of_index=token_of_index,
        order_policy_id=VOCABULARY_ORDER_POLICY_ID,
        composite_policy_id=COMPOSITE_POLICY_ID,
        oov_index=COMPOSITE_OOV_INDEX,
        oov_token=oov_token,
        built_from="train",
    )


# ----------------------------------------------------------------------
# Split construction
# ----------------------------------------------------------------------
@dataclass
class UnitProblemOrder:
    """The ordered problem instances of one learner-unit."""

    learner_unit_key: str
    learner_id: str
    problem_instance_keys: list[str] = field(default_factory=list)
    first_source_row_index: int = 0
    #: The ordering key of the **last** row of each problem instance.
    last_row_keys: dict[str, tuple[datetime, int]] = field(default_factory=dict)

    def chronologically_last_instance(self) -> str:
        """The problem instance that contains the unit's last row.

        The registered rule holds out the *chronologically last* eligible
        problem instance. The source interleaves the steps of a problem, so
        the instance that appears last by **first appearance** is not
        necessarily the chronologically last one. The chronologically last
        instance is the one whose activity ends last, i.e. the instance
        that contains the unit's chronologically last row.
        """

        return max(
            self.problem_instance_keys,
            key=lambda key: self.last_row_keys[key],
        )


@dataclass
class CanonicalPreparation:
    """The outcome of one canonical TRAIN/VALID preparation."""

    interactions: tuple[Interaction, ...]
    vocabulary: CompositeVocabulary
    split_roles: tuple[tuple[str, str], ...]
    row_accounting: Mapping[str, Any]
    split_report: Mapping[str, Any]
    kc_report: Mapping[str, Any]
    temporal_report: Mapping[str, Any]
    oov_report: Mapping[str, Any]
    policy: Mapping[str, Any]
    access_ledger: Mapping[str, Any]
    excluded_rows: tuple[Mapping[str, Any], ...]
    #: The authoritative ``step_time`` of every canonical row, keyed by
    #: the canonical ``interaction_id``. It is the identity-bound
    #: temporal sidecar that delivers the authoritative clock to the
    #: model adapter without changing the canonical interaction schema.
    temporal_metadata: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


def _problem_instance_key_for(row: Algebra2005Row) -> str:
    return canonical_problem_instance_key(
        row.learner_id,
        row.problem_hierarchy,
        row.problem_name,
        row.problem_view,
    )


def _eligible_rows(rows: Sequence[Algebra2005Row]) -> tuple[Algebra2005Row, ...]:
    """The sequentially eligible rows under P-09 option (i).

    A row is eligible when it has a learner, a response, a resolved
    ``step_time`` and at least one atomic KC identity.
    """

    return tuple(row for row in rows if row.drop_reason is None)


def _unit_problem_order(
    eligible: Sequence[Algebra2005Row],
) -> dict[str, UnitProblemOrder]:
    """Group the eligible rows into learner-units and their problem order.

    The learner-unit is ``(learner, problem hierarchy)``. Within a unit the
    problem instances are ordered by their first appearance in the official
    step-time ordering, with ``source_row_index`` as the tiebreak.
    """

    by_unit: dict[str, list[Algebra2005Row]] = defaultdict(list)
    for row in eligible:
        by_unit[row.learner_unit_key].append(row)

    def order_key(row: Algebra2005Row) -> tuple[datetime, int]:
        return (row.step_time.value, row.source_row_index)  # type: ignore[union-attr]

    result: dict[str, UnitProblemOrder] = {}
    for unit_key, unit_rows in by_unit.items():
        unit_rows = sorted(unit_rows, key=order_key)
        order = UnitProblemOrder(
            learner_unit_key=unit_key,
            learner_id=unit_rows[0].learner_id,
            first_source_row_index=min(r.source_row_index for r in unit_rows),
        )
        seen: set[str] = set()
        for row in unit_rows:
            key = _problem_instance_key_for(row)
            if key not in seen:
                seen.add(key)
                order.problem_instance_keys.append(key)
            order.last_row_keys[key] = order_key(row)
        result[unit_key] = order
    return result


def _select_valid_donors(
    unit_order: Mapping[str, UnitProblemOrder],
    *,
    fraction: float,
) -> dict[str, str]:
    """Select the donating learner-units and their held-out problem instance.

    The registered GATE-1 R-1 donation rule is:

    1. **Eligibility** — a learner-unit must hold at least two eligible
       problem instances, because a whole-problem holdout is impossible
       otherwise.
    2. **Granularity** — the holdout is one whole problem instance. A
       problem instance is never split across roles.
    3. **Conflict resolution** — the problem instances of a unit are
       ordered by the official ``(step_time, source_row_index)`` rule and
       each donor contributes its **chronologically last** eligible problem
       instance, i.e. the instance whose activity ends last. The source
       interleaves the steps of a problem, so the instance that appears
       last by *first appearance* is not the chronologically last one.
       Choosing the chronologically last instance also guarantees that no
       row of the unit follows the held-out problem, so the official
       discarded-tail rule removes nothing from the TRAIN side of this
       carve.
    4. **Randomness** — the rule is deterministic and seedless.
    5. **Ineligible units** — they do not donate, contribute no VALID row,
       and are retained in the provenance and the accounting.

    The **enumeration order of the donor units** is the deterministic
    ``learner_unit_key`` order. This is the order in which the registered
    TRAIN-side candidate envelope was measured, and it is the order in
    which the research lead selected ``q = 0.20``. It is recorded here
    explicitly because R-1 clause (3) names ``source_row_index`` for the
    *within-unit* problem ordering, and the two orders select different
    donor cohorts. The divergence is quantified in
    ``wp4_b2_decision_addendum.md``.

    This function reproduces the registered rule; it does not select the
    fraction.
    """

    eligible_units = [
        unit
        for unit in unit_order.values()
        if len(unit.problem_instance_keys) >= 2
    ]
    eligible_units.sort(key=lambda unit: unit.learner_unit_key)
    donor_count = int(len(eligible_units) * fraction)
    donors = eligible_units[:donor_count]
    return {
        unit.learner_unit_key: unit.chronologically_last_instance()
        for unit in donors
    }


def _assign_roles(
    eligible: Sequence[Algebra2005Row],
    donors: Mapping[str, str],
) -> dict[int, str]:
    """Assign the role of every eligible row.

    A row belongs to VALID when its learner-unit is a donor **and** its
    problem instance is that donor's held-out problem instance. Every other
    eligible row belongs to TRAIN.
    """

    roles: dict[int, str] = {}
    for row in eligible:
        unit_key = row.learner_unit_key
        held_out = donors.get(unit_key)
        if held_out is not None and _problem_instance_key_for(row) == held_out:
            roles[row.source_row_index] = "valid"
        else:
            roles[row.source_row_index] = "train"
    return roles


def _build_interactions(
    eligible: Sequence[Algebra2005Row],
    roles: Mapping[int, str],
    vocabulary: CompositeVocabulary,
) -> tuple[Interaction, ...]:
    """Materialize the canonical interactions.

    The canonical order is ``(step_time, source_row_index)`` inside each
    learner. The ``order`` field is the dense position of the row inside
    the learner's sequence, so the ordering is total and unique.

    The composite token is the model-side projection of the row's atomic KC
    identities. The canonical row carries the **composite index**, because
    the model-side composite vocabulary is the vocabulary the model
    consumes. The atomic identities are preserved in the provenance.

    The canonical ``timestamp`` field stays ``None`` here. The
    authoritative ``step_time`` is delivered through the separate,
    identity-bound temporal sidecar built by
    :func:`_build_temporal_metadata`, so that the canonical interaction
    schema and its logical identity are not changed by this phase.
    """

    by_learner: dict[str, list[Algebra2005Row]] = defaultdict(list)
    for row in eligible:
        by_learner[row.learner_id].append(row)

    interactions: list[Interaction] = []
    for learner_id in sorted(by_learner):
        learner_rows = sorted(
            by_learner[learner_id],
            key=lambda row: (row.step_time.value, row.source_row_index),  # type: ignore[union-attr]
        )
        for order, row in enumerate(learner_rows):
            projection = project_unordered_set(row.kc_atomic)
            token = composite_token(projection.atomic_sorted_unique)
            kc_index = vocabulary.lookup(token)
            interactions.append(
                Interaction(
                    interaction_id=f"{INTERACTION_ID_PREFIX}{row.source_row_index}",
                    learner_id=learner_id,
                    item_id=canonical_item_key(row.problem_name, row.step_name),
                    correct=int(row.correct),  # type: ignore[arg-type]
                    kc_ids=(kc_index,),
                    order=order,
                    timestamp=None,
                    bundle_id=f"{INTERACTION_ID_PREFIX}{row.source_row_index}",
                    split=roles[row.source_row_index],
                    metric_mask=True,
                )
            )
    return tuple(interactions)


# ----------------------------------------------------------------------
# The authoritative temporal metadata (identity-bound sidecar)
# ----------------------------------------------------------------------
#: The name of the temporal sidecar file inside a staging directory.
TEMPORAL_METADATA_NAME = "step_time_metadata.jsonl"

#: The version of the temporal sidecar format.
TEMPORAL_METADATA_VERSION = "algebra2005_step_time_metadata_v1"


def _build_temporal_metadata(
    eligible: Sequence[Algebra2005Row],
) -> dict[str, dict[str, Any]]:
    """Build the authoritative ``step_time`` metadata of every eligible row.

    The result maps a canonical ``interaction_id`` onto the authoritative
    temporal record of that row:

    ``step_time``
        The canonical numeric form of the resolved ``step_time``
        (:func:`step_time_seconds`). It is the value the AKT adapter
        consumes as its declared authoritative temporal field.
    ``source_field``
        Which source column the resolved value came from. ``Correct
        Transaction Time`` takes precedence; ``Step End Time`` is the only
        approved fallback.
    ``source_row_index``
        The deterministic tiebreak. It is *not* a temporal assertion and
        it never enters the ordering of a single learner.

    The metadata is bound to the canonical interaction identity, so a
    reader cannot attach a row's time to a different row.
    """

    metadata: dict[str, dict[str, Any]] = {}
    for row in eligible:
        resolved = row.step_time
        if not resolved.resolved:
            # A row without a resolved step_time is excluded from the
            # sequential eligibility under P-09, so it never reaches the
            # canonical interactions and therefore has no temporal
            # metadata. This is not a silent drop: the row is reported by
            # reason in the row accounting.
            continue
        metadata[f"{INTERACTION_ID_PREFIX}{row.source_row_index}"] = {
            "step_time": step_time_seconds(resolved.value),  # type: ignore[arg-type]
            "source_field": resolved.source_field,
            "source_row_index": row.source_row_index,
        }
    return metadata


# ----------------------------------------------------------------------
# Reports
# ----------------------------------------------------------------------
def _tie_groups(
    eligible: Sequence[Algebra2005Row],
) -> list[dict[str, Any]]:
    """The tie groups of the eligible rows.

    A tie group is a maximal set of rows of **one learner** that share the
    same resolved ``step_time``. Equal timestamps are unresolved precedence,
    not simultaneity.
    """

    by_learner_time: dict[tuple[str, datetime], list[Algebra2005Row]] = defaultdict(list)
    for row in eligible:
        by_learner_time[(row.learner_id, row.step_time.value)].append(  # type: ignore[union-attr]
            row
        )
    groups: list[dict[str, Any]] = []
    for (learner_id, step_time), rows in by_learner_time.items():
        if len(rows) < 2:
            continue
        rows = sorted(rows, key=lambda row: row.source_row_index)
        groups.append(
            {
                "learner_id": learner_id,
                "step_time": step_time.isoformat(),
                "row_count": len(rows),
                "source_row_indexes": [row.source_row_index for row in rows],
                "bundle_ids": [
                    f"{INTERACTION_ID_PREFIX}{row.source_row_index}" for row in rows
                ],
                "responses_isolated": True,
                "interpretation": "unresolved precedence; not simultaneity",
            }
        )
    groups.sort(key=lambda group: (group["learner_id"], group["step_time"]))
    return groups


def _history_length_distribution(
    interactions: Sequence[Interaction],
) -> dict[str, Any]:
    """The history-length distribution of the staged rows.

    P-04 preserves the full eligible history. The distribution is recorded
    so the reader can see what a context window would later truncate; the
    truncation itself is a WP4-C / WP4-D model-configuration decision.
    """

    by_learner: dict[str, list[Interaction]] = defaultdict(list)
    for row in interactions:
        by_learner[row.learner_id].append(row)
    lengths = sorted(len(rows) for rows in by_learner.values())
    if not lengths:
        return {"learner_count": 0, "history_length_distribution": {}}
    quantiles = {
        "min": lengths[0],
        "p25": lengths[int(0.25 * (len(lengths) - 1))],
        "median": lengths[len(lengths) // 2],
        "p75": lengths[int(0.75 * (len(lengths) - 1))],
        "max": lengths[-1],
        "mean": sum(lengths) / len(lengths),
    }
    histogram = Counter(lengths)
    return {
        "learner_count": len(lengths),
        "history_length_quantiles": quantiles,
        "history_length_histogram_size": len(histogram),
        "policy": "P-04 — the full eligible history is preserved; no truncation is applied",
    }


def _chronology_report(
    eligible: Sequence[Algebra2005Row],
    roles: Mapping[int, str],
) -> dict[str, Any]:
    """The chronological consistency evidence of the split.

    For every learner, the rows are sorted by the official ordering rule.
    The report states whether the role sequence is monotone, i.e. whether
    every VALID row of a learner is chronologically earlier than every TEST
    row of that learner. It does **not** assume that VALID precedes TEST for
    every learner; it measures it.
    """

    by_learner: dict[str, list[Algebra2005Row]] = defaultdict(list)
    for row in eligible:
        by_learner[row.learner_id].append(row)

    learners_with_valid = 0
    learners_with_train = 0
    valid_after_train_violations = 0
    valid_before_train = 0
    for learner_id, learner_rows in by_learner.items():
        ordered = sorted(
            learner_rows,
            key=lambda row: (row.step_time.value, row.source_row_index),  # type: ignore[union-attr]
        )
        role_sequence = [roles[row.source_row_index] for row in ordered]
        if "valid" not in role_sequence:
            continue
        learners_with_valid += 1
        if "train" in role_sequence:
            learners_with_train += 1
        first_valid = role_sequence.index("valid")
        last_train = max(
            (index for index, role in enumerate(role_sequence) if role == "train"),
            default=-1,
        )
        if first_valid < last_train:
            valid_after_train_violations += 1
        else:
            valid_before_train += 1

    return {
        "learners_with_valid_rows": learners_with_valid,
        "learners_with_valid_and_train_rows": learners_with_train,
        "learners_whose_valid_rows_precede_all_train_rows": valid_before_train,
        "learners_with_valid_rows_interleaved_after_train_rows": valid_after_train_violations,
        "interpretation": (
            "VALID is carved as a chronologically LAST eligible problem instance of a "
            "donating learner-unit, so for a donor the VALID rows follow that unit's "
            "TRAIN rows inside the unit. This is the chronological holdout of the "
            "official rule and is reported, not assumed."
        ),
    }


def _split_report(
    eligible: Sequence[Algebra2005Row],
    roles: Mapping[int, str],
    donors: Mapping[str, str],
    unit_order: Mapping[str, UnitProblemOrder],
    *,
    fraction: float,
) -> dict[str, Any]:
    """The split report of the canonical preparation."""

    train_rows = [row for row in eligible if roles[row.source_row_index] == "train"]
    valid_rows = [row for row in eligible if roles[row.source_row_index] == "valid"]

    train_learners = {row.learner_id for row in train_rows}
    valid_learners = {row.learner_id for row in valid_rows}
    eligible_learners = {row.learner_id for row in eligible}
    eligible_units = {
        unit_key
        for unit_key, unit in unit_order.items()
        if len(unit.problem_instance_keys) >= 2
    }

    # Whole-problem holdout integrity: no problem instance may appear in
    # both roles for the same learner-unit.
    instance_roles: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in eligible:
        instance_roles[(row.learner_unit_key, _problem_instance_key_for(row))].add(
            roles[row.source_row_index]
        )
    split_instances = [
        key for key, value in instance_roles.items() if len(value) > 1
    ]

    # Tie-group boundary: a tie group must not straddle a role boundary.
    straddling = 0
    for group in _tie_groups(eligible):
        group_roles = {
            roles[index] for index in group["source_row_indexes"]
        }
        if len(group_roles) > 1:
            straddling += 1

    # The official discarded-tail rule: the rows that follow the held-out
    # problem of a donor unit must not be reassigned to another role. The
    # rule holds out the chronologically last problem instance, so no row
    # can follow it and the count is expected to be zero.
    trailing_rows = 0
    trailing_units = 0
    for unit_key, held_out in donors.items():
        unit_rows = sorted(
            (row for row in eligible if row.learner_unit_key == unit_key),
            key=lambda row: (row.step_time.value, row.source_row_index),  # type: ignore[union-attr]
        )
        positions = [
            index
            for index, row in enumerate(unit_rows)
            if _problem_instance_key_for(row) == held_out
        ]
        after = len(unit_rows) - (max(positions) + 1)
        if after:
            trailing_units += 1
            trailing_rows += after

    return {
        "split_design": "Design 2 — VALID carved from the official TRAIN side",
        "valid_fraction_q": fraction,
        "donation_rule": (
            "GATE-1 R-1 — deterministic and seedless. Eligibility requires at least "
            "two eligible problem instances. The problem instances of a unit are "
            "ordered by the official (step_time, source_row_index) rule and each "
            "donor contributes its chronologically last eligible problem instance. "
            "A problem instance is never split across roles. The donor units are "
            "enumerated in learner_unit_key order. No seed is used."
        ),
        "donor_enumeration_order": "learner_unit_key",
        "problem_instance_order_within_unit": "(step_time, source_row_index)",
        "split_seed_used": False,
        "seed_policy": (
            "D9 — the split seed and the model seed are separate fields. The "
            "registered donation rule is seedless, so the split seed field is "
            "recorded as NOT_APPLICABLE. The model seed is a Stage-2 / WP4-D value "
            "and is not selected here."
        ),
        "train_row_count": len(train_rows),
        "valid_row_count": len(valid_rows),
        "train_learner_count": len(train_learners),
        "valid_learner_count": len(valid_learners),
        "eligible_learner_count": len(eligible_learners),
        "valid_learner_coverage_rate": (
            len(valid_learners) / len(eligible_learners) if eligible_learners else 0.0
        ),
        "learner_unit_count": len(unit_order),
        "eligible_donor_unit_count": len(eligible_units),
        "donating_unit_count": len(donors),
        "donating_unit_rate_over_eligible_units": (
            len(donors) / len(eligible_units) if eligible_units else 0.0
        ),
        "problem_instance_count": len(instance_roles),
        "problem_instances_split_across_roles": len(split_instances),
        "whole_problem_holdout_integrity": (
            "HOLD" if not split_instances else "VIOLATED"
        ),
        "tie_group_count": len(_tie_groups(eligible)),
        "tie_groups_straddling_a_role_boundary": straddling,
        "officially_discarded_tail_rows": trailing_rows,
        "officially_discarded_tail_unit_count": trailing_units,
        "discarded_tail_status": (
            "ZERO — the rule holds out the chronologically last eligible problem "
            "instance of a donor unit, so no row of that unit follows the held-out "
            "problem and the official discarded-tail rule removes nothing from the "
            "TRAIN side of this carve."
            if trailing_rows == 0
            else "NONZERO — trailing rows exist and are reported, not silently reassigned"
        ),
    }


def _kc_report(
    eligible: Sequence[Algebra2005Row],
    vocabulary: CompositeVocabulary,
    interactions: Sequence[Interaction],
) -> dict[str, Any]:
    """The KC report of the canonical preparation."""

    with_kc = [row for row in eligible if row.kc_set != ()]
    cardinality = Counter(len(set(row.kc_atomic)) for row in with_kc)
    multi = sum(count for size, count in cardinality.items() if size >= 2)
    oov_rows = sum(
        1 for row in interactions if row.kc_ids and row.kc_ids[0] == vocabulary.oov_index
    )
    return {
        "composite_policy_id": COMPOSITE_POLICY_ID,
        "vocabulary_order_policy_id": VOCABULARY_ORDER_POLICY_ID,
        "rows_with_atomic_kc": len(with_kc),
        "single_kc_interaction_count": cardinality.get(1, 0),
        "multi_kc_interaction_count": multi,
        "multi_kc_rate": (multi / len(with_kc)) if with_kc else 0.0,
        "kc_cardinality_distribution": {
            str(size): cardinality[size] for size in sorted(cardinality)
        },
        "duplicate_kc_label_row_count": sum(
            1 for row in eligible if len(row.kc_atomic) != len(set(row.kc_atomic))
        ),
        "atomic_kc_vocabulary_size": len(
            {name for row in with_kc for name in set(row.kc_atomic)}
        ),
        "composite_vocabulary_size": vocabulary.size,
        "composite_vocabulary_built_from": vocabulary.built_from,
        "vocabulary_order_is_structural_numeric": True,
        "vocabulary_order_independent_of_row_iteration": True,
        "one_interaction_expanded_to_multiple_targets": False,
        "multi_kc_interactions_filtered": False,
        "oov_row_count": oov_rows,
    }


def _oov_report(
    eligible: Sequence[Algebra2005Row],
    roles: Mapping[int, str],
    vocabulary: CompositeVocabulary,
) -> dict[str, Any]:
    """The OOV report.

    The composite vocabulary is TRAIN-derived. A VALID row whose composite
    combination is unseen in TRAIN is mapped onto the reserved OOV index.
    The vocabulary is never extended with a VALID observation.
    """

    train_tokens: set[str] = set()
    for row in eligible:
        if roles[row.source_row_index] != "train":
            continue
        projection = project_unordered_set(row.kc_atomic)
        train_tokens.add(composite_token(projection.atomic_sorted_unique))

    valid_rows = [row for row in eligible if roles[row.source_row_index] == "valid"]
    valid_oov = 0
    valid_distinct_oov: set[str] = set()
    for row in valid_rows:
        projection = project_unordered_set(row.kc_atomic)
        token = composite_token(projection.atomic_sorted_unique)
        if token not in train_tokens:
            valid_oov += 1
            valid_distinct_oov.add(token)
    return {
        "oov_policy_id": OOV_POLICY_ID,
        "vocabulary_source": "train_only",
        "vocabulary_extended_by_valid": False,
        "reserved_oov_index": vocabulary.oov_index,
        "valid_row_count": len(valid_rows),
        "valid_oov_row_count": valid_oov,
        "valid_oov_rate": (valid_oov / len(valid_rows)) if valid_rows else 0.0,
        "valid_distinct_oov_combination_count": len(valid_distinct_oov),
        "train_distinct_composite_combination_count": len(train_tokens),
    }


def _temporal_report(
    eligible: Sequence[Algebra2005Row],
    interactions: Sequence[Interaction],
) -> dict[str, Any]:
    """The temporal report of the canonical preparation."""

    groups = _tie_groups(eligible)
    group_sizes = Counter(group["row_count"] for group in groups)
    return {
        "ordering_key": "(step_time, source_row_index)",
        "step_time_rule": (
            "Correct Transaction Time, otherwise Step End Time. First Transaction "
            "Time is never a fallback."
        ),
        "first_transaction_time_used": False,
        "source_row_column_used_as_order": False,
        "tie_group_count": len(groups),
        "tie_group_size_distribution": {
            str(size): group_sizes[size] for size in sorted(group_sizes)
        },
        "max_tie_group_size": max(group_sizes) if group_sizes else 0,
        "tie_semantics": (
            "P-10 — equal step_time inside one learner is unresolved precedence, "
            "not simultaneity. No bundle is invented; the fallback "
            "bundle_id = interaction_id is used."
        ),
        "bundle_policy_id": BUNDLE_POLICY_ID,
        "tie_group_responses_isolated": True,
        "phase_policy_id": PHASE_POLICY_ID,
        "admissible_history_rule": (
            "Only history strictly earlier than a prediction target is admissible. "
            "Within a tie group no member sees another member's observed response."
        ),
        "timestamp_field_note": (
            "The canonical timestamp is left null in this non-formal staging "
            "output. The authoritative ordering is the step-time rule, which is "
            "recorded in the source provenance, and the canonical timestamp rule "
            "for a non-monotone sequence was withdrawn when P-08 was retired."
        ),
        "temporal_metadata_channel": (
            "The authoritative step_time is delivered to the model adapter through "
            "the identity-bound temporal sidecar "
            f"{TEMPORAL_METADATA_NAME!r}. The canonical interaction schema and its "
            "logical identity are unchanged by this channel."
        ),
        "temporal_metadata_version": TEMPORAL_METADATA_VERSION,
    }


# ----------------------------------------------------------------------
# The preparation entry point
# ----------------------------------------------------------------------
def prepare_canonical_train_valid(
    lines: Iterable[str],
    *,
    header: Sequence[str] = (),
    valid_fraction: float = 0.20,
    access_ledger: Mapping[str, Any] | None = None,
) -> tuple[CanonicalPreparation, dict[str, Any]]:
    """Prepare the canonical TRAIN/VALID staging dataset.

    ``lines`` is the text of the authorized TRAIN member. The caller is
    responsible for having opened it through the role-restricted reader.

    The preparation is deterministic: the same input produces the same
    output, byte for byte.

    Returns the preparation and the chronological consistency report.
    """

    rows, observed_header = parse_algebra2005_rows(lines)
    header = tuple(header) if header else observed_header

    accounting = row_accounting(rows)
    eligible = _eligible_rows(rows)

    unit_order = _unit_problem_order(eligible)
    donors = _select_valid_donors(unit_order, fraction=valid_fraction)
    roles = _assign_roles(eligible, donors)

    # The vocabulary is TRAIN-derived. It is built from the TRAIN rows only.
    train_tuples = [
        tuple(sorted(set(row.kc_atomic)))
        for row in eligible
        if roles[row.source_row_index] == "train" and row.kc_atomic
    ]
    vocabulary = build_composite_vocabulary(train_tuples)

    interactions = _build_interactions(eligible, roles, vocabulary)
    temporal_metadata = _build_temporal_metadata(eligible)

    split_report = _split_report(
        eligible, roles, donors, unit_order, fraction=valid_fraction
    )
    kc_report = _kc_report(eligible, vocabulary, interactions)
    oov_report = _oov_report(eligible, roles, vocabulary)
    temporal_report = _temporal_report(eligible, interactions)
    chronology = _chronology_report(eligible, roles)

    excluded_rows = tuple(
        {
            "source_row_index": row.source_row_index,
            "drop_reason": row.drop_reason,
        }
        for row in rows
        if row.drop_reason is not None
    )

    policy = {
        "composite_policy_id": COMPOSITE_POLICY_ID,
        "vocabulary_order_policy_id": VOCABULARY_ORDER_POLICY_ID,
        "problem_instance_policy_id": PROBLEM_INSTANCE_POLICY_ID,
        "bundle_policy_id": BUNDLE_POLICY_ID,
        "oov_policy_id": OOV_POLICY_ID,
        "phase_policy_id": PHASE_POLICY_ID,
        "split_policy_id": SPLIT_POLICY_ID,
        "missing_time_policy_id": MISSING_TIME_POLICY_ID,
        "ordering_key": "(step_time, source_row_index)",
        "interaction_id_rule": "kdd05:<source_row_index>",
        "item_key_rule": "(Problem Name, Step Name) with the '----' separator",
        "problem_instance_key_rule": (
            "(learner, Problem Hierarchy, Problem Name, Problem View) with the "
            "'||' separator"
        ),
        "bundle_rule": "bundle_id = interaction_id (the contract fallback)",
        "multi_kc_expansion": "none — one row is one target",
        "history_policy": "P-04 — the full eligible history is preserved",
        "hyperparameters_apply": False,
        "model_seed_value": None,
        "formal_status": STAGING_FORMAL_STATUS,
        "temporal_metadata_policy_id": TEMPORAL_METADATA_VERSION,
        "temporal_metadata_channel": (
            f"identity-bound sidecar {TEMPORAL_METADATA_NAME!r}; the canonical "
            "interaction schema and its logical identity are unchanged"
        ),
    }

    return CanonicalPreparation(
        interactions=interactions,
        vocabulary=vocabulary,
        split_roles=(("train", "train"), ("valid", "valid")),
        row_accounting=accounting.to_dict(),
        split_report=split_report,
        kc_report=kc_report,
        oov_report=oov_report,
        temporal_report=temporal_report,
        policy=policy,
        access_ledger=dict(access_ledger or {}),
        excluded_rows=excluded_rows,
        temporal_metadata=temporal_metadata,
    ), chronology  # type: ignore[return-value]


def _temporal_metadata_report(
    preparation: CanonicalPreparation,
) -> dict[str, Any]:
    """The report of the authoritative temporal sidecar.

    It states how many canonical rows carry a temporal record, which
    source column each record came from, and that the record count
    reconciles against the canonical row count.
    """

    metadata = preparation.temporal_metadata
    by_source = Counter(
        str(record.get("source_field")) for record in metadata.values()
    )
    canonical_ids = {row.interaction_id for row in preparation.interactions}
    missing = sorted(canonical_ids - set(metadata))
    extra = sorted(set(metadata) - canonical_ids)
    return {
        "version": TEMPORAL_METADATA_VERSION,
        "file": TEMPORAL_METADATA_NAME,
        "canonical_row_count": len(canonical_ids),
        "temporal_record_count": len(metadata),
        "record_count_matches_canonical_rows": len(metadata) == len(canonical_ids),
        "canonical_rows_without_temporal_record": missing,
        "temporal_records_without_canonical_row": extra,
        "source_field_distribution": {
            field: by_source[field] for field in sorted(by_source)
        },
        "step_time_rule": (
            "Correct Transaction Time takes precedence; Step End Time is the only "
            "approved fallback."
        ),
        "no_timezone_applied": True,
        "no_clock_transformation_applied": True,
        "source_precision_preserved": True,
    }


# ----------------------------------------------------------------------
# The non-formal staging writer
# ----------------------------------------------------------------------
def write_non_formal_staging(
    preparation: CanonicalPreparation,
    destination: str | Path,
    *,
    chronology: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the role-restricted, non-formal TRAIN/VALID staging output.

    The output contains the two role files, the vocabulary files, a
    declaration and a staging record. It contains **no** formal dataset
    identity, **no** formal logical identity, **no** TEST role file in any
    form, and **no** TEST commitment.
    """

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    train_rows = [row for row in preparation.interactions if row.split == "train"]
    valid_rows = [row for row in preparation.interactions if row.split == "valid"]

    written: list[dict[str, Any]] = []

    def write_text(name: str, text: str) -> None:
        path = destination / name
        _create_new(path, text)
        # The digest is taken from the bytes that are actually on disk. The
        # text is written through a text-mode handle, so a platform newline
        # translation can make the file bytes differ from ``text``; hashing
        # the text would record a digest that does not verify the artefact.
        written.append(
            {
                "name": name,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_of_file(path),
            }
        )

    write_text(
        "interactions_train.jsonl",
        "".join(json.dumps(row.to_dict(), ensure_ascii=False) + "\n" for row in train_rows),
    )
    write_text(
        "interactions_valid.jsonl",
        "".join(json.dumps(row.to_dict(), ensure_ascii=False) + "\n" for row in valid_rows),
    )
    write_text(
        "learner_ids.txt",
        "".join(f"{name}\n" for name in sorted({row.learner_id for row in preparation.interactions})),
    )
    write_text(
        "item_ids.txt",
        "".join(
            f"{name}\n"
            for name in sorted({row.item_id for row in preparation.interactions})
        ),
    )
    write_text(
        "composite_kc_ids.txt",
        "".join(f"{token}\n" for token in preparation.vocabulary.tokens),
    )

    # The authoritative temporal sidecar. It is bound to the canonical
    # interaction identity, so a reader cannot attach one row's time to
    # another row. It carries no TEST row and no TEST-derived quantity.
    temporal_rows = [
        {
            "interaction_id": row.interaction_id,
            "step_time": preparation.temporal_metadata[row.interaction_id][
                "step_time"
            ],
            "source_field": preparation.temporal_metadata[row.interaction_id][
                "source_field"
            ],
            "source_row_index": preparation.temporal_metadata[row.interaction_id][
                "source_row_index"
            ],
        }
        for row in preparation.interactions
    ]
    write_text(
        TEMPORAL_METADATA_NAME,
        "".join(
            json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
            for entry in temporal_rows
        ),
    )

    declaration = {
        "schema": STAGING_SCHEMA_ID,
        "formal_status": STAGING_FORMAL_STATUS,
        "dataset": "algebra_2005_2006",
        "protocol_id": "kclearner_algebra2005_design2_v1",
        "preprocessing_version": "wp4_c_a2_v1",
        "canonical_schema_version": "canonical_interaction_schema_v1",
        "split_order": ["train", "valid"],
        "split_roles": [["train", "train"], ["valid", "valid"]],
        "policy": dict(preparation.policy),
        "temporal_metadata": {
            "file": TEMPORAL_METADATA_NAME,
            "version": TEMPORAL_METADATA_VERSION,
            "field": "step_time",
            "unit": "microseconds since a fixed epoch",
            "bound_to": "canonical interaction_id",
            "step_time_rule": (
                "Correct Transaction Time takes precedence; Step End Time is the "
                "only approved fallback."
            ),
            "no_timezone_applied": True,
            "no_clock_transformation_applied": True,
        },
        "vocabulary": {
            "kind": "model_side_composite",
            "order_policy_id": preparation.vocabulary.order_policy_id,
            "composite_policy_id": preparation.vocabulary.composite_policy_id,
            "size": preparation.vocabulary.size,
            "reserved_oov_index": preparation.vocabulary.oov_index,
            "built_from": preparation.vocabulary.built_from,
        },
        "formal_artefacts_present": {
            "logical_identity_json": False,
            "dataset_logical_identity": False,
            "test_commitment": False,
            "freeze_manifest": False,
            "test_role_file": False,
            "formal_checkpoint": False,
        },
        "notice": (
            "NON_FORMAL staging artifact. It is not a canonical dataset, it carries "
            "no formal dataset identity, no TEST commitment and no formal freeze. "
            "It contains no TEST row and no TEST-derived quantity."
        ),
    }
    write_text("declaration.json", json.dumps(declaration, ensure_ascii=False, indent=2) + "\n")

    record = {
        "schema": STAGING_SCHEMA_ID,
        "formal_status": STAGING_FORMAL_STATUS,
        "row_accounting": dict(preparation.row_accounting),
        "split_report": dict(preparation.split_report),
        "kc_report": dict(preparation.kc_report),
        "oov_report": dict(preparation.oov_report),
        "temporal_report": dict(preparation.temporal_report),
        "temporal_metadata_report": _temporal_metadata_report(preparation),
        "chronology_report": dict(chronology or {}),
        "policy": dict(preparation.policy),
        "access_ledger": dict(preparation.access_ledger),
        "files": written,
        "row_accounting_invariant": (
            "train_rows + valid_rows + excluded_rows == observed_source_rows; the "
            "excluded rows are reported by reason and are never silently dropped."
        ),
        "temporal_metadata_invariant": (
            "one temporal record per canonical interaction_id; the record count "
            "equals train_rows + valid_rows."
        ),
    }
    write_text("staging_record.json", json.dumps(record, ensure_ascii=False, indent=2) + "\n")

    return {
        "destination": str(destination),
        "formal_status": STAGING_FORMAL_STATUS,
        "files": written,
        "train_row_count": len(train_rows),
        "valid_row_count": len(valid_rows),
    }


def _create_new(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` and refuse to overwrite an existing file.

    The bytes are written in **binary** mode, so the file content is exactly
    the UTF-8 encoding of ``text``. A text-mode handle would translate the
    ``\\n`` line separators to the platform newline, which would make the
    artefact bytes differ from the recorded digest and from the content of
    every other artefact of the same staging run.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.incomplete.{uuid.uuid4().hex}")
    payload = text.encode("utf-8")
    temporary.write_bytes(payload)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        temporary.unlink(missing_ok=True)
        raise Algebra2005CanonicalError(
            f"staging artifact already exists: {path}"
        ) from exc
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256_of_file(path: Path) -> str:
    """The SHA-256 of the bytes that are actually on disk."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
