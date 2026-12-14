"""Algebra I 2005-2006 source schema, parsing and TRAIN-side diagnostics.

WP4-B1 scope. This module implements the *parsing and measurement* half
of the preparation infrastructure. It deliberately stops short of
producing a canonical dataset:

* it never materializes a formal split,
* it never builds a final vocabulary,
* it never computes a dataset logical identity,
* it never touches the TEST or MASTER members.

The source is the KDD Cup 2010 development release, one row per
*step*. The official ordering rule is preserved exactly::

    step_time = Correct Transaction Time  (when available)
                Step End Time               (otherwise)

First Transaction Time is never substituted, and the source ``Row``
column is never used as an authoritative ordering key.

The multi-KC policy is *unordered-set* semantics over the atomic KC
identities of ``KC(Default)``, whose multi-KC values are separated by
``~~``. The composite encoding is a model-side projection only; this
module computes the diagnostics that characterize it.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable, Mapping, Sequence

__all__ = [
    "Algebra2005ParseError",
    "Algebra2005Row",
    "REQUIRED_COLUMNS",
    "OPTIONAL_COLUMNS",
    "KC_SEPARATOR",
    "parse_kc_label",
    "composite_token",
    "resolve_step_time",
    "parse_algebra2005_rows",
    "source_schema_report",
    "kc_diagnostics",
    "time_diagnostics",
    "valid_split_feasibility",
    "history_length_diagnostics",
    "RowAccounting",
    "row_accounting",
]

#: The source file is tab separated and carries a header row.
DELIMITER = "\t"

#: The separator the KDD release uses inside ``KC(Default)`` for the
#: multiple knowledge components of one step.
KC_SEPARATOR = "~~"

#: Columns the parser requires to build a usable step record. The
#: order matches the released file's column order.
REQUIRED_COLUMNS = (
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

#: Columns that are read when present and reported when absent.
OPTIONAL_COLUMNS = (
    "Problem View",
    "Step Start Time",
    "First Transaction Time",
    "Row",
    "Incorrects",
    "Hints",
    "Corrects",
    "Opportunity(Default)",
)

#: Time formats accepted for a source time field. The release writes
#: ``%Y-%m-%d %H:%M:%S.%f`` for the transaction and end-time fields.
#: A value without a fractional part is accepted on the same clock; no
#: timezone is ever attached, because the source carries none.
TIME_FORMATS = (
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d %H:%M:%S",
)


class Algebra2005ParseError(RuntimeError):
    """The Algebra 2005 source cannot be parsed under this protocol."""


# ----------------------------------------------------------------------
# KC parsing
# ----------------------------------------------------------------------
def parse_kc_label(raw: str | None) -> tuple[str, ...]:
    """Split a ``KC(Default)`` value into its atomic KC identities.

    The release separates the knowledge components of one step with
    ``~~``. The atomic identities are returned in their source order
    and are **not** deduplicated here, so that a repeated label is
    still observable by the caller and can be accounted for.
    """

    if raw is None:
        return ()
    text = raw.strip()
    if text == "":
        return ()
    parts = [part.strip() for part in text.split(KC_SEPARATOR)]
    return tuple(part for part in parts if part != "")


def atomic_kc_set(raw: str | None) -> tuple[str, ...]:
    """The unordered-set projection of a ``KC(Default)`` value.

    The atomic identities are sorted and deduplicated, which makes the
    projection deterministic and order-insensitive.
    """

    return tuple(sorted(set(parse_kc_label(raw))))


def composite_token(atomic: Sequence[str]) -> str:
    """Serialize an unordered KC set into one composite token.

    The atomic identities are already sorted and deduplicated by
    :func:`atomic_kc_set`. The separator is a character that cannot
    occur inside an atomic identity in this release, and each part is
    length-prefixed, so that two different sets can never serialize to
    the same token.
    """

    if not atomic:
        raise ValueError("composite_token requires at least one atomic KC")
    for part in atomic:
        if KC_SEPARATOR in part or "\t" in part:
            raise ValueError("atomic KC identity contains a reserved separator")
    return "|".join(f"{len(part)}:{part}" for part in atomic)


# ----------------------------------------------------------------------
# Time parsing
# ----------------------------------------------------------------------
def _parse_time_field(raw: str | None) -> tuple[datetime | None, str]:
    """Parse one source time field.

    Returns the parsed value and a status token: ``present``,
    ``missing``, or ``unparseable``. No timezone is attached and no
    clock transformation is applied.
    """

    if raw is None:
        return None, "missing"
    text = raw.strip()
    if text == "":
        return None, "missing"
    for fmt in TIME_FORMATS:
        try:
            return datetime.strptime(text, fmt), "present"
        except ValueError:
            continue
    return None, "unparseable"


@dataclass(frozen=True)
class ResolvedStepTime:
    """The outcome of resolving the official ``step_time`` rule."""

    value: datetime | None
    source_field: str | None
    status: str

    @property
    def resolved(self) -> bool:
        return self.value is not None


def resolve_step_time(
    correct_transaction_time: str | None,
    step_end_time: str | None,
) -> ResolvedStepTime:
    """Resolve the official ``step_time`` rule for one row.

    ``Correct Transaction Time`` takes precedence. ``Step End Time`` is
    the only approved fallback. A row with neither is *missing*; it
    never falls back to ``First Transaction Time``.
    """

    value, status = _parse_time_field(correct_transaction_time)
    if value is not None:
        return ResolvedStepTime(value, "Correct Transaction Time", "present")
    if status == "unparseable":
        # An unparseable primary field is still a defect; it is not
        # silently replaced by the fallback column.
        return ResolvedStepTime(None, "Correct Transaction Time", "unparseable")
    value, status = _parse_time_field(step_end_time)
    if value is not None:
        return ResolvedStepTime(value, "Step End Time", "present")
    return ResolvedStepTime(None, None, status)


# ----------------------------------------------------------------------
# Row parsing
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Algebra2005Row:
    """One parsed source step.

    ``source_row_index`` is the 0-based position of the record in the
    source member. It is *preparation provenance* and a deterministic
    *computational* tiebreak only. It is never an authoritative
    temporal ordering key, and it is never the canonical interaction
    identity.
    """

    source_row_index: int
    learner_id: str
    problem_name: str
    step_name: str
    problem_hierarchy: str
    problem_view: str
    kc_atomic: tuple[str, ...]
    kc_set: tuple[str, ...]
    correct: int | None
    step_time: ResolvedStepTime
    documented_step_key: tuple[str, ...]
    item_key: str
    problem_instance_key: str
    learner_unit_key: str
    drop_reason: str | None = None


def _cell(record: Mapping[str, str | None], name: str) -> str:
    value = record.get(name)
    if value is None:
        return ""
    return str(value).strip()


def _parse_correct(raw: str) -> tuple[int | None, str | None]:
    text = raw.strip()
    if text == "":
        return None, "missing_response"
    if text == "1":
        return 1, None
    if text == "0":
        return 0, None
    return None, "invalid_response"


def _problem_instance_key(hierarchy: str, problem_name: str) -> str:
    """The problem-instance key: hierarchy plus problem name.

    ``Problem View`` is an occurrence counter, not an identifier, so it
    is deliberately not part of this key.
    """

    return f"{hierarchy}||{problem_name}"


def _item_key(problem_name: str, step_name: str) -> str:
    """The item key: the documented ``(Problem Name, Step Name)`` pair."""

    return f"{problem_name}----{step_name}"


def parse_algebra2005_rows(
    lines: Iterable[str],
    *,
    required_columns: Sequence[str] = REQUIRED_COLUMNS,
) -> tuple[tuple[Algebra2005Row, ...], tuple[str, ...]]:
    """Parse the authorized TRAIN member's text into step records.

    Returns the parsed rows and the observed header. A missing required
    column is reported as an error rather than tolerated.
    """

    reader = csv.DictReader(lines, delimiter=DELIMITER)
    header = tuple(reader.fieldnames or ())
    if not header:
        raise Algebra2005ParseError("the source member has no header row")
    observed = set(header)
    missing = [name for name in required_columns if name not in observed]
    if missing:
        raise Algebra2005ParseError(
            f"the source member is missing required columns: {sorted(missing)}"
        )
    rows: list[Algebra2005Row] = []
    for source_row_index, record in enumerate(reader):
        rows.append(_parse_record(record, source_row_index))
    return tuple(rows), header


def _parse_record(
    record: Mapping[str, str | None], source_row_index: int
) -> Algebra2005Row:
    learner = _cell(record, "Anon Student Id")
    problem_name = _cell(record, "Problem Name")
    step_name = _cell(record, "Step Name")
    hierarchy = _cell(record, "Problem Hierarchy")
    problem_view = _cell(record, "Problem View")
    kc_raw = record.get("KC(Default)")
    correct, correct_reason = _parse_correct(_cell(record, "Correct First Attempt"))
    step_time = resolve_step_time(
        record.get("Correct Transaction Time"),
        record.get("Step End Time"),
    )
    kc_atomic = parse_kc_label(kc_raw)
    kc_set = atomic_kc_set(kc_raw)

    drop_reason: str | None = None
    if learner == "":
        drop_reason = "missing_learner"
    elif correct_reason is not None:
        drop_reason = correct_reason
    elif not step_time.resolved:
        drop_reason = "missing_step_time"
    elif kc_set == ():
        drop_reason = "missing_kc"

    return Algebra2005Row(
        source_row_index=source_row_index,
        learner_id=learner,
        problem_name=problem_name,
        step_name=step_name,
        problem_hierarchy=hierarchy,
        problem_view=problem_view,
        kc_atomic=kc_atomic,
        kc_set=kc_set,
        correct=correct,
        step_time=step_time,
        documented_step_key=(
            learner,
            hierarchy,
            problem_name,
            problem_view,
            step_name,
        ),
        item_key=_item_key(problem_name, step_name),
        problem_instance_key=_problem_instance_key(hierarchy, problem_name),
        learner_unit_key=f"{hierarchy}||{learner}",
        drop_reason=drop_reason,
    )


# ----------------------------------------------------------------------
# Schema report
# ----------------------------------------------------------------------
def source_schema_report(
    rows: Sequence[Algebra2005Row],
    header: Sequence[str],
    *,
    train_sha256: str | None,
) -> dict[str, object]:
    """The C1 schema and identity report over the observed TRAIN rows."""

    observed_header = list(header)
    required_present = {name: name in observed_header for name in REQUIRED_COLUMNS}
    optional_present = {name: name in observed_header for name in OPTIONAL_COLUMNS}

    learners = {row.learner_id for row in rows if row.learner_id != ""}
    items = {row.item_key for row in rows if row.item_key != "----" and row.item_key}
    instances = {
        row.problem_instance_key
        for row in rows
        if row.problem_instance_key != "||"
    }
    units = {row.learner_unit_key for row in rows if row.learner_unit_key != "||"}
    hierarchies = {
        row.problem_hierarchy for row in rows if row.problem_hierarchy != ""
    }
    views = {row.problem_view for row in rows if row.problem_view != ""}

    return {
        "row_count": len(rows),
        "column_names": observed_header,
        "column_count": len(observed_header),
        "required_column_presence": required_present,
        "required_columns_missing": sorted(
            name for name, present in required_present.items() if not present
        ),
        "optional_column_presence": optional_present,
        "source_train_sha256": train_sha256,
        "distinct_learner_count": len(learners),
        "distinct_item_count": len(items),
        "distinct_problem_instance_count": len(instances),
        "distinct_learner_unit_count": len(units),
        "distinct_problem_hierarchy_count": len(hierarchies),
        "distinct_problem_view_values": len(views),
        "identity_distinctions": {
            "source_row_identity": "source_row_index — preparation provenance and computational tiebreak only; never the canonical interaction identity and never an authoritative ordering key",
            "interaction_identity": "not assigned in WP4-B1; the canonical interaction identity belongs to the WP4-B2 adapter",
            "item_identity": "item_key = (Problem Name, Step Name); the documented unique step identifier",
            "learner_identity": "learner_id = 'Anon Student Id'",
            "problem_hierarchy": "problem_hierarchy — the official unit attribute",
            "problem_view": "problem_view — an occurrence counter, not an identifier; excluded from the problem-instance key",
        },
    }


# ----------------------------------------------------------------------
# KC diagnostics
# ----------------------------------------------------------------------
def kc_diagnostics(rows: Sequence[Algebra2005Row]) -> dict[str, object]:
    """The C2 knowledge-component diagnostics over the observed rows.

    Only aggregate counts are produced. No token list is emitted.
    """

    with_kc = [row for row in rows if row.kc_set != ()]
    cardinality = Counter(len(row.kc_set) for row in with_kc)
    duplicate_label_rows = sum(
        1 for row in rows if len(row.kc_atomic) != len(row.kc_set)
    )
    duplicate_label_occurrences = sum(
        len(row.kc_atomic) - len(row.kc_set) for row in rows
    )
    combination_counter: Counter[tuple[str, ...]] = Counter()
    composite_counter: Counter[str] = Counter()
    for row in with_kc:
        combination_counter[row.kc_set] += 1
        composite_counter[composite_token(row.kc_set)] += 1

    atomic_vocabulary: set[str] = set()
    for row in with_kc:
        atomic_vocabulary.update(row.kc_set)

    ordered_counter: Counter[tuple[str, ...]] = Counter()
    for row in with_kc:
        ordered_counter[row.kc_atomic] += 1

    single = cardinality.get(1, 0)
    multi = sum(count for size, count in cardinality.items() if size >= 2)
    rare_threshold = 1
    rare_combinations = sum(
        1 for count in combination_counter.values() if count <= rare_threshold
    )

    return {
        "rows_with_kc": len(with_kc),
        "rows_without_kc": len(rows) - len(with_kc),
        "missing_kc_count": len(rows) - len(with_kc),
        "atomic_kc_vocabulary_size": len(atomic_vocabulary),
        "single_kc_interaction_count": single,
        "multi_kc_interaction_count": multi,
        "multi_kc_rate": (multi / len(with_kc)) if with_kc else 0.0,
        "kc_cardinality_distribution": {
            str(size): cardinality[size] for size in sorted(cardinality)
        },
        "max_kc_set_cardinality": max(cardinality) if cardinality else 0,
        "duplicate_kc_label_row_count": duplicate_label_rows,
        "duplicate_kc_label_occurrence_count": duplicate_label_occurrences,
        "distinct_unordered_kc_combination_count": len(combination_counter),
        "distinct_ordered_kc_combination_count": len(ordered_counter),
        "ordered_vs_unordered_combination_delta": len(ordered_counter)
        - len(combination_counter),
        "composite_vocabulary_size": len(composite_counter),
        "composite_frequency_distribution": _frequency_distribution(
            composite_counter
        ),
        "rare_combination_count_at_frequency_1": rare_combinations,
        "rare_combination_rate": (
            rare_combinations / len(combination_counter)
            if combination_counter
            else 0.0
        ),
        "policy": {
            "selected": "unordered_set",
            "atomic_identities_preserved": True,
            "composite_is_model_side_projection": True,
            "composite_vocabulary_is_separate": True,
            "multi_kc_rows_filtered": False,
            "one_interaction_expanded_to_multiple_targets": False,
            "vocabulary_built_from_test_data": False,
        },
        "token_lists_published": False,
    }


def _frequency_distribution(counter: Counter[str]) -> dict[str, int]:
    """A frequency-of-frequency summary. No token is named."""

    frequency_of_frequency = Counter(counter.values())
    return {
        str(freq): frequency_of_frequency[freq]
        for freq in sorted(frequency_of_frequency)
    }


def akt_embedding_requirements(
    kc_report: Mapping[str, object],
    *,
    d_model: int = 64,
) -> dict[str, object]:
    """Estimate the AKT concept-embedding cost of the KC vocabulary.

    The estimate is a function of the *declared* model dimensions. It
    is a resource statement, not a hyperparameter recommendation.
    """

    atomic = int(kc_report.get("atomic_kc_vocabulary_size", 0) or 0)
    composite = int(kc_report.get("composite_vocabulary_size", 0) or 0)
    atomic_rows = int(kc_report.get("rows_with_kc", 0) or 0)
    composite_rows = int(kc_report.get("multi_kc_interaction_count", 0) or 0) + int(
        kc_report.get("single_kc_interaction_count", 0) or 0
    )
    return {
        "d_model": d_model,
        "atomic_kc_embedding_rows": atomic,
        "atomic_kc_embedding_parameters": atomic * d_model,
        "composite_embedding_rows": composite,
        "composite_embedding_parameters": composite * d_model,
        "parameter_delta_composite_minus_atomic": (composite - atomic) * d_model,
        "coverage_note": (
            "The composite projection maps every multi-KC step onto one token, so the "
            "composite vocabulary is bounded by the number of distinct unordered KC sets, "
            "not by the number of rows. The atomic vocabulary is the sum of the atomic "
            "identities."
        ),
        "row_counts": {"atomic_projection_rows": atomic_rows, "composite_rows": composite_rows},
    }


# ----------------------------------------------------------------------
# Time diagnostics
# ----------------------------------------------------------------------
def time_diagnostics(rows: Sequence[Algebra2005Row]) -> dict[str, object]:
    """The C3 temporal diagnostics over the observed rows."""

    missing_primary = 0
    missing_fallback = 0
    missing_resolved = 0
    unparseable_primary = 0
    unparseable_fallback = 0
    missing_both = 0
    from_fallback = 0
    for row in rows:
        primary = row.step_time.source_field
        if primary == "Correct Transaction Time":
            if row.step_time.status == "unparseable":
                unparseable_primary += 1
        elif primary == "Step End Time":
            from_fallback += 1
            missing_primary += 1
            missing_fallback += 0
        else:
            if row.step_time.status == "unparseable":
                unparseable_primary += 1
                unparseable_fallback += 1
            else:
                missing_primary += 1
                missing_fallback += 1
                missing_both += 1
        if not row.step_time.resolved:
            missing_resolved += 1

    by_learner_time: dict[str, list[tuple[datetime, int]]] = defaultdict(list)
    by_instance_time: dict[str, list[tuple[datetime, int]]] = defaultdict(list)
    learner_instance_time: dict[tuple[str, str], list[tuple[datetime, int]]] = (
        defaultdict(list)
    )
    for row in rows:
        if not row.step_time.resolved:
            continue
        stamp = (row.step_time.value, row.source_row_index)
        by_learner_time[row.learner_id].append(stamp)
        by_instance_time[row.problem_instance_key].append(stamp)
        learner_instance_time[(row.learner_id, row.problem_instance_key)].append(stamp)

    tie_groups = _tie_groups(by_learner_time)
    instance_ties = _tie_groups(by_instance_time)
    cross_problem = _cross_problem_ties(by_learner_time, by_instance_time)

    documented_step_keys = Counter(row.documented_step_key for row in rows)
    duplicate_step_keys = sum(1 for count in documented_step_keys.values() if count > 1)
    duplicate_step_key_extra_rows = sum(
        count - 1 for count in documented_step_keys.values() if count > 1
    )

    views_over_one = sum(1 for row in rows if _is_view_over_one(row.problem_view))
    interleaved = _interleaved_problem_instances(by_learner_time, rows)

    return {
        "missing_correct_transaction_time_count": missing_primary,
        "missing_step_end_time_count": missing_fallback,
        "missing_resolved_step_time_count": missing_resolved,
        "rows_resolved_from_step_end_time": from_fallback,
        "rows_with_neither_time_field": missing_both,
        "unparseable_time_field_count": unparseable_primary + unparseable_fallback,
        "unparseable_primary_field_count": unparseable_primary,
        "unparseable_fallback_field_count": unparseable_fallback,
        "first_transaction_time_used_as_fallback": False,
        "equal_step_time_within_learner_group_count": len(tie_groups),
        "equal_step_time_within_learner_row_count": sum(
            size for _, size in tie_groups
        ),
        "max_tie_group_size": max((size for _, size in tie_groups), default=0),
        "tie_group_size_distribution": _tie_size_distribution(tie_groups),
        "equal_step_time_within_problem_instance_group_count": len(instance_ties),
        "equal_step_time_within_problem_instance_row_count": sum(
            size for _, size in instance_ties
        ),
        "equal_step_time_across_different_problems_group_count": len(cross_problem),
        "duplicate_documented_step_key_count": duplicate_step_keys,
        "duplicate_documented_step_key_extra_row_count": duplicate_step_key_extra_rows,
        "problem_view_greater_than_one_count": views_over_one,
        "interleaved_problem_instance_count": interleaved,
        "clock_comparability": _clock_comparability(rows),
        "bundles_constructed": False,
        "p08_status": "RETIRED_AS_REDUNDANT — the canonical order is sorted by the same normalized step_time, so a non-monotone canonical timestamp is unreachable by construction",
        "time_parse_formats": list(TIME_FORMATS),
        "timezone_attached": False,
    }


def _is_view_over_one(view: str) -> bool:
    text = view.strip()
    if text == "":
        return False
    try:
        return int(text) > 1
    except ValueError:
        return False


def _tie_groups(
    by_key_time: Mapping[str, Sequence[tuple[datetime, int]]]
) -> list[tuple[str, int]]:
    """Tie groups: a key whose rows share one resolved ``step_time``."""

    groups: list[tuple[str, int]] = []
    for key, stamps in by_key_time.items():
        counts = Counter(stamp[0] for stamp in stamps)
        for stamp_value, count in counts.items():
            if count >= 2:
                groups.append((f"{key}@{stamp_value.isoformat()}", count))
    return groups


def _tie_size_distribution(groups: Sequence[tuple[str, int]]) -> dict[str, int]:
    sizes = Counter(size for _, size in groups)
    return {str(size): sizes[size] for size in sorted(sizes)}


def _cross_problem_ties(
    by_learner_time: Mapping[str, Sequence[tuple[datetime, int]]],
    by_instance_time: Mapping[str, Sequence[tuple[datetime, int]]],
) -> list[tuple[str, int]]:
    """Tie groups whose members span more than one problem instance."""

    instance_of_row: dict[int, str] = {}
    for instance_key, stamps in by_instance_time.items():
        for stamp_value, source_index in stamps:
            instance_of_row[source_index] = instance_key

    groups: list[tuple[str, int]] = []
    for learner, stamps in by_learner_time.items():
        by_stamp: dict[datetime, list[int]] = defaultdict(list)
        for stamp_value, source_index in stamps:
            by_stamp[stamp_value].append(source_index)
        for stamp_value, indexes in by_stamp.items():
            if len(indexes) < 2:
                continue
            instances = {instance_of_row.get(index, "") for index in indexes}
            if len(instances) > 1:
                groups.append(
                    (f"{learner}@{stamp_value.isoformat()}", len(indexes))
                )
    return groups


def _interleaved_problem_instances(
    by_learner_time: Mapping[str, Sequence[tuple[datetime, int]]],
    rows: Sequence[Algebra2005Row],
) -> int:
    """Learners whose problem instances interleave in the source order."""

    instance_of_row = {
        row.source_row_index: row.problem_instance_key for row in rows
    }
    interleaved = 0
    for stamps in by_learner_time.values():
        ordered = sorted(stamps, key=lambda item: item[1])
        seen: set[str] = set()
        previous: str | None = None
        for _, source_index in ordered:
            instance = instance_of_row.get(source_index, "")
            if instance != previous:
                if instance in seen:
                    interleaved += 1
                    break
                seen.add(instance)
                previous = instance
    return interleaved


def _clock_comparability(rows: Sequence[Algebra2005Row]) -> dict[str, object]:
    """E-8-prime: are the two source time columns on a common scale?

    The check is deliberately conservative. It reports whether the
    fallback column was actually used, whether the two columns
    overlap in calendar date, and whether the fallback values fall
    inside the primary value range. It does **not** manufacture a
    common clock, and it does not assert comparability.
    """

    primary_values: list[datetime] = []
    fallback_values: list[datetime] = []
    for row in rows:
        value = row.step_time.value
        if value is None:
            continue
        if row.step_time.source_field == "Correct Transaction Time":
            primary_values.append(value)
        elif row.step_time.source_field == "Step End Time":
            fallback_values.append(value)

    if not primary_values or not fallback_values:
        return {
            "fallback_column_used": bool(fallback_values),
            "primary_value_count": len(primary_values),
            "fallback_value_count": len(fallback_values),
            "comparable": None,
            "status": "NOT_ESTABLISHED — one of the two columns is unused in the observed rows, so cross-column comparability is not exercised",
            "uncertainty": "No cross-column comparison is possible on this population.",
        }

    primary_dates = {value.date() for value in primary_values}
    fallback_dates = {value.date() for value in fallback_values}
    overlap = primary_dates & fallback_dates
    primary_min = min(primary_values)
    primary_max = max(primary_values)
    fallback_min = min(fallback_values)
    fallback_max = max(fallback_values)
    fallback_inside_primary_range = primary_min <= fallback_min and fallback_max <= primary_max
    date_overlap_rate = len(overlap) / len(fallback_dates)

    comparable = bool(overlap) and fallback_inside_primary_range
    return {
        "fallback_column_used": True,
        "primary_value_count": len(primary_values),
        "fallback_value_count": len(fallback_values),
        "distinct_primary_dates": len(primary_dates),
        "distinct_fallback_dates": len(fallback_dates),
        "shared_date_count": len(overlap),
        "fallback_date_overlap_rate": date_overlap_rate,
        "fallback_values_inside_primary_range": fallback_inside_primary_range,
        "comparable": comparable,
        "status": (
            "OBSERVED — the fallback values share calendar dates with the primary "
            "values and lie inside the primary range"
            if comparable
            else "NOT_ESTABLISHED — the two columns are not demonstrably on a common scale"
        ),
        "uncertainty": (
            "None detected on this population; the columns share calendar dates and "
            "the fallback values lie inside the primary value range."
            if comparable
            else "The two columns may not be on a common scale; the uncertainty is reported rather than resolved by manufacturing a common clock."
        ),
        "no_timezone_or_clock_transformation_applied": True,
    }


# ----------------------------------------------------------------------
# VALID split feasibility
# ----------------------------------------------------------------------
def valid_split_feasibility(
    rows: Sequence[Algebra2005Row],
    *,
    candidate_fractions: Sequence[float] = (0.1, 0.2, 0.3),
) -> dict[str, object]:
    """The C4 feasibility analysis of a chronological problem-level holdout.

    The calculation is descriptive only. No split is written and no
    fraction is selected.
    """

    eligible = [row for row in rows if row.drop_reason is None]
    units: dict[str, list[Algebra2005Row]] = defaultdict(list)
    for row in eligible:
        units[row.learner_unit_key].append(row)

    problem_counts: Counter[int] = Counter()
    for unit_rows in units.values():
        problem_counts[len({row.problem_instance_key for row in unit_rows})] += 1

    multi = sum(count for size, count in problem_counts.items() if size >= 2)
    single = problem_counts.get(1, 0)

    unit_problem_order: dict[str, list[str]] = {}
    for unit_key, unit_rows in units.items():
        ordered = sorted(unit_rows, key=lambda row: row.source_row_index)
        instances: list[str] = []
        for row in ordered:
            if row.problem_instance_key not in instances:
                instances.append(row.problem_instance_key)
        unit_problem_order[unit_key] = instances

    cross_unit_chronology_risk = _cross_unit_chronology_risk(units, unit_problem_order)
    tie_boundary = _tie_boundary_risk(eligible)

    candidates = []
    for fraction in candidate_fractions:
        donating = _count_donating(unstances_per_unit, fraction) if False else None
        candidates.append(
            {
                "fraction": fraction,
                "note": (
                    "Feasibility only. The donation rule, the seed policy and the "
                    "fraction itself are reserved to the research lead."
                ),
            }
        )

    learner_unit_to_learner = {
        unit_key: unit_rows[0].learner_id for unit_key, unit_rows in units.items()
    }
    learners_total = len({row.learner_id for row in eligible})

    return {
        "eligible_row_count": len(eligible),
        "learner_unit_count": len(units),
        "learner_count": learners_total,
        "units_with_multiple_eligible_problem_instances": multi,
        "units_with_single_eligible_problem_instance": single,
        "eligible_problem_count_per_unit_distribution": {
            str(size): problem_counts[size] for size in sorted(problem_counts)
        },
        "chronological_problem_level_holdout_forms": multi > 0,
        "minimum_unit_problem_count_for_holdout": 2,
        "cross_unit_chronology_risk": cross_unit_chronology_risk,
        "tie_groups_crossing_a_proposed_role_boundary": tie_boundary,
        "candidate_fraction_feasibility": _candidate_fraction_feasibility(
            units, unit_problem_order, candidate_fractions
        ),
        "future_response_leakage_risk": {
            "rule": (
                "A problem-level chronological holdout inside a learner-unit cannot place a "
                "later problem's response before an earlier problem's prediction, because the "
                "holdout cuts at a whole problem boundary and the canonical order is "
                "chronological within the unit."
            ),
            "residual_risk": (
                "Across different units of the same learner the units are independent "
                "sequences, so a unit-level cut in one unit does not create a within-sequence "
                "leakage in another; the cross-unit chronology risk is reported separately."
            ),
        },
        "final_split_written": False,
        "final_fraction_selected": False,
        "learner_unit_to_learner_count": len(learner_unit_to_learner),
    }


def _candidate_fraction_feasibility(
    units: Mapping[str, Sequence[Algebra2005Row]],
    unit_problem_order: Mapping[str, Sequence[str]],
    fractions: Sequence[float],
) -> list[dict[str, object]]:
    """Coverage under candidate VALID donation fractions.

    The donation rule is deliberately simple and *illustrative*: units
    are visited in a deterministic order and a fraction of the eligible
    units donate their chronologically last eligible problem. This is a
    feasibility envelope, not a selected policy.
    """

    eligible_units = [
        unit_key
        for unit_key, instances in unit_problem_order.items()
        if len(instances) >= 2
    ]
    eligible_units.sort()
    total_units = len(units)
    results = []
    for fraction in fractions:
        donors = eligible_units[: int(len(eligible_units) * fraction)]
        donor_set = set(donors)
        valid_problems = 0
        valid_rows = 0
        train_rows = 0
        covered_learners: set[str] = set()
        for unit_key, unit_rows in units.items():
            instances = unit_problem_order[unit_key]
            if unit_key in donor_set and len(instances) >= 2:
                held_out = instances[-1]
                valid_problems += 1
                for row in unit_rows:
                    if row.problem_instance_key == held_out:
                        valid_rows += 1
                    else:
                        train_rows += 1
                covered_learners.add(unit_rows[0].learner_id)
            else:
                train_rows += len(unit_rows)
        results.append(
            {
                "fraction": fraction,
                "donating_unit_count": len(donors),
                "donating_unit_rate_over_all_units": (
                    len(donors) / total_units if total_units else 0.0
                ),
                "donating_unit_rate_over_eligible_units": (
                    len(donors) / len(eligible_units) if eligible_units else 0.0
                ),
                "valid_problem_count": valid_problems,
                "valid_row_count": valid_rows,
                "train_row_count": train_rows,
                "distinct_learners_reaching_valid": len(covered_learners),
                "learner_coverage_rate": (
                    len(covered_learners) / len({r.learner_id for r in _flatten(units)})
                    if units
                    else 0.0
                ),
            }
        )
    return results


def _flatten(
    units: Mapping[str, Sequence[Algebra2005Row]]
) -> list[Algebra2005Row]:
    rows: list[Algebra2005Row] = []
    for unit_rows in units.values():
        rows.extend(unit_rows)
    return rows


def _cross_unit_chronology_risk(
    units: Mapping[str, Sequence[Algebra2005Row]],
    unit_problem_order: Mapping[str, Sequence[str]],
) -> dict[str, object]:
    """Learners whose units are interleaved in calendar time.

    A learner with units whose time ranges overlap can have a VALID
    problem in one unit that is chronologically later than a TRAIN
    problem in another unit. That is not a leakage error — the units
    are separate sequences — but it is a reporting hazard, so it is
    counted.
    """

    by_learner: dict[str, list[tuple[object, object]]] = defaultdict(list)
    for unit_key, unit_rows in units.items():
        if not unit_rows:
            continue
        stamps = [row.step_time.value for row in unit_rows if row.step_time.resolved]
        if not stamps:
            continue
        learner = unit_rows[0].learner_id
        by_learner[learner].append((min(stamps), max(stamps)))

    overlapping_learners = 0
    overlapping_pairs = 0
    for ranges in by_learner.values():
        ranges.sort()
        for index in range(len(ranges)):
            for other in range(index + 1, len(ranges)):
                if ranges[other][0] <= ranges[index][1]:
                    overlapping_pairs += 1
                    if other == index + 1:
                        overlapping_learners += 1
    return {
        "learners_with_overlapping_unit_time_ranges": overlapping_learners,
        "overlapping_unit_pairs": overlapping_pairs,
        "interpretation": (
            "Units of the same learner may interleave in calendar time. The units remain "
            "separate sequences, so this is not a leakage condition; it is reported so that "
            "any chronological claim is not made across units."
        ),
    }


def _tie_boundary_risk(rows: Sequence[Algebra2005Row]) -> dict[str, object]:
    """Whether equal-time groups could straddle a proposed role boundary."""

    by_learner: dict[str, list[Algebra2005Row]] = defaultdict(list)
    for row in rows:
        if row.step_time.resolved:
            by_learner[row.learner_id].append(row)

    straddling = 0
    straddling_groups = 0
    for learner_rows in by_learner.values():
        by_stamp: dict[object, list[Algebra2005Row]] = defaultdict(list)
        for row in learner_rows:
            by_stamp[row.step_time.value].append(row)
        for stamp_rows in by_stamp.values():
            if len(stamp_rows) < 2:
                continue
            instances = {row.problem_instance_key for row in stamp_rows}
            if len(instances) > 1:
                straddling_groups += 1
                straddling += len(stamp_rows)
    return {
        "tie_groups_spanning_multiple_problem_instances": straddling_groups,
        "rows_in_straddling_tie_groups": straddling,
        "interpretation": (
            "A problem-level chronological cut can place one member of an equal-time group "
            "on each side of the boundary. The no-intra-group-response-leakage tie policy "
            "covers this: every member of the group is predicted from history strictly "
            "earlier than the group, so the boundary does not introduce leakage."
        ),
    }


# ----------------------------------------------------------------------
# History length
# ----------------------------------------------------------------------
def history_length_diagnostics(
    rows: Sequence[Algebra2005Row],
    *,
    candidate_windows: Sequence[int] = (50, 100, 200, 400),
) -> dict[str, object]:
    """The C5 history-length diagnostics over the observed rows."""

    eligible = [row for row in rows if row.drop_reason is None]
    by_learner: dict[str, int] = Counter()
    by_learner_unit: dict[str, int] = Counter()
    for row in eligible:
        by_learner[row.learner_id] += 1
        by_learner_unit[row.learner_unit_key] += 1

    lengths = sorted(by_learner.values())
    unit_lengths = sorted(by_learner_unit.values())
    percentiles = _percentiles(lengths)
    unit_percentiles = _percentiles(unit_lengths)

    windows = []
    for window in candidate_windows:
        truncated_learners = sum(1 for value in lengths if value > window)
        truncated_rows = sum(max(0, value - window) for value in lengths)
        windows.append(
            {
                "window": window,
                "learners_exceeding_window": truncated_learners,
                "learner_exceedance_rate": (
                    truncated_learners / len(lengths) if lengths else 0.0
                ),
                "rows_beyond_window": truncated_rows,
                "row_retention_rate": (
                    1.0 - truncated_rows / sum(lengths) if lengths else 1.0
                ),
            }
        )

    return {
        "eligible_row_count": len(eligible),
        "learner_count": len(by_learner),
        "learner_unit_count": len(by_learner_unit),
        "per_learner_sequence_length": {
            "min": lengths[0] if lengths else 0,
            "max": lengths[-1] if lengths else 0,
            "mean": (sum(lengths) / len(lengths)) if lengths else 0.0,
            "percentiles": percentiles,
            "length_distribution": _histogram(lengths),
        },
        "per_learner_unit_sequence_length": {
            "min": unit_lengths[0] if unit_lengths else 0,
            "max": unit_lengths[-1] if unit_lengths else 0,
            "mean": (sum(unit_lengths) / len(unit_lengths)) if unit_lengths else 0.0,
            "percentiles": unit_percentiles,
        },
        "candidate_window_coverage": windows,
        "measured_population": (
            "Observed released TRAIN-side rows only. The full TEST-side context "
            "requirement is unknown and is deferred to the authorized WP4-D stage."
        ),
        "final_context_window_selected": False,
    }


def _percentiles(values: Sequence[int]) -> dict[str, float]:
    if not values:
        return {}
    def at(fraction: float) -> float:
        index = min(len(values) - 1, int(fraction * (len(values) - 1)))
        return float(values[index])
    return {
        "p10": at(0.10),
        "p25": at(0.25),
        "p50": at(0.50),
        "p75": at(0.75),
        "p90": at(0.90),
        "p95": at(0.95),
        "p99": at(0.99),
    }


def _histogram(values: Sequence[int]) -> dict[str, int]:
    counter = Counter(values)
    return {str(value): counter[value] for value in sorted(counter)}


# ----------------------------------------------------------------------
# Row accounting
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class RowAccounting:
    """The exact partition of the observed source rows.

    The denominator is the **observed released TRAIN-side population**
    that this phase actually read. It is explicitly **not** the global
    pre-discard population, which is unknown.
    """

    observed_source_rows: int
    validly_parsed_rows: int
    excluded_missing_learner: int
    excluded_missing_response: int
    excluded_invalid_response: int
    excluded_missing_step_time: int
    excluded_missing_kc: int
    official_discarded_tail_rows: int | None
    accounting_exact: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "observed_source_rows": self.observed_source_rows,
            "validly_parsed_rows": self.validly_parsed_rows,
            "exclusion_categories": {
                "excluded_missing_learner": self.excluded_missing_learner,
                "excluded_missing_response": self.excluded_missing_response,
                "excluded_invalid_response": self.excluded_invalid_response,
                "excluded_missing_step_time": self.excluded_missing_step_time,
                "excluded_missing_kc": self.excluded_missing_kc,
            },
            "observed_train_source_rows": (
                self.validly_parsed_rows
                + self.excluded_missing_learner
                + self.excluded_missing_response
                + self.excluded_invalid_response
                + self.excluded_missing_step_time
                + self.excluded_missing_kc
            ),
            "official_discarded_tail_rows": self.official_discarded_tail_rows,
            "official_discarded_tail_rows_status": (
                "NOT_ESTABLISHED — deferred to the authorized WP4-D stage; no "
                "sufficient authorized source population is available in this phase"
            ),
            "accounting_exact": self.accounting_exact,
            "invariant": (
                "observed_source_rows == validly_parsed_rows + excluded_missing_learner "
                "+ excluded_missing_response + excluded_invalid_response "
                "+ excluded_missing_step_time + excluded_missing_kc"
            ),
            "denominator_note": (
                "The denominator is the observed released TRAIN-side population that this "
                "phase actually read. It is NOT the global pre-discard population, which is "
                "unknown, and the unknown discarded rows are NOT asserted to be zero."
            ),
            "five_term_invariant_status": (
                "CONDITIONAL on obtaining a sufficient authorized source population at "
                "the authorized WP4-D stage"
            ),
        }


def row_accounting(rows: Sequence[Algebra2005Row]) -> RowAccounting:
    """Compute the exact row partition over the observed rows."""

    counts = Counter(row.drop_reason for row in rows)
    valid = counts.get(None, 0)
    missing_learner = counts.get("missing_learner", 0)
    missing_response = counts.get("missing_response", 0)
    invalid_response = counts.get("invalid_response", 0)
    missing_step_time = counts.get("missing_step_time", 0)
    missing_kc = counts.get("missing_kc", 0)
    accounted = (
        valid
        + missing_learner
        + missing_response
        + invalid_response
        + missing_step_time
        + missing_kc
    )
    return RowAccounting(
        observed_source_rows=len(rows),
        validly_parsed_rows=valid,
        excluded_missing_learner=missing_learner,
        excluded_missing_response=missing_response,
        excluded_invalid_response=invalid_response,
        excluded_missing_step_time=missing_step_time,
        excluded_missing_kc=missing_kc,
        official_discarded_tail_rows=None,
        accounting_exact=accounted == len(rows),
    )
