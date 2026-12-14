"""Paired aggregator for the ASSISTments OOV-01 sensitivity comparison.

Purpose
-------
The OOV-01 plan requires the difference between the historical and the
corrected arm to be reported **as a distribution, with the number of rows
whose difference is non-zero**, and it requires the paired aggregate
metrics of both arms plus the paired difference of each metric. This tool
computes exactly that from two per-arm trace files, the two arm metric
files, the two arm identity files, and (optionally) the two arm
checkpoints.

It does not train, does not read any dataset, and does not score any row.
It consumes artifacts that a later, authorized execution produced.

Pairing key
-----------
``interaction_id``. It is the canonical interaction identity of the
ASSISTments MAIN_V1 preparation (``assist17:<index>``) and it is unique
within a split. The tool refuses to compare two arms whose interaction id
sets differ, and it refuses to compare arms whose metric-eligible
population differs, because the plan states that a difference in the
eligible ``n`` is a bug and not a finding.

Trace record contract
---------------------
Every trace line is one JSON object. The tool fails closed when a required
field is missing: it never silently skips a required comparison.

Required for both families::

    interaction_id, split, phase, learner_id, problem_idx, group_id,
    correct, metric_mask, is_problem_oov,
    p_global, theta_pre, theta_post, b_pre, b_post

Required additionally for AR-KT (``model == "ar_kt"`` in the identity)::

    p_art, kc_ids, r_post_pre, r_post_post

``r_post_pre`` and ``r_post_post`` are lists in the recorded ``kc_ids``
order.

Identity file contract
----------------------
Each arm needs one JSON object with these keys::

    config_hash, freeze_id, checkpoint_sha256,
    problem_oov_semantics_id, protocol_id, model

Direction
---------
``neutral - legacy``. The neutral arm is the corrected arm, so a positive
value means the corrected arm produced the larger quantity.

Tolerance
---------
The plan does not fix a tolerance for the paired difference distributions.
The default here is ``1e-12`` absolute, which is the ``atol`` of the frozen
numerical comparison rule of the project, and it is reported as a
*proposed* value rather than a frozen requirement. Both the exact non-zero
count and the count exceeding the tolerance are reported.

Checkpoint comparison
---------------------
``compare_checkpoints`` compares the numeric state arrays of two native
TRAIN-only ``.npz`` checkpoints, including the residual bookkeeping
(``r_post``, ``r_seen``, ``last_r_update_ts``) and the hyperparameter
scalars. Floating arrays are compared within ``atol + rtol * abs(neutral)``
and integer and boolean arrays exactly, so byte equivalence of the two
archives is neither required nor claimed: two ``npz`` files may differ
byte-wise (compression metadata, member order) while holding identical
numbers. File SHA-256 is reported for provenance only; it is never used as
proof of numeric equivalence. A missing or extra key, a shape mismatch, a
dtype-family mismatch or a non-finite value fails closed, and NaN is never
treated as equal to NaN.

Structural counts
-----------------
The section 3.1 counts are computed per arm from the trace alone:
problem-OOV rows per split and per replay phase, the affected learners, the
learners that still have a metric-eligible row after their last problem-OOV
row, and the eligible rows after that last OOV row. "After" follows the
execution order (the file order, ordered inside each block by
``row_index``), and the OOV membership comes from the explicit marker,
never from the metric mask.

Private trace export
--------------------
``export_streaming_trace_jsonl`` serialises a native
``StreamingResult`` (or any iterable of its trace rows) into the private
per-interaction JSONL that the comparators consume. It introduces no new
data structure: every before/after bundle quantity is already on the row.

Usage
-----
    python tools/oov_sensitivity_pair_compare.py \
        --legacy-trace <legacy.jsonl> \
        --neutral-trace <neutral.jsonl> \
        --legacy-metrics <legacy_metrics.json> \
        --neutral-metrics <neutral_metrics.json> \
        --legacy-identity <legacy_identity.json> \
        --neutral-identity <neutral_identity.json> \
        --legacy-checkpoint <legacy_state_train_only.npz> \
        --neutral-checkpoint <neutral_state_train_only.npz> \
        --output <comparison.json>

The per-interaction trace files stay local and private. Only the
aggregate report is intended for scientific review or manuscript use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

DEFAULT_TOLERANCE = 1e-12

#: Scalar quantities always compared row by row.
SCALAR_FIELDS = (
    "p_global",
    "theta_pre",
    "theta_post",
    "b_pre",
    "b_post",
)

#: Fields every trace record must carry.
REQUIRED_COMMON = (
    "interaction_id",
    "split",
    "phase",
    "learner_id",
    "problem_idx",
    "group_id",
    "correct",
    "metric_mask",
    "is_problem_oov",
    "p_global",
    "theta_pre",
    "theta_post",
    "b_pre",
    "b_post",
)

#: Additional fields the AR-KT trace must carry.
REQUIRED_AR_KT = ("p_art", "kc_ids", "r_post_pre", "r_post_post")

#: Identity keys each arm must provide.
REQUIRED_IDENTITY = (
    "config_hash",
    "freeze_id",
    "checkpoint_sha256",
    "problem_oov_semantics_id",
    "protocol_id",
    "model",
)


class ComparisonError(RuntimeError):
    """The two arms cannot be compared."""


def _finite(value: object, where: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ComparisonError(f"{where} is not numeric: {value!r}") from exc
    if not math.isfinite(number):
        raise ComparisonError(f"{where} is not finite: {value!r}")
    return number


def _read_trace(path: Path, required: tuple[str, ...]) -> dict[str, dict]:
    path = Path(path)
    if not path.is_file():
        raise ComparisonError(f"trace file does not exist: {path}")
    rows: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            missing = sorted(set(required) - set(record))
            if missing:
                raise ComparisonError(
                    f"{path}:{line_number} is missing required fields {missing}"
                )
            key = str(record["interaction_id"])
            if key in rows:
                raise ComparisonError(f"duplicate interaction_id in {path}: {key}")
            for name in required:
                value = record[name]
                if name in ("interaction_id", "split", "phase", "learner_id"):
                    if not isinstance(value, str) or value == "":
                        raise ComparisonError(
                            f"{path}:{line_number} has an empty {name}"
                        )
                elif name in ("metric_mask", "is_problem_oov"):
                    if not isinstance(value, bool):
                        raise ComparisonError(
                            f"{path}:{line_number} {name} is not a boolean"
                        )
                elif name in ("problem_idx", "group_id", "correct"):
                    if not isinstance(value, int) or isinstance(value, bool):
                        raise ComparisonError(
                            f"{path}:{line_number} {name} is not an integer"
                        )
                elif name == "kc_ids":
                    if not isinstance(value, list):
                        raise ComparisonError(
                            f"{path}:{line_number} kc_ids is not a list"
                        )
                    for item in value:
                        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
                            raise ComparisonError(
                                f"{path}:{line_number} kc_ids entry is not a "
                                f"non-negative integer: {item!r}"
                            )
                elif name in ("r_post_pre", "r_post_post"):
                    if not isinstance(value, list) or not all(
                        isinstance(item, (int, float)) and not isinstance(item, bool)
                        for item in value
                    ):
                        raise ComparisonError(
                            f"{path}:{line_number} {name} is not a numeric list"
                        )
                    for item in value:
                        _finite(item, f"{path}:{line_number} {name}")
                    if len(value) != len(record["kc_ids"]):
                        raise ComparisonError(
                            f"{path}:{line_number} {name} has {len(value)} entries "
                            f"but kc_ids has {len(record['kc_ids'])}; the state "
                            "keys and the KC keys must match"
                        )
                else:
                    _finite(value, f"{path}:{line_number} {name}")
            if "k_c" in record:
                pairs = record["k_c"]
                if not isinstance(pairs, list):
                    raise ComparisonError(f"{path}:{line_number} k_c is not a list")
                covered: set[int] = set()
                for pair in pairs:
                    if (
                        not isinstance(pair, list)
                        or len(pair) != 2
                        or not all(isinstance(entry, int) and not isinstance(entry, bool) for entry in pair)
                        or pair[0] < 0
                        or pair[1] < 1
                    ):
                        raise ComparisonError(
                            f"{path}:{line_number} k_c entry is invalid: {pair!r}"
                        )
                    if pair[0] in covered:
                        raise ComparisonError(
                            f"{path}:{line_number} k_c repeats KC {pair[0]}"
                        )
                    covered.add(pair[0])
                missing = sorted(set(record["kc_ids"]) - covered)
                if missing:
                    raise ComparisonError(
                        f"{path}:{line_number} k_c has no count for KC ids {missing}"
                    )
            rows[key] = record
    if not rows:
        raise ComparisonError(f"empty trace: {path}")
    return rows


def _read_json(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ComparisonError(f"{path} is not a JSON object")
    return document


def _identity(path: Path) -> dict:
    document = _read_json(path)
    missing = sorted(set(REQUIRED_IDENTITY) - set(document))
    if missing:
        raise ComparisonError(f"{path} is missing identity fields {missing}")
    for name in REQUIRED_IDENTITY:
        value = document[name]
        if not isinstance(value, str) or value == "":
            raise ComparisonError(f"{path} identity {name} is not a non-empty string")
    return {name: document[name] for name in REQUIRED_IDENTITY}


def _distribution(values: list[float], tolerance: float) -> dict:
    """Summarise one paired difference distribution.

    ``exact_nonzero_count`` is the literal section 3.2 requirement
    (``difference != 0.0``). ``exceeding_tolerance_count`` is the same
    count above the proposed numerical tolerance. Their difference is the
    number of rows that changed exactly but only within floating noise.
    """

    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ComparisonError(f"tolerance must be finite and >= 0, got {tolerance!r}")
    if not values:
        raise ComparisonError("a required comparison produced no paired values")
    for value in values:
        if not math.isfinite(value):
            raise ComparisonError(f"a paired difference is not finite: {value!r}")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 0:
        median = 0.5 * (ordered[middle - 1] + ordered[middle])
    else:
        median = ordered[middle]
    absolute = sorted(abs(value) for value in values)
    p95 = absolute[min(len(absolute) - 1, int(math.ceil(0.95 * len(absolute))) - 1)]
    exact_nonzero = sum(1 for value in values if value != 0.0)
    above = sum(1 for value in values if abs(value) > tolerance)
    return {
        "n": len(values),
        "tolerance": tolerance,
        "exact_nonzero_count": exact_nonzero,
        "exact_nonzero_fraction": exact_nonzero / len(values),
        "exceeding_tolerance_count": above,
        "exceeding_tolerance_fraction": above / len(values),
        "exact_nonzero_but_within_tolerance_count": exact_nonzero - above,
        "negative_count": sum(1 for value in values if value < 0.0),
        "zero_count": sum(1 for value in values if value == 0.0),
        "positive_count": sum(1 for value in values if value > 0.0),
        "min": ordered[0],
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
        "median": median,
        "p95_abs": p95,
        "max_abs": absolute[-1],
        "sum_abs": sum(absolute),
    }


def _metric_block(metrics: dict, arm: str) -> dict:
    missing = [name for name in ("auc", "nll", "brier", "n") if name not in metrics]
    if missing:
        raise ComparisonError(f"{arm} metrics are missing {missing}")
    block = {name: metrics[name] for name in ("auc", "nll", "brier", "n")}
    if block["n"] is None or int(block["n"]) < 0:
        raise ComparisonError(f"{arm} metrics have an invalid eligible n")
    for name in ("auc", "nll", "brier"):
        if block[name] is not None:
            _finite(block[name], f"{arm} metrics {name}")
    return block


def _execution_order(rows: dict[str, dict]) -> list[str]:
    """The interaction ids in execution order.

    ``row_index`` is the index inside one streaming pass, so it restarts per
    concatenated split/phase block. When it is present it orders each block;
    otherwise the file order (the dict insertion order) is the execution
    order, which is how the private trace is written.
    """

    keys = list(rows)
    if not all("row_index" in rows[key] for key in keys):
        if any("row_index" in rows[key] for key in keys):
            raise ComparisonError(
                "row_index is present on some trace rows and absent on others"
            )
        return keys
    by_block: dict[tuple[str, str], list[str]] = {}
    block_order: list[tuple[str, str]] = []
    for key in keys:
        block = (rows[key]["split"], rows[key]["phase"])
        if block not in by_block:
            by_block[block] = []
            block_order.append(block)
        by_block[block].append(key)
    ordered: list[str] = []
    for block in block_order:
        members = by_block[block]
        indices = [rows[key]["row_index"] for key in members]
        for index in indices:
            if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                raise ComparisonError(f"row_index is not a non-negative integer: {index!r}")
        if len(set(indices)) != len(indices):
            raise ComparisonError(f"duplicate row_index inside block {block}")
        ordered.extend(
            key for _, key in sorted(zip(indices, members), key=lambda pair: pair[0])
        )
    return ordered


def _structural(rows: dict[str, dict]) -> dict:
    """§3.1 structural counts for one arm.

    Counts are per split and per replay phase. "After the last OOV row" uses
    execution order, never the file's arbitrary key order, and a row counts
    only when its ``metric_mask`` is true. The OOV membership itself comes
    from the explicit ``is_problem_oov`` marker, never from the mask.
    """

    order = _execution_order(rows)
    by_phase: dict[str, dict[str, dict[str, int]]] = {}
    affected: set[str] = set()
    last_oov: dict[str, int] = {}
    for position, key in enumerate(order):
        record = rows[key]
        split = record["split"]
        phase = record["phase"]
        block = by_phase.setdefault(split, {}).setdefault(
            phase,
            {
                "rows": 0,
                "problem_oov_rows": 0,
                "metric_eligible_rows": 0,
                "metric_eligible_problem_oov_rows": 0,
            },
        )
        block["rows"] += 1
        if record["metric_mask"]:
            block["metric_eligible_rows"] += 1
        if record["is_problem_oov"]:
            block["problem_oov_rows"] += 1
            if record["metric_mask"]:
                block["metric_eligible_problem_oov_rows"] += 1
            affected.add(record["learner_id"])
            last_oov[record["learner_id"]] = position
    after = 0
    per_learner_after: dict[str, int] = {}
    for position, key in enumerate(order):
        record = rows[key]
        learner = record["learner_id"]
        if learner in last_oov and position > last_oov[learner] and record["metric_mask"]:
            after += 1
            per_learner_after[learner] = per_learner_after.get(learner, 0) + 1
    learners_without_any_eligible = sum(
        1
        for learner in affected
        if not any(
            rows[key]["learner_id"] == learner and rows[key]["metric_mask"]
            for key in order
        )
    )
    return {
        "oov_rows_by_split_and_phase": {
            split: {
                phase: dict(sorted(block.items()))
                for phase, block in sorted(phases.items())
            }
            for split, phases in sorted(by_phase.items())
        },
        "oov_rows_total": sum(
            block["problem_oov_rows"]
            for phases in by_phase.values()
            for block in phases.values()
        ),
        "affected_learners": len(affected),
        "learners_with_eligible_rows_after_last_oov": len(
            [count for count in per_learner_after.values() if count > 0]
        ),
        "learners_without_eligible_rows_after_last_oov": len(affected)
        - len([count for count in per_learner_after.values() if count > 0]),
        "affected_learners_without_any_eligible_row": learners_without_any_eligible,
        "eligible_rows_after_last_oov": after,
    }


def _pair_rows(
    legacy_rows: dict[str, dict],
    neutral_rows: dict[str, dict],
) -> list[str]:
    legacy_keys = set(legacy_rows)
    neutral_keys = set(neutral_rows)
    only_legacy = sorted(legacy_keys - neutral_keys)
    only_neutral = sorted(neutral_keys - legacy_keys)
    if only_legacy or only_neutral:
        raise ComparisonError(
            "the two arms do not cover the same interaction population: "
            f"{len(only_legacy)} only in the legacy arm, "
            f"{len(only_neutral)} only in the neutral arm"
        )
    for key in sorted(legacy_keys):
        left = legacy_rows[key]
        right = neutral_rows[key]
        for name in (
            "split",
            "phase",
            "learner_id",
            "problem_idx",
            "group_id",
            "correct",
            "metric_mask",
            "is_problem_oov",
        ):
            if left[name] != right[name]:
                raise ComparisonError(
                    f"interaction {key} disagrees on {name}: "
                    f"{left[name]!r} vs {right[name]!r}"
                )
        if list(left.get("kc_ids") or []) != list(right.get("kc_ids") or []):
            raise ComparisonError(f"interaction {key} disagrees on kc_ids")
        if "k_c" in left or "k_c" in right:
            if [[int(a), int(b)] for a, b in left.get("k_c") or []] != [
                [int(a), int(b)] for a, b in right.get("k_c") or []
            ]:
                raise ComparisonError(
                    f"interaction {key} disagrees on the k_c state keys"
                )
    return sorted(legacy_keys)


def compare(
    legacy_rows: dict[str, dict],
    neutral_rows: dict[str, dict],
    legacy_metrics: dict,
    neutral_metrics: dict,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    legacy_identity: dict | None = None,
    neutral_identity: dict | None = None,
) -> dict:
    """Return the paired comparison report."""

    shared = _pair_rows(legacy_rows, neutral_rows)
    legacy_block = _metric_block(legacy_metrics, "legacy")
    neutral_block = _metric_block(neutral_metrics, "neutral")
    if legacy_block["n"] != neutral_block["n"]:
        raise ComparisonError(
            "the metric-eligible populations differ between the arms "
            f"({legacy_block['n']} vs {neutral_block['n']}); the plan states "
            "that a difference in n is a bug, not a finding"
        )

    identity = None
    if legacy_identity is not None or neutral_identity is not None:
        if legacy_identity is None or neutral_identity is None:
            raise ComparisonError("both arm identities are required")
        for arm, document in (("legacy", legacy_identity), ("neutral", neutral_identity)):
            missing = sorted(set(REQUIRED_IDENTITY) - set(document))
            if missing:
                raise ComparisonError(f"{arm} identity is missing {missing}")
        if legacy_identity["model"] != neutral_identity["model"]:
            raise ComparisonError("the arms disagree about the model family")
        # The plan requires each arm to carry its own protocol, configuration,
        # freeze and semantics identity. Equal values mean the arms are not
        # distinguishable, which is a bug in the evidence, not a finding.
        for name, label in (
            ("problem_oov_semantics_id", "problem-OOV semantics"),
            ("protocol_id", "protocol identifier"),
            ("config_hash", "configuration hash"),
            ("freeze_id", "freeze identifier"),
        ):
            if legacy_identity[name] == neutral_identity[name]:
                raise ComparisonError(
                    f"the arms record the same {label} ({legacy_identity[name]!r}); "
                    "each arm must carry its own identity"
                )
        shared_checkpoint = (
            legacy_identity["checkpoint_sha256"]
            == neutral_identity["checkpoint_sha256"]
        )
        identity = {
            "legacy": dict(legacy_identity),
            "neutral": dict(neutral_identity),
            # Plan section 4 allows the same TRAIN-only checkpoint only when
            # TRAIN holds no problem-OOV row and separate identity evidence
            # exists for each arm. It is reported, not treated as a failure.
            "independent_checkpoints": not shared_checkpoint,
            "shared_checkpoint_note": (
                None
                if not shared_checkpoint
                else "the same checkpoint digest is recorded in both arms; "
                "plan section 4 allows this only when TRAIN holds no "
                "problem-OOV row and each arm has separate identity evidence"
            ),
            "byte_sha256_is_not_equivalence_proof": True,
        }
        ar_kt = legacy_identity["model"] == "ar_kt"
    else:
        ar_kt = any("r_post_pre" in record for record in legacy_rows.values())

    eligible = [
        key
        for key in shared
        if legacy_rows[key]["metric_mask"] and neutral_rows[key]["metric_mask"]
    ]
    if not eligible:
        raise ComparisonError("no metric-eligible paired interaction")

    fields: dict[str, dict] = {}
    scalar_names = list(SCALAR_FIELDS) + (["p_art"] if ar_kt else [])
    for field in scalar_names:
        differences = [
            _finite(neutral_rows[key][field], f"neutral {key} {field}")
            - _finite(legacy_rows[key][field], f"legacy {key} {field}")
            for key in eligible
        ]
        fields[field] = _distribution(differences, tolerance)
        fields[field]["compared_rows"] = len(differences)

    headline_field = "p_art" if ar_kt else "p_global"
    headline_differences = [
        _finite(neutral_rows[key][headline_field], f"neutral {key} {headline_field}")
        - _finite(legacy_rows[key][headline_field], f"legacy {key} {headline_field}")
        for key in eligible
    ]
    headline = _distribution(headline_differences, tolerance)

    residual_fields: dict[str, dict] = {}
    if ar_kt:
        for side in ("r_post_pre", "r_post_post"):
            # One entry per KC token of the row, so the vector length varies
            # with the row's kc_ids. The kc_ids already matched between the
            # arms, so every (row, position) pair exists in both arms and is
            # compared exactly once.
            pooled: list[float] = []
            by_position: dict[int, list[float]] = {}
            for key in eligible:
                left = legacy_rows[key][side]
                right = neutral_rows[key][side]
                expected = len(legacy_rows[key]["kc_ids"])
                if len(left) != expected or len(right) != expected:
                    raise ComparisonError(
                        f"interaction {key} {side} does not match its kc_ids length"
                    )
                if len(left) != len(right):
                    raise ComparisonError(
                        f"interaction {key} {side} has width {len(left)} in the "
                        f"legacy arm and {len(right)} in the neutral arm"
                    )
                for index, (a, b) in enumerate(zip(left, right)):
                    difference = _finite(b, f"neutral {key} {side}[{index}]") - _finite(
                        a, f"legacy {key} {side}[{index}]"
                    )
                    pooled.append(difference)
                    by_position.setdefault(index, []).append(difference)
            residual_fields[side] = _distribution(pooled, tolerance)
            for index in sorted(by_position):
                residual_fields[f"{side}_{index}"] = _distribution(
                    by_position[index], tolerance
                )

    metric_deltas = {}
    for name in ("auc", "nll", "brier"):
        left = legacy_block[name]
        right = neutral_block[name]
        metric_deltas[name] = (
            None if left is None or right is None else float(right) - float(left)
        )

    legacy_structural = _structural(legacy_rows)
    neutral_structural = _structural(neutral_rows)
    if legacy_structural != neutral_structural:
        raise ComparisonError(
            "the arms disagree on the OOV structural counts: "
            f"{legacy_structural} vs {neutral_structural}"
        )

    return {
        "tool": "oov_sensitivity_pair_compare",
        "tool_version": "2",
        "direction": "neutral_minus_legacy",
        "pairing_key": "interaction_id",
        "population": {
            "paired_interactions": len(shared),
            "metric_eligible_paired": len(eligible),
            "only_in_legacy": 0,
            "only_in_neutral": 0,
            "metric_eligible_n_legacy": legacy_block["n"],
            "metric_eligible_n_neutral": neutral_block["n"],
            "metric_eligible_n_delta": int(neutral_block["n"]) - int(legacy_block["n"]),
        },
        "structural_counts": legacy_structural,
        "tolerance": {
            "absolute": tolerance,
            "status": "PROPOSED",
            "basis": (
                "the plan fixes no tolerance for the paired difference "
                "distributions; 1e-12 is the atol of the frozen numerical "
                "comparison rule of the project and is offered for approval"
            ),
        },
        "headline_field": headline_field,
        "headline": headline,
        "scalar_fields": fields,
        "residual_fields": residual_fields,
        "metrics": {
            "legacy": legacy_block,
            "neutral": neutral_block,
            "paired_delta": metric_deltas,
        },
        "identity": identity,
        "privacy": {
            "aggregate_statistics_only": True,
            "per_interaction_values_emitted": False,
        },
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare_checkpoints(
    legacy_path: Path,
    neutral_path: Path,
    *,
    atol: float = DEFAULT_TOLERANCE,
    rtol: float = 1e-10,
) -> dict:
    """Compare the numeric state of two native TRAIN-only checkpoints.

    Byte hashes are provenance only. Equivalence is established per array:
    floating arrays within ``atol + rtol * abs(neutral)``, integer and
    boolean arrays exactly. The residual bookkeeping arrays
    (``r_post``, ``r_seen``, ``last_r_update_ts``) are always compared when
    present, as are the hyperparameter scalars. A missing or extra key, a
    shape mismatch, a dtype-family mismatch or a non-finite value fails
    closed; NaN is never treated as equal to NaN.
    """

    if not math.isfinite(atol) or atol < 0.0:
        raise ComparisonError(f"atol must be finite and >= 0, got {atol!r}")
    if not math.isfinite(rtol) or rtol < 0.0:
        raise ComparisonError(f"rtol must be finite and >= 0, got {rtol!r}")

    with np.load(legacy_path, allow_pickle=False) as left, np.load(
        neutral_path, allow_pickle=False
    ) as right:
        left_keys = set(left.files)
        right_keys = set(right.files)
        asymmetric = sorted(left_keys ^ right_keys)
        if asymmetric:
            raise ComparisonError(
                f"the checkpoints do not carry the same keys: {asymmetric}"
            )
        arrays: dict[str, dict] = {}
        for name in sorted(left_keys):
            a = left[name]
            b = right[name]
            if a.shape != b.shape:
                raise ComparisonError(
                    f"checkpoint array {name} has shapes {a.shape} vs {b.shape}"
                )
            families = {
                "f": "float",
                "i": "int",
                "u": "int",
                "b": "bool",
                "U": "string",
                "S": "string",
            }
            family_left = families.get(a.dtype.kind)
            family_right = families.get(b.dtype.kind)
            if family_left is None or family_right is None:
                raise ComparisonError(
                    f"checkpoint array {name} has an unsupported dtype "
                    f"{a.dtype} / {b.dtype}"
                )
            if family_left != family_right:
                raise ComparisonError(
                    f"checkpoint array {name} changes dtype family "
                    f"({a.dtype} vs {b.dtype})"
                )
            entry: dict = {
                "dtype": str(a.dtype),
                "shape": list(a.shape),
                "exactly_equal": bool(np.array_equal(a, b)),
                "family": family_left,
            }
            if family_left == "float":
                finite_a = np.isfinite(a.astype(np.float64)).all()
                finite_b = np.isfinite(b.astype(np.float64)).all()
                if not finite_a or not finite_b:
                    raise ComparisonError(f"checkpoint array {name} is not finite")
                difference = np.abs(
                    a.astype(np.float64) - b.astype(np.float64)
                )
                limit = atol + rtol * np.abs(b.astype(np.float64))
                within = difference <= limit
                entry.update(
                    {
                        "max_abs_difference": float(difference.max()) if difference.size else 0.0,
                        "nonzero_entries": int(np.count_nonzero(difference)),
                        "mismatch_count": int((~within).sum()),
                        "within_tolerance": bool(within.all()),
                    }
                )
            else:
                different = a != b
                entry.update(
                    {
                        "mismatch_count": int(different.sum()),
                        "within_tolerance": not bool(different.any()),
                    }
                )
                if family_left == "bool":
                    entry["count_true"] = [int(a.sum()), int(b.sum())]
            if a.shape == ():
                entry["value"] = [a.item(), b.item()]
            arrays[name] = entry

    residual = [
        name for name in ("r_post", "r_seen", "last_r_update_ts") if name in arrays
    ]
    hyperparameters = [
        name for name, entry in arrays.items() if entry["shape"] == []
    ]
    return {
        "tool": "oov_sensitivity_checkpoint_compare",
        "tool_version": "2",
        "mode": "train_only_npz_numeric",
        "legacy_path": str(legacy_path),
        "neutral_path": str(neutral_path),
        "legacy_file_sha256": _file_sha256(legacy_path),
        "neutral_file_sha256": _file_sha256(neutral_path),
        "byte_sha256_is_not_equivalence_proof": True,
        "byte_equivalence_required": False,
        "atol": atol,
        "rtol": rtol,
        "tolerance_rule": "abs(legacy - neutral) <= atol + rtol * abs(neutral)",
        "arrays": arrays,
        "all_arrays_exactly_equal": all(
            entry["exactly_equal"] for entry in arrays.values()
        ),
        "all_arrays_within_tolerance": all(
            entry["within_tolerance"] for entry in arrays.values()
        ),
        "bookkeeping": {
            "residual_keys_compared": residual,
            "hyperparameter_keys_compared": sorted(hyperparameters),
        },
        "privacy": {
            "aggregate_statistics_only": True,
            "per_element_values_emitted": False,
        },
    }


def export_streaming_trace_jsonl(
    result,
    destination: Path,
    *,
    split: str,
    phase: str,
    metric_mask_by_interaction: dict[str, bool] | None = None,
    learner_id_by_index: dict[int, str] | None = None,
    item_id_by_index: dict[int, str] | None = None,
    problem_oov_interaction_ids=(),
    overwrite: bool = False,
) -> dict:
    """Write one private JSONL line per streaming trace row.

    This is the minimal native export the comparators consume. ``result`` is
    a ``StreamingResult`` (or any object with a ``rows`` attribute, or an
    iterable of trace rows). Every before/after bundle quantity the plan
    section 3.2 names is already on the row, so nothing is recomputed and no
    new data structure is introduced. An existing file is never overwritten
    unless ``overwrite`` is true, because a trace is an execution artifact.
    """

    destination = Path(destination)
    if destination.exists() and not overwrite:
        raise ComparisonError(f"refusing to overwrite an existing trace: {destination}")
    if not isinstance(split, str) or not split:
        raise ComparisonError("split must be a non-empty string")
    if not isinstance(phase, str) or not phase:
        raise ComparisonError("phase must be a non-empty string")
    rows = getattr(result, "rows", result)
    oov_ids = set(problem_oov_interaction_ids)
    mask = metric_mask_by_interaction
    if mask is not None:
        mask = {str(key): value for key, value in mask.items()}
        for key, value in mask.items():
            if not isinstance(value, bool):
                raise ComparisonError(f"metric_mask[{key}] is not a boolean")

    lines: list[str] = []
    seen: set[str] = set()
    eligible = 0
    oov_rows = 0
    for row in rows:
        key = getattr(row, "interaction_id", None)
        if not isinstance(key, str) or not key:
            raise ComparisonError("a trace row has no interaction_id")
        if key in seen:
            raise ComparisonError(f"duplicate interaction_id in the trace: {key!r}")
        seen.add(key)
        if mask is not None:
            if key not in mask:
                raise ComparisonError(f"no metric_mask given for interaction {key!r}")
            metric_mask = bool(mask[key])
        else:
            metric_mask = True
        eligible += 1 if metric_mask else 0
        is_oov = key in oov_ids
        oov_rows += 1 if is_oov else 0
        learner_id = (
            learner_id_by_index.get(int(row.student_idx))
            if learner_id_by_index is not None
            else None
        )
        item_id = (
            item_id_by_index.get(int(row.problem_idx))
            if item_id_by_index is not None
            else None
        )
        record = {
            "row_index": int(row.row_index),
            "interaction_id": key,
            "learner_id": learner_id if learner_id is not None else str(row.student_idx),
            "student_idx": int(row.student_idx),
            "item_id": item_id if item_id is not None else str(row.problem_idx),
            "problem_idx": int(row.problem_idx),
            "group_id": int(row.group_id),
            "run_id": int(row.run_id),
            "run_start": int(row.run_start),
            "run_end": int(row.run_end),
            "split": split,
            "phase": phase,
            "correct": int(row.correct),
            "metric_mask": metric_mask,
            "is_problem_oov": is_oov,
            "theta_pre": float(row.theta_pre),
            "theta_post": float(row.theta_post),
            "b_pre": float(row.b_pre),
            "b_post": float(row.b_post),
            "p_global": float(row.p_global),
            "p_art": float(row.p_art),
            "probability": float(row.probability),
            "r_bar": float(row.r_bar),
            "e_group": float(row.e_group),
            "kc_ids": [int(kc) for kc in row.kc_ids],
            "k_c": [[int(kc), int(count)] for kc, count in row.k_c],
            "r_post_pre": [float(value) for value in row.r_post_pre],
            "r_post_post": [float(value) for value in row.r_post_post],
        }
        for name, value in record.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ComparisonError(f"trace row {key} has a non-finite {name}")
        lines.append(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(lines), encoding="utf-8")
    return {
        "rows": len(lines),
        "file": destination.name,
        "split": split,
        "phase": phase,
        "problem_oov_rows": oov_rows,
        "metric_eligible_rows": eligible,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Paired aggregator for the ASSISTments OOV-01 sensitivity "
            "comparison. Consumes two per-arm trace files, two arm metric "
            "files, optionally two identity files and two checkpoints; "
            "emits aggregate statistics only."
        )
    )
    parser.add_argument("--legacy-trace", required=True)
    parser.add_argument("--neutral-trace", required=True)
    parser.add_argument("--legacy-metrics", required=True)
    parser.add_argument("--neutral-metrics", required=True)
    parser.add_argument("--legacy-identity", default=None)
    parser.add_argument("--neutral-identity", default=None)
    parser.add_argument("--legacy-checkpoint", default=None)
    parser.add_argument("--neutral-checkpoint", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help="absolute tolerance used to count a non-zero difference",
    )
    parser.add_argument(
        "--checkpoint-atol",
        type=float,
        default=DEFAULT_TOLERANCE,
        help="absolute tolerance of the checkpoint numeric comparison",
    )
    parser.add_argument(
        "--checkpoint-rtol",
        type=float,
        default=1e-10,
        help="relative tolerance of the checkpoint numeric comparison",
    )
    arguments = parser.parse_args(argv)

    legacy_identity = (
        _identity(Path(arguments.legacy_identity))
        if arguments.legacy_identity
        else None
    )
    neutral_identity = (
        _identity(Path(arguments.neutral_identity))
        if arguments.neutral_identity
        else None
    )
    ar_kt = (legacy_identity or {}).get("model") == "ar_kt" or (
        neutral_identity or {}
    ).get("model") == "ar_kt"
    required = REQUIRED_COMMON + (REQUIRED_AR_KT if ar_kt else ())

    try:
        report = compare(
            _read_trace(Path(arguments.legacy_trace), required),
            _read_trace(Path(arguments.neutral_trace), required),
            _read_json(Path(arguments.legacy_metrics)),
            _read_json(Path(arguments.neutral_metrics)),
            tolerance=arguments.tolerance,
            legacy_identity=legacy_identity,
            neutral_identity=neutral_identity,
        )
        if bool(arguments.legacy_checkpoint) != bool(arguments.neutral_checkpoint):
            raise ComparisonError("both arm checkpoints are required")
        if arguments.legacy_checkpoint:
            report["checkpoint_comparison"] = compare_checkpoints(
                Path(arguments.legacy_checkpoint),
                Path(arguments.neutral_checkpoint),
                atol=arguments.checkpoint_atol,
                rtol=arguments.checkpoint_rtol,
            )
    except ComparisonError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output:
        destination = Path(arguments.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            print(
                f"refusing to overwrite an existing report: {destination}",
                file=sys.stderr,
            )
            return 2
        destination.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
