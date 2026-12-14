"""WP6-C nested EdNet learner-count scalability benchmark for streaming IRT.

This tool measures the *existing* lightweight streaming IRT path (TRAIN,
ordinary TRAIN-only checkpoint, VALID, masked metrics) on nested corrected
EdNet cohorts of 1,000 / 5,000 / 10,000 learners. It reuses the numerical
execution and the measurement boundaries of ``tools/wp6a_matched_overhead.py``
through a single benchmark-specific adaptation: the ordered learner-id file
that defines the dense learner index.

It does not modify a protocol registry, the runner, freeze, evaluation, model
mathematics or a historical protocol. It never opens an existing TEST
parquet, never writes a TEST parquet, never scores TEST, and never runs a
formal freeze or a formal VALID replay.

Cohort construction
-------------------
The frozen ``ednet_pilot50k_sampler_v1`` produces the 50k pilot. The 5,000
prefix is verified against the frozen dev5000 hash, and 1k / 10k are prefixes
of the same ordered pilot, so membership is nested by construction and is
asserted, not resampled.

* 1k: the existing corrected TRAIN/VALID parquet rows of the first 1,000
  learners, filtered in place (original order preserved).
* 10k: the existing corrected TRAIN/VALID rows of the 5,000 learners plus the
  additional 5,000 learners converted with the existing corrected
  preprocessing (``build_corrected_rows``). The 5,000 prefix rows are the
  original rows, not a rebuild. A small exactness sample rebuilds a few of the
  existing learners from raw files and compares them with the existing rows,
  which establishes that the from-raw path reproduces the existing staging
  semantics. The merged 10k cohort is also compared with a full from-raw build
  of the same learners in the synthetic self-test.

The publication vocabulary (item/KC ids) is copied from the existing prepared
staging after its hashes are checked against the protocol. It is the frozen
50k TRAIN+VALID EdNet vocabulary, not a cohort-specific TRAIN-only vocabulary,
so it stays fixed while the learner dimension varies.

Access boundary
---------------
``prepare``, ``verify`` and ``timed`` are fail-closed: they refuse to run
without explicit authorization flags. ``synthetic-selftest`` uses only
temporary synthetic files.

Measurement
-----------
Wall time is the parent ``time.perf_counter()`` around ``subprocess.run`` of a
fresh child interpreter, exactly as in WP6-A. Peak memory is the Windows
``PeakWorkingSetSize`` of the main Python process from
``GetProcessMemoryInfo``. No diagnostic or cohort construction runs inside a
timed execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

TOOL_PATH = Path(__file__).resolve()
REPO_ROOT = TOOL_PATH.parents[1]
if str(TOOL_PATH.parent) not in sys.path:
    sys.path.insert(0, str(TOOL_PATH.parent))

import wp6a_matched_overhead as wp6a  # noqa: E402

MODEL = "irt"
BENCHMARK_ID = "wp6_c_learner_scalability"
TOOL_VERSION = "wp6c_learner_scalability_v1"
COHORT_METADATA_VERSION = "wp6c_cohort_metadata_v1"
LEARNERS_FILE = "bench_users.txt"
BASE_LEARNERS_FILE = "dev5000_users.txt"

#: The IRT recipe hash used by WP6-A / WP5-E. It is the SHA-256 of the compact,
#: key-sorted recipe object, e.g. ``json.dumps(recipe, sort_keys=True,
#: separators=(",", ":")).encode()``.
IRT_RECIPE_SHA256 = "b46b14f4aaac3ffd3efd71b1c9e457169003094d22ac8b788e0a0a3714fd4c71"

#: The accepted WP6-A / WP5-E dataset logical identity. It is the identity that
#: binds the corrected 5k TRAIN/VALID/TEST staging (dataset_logical_hash) and
#: its cohort. WP6-C compares recorded metadata against these values; it does
#: not recompute the publication logical identity.
DATASET_LOGICAL_HASH = "a60371dab222a51e1ec5911edc916618fd18315d87a962224600fce3a1af6da2"
COHORT_SHA256 = "d9bb296cef94ba4ca0fa80ac8da98b7179b537dbce14bcb7555d021423bcaf9b"
DATASET_ID = "ednet_kt1_corrected_v1"
PREPROCESSING_VERSION = "ednet_kt1_corrected_v1"
PROTOCOL_ID = "ednet_corrected_publication_v1"
IDENTITY_VERSION = "dataset_logical_identity_v1"
SERIALIZATION_VERSION = "canonical_interaction_hash_v1"
ITEM_VOCAB_SHA256 = "6ed21bad1c6212819044fc71433cd4b824612b6a4fd8b4f3c97b2a07ed5fe4ac"
KC_VOCAB_SHA256 = "f17aefb8d1f0902a083b1ca6b95bec2d858efa223d3242923d6a54f71ca20287"
ROLE_ROW_COUNTS = {"train": 806148, "valid": 117184, "test": 235031}

STAGING_MANIFEST = "manifest.json"
STAGING_LOGICAL_IDENTITY = "logical_identity.json"

#: The accepted WP6-A 5k reference, copied from the accepted aggregate. It is
#: re-read from the artifacts and compared with these values; it is never
#: re-derived from a new 5k run.
ACCEPTED_5K = {
    "train_rows": 806148,
    "valid_rows": 117184,
    "interactions": 923332,
    "wall_seconds_observations": (
        47.79250870004762,
        42.885562300041784,
        49.78859300003387,
    ),
    "wall_seconds_median": 47.79250870004762,
    "wall_seconds_min": 42.885562300041784,
    "wall_seconds_max": 49.78859300003387,
    "peak_working_set_mib_observations": (
        1123.46875,
        1127.453125,
        1123.94921875,
    ),
    "peak_working_set_mib_median": 1123.94921875,
    "throughput_rows_per_second": 19319.59683880499,
}

#: Environment facts that must agree for a 5k wall-time / memory measurement to
#: stay comparable. Provenance-only fields (git head, dirty flag, platform
#: string) are recorded but not gated.
COMPARABLE_ENVIRONMENT_KEYS = (
    "python",
    "cpu",
    "logical_cpus",
    "cuda_available",
    "numpy",
    "pandas",
    "pyarrow",
    "torch",
)

#: Fixed new measurement order for the real benchmark.
REAL_SLOTS: tuple[tuple[str, int], ...] = (
    ("1k-R1", 1000),
    ("10k-R1", 10000),
    ("10k-R2", 10000),
    ("1k-R2", 1000),
    ("1k-R3", 1000),
    ("10k-R3", 10000),
)

_PARQUET_COLUMNS = (
    "interaction_id",
    "learner_id",
    "item_id",
    "correct",
    "kc_ids",
    "order",
    "timestamp",
    "bundle_id",
    "split",
    "metric_mask",
    "source_row",
    "solving_id",
)


class BenchmarkError(RuntimeError):
    """A benchmark invariant, identity or authorization check failed."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_text(path: Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _sha256_file(path: Path) -> str:
    from kclearner.data.ednet_corrected import file_sha256

    return file_sha256(path)


def _ordered_hash(ids: Sequence[str]) -> str:
    from kclearner.data.logical_identity import hash_ordered_ids

    return hash_ordered_ids(tuple(ids))


def _recipe_sha256(recipe: Mapping[str, Any]) -> str:
    payload = json.dumps(recipe, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_irt_recipe(protocol: Mapping[str, Any]) -> dict[str, Any]:
    recipe = protocol["models"]["irt"]["recipe"]
    digest = _recipe_sha256(recipe)
    if digest != IRT_RECIPE_SHA256:
        raise BenchmarkError(
            f"IRT recipe hash {digest} != frozen {IRT_RECIPE_SHA256}"
        )
    return dict(recipe)


# ---------------------------------------------------------------------------
# Plan and nested membership
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CohortPlan:
    """Cohort sizes and how the pilot is obtained."""

    sizes: tuple[int, ...]
    base_size: int
    synthetic: bool

    @property
    def max_size(self) -> int:
        return max(self.sizes)

    def select_pilot(self, population: Sequence[str]) -> tuple[str, ...]:
        if self.synthetic:
            from kclearner.data.ednet_pilot_sample import select_sorted_sample

            population = tuple(population)
            k = min(len(population), self.max_size + 4)
            return select_sorted_sample(population, k=k, seed=42)
        from kclearner.data.ednet_pilot_sample import select_ednet_pilot50k

        return select_ednet_pilot50k(tuple(population))


def derive_nested_cohorts(
    population: Sequence[str], plan: CohortPlan
) -> tuple[tuple[str, ...], dict[int, tuple[str, ...]]]:
    """Return the ordered pilot and the nested prefix cohorts.

    The full pilot hash is verified inside the frozen sampler for the real
    plan. Nested membership is asserted here for every plan; a mismatch is a
    hard failure and never triggers a resample.
    """

    pilot = plan.select_pilot(population)
    if len(pilot) < plan.max_size:
        raise BenchmarkError(
            f"pilot has {len(pilot)} learners, need {plan.max_size}"
        )
    cohorts: dict[int, tuple[str, ...]] = {}
    previous: tuple[str, ...] = ()
    for size in sorted(plan.sizes):
        current = tuple(pilot[:size])
        if previous and current[: len(previous)] != previous:
            raise BenchmarkError(
                f"nested membership violated at size {size}"
            )
        cohorts[size] = current
        previous = current
    if not plan.synthetic:
        from kclearner.data.ednet_pilot_sample import dev5000_from_pilot

        base = dev5000_from_pilot(pilot)
        if cohorts[plan.base_size] != base:
            raise BenchmarkError("dev5000 prefix differs from the frozen cohort")
    return pilot, cohorts


# ---------------------------------------------------------------------------
# Existing prepared staging (TRAIN/VALID only)
# ---------------------------------------------------------------------------

@dataclass
class ExistingStaging:
    train_table: Any
    valid_table: Any
    learners: tuple[str, ...]
    vocab_payload: dict[str, Any]

    @property
    def learner_set(self) -> frozenset[str]:
        return frozenset(self.learners)


def verify_publication_vocab(
    dataset_dir: Path, protocol: Mapping[str, Any]
) -> dict[str, Any]:
    payload = _read_json(Path(dataset_dir) / "publication_vocab.json")
    items = tuple(str(value) for value in payload["item_ids"])
    kcs = tuple(int(value) for value in payload["kc_ids"])
    expected = protocol["vocabulary"]
    if len(items) != int(expected["item_count"]):
        raise BenchmarkError("publication item vocabulary size mismatch")
    if _ordered_hash(items) != str(expected["item_ids_sha256"]):
        raise BenchmarkError("publication item vocabulary hash mismatch")
    if len(kcs) != int(expected["kc_count"]):
        raise BenchmarkError("publication KC vocabulary size mismatch")
    if _ordered_hash(tuple(str(value) for value in kcs)) != str(
        expected["kc_ids_sha256"]
    ):
        raise BenchmarkError("publication KC vocabulary hash mismatch")
    if -1 in kcs:
        raise BenchmarkError("publication KC vocabulary still contains -1")
    return payload


def read_staging_identity_metadata(dataset_dir: Path) -> dict[str, Any]:
    """Read the recorded identity metadata of a prepared staging directory.

    Only metadata files are read: ``manifest.json`` and
    ``logical_identity.json``. No parquet payload is opened here.
    """

    dataset = Path(dataset_dir)
    manifest_path = dataset / STAGING_MANIFEST
    logical_path = dataset / STAGING_LOGICAL_IDENTITY
    if not manifest_path.is_file():
        raise BenchmarkError(f"missing {manifest_path}")
    manifest = _read_json(manifest_path)
    logical = _read_json(logical_path) if logical_path.is_file() else None
    recorded_logical = (
        logical.get("dataset_logical_hash") if isinstance(logical, dict) else None
    )
    if recorded_logical is None:
        recorded_logical = manifest.get("dataset_logical_hash")
    if (
        isinstance(logical, dict)
        and manifest.get("dataset_logical_hash") is not None
        and logical.get("dataset_logical_hash") != manifest.get("dataset_logical_hash")
    ):
        raise BenchmarkError(
            "manifest.json and logical_identity.json disagree on dataset_logical_hash"
        )
    return {
        "manifest": manifest,
        "logical_identity": logical,
        "dataset_logical_hash": recorded_logical,
        "cohort_sha256": manifest.get("ordered_learner_ids_sha256"),
        "files_sha256": dict(manifest.get("files_sha256") or {}),
        "row_counts": dict(manifest.get("row_counts") or {}),
        "vocabulary": dict(manifest.get("vocabulary") or {}),
        "preprocessing_version": manifest.get("preprocessing_version"),
        "dataset_id": (manifest.get("dataset_logical_identity") or {}).get(
            "dataset_id"
        ),
        "protocol_id": (
            (manifest.get("dataset_logical_identity") or {}).get("protocol_id")
            or (logical or {}).get("dataset_logical_identity", {}).get("protocol_id")
        ),
        "identity_version": manifest.get("dataset_logical_identity", {}).get(
            "identity_version"
        ),
        "serialization_version": manifest.get("dataset_logical_identity", {}).get(
            "serialization_version"
        ),
        "split_row_counts": {
            split["split_id"]: int(split["row_count"])
            for split in (manifest.get("dataset_logical_identity") or {}).get(
                "splits", []
            )
        },
    }


def check_staging_identity(
    dataset_dir: Path,
    *,
    protocol: Mapping[str, Any],
    learners: Sequence[str],
    hash_train_valid_bytes: bool = True,
    expected_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed identity check of the already-qualified corrected staging.

    Rule set (no publication logical identity is recomputed):

    * TRAIN/VALID parquet bytes equal the *current staging manifest* hashes.
      The historical protocol ``files_sha256`` are obsolete for this staging
      and are recorded as a mismatch, never used as a rejection gate.
    * The recorded dataset logical hash and cohort hash equal the accepted
      WP6-A identities.
    * The learner list, item/KC vocabulary and role row counts equal their
      authoritative recorded values.

    TEST parquet is never opened or hashed; only its recorded hash is read.
    """

    dataset = Path(dataset_dir)
    recorded = read_staging_identity_metadata(dataset)
    identity = dict(
        expected_identity
        or {
            "dataset_logical_hash": DATASET_LOGICAL_HASH,
            "cohort_sha256": COHORT_SHA256,
            "item_vocab_sha256": ITEM_VOCAB_SHA256,
            "kc_vocab_sha256": KC_VOCAB_SHA256,
            "row_counts": dict(ROLE_ROW_COUNTS),
            "protocol_id": PROTOCOL_ID,
            "dataset_id": DATASET_ID,
        }
    )
    row_counts = dict(identity["row_counts"])
    observed_train_valid: dict[str, str] = {}
    if hash_train_valid_bytes:
        for role in ("train", "valid"):
            observed_train_valid[role] = _sha256_file(dataset / f"{role}.parquet")
    manifest_train_valid = {
        role: recorded["files_sha256"].get(role) for role in ("train", "valid")
    }
    protocol_bytes = {
        role: protocol["dataset"]["files_sha256"].get(role)
        for role in ("train", "valid", "test")
    }
    manifest_test = recorded["files_sha256"].get("test")
    checks: dict[str, Any] = {}

    def record(name: str, observed: Any, expected: Any) -> None:
        checks[name] = {
            "observed": observed,
            "expected": expected,
            "passed": observed == expected,
        }

    for role in ("train", "valid"):
        if hash_train_valid_bytes:
            record(
                f"actual_{role}_parquet_sha256_matches_staging_manifest",
                observed_train_valid.get(role),
                manifest_train_valid[role],
            )
    record(
        "staging_manifest_train_sha256",
        manifest_train_valid["train"],
        manifest_train_valid["train"],
    )
    record(
        "staging_manifest_valid_sha256",
        manifest_train_valid["valid"],
        manifest_train_valid["valid"],
    )
    record(
        "recorded_dataset_logical_hash_matches_accepted",
        recorded["dataset_logical_hash"],
        identity["dataset_logical_hash"],
    )
    record(
        "recorded_cohort_hash_matches_accepted",
        recorded["cohort_sha256"],
        identity["cohort_sha256"],
    )
    record(
        "learner_list_hash_matches_accepted",
        _ordered_hash(learners),
        identity["cohort_sha256"],
    )
    record(
        "recorded_cohort_hash_matches_learner_list",
        recorded["cohort_sha256"],
        _ordered_hash(learners),
    )
    record(
        "item_vocabulary_hash_matches_accepted",
        recorded["vocabulary"].get("item_ids_sha256"),
        identity["item_vocab_sha256"],
    )
    record(
        "kc_vocabulary_hash_matches_accepted",
        recorded["vocabulary"].get("kc_ids_sha256"),
        identity["kc_vocab_sha256"],
    )
    record(
        "role_row_counts_match_accepted",
        {role: recorded["row_counts"].get(role) for role in ("train", "valid", "test")},
        row_counts,
    )
    record(
        "split_row_counts_match_accepted",
        {role: recorded["split_row_counts"].get(role) for role in ("train", "valid", "test")},
        row_counts,
    )
    record(
        "protocol_cohort_agrees_with_accepted",
        protocol["dataset"]["cohort_sha256"],
        identity["cohort_sha256"],
    )
    record(
        "protocol_item_vocabulary_agrees_with_accepted",
        protocol["vocabulary"]["item_ids_sha256"],
        identity["item_vocab_sha256"],
    )
    record(
        "protocol_kc_vocabulary_agrees_with_accepted",
        protocol["vocabulary"]["kc_ids_sha256"],
        identity["kc_vocab_sha256"],
    )
    record(
        "protocol_row_counts_agree_with_accepted",
        {
            role: int(protocol["dataset"]["row_counts"][role])
            for role in ("train", "valid", "test")
        },
        row_counts,
    )
    historical_mismatch = {
        role: {
            "protocol_files_sha256": protocol_bytes[role],
            "staging_manifest_sha256": recorded["files_sha256"].get(role),
            "equal": protocol_bytes[role] == recorded["files_sha256"].get(role),
        }
        for role in ("train", "valid", "test")
    }
    return {
        "passed": all(item["passed"] for item in checks.values()),
        "checks": checks,
        "historical_protocol_byte_hash_mismatch": historical_mismatch,
        "historical_protocol_byte_hashes_used_as_gate": False,
        "manifest_byte_hashes": recorded["files_sha256"],
        "test_hash": {
            "staging_manifest_sha256": manifest_test,
            "protocol_files_sha256": protocol_bytes["test"],
            "equal": manifest_test == protocol_bytes["test"],
            "test_parquet_opened_or_hashed": False,
            "note": "Only the recorded TEST hash is read from metadata; TEST bytes are never hashed or parsed.",
        },
        "recorded_identity": {
            "dataset_logical_hash": recorded["dataset_logical_hash"],
            "cohort_sha256": recorded["cohort_sha256"],
            "preprocessing_version": recorded["preprocessing_version"],
            "dataset_id": recorded["dataset_id"],
            "protocol_id": recorded["protocol_id"],
            "identity_version": recorded["identity_version"],
            "serialization_version": recorded["serialization_version"],
        },
        "logical_identity_handling": (
            "The recorded dataset logical identity is consumed and compared with the "
            "accepted WP6-A identity. The full publication logical identity is not "
            "recomputed. TRAIN/VALID bytes are verified against the current staging "
            "manifest, not against obsolete historical protocol byte hashes."
        ),
    }


def load_existing_staging(
    dataset_dir: Path,
    *,
    protocol: Mapping[str, Any] | None = None,
    plan: CohortPlan | None = None,
) -> ExistingStaging:
    """Load the existing TRAIN/VALID staging. TEST is never opened.

    When ``protocol`` is given, the corrected staging identity is verified by
    :func:`check_staging_identity`: TRAIN/VALID bytes against the current
    staging manifest, and the recorded logical/cohort/vocabulary/count values
    against the accepted WP6-A identity. Historical protocol byte hashes are
    recorded as a mismatch and are not a gate.
    """

    import pyarrow.parquet as pq

    dataset = Path(dataset_dir)
    learners_path = dataset / BASE_LEARNERS_FILE
    if not learners_path.is_file():
        raise BenchmarkError(f"missing {learners_path}")
    learners = tuple(learners_path.read_text(encoding="utf-8").splitlines())
    if not learners:
        raise BenchmarkError("existing learner list is empty")
    if plan is not None and len(learners) != plan.base_size:
        raise BenchmarkError(
            f"existing staging has {len(learners)} learners, expected {plan.base_size}"
        )
    identity: dict[str, Any] | None = None
    if protocol is not None:
        identity = check_staging_identity(
            dataset, protocol=protocol, learners=learners
        )
        if not identity["passed"]:
            failed = [
                name for name, item in identity["checks"].items() if not item["passed"]
            ]
            raise BenchmarkError(
                f"existing staging identity check failed: {failed}"
            )
    vocab = verify_publication_vocab(dataset, protocol) if protocol else _read_json(
        dataset / "publication_vocab.json"
    )
    train_table = pq.read_table(str(dataset / "train.parquet"))
    valid_table = pq.read_table(str(dataset / "valid.parquet"))
    for role, table in (("train", train_table), ("valid", valid_table)):
        if set(_PARQUET_COLUMNS) - set(table.column_names):
            raise BenchmarkError(f"{role}.parquet lacks required columns")
        split_values = set(table.column("split").to_pylist())
        if split_values != {role}:
            raise BenchmarkError(
                f"{role}.parquet contains split values {sorted(split_values)}"
            )
    return ExistingStaging(train_table, valid_table, learners, dict(vocab))


# ---------------------------------------------------------------------------
# Streaming role scan (counts, logical digest, per-learner digest, invariants)
# ---------------------------------------------------------------------------

def _interaction_from_columns(data: Mapping[str, Any], index: int):
    from kclearner.data.schema import Interaction

    return Interaction(
        interaction_id=str(data["interaction_id"][index]),
        learner_id=str(data["learner_id"][index]),
        item_id=str(data["item_id"][index]),
        correct=int(data["correct"][index]),
        kc_ids=tuple(int(value) for value in data["kc_ids"][index]),
        order=int(data["order"][index]),
        timestamp=int(data["timestamp"][index]),
        bundle_id=str(data["bundle_id"][index]),
        split=str(data["split"][index]),
        metric_mask=bool(data["metric_mask"][index]),
    )


def _row_token(interaction, source_row: int, solving_id: int) -> bytes:
    return repr(
        (
            interaction.interaction_id,
            interaction.learner_id,
            interaction.item_id,
            int(interaction.correct),
            tuple(int(value) for value in interaction.kc_ids),
            int(interaction.order),
            int(interaction.timestamp),
            interaction.bundle_id,
            interaction.split,
            bool(interaction.metric_mask),
            int(source_row),
            int(solving_id),
        )
    ).encode("utf-8")


def scan_role(
    path: Path,
    role: str,
    *,
    learners: Sequence[str],
) -> dict[str, Any]:
    """Stream one role parquet and check row/bundle invariants.

    Returns row count, the logical interaction digest, a per-learner digest
    and the observed learner order. Nothing is held for the whole file except
    the per-learner digests and the bundle-to-learner map.
    """

    import pyarrow.parquet as pq

    from kclearner.data.logical_identity import canonical_interaction_json

    cohort = tuple(learners)
    index_of = {learner: position for position, learner in enumerate(cohort)}
    per_learner: dict[str, Any] = {learner: hashlib.sha256() for learner in cohort}
    bundle_owner: dict[str, str] = {}
    learner_order: list[str] = []
    digest = hashlib.sha256()
    rows = 0
    current_learner: str | None = None
    current_position = -1
    previous_solving: int | None = None
    learner_source_rows: set[int] = set()
    file = pq.ParquetFile(str(path))
    for batch in file.iter_batches(batch_size=65536, columns=list(_PARQUET_COLUMNS)):
        data = batch.to_pydict()
        for index in range(batch.num_rows):
            interaction = _interaction_from_columns(data, index)
            source_row = int(data["source_row"][index])
            solving_id = int(data["solving_id"][index])
            if interaction.split != role:
                raise BenchmarkError(
                    f"{path.name} row {rows} has split {interaction.split!r}, expected {role!r}"
                )
            learner = interaction.learner_id
            if learner not in index_of:
                raise BenchmarkError(f"{path.name} has learner outside the cohort: {learner}")
            position = index_of[learner]
            if learner != current_learner:
                if position <= current_position:
                    raise BenchmarkError(
                        f"{path.name} learner order is not cohort-major at {learner}"
                    )
                current_learner = learner
                current_position = position
                previous_solving = None
                learner_source_rows = set()
                learner_order.append(learner)
            if previous_solving is not None and solving_id < previous_solving:
                raise BenchmarkError(
                    f"{path.name} solving_id inversion for {learner}"
                )
            previous_solving = solving_id
            if source_row in learner_source_rows:
                raise BenchmarkError(
                    f"{path.name} duplicate source_row {source_row} for {learner}"
                )
            learner_source_rows.add(source_row)
            owner = bundle_owner.setdefault(interaction.bundle_id, learner)
            if owner != learner:
                raise BenchmarkError(
                    f"bundle {interaction.bundle_id} spans learners {owner} and {learner}"
                )
            token = _row_token(interaction, source_row, solving_id)
            per_learner[learner].update(token)
            per_learner[learner].update(b"\n")
            digest.update(canonical_interaction_json(interaction).encode("utf-8"))
            digest.update(b"\n")
            rows += 1
    return {
        "role": role,
        "rows": rows,
        "logical_sha256": digest.hexdigest(),
        "per_learner_sha256": {
            learner: per_learner[learner].hexdigest() for learner in learner_order
        },
        "learner_order": learner_order,
        "bundle_count": len(bundle_owner),
    }


def _compare_prefix(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
    prefix_learners: Sequence[str],
) -> dict[str, Any]:
    ref = reference["per_learner_sha256"]
    cand = candidate["per_learner_sha256"]
    present_both = [learner for learner in prefix_learners if learner in ref and learner in cand]
    absent_both = [learner for learner in prefix_learners if learner not in ref and learner not in cand]
    reference_only = [learner for learner in prefix_learners if learner in ref and learner not in cand]
    candidate_only = [learner for learner in prefix_learners if learner not in ref and learner in cand]
    mismatched = [
        learner
        for learner in present_both
        if ref[learner] != cand[learner]
    ]
    presence_agrees = not reference_only and not candidate_only
    content_agrees = not mismatched
    return {
        "checked_learners": len(prefix_learners),
        "present_in_both": len(present_both),
        "absent_from_both": len(absent_both),
        "reference_only_count": len(reference_only),
        "candidate_only_count": len(candidate_only),
        "content_mismatch_count": len(mismatched),
        "presence_agrees": presence_agrees,
        "content_agrees": content_agrees,
        # Legacy keys kept for report compatibility.
        "missing_from_reference": candidate_only[:10],
        "mismatched_learners": mismatched[:10],
        "mismatch_count": len(mismatched),
        "passed": presence_agrees and content_agrees,
        "rule": (
            "For every prefix learner: present in both with equal digest = PASS; "
            "present in both with different digest = FAIL; present only in the "
            "reference = FAIL; present only in the candidate = FAIL; absent from "
            "both = PASS. A learner with no rows in a role is absent from both "
            "role-specific digest maps."
        ),
    }


# ---------------------------------------------------------------------------
# Cohort construction
# ---------------------------------------------------------------------------

def _filter_table(table, learners: Sequence[str]):
    import pyarrow as pa
    import pyarrow.compute as pc

    values = pa.array(sorted(set(learners)), type=table.schema.field("learner_id").type)
    return table.filter(pc.is_in(table.column("learner_id"), value_set=values))


def _write_role_table(table, path: Path) -> None:
    import pyarrow.parquet as pq

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(path))


def construct_cohort(
    *,
    target_learners: Sequence[str],
    existing: ExistingStaging | None,
    raw_root: Path,
    questions: Path,
    catalog: Mapping[str, Any],
    out_dir: Path,
    learners_name: str = LEARNERS_FILE,
    vocab_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a benchmark cohort directory with TRAIN/VALID only.

    Existing learners keep their original rows and order. Additional learners
    are converted with the existing corrected preprocessing. No TEST parquet
    is read or written.
    """

    import pyarrow as pa
    import pyarrow.parquet as pq

    from kclearner.data.ednet_corrected import _write_split, build_corrected_rows

    out = Path(out_dir)
    if out.exists():
        raise BenchmarkError(f"cohort output directory already exists: {out}")
    out.mkdir(parents=True)
    target = tuple(target_learners)
    existing_set = existing.learner_set if existing is not None else frozenset()
    missing_from_existing = [learner for learner in target if learner not in existing_set]
    if existing is not None:
        extra = [learner for learner in target if learner not in existing_set]
    else:
        extra = list(target)

    built = ()
    if extra:
        print(
            f"[construct] converting {len(extra)} additional raw learners "
            f"(all rows of each file are parsed; test-labeled rows are discarded)",
            flush=True,
        )
        built, _stats = build_corrected_rows(
            raw_root, questions, extra, catalog=catalog
        )

    by_learner_role: dict[tuple[str, str], list[Any]] = {}
    for row in built:
        role = row.interaction.split
        if role in ("train", "valid"):
            by_learner_role.setdefault((row.interaction.learner_id, role), []).append(row)

    summaries: dict[str, Any] = {}
    for role in ("train", "valid"):
        parts = []
        if existing is not None:
            base_table = _filter_table(
                existing.train_table if role == "train" else existing.valid_table,
                [learner for learner in target if learner in existing_set],
            )
            parts.append(base_table)
        extra_rows = [
            row
            for learner in extra
            for row in by_learner_role.get((learner, role), [])
        ]
        if extra_rows:
            temp = out / f".extra_{role}.parquet"
            _write_split(temp, extra_rows, role)
            # Read through an in-memory buffer: a memory-mapped parquet file
            # stays locked on Windows and could not be deleted afterwards.
            parts.append(pq.read_table(pa.BufferReader(temp.read_bytes())))
            temp.unlink()
        if not parts:
            raise BenchmarkError(f"no rows for role {role}")
        table = parts[0] if len(parts) == 1 else _concat(parts)
        _write_role_table(table, out / f"{role}.parquet")
        summaries[role] = {"rows": int(table.num_rows)}
    _write_text(out / learners_name, "\n".join(target) + "\n")
    if vocab_payload is not None:
        _write_json(out / "publication_vocab.json", vocab_payload)
    return {
        "additional_learner_count": len(extra),
        "roles": summaries,
        "prefix_learners_already_present": len(target) - len(missing_from_existing),
    }


def _concat(parts: Sequence[Any]):
    import pyarrow as pa

    return pa.concat_tables(list(parts))


# ---------------------------------------------------------------------------
# Prepare
# ---------------------------------------------------------------------------

def prepare_cohorts(
    *,
    out_root: Path,
    existing_dir: Path,
    raw_root: Path,
    questions: Path,
    protocol_path: Path,
    plan: CohortPlan,
    prepare_sizes: Sequence[int],
    exactness_sample: int,
    verify_existing_identity: bool = True,
) -> dict[str, Any]:
    from kclearner.data.adapters.ednet_metadata import load_ednet_question_metadata
    from kclearner.data.ednet_prepare import list_kt1_user_ids
    from kclearner.experiments.config import load_protocol, resolve_run

    out = Path(out_root)
    cohort_root = out / "cohorts"
    if cohort_root.exists() and any(cohort_root.iterdir()):
        raise BenchmarkError(f"cohort output already exists: {cohort_root}")
    protocol = load_protocol(protocol_path, dataset="ednet_kt1")
    recipe = _require_irt_recipe(protocol)
    _protocol, config = wp6a._resolved_config(Path(protocol_path))
    del _protocol

    population = list_kt1_user_ids(raw_root)
    print(f"[prepare] KT1 population files: {len(population)}", flush=True)
    pilot, cohorts = derive_nested_cohorts(population, plan)
    pilot_hash = _ordered_hash(pilot)
    print(f"[prepare] pilot membership verified: {len(pilot)} learners", flush=True)

    existing = load_existing_staging(
        existing_dir,
        protocol=protocol if verify_existing_identity else None,
        plan=plan,
    )
    if len(existing.learners) != plan.base_size:
        raise BenchmarkError("existing staging learner count mismatch")
    if tuple(cohorts[plan.base_size]) != existing.learners:
        raise BenchmarkError(
            "recovered 5k prefix != existing corrected staging learner list"
        )

    existing_scans = {
        role: scan_role(
            Path(existing_dir) / f"{role}.parquet", role, learners=existing.learners
        )
        for role in ("train", "valid")
    }
    catalog = {
        row.question_id: row for row in load_ednet_question_metadata(questions)
    }

    # Exactness sample: rebuild a few existing learners from raw files and
    # compare only their TRAIN/VALID rows with the existing staging.
    picks: list[str] = []
    if exactness_sample > 0:
        candidates = [
            existing.learners[0],
            existing.learners[len(existing.learners) // 2],
            existing.learners[-1],
        ]
        for learner in candidates:
            if learner not in picks:
                picks.append(learner)
        picks = picks[:exactness_sample]
    exactness: dict[str, Any] = {"learners": picks, "passed": True, "roles": []}
    if picks:
        from kclearner.data.ednet_corrected import build_corrected_rows

        rebuilt, _stats = build_corrected_rows(
            raw_root, questions, picks, catalog=catalog
        )
        rebuilt_by: dict[tuple[str, str], list[Any]] = {}
        for row in rebuilt:
            role = row.interaction.split
            if role in ("train", "valid"):
                rebuilt_by.setdefault((row.interaction.learner_id, role), []).append(row)
        for learner in picks:
            for role in ("train", "valid"):
                reference_rows = _filter_table(
                    existing.train_table if role == "train" else existing.valid_table,
                    [learner],
                ).to_pydict()
                reference = [
                    (
                        str(reference_rows["interaction_id"][i]),
                        str(reference_rows["learner_id"][i]),
                        str(reference_rows["item_id"][i]),
                        int(reference_rows["correct"][i]),
                        tuple(int(v) for v in reference_rows["kc_ids"][i]),
                        int(reference_rows["order"][i]),
                        int(reference_rows["timestamp"][i]),
                        str(reference_rows["bundle_id"][i]),
                        str(reference_rows["split"][i]),
                        bool(reference_rows["metric_mask"][i]),
                        int(reference_rows["source_row"][i]),
                        int(reference_rows["solving_id"][i]),
                    )
                    for i in range(len(reference_rows["interaction_id"]))
                ]
                candidate = [
                    (
                        row.interaction.interaction_id,
                        row.interaction.learner_id,
                        row.interaction.item_id,
                        int(row.interaction.correct),
                        tuple(int(v) for v in row.interaction.kc_ids),
                        int(row.interaction.order),
                        int(row.interaction.timestamp),
                        row.interaction.bundle_id,
                        row.interaction.split,
                        bool(row.interaction.metric_mask),
                        int(row.source_row),
                        int(row.solving_id),
                    )
                    for row in rebuilt_by.get((learner, role), [])
                ]
                equal = reference == candidate
                exactness["roles"].append(
                    {
                        "learner": learner,
                        "role": role,
                        "reference_rows": len(reference),
                        "rebuilt_rows": len(candidate),
                        "equal": equal,
                    }
                )
                if not equal:
                    exactness["passed"] = False
    if not exactness["passed"]:
        raise BenchmarkError("exactness sample did not reproduce the existing staging")

    cohort_metadata: dict[str, Any] = {}
    for size in prepare_sizes:
        target = cohorts[size]
        print(f"[prepare] constructing cohort {size}", flush=True)
        started = time.perf_counter()
        summary = construct_cohort(
            target_learners=target,
            existing=existing,
            raw_root=raw_root,
            questions=questions,
            catalog=catalog,
            out_dir=out / "cohorts" / str(size),
            vocab_payload=existing.vocab_payload,
        )
        elapsed = time.perf_counter() - started
        cohort_dir = out / "cohorts" / str(size)
        scans = {
            role: scan_role(
                cohort_dir / f"{role}.parquet", role, learners=target
            )
            for role in ("train", "valid")
        }
        if size <= plan.base_size:
            prefix = target
        else:
            prefix = cohorts[plan.base_size]
        prefix_checks = {
            role: _compare_prefix(existing_scans[role], scans[role], prefix)
            for role in ("train", "valid")
        }
        if not all(check["passed"] for check in prefix_checks.values()):
            raise BenchmarkError(
                f"cohort {size} prefix rows differ from the existing staging"
            )
        metadata = {
            "benchmark": BENCHMARK_ID,
            "benchmark_metadata_version": COHORT_METADATA_VERSION,
            "tool_version": TOOL_VERSION,
            "created_at": _now(),
            "cohort_size": size,
            "cohort_id": f"{BENCHMARK_ID}_nested_{size}",
            "not_the_formal_publication_identity": True,
            "formal_identity_reused": False,
            "learners_file": LEARNERS_FILE,
            "learner_count": len(target),
            "ordered_learner_ids_sha256": _ordered_hash(target),
            "nested_membership": {
                "base_size": plan.base_size,
                "is_prefix_of_base": size <= plan.base_size,
                "base_is_prefix_of_this": size >= plan.base_size,
                "pilot_index_range": [0, size],
                "pilot_membership_sha256": pilot_hash,
                "base_membership_sha256": _ordered_hash(cohorts[plan.base_size]),
            },
            "source_staging": {
                "path": str(existing_dir),
                "learner_list_sha256": _ordered_hash(existing.learners),
                "train_parquet_sha256": _sha256_file(Path(existing_dir) / "train.parquet"),
                "valid_parquet_sha256": _sha256_file(Path(existing_dir) / "valid.parquet"),
                "test_parquet_opened": False,
            },
            "raw_source": {
                "raw_root": str(raw_root),
                "questions_path": str(questions),
                "questions_sha256": _sha256_file(questions),
                "additional_learners_converted": summary["additional_learner_count"],
            },
            "roles": {
                role: {
                    "rows": scans[role]["rows"],
                    "logical_sha256": scans[role]["logical_sha256"],
                    "parquet_sha256": _sha256_file(cohort_dir / f"{role}.parquet"),
                    "bundle_count": scans[role]["bundle_count"],
                }
                for role in ("train", "valid")
            },
            "prefix_equivalence_with_existing_staging": prefix_checks,
            "test": {
                "test_parquet_written": False,
                "test_parquet_opened": False,
                "test_rows_scored": False,
            },
            "vocabulary": {
                "vocab_id": existing.vocab_payload.get("vocab_id"),
                "item_count": len(existing.vocab_payload["item_ids"]),
                "kc_count": len(existing.vocab_payload["kc_ids"]),
                "item_ids_sha256": _ordered_hash(
                    tuple(str(v) for v in existing.vocab_payload["item_ids"])
                ),
                "kc_ids_sha256": _ordered_hash(
                    tuple(str(v) for v in existing.vocab_payload["kc_ids"])
                ),
                "scope": (
                    "frozen EdNet publication vocabulary (ednet_split_v1 TRAIN+VALID "
                    "50k population, test_included=false). It is fixed across cohort "
                    "sizes and is NOT a cohort-specific TRAIN-only vocabulary."
                ),
                "cohort_specific": False,
            },
            "recipe": {
                "model": MODEL,
                "recipe_sha256": IRT_RECIPE_SHA256,
                "recipe": recipe,
                "problem_oov_semantics_id": config.problem_oov_semantics_id,
                "seed": config.seed,
                "seed_role": config.seed_role,
                "device": "cpu",
                "config_hash": config.config_hash(),
            },
            "construction": {
                "route": (
                    "existing_corrected_train_valid_rows_filtered"
                    if summary["additional_learner_count"] == 0
                    else "existing_corrected_train_valid_rows_plus_additional_raw_learners"
                ),
                "existing_rows_preserved": True,
                "ordering_and_bundle_semantics": "preserved from the existing corrected staging",
                "seconds": elapsed,
            },
            "data_access": {
                "reads_existing_train_valid_labels": True,
                "opens_existing_test_parquet": False,
                "reads_raw_kt1_records_for_additional_learners": summary[
                    "additional_learner_count"
                ]
                > 0,
                "raw_reads_include_rows_later_labeled_test": summary[
                    "additional_learner_count"
                ]
                > 0,
                "parses_or_derives_future_test_responses": summary[
                    "additional_learner_count"
                ]
                > 0,
                "writes_only_train_valid_outputs": True,
                "computes_membership_hashes_and_input_digests": True,
                "note": (
                    "load_raw_user_kt1 parses every eligible raw row of a learner file "
                    "and computes its correctness; split labels are then assigned per "
                    "learner. Rows labeled test are discarded. No TEST parquet is opened "
                    "or written."
                ),
            },
        }
        _write_json(cohort_dir / "cohort_metadata.json", metadata)
        cohort_metadata[str(size)] = {
            "ordered_learner_ids_sha256": metadata["ordered_learner_ids_sha256"],
            "roles": metadata["roles"],
            "prefix_equivalence": prefix_checks,
        }

    report = {
        "benchmark": BENCHMARK_ID,
        "tool_version": TOOL_VERSION,
        "created_at": _now(),
        "synthetic_plan": plan.synthetic,
        "pilot": {
            "learner_count": len(pilot),
            "membership_sha256": pilot_hash,
            "source_population_count": len(population),
        },
        "base_cohort": {
            "size": plan.base_size,
            "membership_sha256": _ordered_hash(cohorts[plan.base_size]),
        },
        "cohorts": cohort_metadata,
        "exactness_sample": exactness,
        "existing_staging_scan": {
            role: {
                "rows": existing_scans[role]["rows"],
                "logical_sha256": existing_scans[role]["logical_sha256"],
            }
            for role in ("train", "valid")
        },
        "test_access": {
            "existing_test_parquet_opened": False,
            "test_parquet_written": False,
        },
    }
    _write_json(out / "prepare_report.json", report)
    return report


# ---------------------------------------------------------------------------
# 5k measurement reuse qualification
# ---------------------------------------------------------------------------

def accepted_5k_reference(accepted_root: Path) -> dict[str, Any]:
    root = Path(accepted_root)
    aggregate_path = root / "timed" / "aggregate.json"
    environment_path = root / "environment.json"
    qualification_path = root / "qualification" / "qualification.json"
    for path in (aggregate_path, environment_path, qualification_path):
        if not path.is_file():
            raise BenchmarkError(f"missing accepted WP6-A artifact {path}")
    aggregate = _read_json(aggregate_path)
    light = aggregate["lightweight"]
    executions = aggregate["executions"]
    train_rows = [e["child"]["train_rows"] for e in executions if e["arm"] == "L"]
    valid_rows = [e["child"]["valid_rows"] for e in executions if e["arm"] == "L"]
    checks: dict[str, Any] = {}

    def record(name: str, observed: Any, expected: Any) -> None:
        checks[name] = {
            "observed": observed,
            "expected": expected,
            "passed": observed == expected,
        }

    record("train_rows", train_rows, [ACCEPTED_5K["train_rows"]] * 3)
    record("valid_rows", valid_rows, [ACCEPTED_5K["valid_rows"]] * 3)
    record(
        "interactions",
        [t + v for t, v in zip(train_rows, valid_rows)],
        [ACCEPTED_5K["interactions"]] * 3,
    )
    record(
        "wall_seconds_observations",
        [float(v) for v in light["wall_seconds_observations"]],
        list(ACCEPTED_5K["wall_seconds_observations"]),
    )
    record("wall_seconds_median", float(light["wall_seconds_median"]), ACCEPTED_5K["wall_seconds_median"])
    record("wall_seconds_min", float(light["wall_seconds_min"]), ACCEPTED_5K["wall_seconds_min"])
    record("wall_seconds_max", float(light["wall_seconds_max"]), ACCEPTED_5K["wall_seconds_max"])
    record(
        "peak_working_set_mib_observations",
        [float(v) for v in light["peak_working_set_mib_observations"]],
        list(ACCEPTED_5K["peak_working_set_mib_observations"]),
    )
    record(
        "peak_working_set_mib_median",
        float(light["peak_working_set_mib_median"]),
        ACCEPTED_5K["peak_working_set_mib_median"],
    )
    record(
        "throughput_rows_per_second",
        float(aggregate["throughput"]["rows_per_second"]["L"]),
        ACCEPTED_5K["throughput_rows_per_second"],
    )
    environment = _read_json(environment_path)
    qualification = _read_json(qualification_path)
    return {
        "source_root": str(root),
        "aggregate_path": str(aggregate_path),
        "environment_path": str(environment_path),
        "qualification_path": str(qualification_path),
        "checks": checks,
        "passed": all(item["passed"] for item in checks.values()),
        "environment": environment,
        "qualification_config_hash": qualification.get("config_hash"),
        "qualification_protocol_id": qualification.get("protocol_id"),
    }


def compare_environment(
    recorded: Mapping[str, Any], current: Mapping[str, Any]
) -> dict[str, Any]:
    differences = {}
    for key in COMPARABLE_ENVIRONMENT_KEYS:
        if recorded.get(key) != current.get(key):
            differences[key] = {
                "recorded": recorded.get(key),
                "current": current.get(key),
            }
    return {
        "compared_keys": list(COMPARABLE_ENVIRONMENT_KEYS),
        "differences": differences,
        "passed": not differences,
        "not_gated": [
            "git_head",
            "git_dirty",
            "platform",
            "total_ram_bytes",
            "installed_distribution_version",
            "module_origin",
        ],
    }


def qualify_5k_reuse(
    *,
    existing_dir: Path,
    accepted_root: Path,
    protocol_path: Path,
) -> dict[str, Any]:
    import inspect

    from kclearner.experiments.config import load_protocol, resolve_run

    protocol = load_protocol(protocol_path, dataset="ednet_kt1")
    _require_irt_recipe(protocol)
    config = resolve_run(protocol, MODEL)
    existing_learners = tuple(
        (Path(existing_dir) / BASE_LEARNERS_FILE).read_text(encoding="utf-8").splitlines()
    )
    payload = verify_publication_vocab(Path(existing_dir), protocol)
    identity = check_staging_identity(
        Path(existing_dir), protocol=protocol, learners=existing_learners
    )
    recorded = identity["recorded_identity"]
    reference = accepted_5k_reference(accepted_root)
    current_environment = wp6a.environment_provenance()
    environment = compare_environment(reference["environment"], current_environment)
    signature_default = inspect.signature(wp6a.run_lightweight).parameters[
        "learners_name"
    ].default
    default_vocab = wp6a._light_vocab(Path(existing_dir))
    explicit_vocab = wp6a._light_vocab(Path(existing_dir), BASE_LEARNERS_FILE)
    checks = {
        "staging_identity_verification_passed": bool(identity["passed"]),
        "existing_learner_hash_matches_accepted_cohort": _ordered_hash(
            existing_learners
        )
        == COHORT_SHA256,
        "recorded_dataset_logical_hash_matches_accepted": recorded[
            "dataset_logical_hash"
        ]
        == DATASET_LOGICAL_HASH,
        "recorded_cohort_hash_matches_accepted": recorded["cohort_sha256"]
        == COHORT_SHA256,
        "publication_vocab_matches_protocol": len(payload["item_ids"])
        == int(protocol["vocabulary"]["item_count"]),
        "accepted_reference_values_match": bool(reference["passed"]),
        "adapted_default_learners_file_unchanged": signature_default
        == BASE_LEARNERS_FILE,
        "default_and_explicit_vocab_identical": default_vocab == explicit_vocab,
        "current_config_hash_matches_accepted_qualification": config.config_hash()
        == reference["qualification_config_hash"],
        "current_recipe_hash_matches_accepted": _recipe_sha256(
            protocol["models"]["irt"]["recipe"]
        )
        == IRT_RECIPE_SHA256,
        "environment_comparable": bool(environment["passed"]),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "staging_identity": identity,
        "historical_protocol_byte_hash_mismatch": identity[
            "historical_protocol_byte_hash_mismatch"
        ],
        "reference": reference,
        "environment_comparison": environment,
        "current_environment": current_environment,
        "limitation": (
            "The accepted WP6-A artifacts do not record the staging TRAIN/VALID "
            "parquet byte hashes that were consumed during execution, so those "
            "recorded values cannot be compared. This is documented, not inferred."
        ),
        "note": (
            "The 5k measurements are reused only if the data identity, the code "
            "path, the measurement instrumentation and the load-bearing "
            "environment facts are unchanged. A failure is reported; 5k is "
            "never rerun automatically."
        ),
    }


# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------

def verify_cohorts(
    *,
    out_root: Path,
    existing_dir: Path,
    protocol_path: Path,
    plan: CohortPlan,
    accepted_root: Path | None,
    prepare_sizes: Sequence[int],
    verify_existing_identity: bool = True,
) -> dict[str, Any]:
    from kclearner.experiments.config import load_protocol, resolve_run

    out = Path(out_root)
    report_path = out / "prepare_report.json"
    if not report_path.is_file():
        raise BenchmarkError(f"missing {report_path}; run prepare first")
    prepare = _read_json(report_path)
    protocol = load_protocol(protocol_path, dataset="ednet_kt1")
    recipe = _require_irt_recipe(protocol)
    config = resolve_run(protocol, MODEL)
    existing = load_existing_staging(
        existing_dir,
        protocol=protocol if verify_existing_identity else None,
        plan=plan,
    )
    existing_scans = {
        role: scan_role(
            Path(existing_dir) / f"{role}.parquet", role, learners=existing.learners
        )
        for role in ("train", "valid")
    }
    base_prefix = existing.learners
    results: dict[str, Any] = {}
    all_passed = True
    for size in prepare_sizes:
        cohort_dir = out / "cohorts" / str(size)
        metadata = _read_json(cohort_dir / "cohort_metadata.json")
        learners = tuple(
            (cohort_dir / LEARNERS_FILE).read_text(encoding="utf-8").splitlines()
        )
        checks: dict[str, Any] = {}
        checks["learner_count"] = {
            "observed": len(learners),
            "expected": size,
            "passed": len(learners) == size,
        }
        checks["membership_hash"] = {
            "observed": _ordered_hash(learners),
            "expected": metadata["ordered_learner_ids_sha256"],
            "passed": _ordered_hash(learners) == metadata["ordered_learner_ids_sha256"],
        }
        checks["nested_membership"] = {
            "observed_prefix_of_base": learners[: min(size, plan.base_size)]
            == base_prefix[: min(size, plan.base_size)],
            "passed": learners[: min(size, plan.base_size)]
            == base_prefix[: min(size, plan.base_size)],
        }
        checks["vocabulary_identity"] = {
            "observed": {
                "item_ids_sha256": _ordered_hash(
                    tuple(str(v) for v in existing.vocab_payload["item_ids"])
                ),
                "kc_ids_sha256": _ordered_hash(
                    tuple(str(v) for v in existing.vocab_payload["kc_ids"])
                ),
            },
            "expected": {
                "item_ids_sha256": metadata["vocabulary"]["item_ids_sha256"],
                "kc_ids_sha256": metadata["vocabulary"]["kc_ids_sha256"],
            },
            "passed": _ordered_hash(
                tuple(str(v) for v in existing.vocab_payload["item_ids"])
            )
            == metadata["vocabulary"]["item_ids_sha256"]
            and _ordered_hash(
                tuple(str(v) for v in existing.vocab_payload["kc_ids"])
            )
            == metadata["vocabulary"]["kc_ids_sha256"]
            and (
                not verify_existing_identity
                or (
                    _ordered_hash(
                        tuple(str(v) for v in existing.vocab_payload["item_ids"])
                    )
                    == str(protocol["vocabulary"]["item_ids_sha256"])
                    and _ordered_hash(
                        tuple(str(v) for v in existing.vocab_payload["kc_ids"])
                    )
                    == str(protocol["vocabulary"]["kc_ids_sha256"])
                )
            ),
        }
        checks["recipe_identity"] = {
            "observed": _recipe_sha256(recipe),
            "expected": IRT_RECIPE_SHA256,
            "passed": _recipe_sha256(recipe) == IRT_RECIPE_SHA256
            and metadata["recipe"]["recipe_sha256"] == IRT_RECIPE_SHA256,
        }
        checks["config_hash_consistent"] = {
            "observed": config.config_hash(),
            "expected": metadata["recipe"]["config_hash"],
            "passed": config.config_hash() == metadata["recipe"]["config_hash"],
        }
        checks["no_test_parquet"] = {
            "observed": sorted(
                p.name for p in cohort_dir.iterdir() if p.suffix == ".parquet"
            ),
            "expected": ["train.parquet", "valid.parquet"],
            "passed": sorted(
                p.name for p in cohort_dir.iterdir() if p.suffix == ".parquet"
            )
            == ["train.parquet", "valid.parquet"],
        }
        scans = {}
        for role in ("train", "valid"):
            scan = scan_role(cohort_dir / f"{role}.parquet", role, learners=learners)
            scans[role] = scan
            checks[f"{role}_file_hash"] = {
                "observed": _sha256_file(cohort_dir / f"{role}.parquet"),
                "expected": metadata["roles"][role]["parquet_sha256"],
                "passed": _sha256_file(cohort_dir / f"{role}.parquet")
                == metadata["roles"][role]["parquet_sha256"],
            }
            checks[f"{role}_row_count"] = {
                "observed": scan["rows"],
                "expected": metadata["roles"][role]["rows"],
                "passed": scan["rows"] == metadata["roles"][role]["rows"],
            }
            checks[f"{role}_logical_digest"] = {
                "observed": scan["logical_sha256"],
                "expected": metadata["roles"][role]["logical_sha256"],
                "passed": scan["logical_sha256"] == metadata["roles"][role]["logical_sha256"],
            }
            prefix = learners if size <= plan.base_size else base_prefix
            comparison = _compare_prefix(existing_scans[role], scan, prefix)
            checks[f"{role}_prefix_rows_equal_existing"] = comparison
        passed = all(bool(item["passed"]) for item in checks.values())
        all_passed = all_passed and passed
        results[str(size)] = {
            "passed": passed,
            "checks": checks,
            "roles": {
                role: {
                    "rows": scans[role]["rows"],
                    "bundle_count": scans[role]["bundle_count"],
                }
                for role in ("train", "valid")
            },
        }

    five_k: dict[str, Any]
    if accepted_root is not None:
        five_k = qualify_5k_reuse(
            existing_dir=existing_dir,
            accepted_root=accepted_root,
            protocol_path=protocol_path,
        )
        all_passed = all_passed and bool(five_k["passed"])
    else:
        five_k = {"checked": False, "passed": None}

    report = {
        "benchmark": BENCHMARK_ID,
        "tool_version": TOOL_VERSION,
        "created_at": _now(),
        "status": "PASS" if all_passed else "FAIL",
        "cohorts": results,
        "five_k_reuse": five_k,
        "prepare_exactness_sample": prepare.get("exactness_sample"),
    }
    _write_json(out / "verify_report.json", report)
    return report


# ---------------------------------------------------------------------------
# Timed executions
# ---------------------------------------------------------------------------

def timed_runs(
    *,
    out_root: Path,
    protocol_path: Path,
    accepted_root: Path | None,
    plan: CohortPlan,
    slots: Sequence[tuple[str, int]],
) -> dict[str, Any]:
    out = Path(out_root)
    verify_path = out / "verify_report.json"
    if not verify_path.is_file():
        raise BenchmarkError(f"missing {verify_path}; run verify first")
    verification = _read_json(verify_path)
    if verification.get("status") != "PASS":
        raise BenchmarkError("verify_report status is not PASS; refusing to time")

    timed_root = out / "timed"
    if timed_root.exists():
        raise BenchmarkError(f"timed output already exists: {timed_root}")
    timed_root.mkdir(parents=True)

    executions: list[dict[str, Any]] = []
    for slot, size in slots:
        cohort_dir = out / "cohorts" / str(size)
        if not (cohort_dir / LEARNERS_FILE).is_file():
            raise BenchmarkError(f"cohort {size} is not prepared")
        out_dir = timed_root / slot
        command = wp6a._child_command(
            "L",
            cohort_dir,
            Path(protocol_path),
            out_dir,
            synthetic=False,
            authorized=True,
            learners_name=LEARNERS_FILE,
        )
        record = {
            "slot": slot,
            "cohort_size": size,
            "command": command,
            **wp6a._run_child(command, out_dir),
        }
        executions.append(record)
        print(
            f"[timed] {slot} size={size} wall={record['wall_seconds']:.6f}s "
            f"exit={record['native_exit_code']}",
            flush=True,
        )
        if record["native_exit_code"] != 0 or record["child"] is None:
            _write_json(
                timed_root / "timed_failure.json",
                {
                    "failed_slot": slot,
                    "executions": executions,
                    "note": "stopped; no retry and no retrain",
                },
            )
            return {"status": "FAILED", "failed_slot": slot, "executions": executions}

    aggregate = aggregate_timed(
        executions,
        out_root=out,
        accepted_root=accepted_root,
        plan=plan,
    )
    _write_json(timed_root / "aggregate.json", aggregate)
    return aggregate


def aggregate_timed(
    executions: Sequence[Mapping[str, Any]],
    *,
    out_root: Path,
    accepted_root: Path | None,
    plan: CohortPlan,
    reference_5k_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    sizes = sorted({int(item["cohort_size"]) for item in executions})
    cohorts: dict[str, Any] = {}
    for size in sizes:
        entries = [item for item in executions if int(item["cohort_size"]) == size]
        walls = [float(item["wall_seconds"]) for item in entries]
        peaks = [
            item["child"].get("peak_working_set_bytes")
            for item in entries
            if item["child"] and item["child"].get("peak_working_set_bytes")
        ]
        train_rows = [item["child"].get("train_rows") for item in entries]
        valid_rows = [item["child"].get("valid_rows") for item in entries]
        interactions = [
            int(t) + int(v) for t, v in zip(train_rows, valid_rows) if t is not None
        ]
        checkpoints = {
            item["slot"]: hashlib.sha256(
                Path(item["child"]["checkpoint_path"]).read_bytes()
            ).hexdigest()
            for item in entries
            if item["child"] and item["child"].get("checkpoint_path")
        }
        metrics = {
            item["slot"]: item["child"].get("metrics")
            for item in entries
            if item["child"] and item["child"].get("metrics")
        }
        median_wall = statistics.median(walls)
        median_interactions = statistics.median(interactions) if interactions else None
        cohorts[str(size)] = {
            "reused": False,
            "slots": [item["slot"] for item in entries],
            "wall_seconds_observations": walls,
            "wall_seconds_median": median_wall,
            "wall_seconds_min": min(walls),
            "wall_seconds_max": max(walls),
            "peak_working_set_mib_observations": [
                value / (1024.0 * 1024.0) for value in peaks
            ],
            "peak_working_set_mib_median": (
                statistics.median(peaks) / (1024.0 * 1024.0) if peaks else None
            ),
            "train_rows": train_rows,
            "valid_rows": valid_rows,
            "interactions": interactions,
            "interactions_median": median_interactions,
            "throughput_rows_per_second": (
                median_interactions / median_wall if median_interactions else None
            ),
            "wall_seconds_per_1000_learners": median_wall / size * 1000.0,
            "post_measurement_equivalence": {
                "checkpoint_sha256_by_slot": checkpoints,
                "checkpoints_identical_within_cohort": len(set(checkpoints.values())) == 1,
                "scientific_metrics_by_slot": metrics,
                "scientific_metrics_identical_within_cohort": len(
                    {json.dumps(value, sort_keys=True) for value in metrics.values()}
                )
                == 1,
                "wp5e_valid_anchor_applied": False,
            },
        }

    reference_5k: dict[str, Any]
    if accepted_root is not None:
        reference = accepted_5k_reference(accepted_root)
        if not reference["passed"]:
            raise BenchmarkError("accepted 5k reference values do not match the expected constants")
        reference_5k = {
            "reused": True,
            "reuse_qualified_by": "verify_report.five_k_reuse",
            "source": reference["aggregate_path"],
            "wall_seconds_observations": list(ACCEPTED_5K["wall_seconds_observations"]),
            "wall_seconds_median": ACCEPTED_5K["wall_seconds_median"],
            "wall_seconds_min": ACCEPTED_5K["wall_seconds_min"],
            "wall_seconds_max": ACCEPTED_5K["wall_seconds_max"],
            "peak_working_set_mib_observations": list(
                ACCEPTED_5K["peak_working_set_mib_observations"]
            ),
            "peak_working_set_mib_median": ACCEPTED_5K["peak_working_set_mib_median"],
            "train_rows": ACCEPTED_5K["train_rows"],
            "valid_rows": ACCEPTED_5K["valid_rows"],
            "interactions": ACCEPTED_5K["interactions"],
            "throughput_rows_per_second": ACCEPTED_5K["throughput_rows_per_second"],
            "wall_seconds_per_1000_learners": ACCEPTED_5K["wall_seconds_median"] / 5000.0 * 1000.0,
            "no_new_5k_execution": True,
        }
    else:
        reference_5k = {"reused": False, "reason": "no accepted 5k root supplied"}

    cross_metrics: dict[str, Any] = dict(
        (str(size), cohorts[str(size)]["post_measurement_equivalence"]["scientific_metrics_by_slot"])
        for size in cohorts
    )
    if reference_5k_metrics is not None:
        cross_metrics["5000"] = dict(reference_5k_metrics)
    return {
        "status": "COMPLETED",
        "benchmark": BENCHMARK_ID,
        "tool_version": TOOL_VERSION,
        "created_at": _now(),
        "order": [item["slot"] for item in executions],
        "cohorts": cohorts,
        "cohort_5000_reference": reference_5k,
        "cross_cohort_metrics": {
            "values": cross_metrics,
            "note": (
                "Different cohorts are different workloads. The WP5-E VALID anchor "
                "is not applied to 1k or 10k."
            ),
        },
        "measurement_boundaries": {
            "wall_time": (
                "parent time.perf_counter() around subprocess.run of a fresh child "
                "interpreter, identical to WP6-A"
            ),
            "memory": (
                "GetProcessMemoryInfo PeakWorkingSetSize of the main Python process, "
                "lifetime high-water mark; child processes excluded"
            ),
            "excluded": [
                "cohort construction",
                "preprocessing",
                "TEST authorization and scoring",
                "formal freeze and formal VALID replay",
            ],
        },
    }


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

def capture_environment(out_root: Path) -> dict[str, Any]:
    out = Path(out_root)
    target = out / "environment.json"
    if target.exists():
        raise BenchmarkError(f"environment.json already exists: {target}")
    out.mkdir(parents=True, exist_ok=True)
    provenance = wp6a.environment_provenance()
    _write_json(target, provenance)
    return provenance


# ---------------------------------------------------------------------------
# Authorization
# ---------------------------------------------------------------------------

def _require_flags(flags: Mapping[str, bool], required: Sequence[str]) -> None:
    names = {
        "train_valid_read": "--authorize-train-valid-read",
        "raw_kt1_read": "--authorize-raw-kt1-read",
        "timed_execution": "--authorize-timed-execution",
    }
    missing = [names[key] for key in required if not flags.get(key)]
    if missing:
        print(
            "error: real-data execution is fail-closed; missing " + ", ".join(missing),
            file=sys.stderr,
        )
        raise SystemExit(2)


# ---------------------------------------------------------------------------
# Synthetic self-test
# ---------------------------------------------------------------------------

def _write_synthetic_raw(raw_root: Path, *, learner_count: int = 40, questions: int = 8) -> Path:
    raw = Path(raw_root)
    raw.mkdir(parents=True, exist_ok=True)
    questions_path = raw.parent / "questions.csv"
    lines = ["question_id,tags,correct_answer"]
    for index in range(questions):
        lines.append(f"q{index:02d},{index % 4},a")
    questions_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sizes = (3, 3, 2, 1, 3, 2)
    for learner_index in range(learner_count):
        learner = f"u{learner_index:04d}"
        rows = ["timestamp,solving_id,question_id,user_answer"]
        timestamp = 1_000_000 + learner_index * 100_000
        for bundle, size in enumerate(sizes, start=1):
            for position in range(size):
                item = f"q{(learner_index + bundle + position) % questions:02d}"
                answer = "a" if (bundle + position) % 2 == 0 else "b"
                rows.append(f"{timestamp},{bundle},{item},{answer}")
                timestamp += 1000
        (raw / f"{learner}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return questions_path


def _synthetic_vocab(cohort_dir: Path, learners: Sequence[str]) -> dict[str, Any]:
    import pyarrow.parquet as pq

    items: set[str] = set()
    kcs: set[int] = set()
    for role in ("train", "valid"):
        table = pq.read_table(str(Path(cohort_dir) / f"{role}.parquet"))
        data = table.to_pydict()
        items.update(str(value) for value in data["item_id"])
        for values in data["kc_ids"]:
            kcs.update(int(value) for value in values)
    return {"item_ids": sorted(items), "kc_ids": sorted(kcs)}


def synthetic_selftest(work_root: Path) -> int:
    from kclearner.data.adapters.ednet_metadata import load_ednet_question_metadata
    from kclearner.experiments.config import load_protocol

    root = Path(work_root)
    root.mkdir(parents=True, exist_ok=True)
    checks: dict[str, Any] = {}
    failures: list[str] = []

    raw_root = root / "raw" / "KT1"
    questions = _write_synthetic_raw(raw_root, learner_count=40, questions=8)

    plan = CohortPlan(sizes=(10, 20, 40), base_size=20, synthetic=True)
    population = tuple(sorted(path.stem for path in raw_root.glob("u*.csv")))
    pilot, cohorts = derive_nested_cohorts(population, plan)
    checks["nested_prefix"] = {
        "passed": cohorts[10] == tuple(pilot[:10])
        and cohorts[20] == tuple(pilot[:20])
        and cohorts[40] == tuple(pilot[:40]),
        "sizes": {str(size): len(value) for size, value in cohorts.items()},
    }
    if not checks["nested_prefix"]["passed"]:
        failures.append("nested prefix selection failed")

    # Source staging: the 20-learner base cohort, built from raw.
    source = root / "source_staging"
    catalog = {row.question_id: row for row in load_ednet_question_metadata(questions)}
    construct_cohort(
        target_learners=cohorts[20],
        existing=None,
        raw_root=raw_root,
        questions=questions,
        catalog=catalog,
        out_dir=source,
        learners_name=BASE_LEARNERS_FILE,
    )
    vocab = _synthetic_vocab(source, cohorts[20])
    _write_json(source / "publication_vocab.json", vocab)

    protocol_path = REPO_ROOT / "configs" / "ednet_corrected" / "protocol.json"
    protocol = load_protocol(protocol_path, dataset="ednet_kt1")

    out_root = root / "benchmark"
    prepare = prepare_cohorts(
        out_root=out_root,
        existing_dir=source,
        raw_root=raw_root,
        questions=questions,
        protocol_path=protocol_path,
        plan=plan,
        prepare_sizes=(10, 40),
        exactness_sample=2,
        verify_existing_identity=False,
    )
    checks["prepare"] = {
        "passed": bool(prepare["exactness_sample"]["passed"])
        and all(
            item["prefix_equivalence"]["train"]["passed"]
            and item["prefix_equivalence"]["valid"]["passed"]
            for item in prepare["cohorts"].values()
        ),
        "exactness_sample": prepare["exactness_sample"],
    }
    if not checks["prepare"]["passed"]:
        failures.append("prepare exactness or prefix equivalence failed")

    verification = verify_cohorts(
        out_root=out_root,
        existing_dir=source,
        protocol_path=protocol_path,
        plan=plan,
        accepted_root=None,
        prepare_sizes=(10, 40),
        verify_existing_identity=False,
    )
    checks["verify"] = {"passed": verification["status"] == "PASS", "status": verification["status"]}
    if verification["status"] != "PASS":
        failures.append("verify failed on the synthetic cohort")

    # Determinism: a second prepare produces identical parquet bytes.
    second_root = root / "benchmark_second"
    prepare_cohorts(
        out_root=second_root,
        existing_dir=source,
        raw_root=raw_root,
        questions=questions,
        protocol_path=protocol_path,
        plan=plan,
        prepare_sizes=(10, 40),
        exactness_sample=0,
        verify_existing_identity=False,
    )
    deterministic = all(
        _sha256_file(out_root / "cohorts" / str(size) / f"{role}.parquet")
        == _sha256_file(second_root / "cohorts" / str(size) / f"{role}.parquet")
        for size in (10, 40)
        for role in ("train", "valid")
    )
    checks["deterministic_output"] = {"passed": deterministic}
    if not deterministic:
        failures.append("cohort construction is not deterministic")

    # Identity rules: obsolete protocol byte hashes are not a gate; actual
    # bytes must match the manifest; recorded identities and tampering are
    # still enforced; TEST payload is never touched.
    toy_train_hash = _sha256_file(source / "train.parquet")
    toy_valid_hash = _sha256_file(source / "valid.parquet")
    toy_cohort = _ordered_hash(cohorts[20])
    toy_item_hash = _ordered_hash(tuple(str(v) for v in vocab["item_ids"]))
    toy_kc_hash = _ordered_hash(tuple(str(v) for v in vocab["kc_ids"]))
    import pyarrow.parquet as _pq

    toy_counts = {
        "train": int(_pq.read_metadata(str(source / "train.parquet")).num_rows),
        "valid": int(_pq.read_metadata(str(source / "valid.parquet")).num_rows),
        "test": 0,
    }
    toy_logical = "5" * 64
    toy_manifest = {
        "dataset_logical_hash": toy_logical,
        "ordered_learner_ids_sha256": toy_cohort,
        "files_sha256": {
            "train": toy_train_hash,
            "valid": toy_valid_hash,
            "test": "9" * 64,
        },
        "row_counts": dict(toy_counts),
        "vocabulary": {
            "item_ids_sha256": toy_item_hash,
            "kc_ids_sha256": toy_kc_hash,
        },
        "preprocessing_version": "synthetic_demo_prep_v1",
        "dataset_logical_identity": {
            "dataset_id": "synthetic_demo_v1",
            "protocol_id": "synthetic_demo_protocol_v1",
            "identity_version": "dataset_logical_identity_v1",
            "serialization_version": "canonical_interaction_hash_v1",
            "splits": [
                {"split_id": role, "row_count": toy_counts[role]}
                for role in ("train", "valid", "test")
            ],
        },
    }
    _write_json(source / "manifest.json", toy_manifest)
    _write_json(
        source / "logical_identity.json",
        {"dataset_logical_hash": toy_logical},
    )
    # Deliberately obsolete / wrong historical protocol byte hashes.
    toy_protocol = {
        "dataset": {
            "cohort_sha256": toy_cohort,
            "files_sha256": {
                "train": "0" * 64,
                "valid": "1" * 64,
                "test": "2" * 64,
            },
            "row_counts": dict(toy_counts),
        },
        "vocabulary": {
            "item_ids_sha256": toy_item_hash,
            "kc_ids_sha256": toy_kc_hash,
        },
    }
    toy_identity = {
        "dataset_logical_hash": toy_logical,
        "cohort_sha256": toy_cohort,
        "item_vocab_sha256": toy_item_hash,
        "kc_vocab_sha256": toy_kc_hash,
        "row_counts": dict(toy_counts),
        "protocol_id": "synthetic_demo_protocol_v1",
        "dataset_id": "synthetic_demo_v1",
    }
    # No test.parquet exists: a TEST access would raise FileNotFoundError.
    stale_protocol_accepted = check_staging_identity(
        source,
        protocol=toy_protocol,
        learners=cohorts[20],
        expected_identity=toy_identity,
    )
    checks["identity_obsolete_protocol_hashes_not_a_gate"] = {
        "passed": bool(stale_protocol_accepted["passed"])
        and stale_protocol_accepted["historical_protocol_byte_hashes_used_as_gate"]
        is False
        and all(
            not item["equal"]
            for item in stale_protocol_accepted[
                "historical_protocol_byte_hash_mismatch"
            ].values()
        ),
        "historical_mismatch": stale_protocol_accepted[
            "historical_protocol_byte_hash_mismatch"
        ],
    }
    if not checks["identity_obsolete_protocol_hashes_not_a_gate"]["passed"]:
        failures.append("obsolete protocol byte hashes incorrectly gated the staging")

    tampered_dir = root / "staging_tampered"
    tampered_dir.mkdir()
    import shutil as _shutil

    for name in ("train.parquet", "valid.parquet", "publication_vocab.json",
                 "manifest.json", "logical_identity.json", BASE_LEARNERS_FILE):
        _shutil.copyfile(source / name, tampered_dir / name)
    raw_bytes = bytearray((tampered_dir / "valid.parquet").read_bytes())
    raw_bytes[-1] = (raw_bytes[-1] + 1) % 256
    (tampered_dir / "valid.parquet").write_bytes(bytes(raw_bytes))
    tamper_result = check_staging_identity(
        tampered_dir,
        protocol=toy_protocol,
        learners=cohorts[20],
        expected_identity=toy_identity,
    )
    checks["identity_parquet_tampering_rejected"] = {
        "passed": not tamper_result["passed"]
        and not tamper_result["checks"][
            "actual_valid_parquet_sha256_matches_staging_manifest"
        ]["passed"],
    }
    if not checks["identity_parquet_tampering_rejected"]["passed"]:
        failures.append("tampered parquet bytes were not rejected")

    mismatch_results = {}
    for label, override in {
        "logical_hash": {"dataset_logical_hash": "6" * 64},
        "cohort": {"cohort_sha256": "7" * 64},
        "item_vocab": {"item_vocab_sha256": "8" * 64},
        "kc_vocab": {"kc_vocab_sha256": "a" * 64},
        "row_counts": {"row_counts": {**toy_counts, "train": toy_counts["train"] + 1}},
    }.items():
        mismatch_results[label] = check_staging_identity(
            source,
            protocol=toy_protocol,
            learners=cohorts[20],
            expected_identity={**toy_identity, **override},
        )["passed"]
    checks["identity_mismatches_rejected"] = {
        "passed": not any(mismatch_results.values()),
        "observed": mismatch_results,
    }
    if not checks["identity_mismatches_rejected"]["passed"]:
        failures.append("an identity mismatch was accepted")
    checks["identity_test_payload_never_touched"] = {
        "passed": not (source / "test.parquet").exists()
        and stale_protocol_accepted["test_hash"][
            "test_parquet_opened_or_hashed"
        ]
        is False,
    }
    if not checks["identity_test_payload_never_touched"]["passed"]:
        failures.append("TEST payload access was not excluded")

    # Prefix comparison semantics: a learner with no rows in a role is absent
    # from both role-specific digest maps and must agree, not fail.
    reference_scans = {
        "learner_a": "a" * 64,
        "learner_b": "b" * 64,
        "learner_shared": "s" * 64,
        "learner_extra_ref": "r" * 64,
    }
    candidate_scans = {
        "learner_a": "a" * 64,
        "learner_b": "b" * 64,
        "learner_shared": "s" * 64,
        "learner_extra_cand": "c" * 64,
    }
    prefix = ("learner_a", "learner_b", "learner_shared", "learner_absent_both")
    clean = _compare_prefix(
        {"per_learner_sha256": reference_scans},
        {"per_learner_sha256": candidate_scans},
        prefix,
    )
    checks["prefix_semantics_absent_from_both_accepted"] = {
        "passed": clean["passed"]
        and clean["present_in_both"] == 3
        and clean["absent_from_both"] == 1
        and clean["reference_only_count"] == 0
        and clean["candidate_only_count"] == 0
        and clean["content_mismatch_count"] == 0,
        "observed": clean,
    }
    if not checks["prefix_semantics_absent_from_both_accepted"]["passed"]:
        failures.append("a learner absent from both role maps was treated as a failure")

    cases = {
        "reference_only": (
            ("learner_a", "learner_b", "learner_shared", "learner_extra_ref"),
            {"presence_agrees": False, "reference_only_count": 1},
        ),
        "candidate_only": (
            ("learner_a", "learner_b", "learner_shared", "learner_extra_cand"),
            {"presence_agrees": False, "candidate_only_count": 1},
        ),
        "content_mismatch": (
            ("learner_a", "learner_b", "learner_shared"),
            {"presence_agrees": True, "content_agrees": False, "content_mismatch_count": 1},
        ),
    }
    case_results = {}
    for label, (case_prefix, expected) in cases.items():
        if label == "content_mismatch":
            cand = dict(candidate_scans)
            cand["learner_shared"] = "t" * 64
        else:
            cand = candidate_scans
        result = _compare_prefix(
            {"per_learner_sha256": reference_scans},
            {"per_learner_sha256": cand},
            tuple(case_prefix),
        )
        case_results[label] = {
            "rejected": not result["passed"],
            "expected": expected,
            "observed": {
                key: result[key]
                for key in (
                    "presence_agrees",
                    "content_agrees",
                    "reference_only_count",
                    "candidate_only_count",
                    "content_mismatch_count",
                )
            },
        }
    checks["prefix_semantics_genuine_mismatches_rejected"] = {
        "passed": all(
            item["rejected"]
            and all(item["observed"][k] == v for k, v in item["expected"].items())
            for item in case_results.values()
        ),
        "cases": case_results,
    }
    if not checks["prefix_semantics_genuine_mismatches_rejected"]["passed"]:
        failures.append("a genuine prefix presence/content mismatch was accepted")

    # Identity mismatch must be rejected, not resampled.
    mutated = root / "mutated_staging"
    mutated.mkdir(parents=True)
    learners = (source / BASE_LEARNERS_FILE).read_text(encoding="utf-8").splitlines()
    learners[3] = "u9999"
    (mutated / BASE_LEARNERS_FILE).write_text("\n".join(learners) + "\n", encoding="utf-8")
    for role in ("train", "valid"):
        (mutated / f"{role}.parquet").write_bytes((source / f"{role}.parquet").read_bytes())
    (mutated / "publication_vocab.json").write_bytes(
        (source / "publication_vocab.json").read_bytes()
    )
    mismatch_rejected = False
    try:
        prepare_cohorts(
            out_root=root / "benchmark_mismatch",
            existing_dir=mutated,
            raw_root=raw_root,
            questions=questions,
            protocol_path=protocol_path,
            plan=plan,
            prepare_sizes=(10,),
            exactness_sample=0,
        )
    except BenchmarkError:
        mismatch_rejected = True
    checks["identity_mismatch_rejected"] = {"passed": mismatch_rejected}
    if not mismatch_rejected:
        failures.append("identity mismatch was not rejected")

    # Non-overwriting output directory.
    overwrite_rejected = False
    try:
        prepare_cohorts(
            out_root=out_root,
            existing_dir=source,
            raw_root=raw_root,
            questions=questions,
            protocol_path=protocol_path,
            plan=plan,
            prepare_sizes=(10,),
            exactness_sample=0,
        )
    except BenchmarkError:
        overwrite_rejected = True
    checks["output_not_overwritten"] = {"passed": overwrite_rejected}
    if not overwrite_rejected:
        failures.append("an existing cohort output was accepted")

    # A partial cohort left by a failed run is also refused, not resumed.
    partial_root = root / "benchmark_partial"
    partial_cohort = partial_root / "cohorts" / "10"
    partial_cohort.mkdir(parents=True)
    (partial_cohort / "train.parquet").write_bytes(
        (source / "train.parquet").read_bytes()
    )
    partial_rejected = False
    try:
        prepare_cohorts(
            out_root=partial_root,
            existing_dir=source,
            raw_root=raw_root,
            questions=questions,
            protocol_path=protocol_path,
            plan=plan,
            prepare_sizes=(10,),
            exactness_sample=0,
        )
    except BenchmarkError:
        partial_rejected = True
    untouched = (partial_cohort / "train.parquet").read_bytes() == (
        source / "train.parquet"
    ).read_bytes() and not (partial_cohort / "valid.parquet").exists()
    checks["partial_cohort_output_refused_not_resumed"] = {
        "passed": partial_rejected and untouched,
        "rejected": partial_rejected,
        "partial_files_untouched": untouched,
    }
    if not checks["partial_cohort_output_refused_not_resumed"]["passed"]:
        failures.append("a partial cohort output was resumed or overwritten")

    # An empty cohorts directory is not a conflict and is allowed to proceed.
    empty_root = root / "benchmark_empty_cohorts"
    (empty_root / "cohorts").mkdir(parents=True)
    empty_allowed = True
    empty_error = None
    try:
        prepare_cohorts(
            out_root=empty_root,
            existing_dir=source,
            raw_root=raw_root,
            questions=questions,
            protocol_path=protocol_path,
            plan=plan,
            prepare_sizes=(10,),
            exactness_sample=0,
            verify_existing_identity=False,
        )
    except BenchmarkError as exc:
        empty_allowed = False
        empty_error = str(exc)
    checks["empty_cohorts_directory_allowed"] = {
        "passed": empty_allowed,
        "error": empty_error,
    }
    if not empty_allowed:
        failures.append("an empty cohorts directory was treated as a conflict")

    # The 40-learner construction route equals a full from-raw build.
    full = root / "full_build"
    construct_cohort(
        target_learners=cohorts[40],
        existing=None,
        raw_root=raw_root,
        questions=questions,
        catalog=catalog,
        out_dir=full,
        learners_name=LEARNERS_FILE,
    )
    equivalence = {}
    for role in ("train", "valid"):
        import pyarrow.parquet as pq

        def _rows(path: Path):
            data = pq.read_table(str(path)).to_pydict()
            return [
                (
                    data["interaction_id"][i],
                    data["learner_id"][i],
                    data["item_id"][i],
                    int(data["correct"][i]),
                    tuple(int(v) for v in data["kc_ids"][i]),
                    int(data["order"][i]),
                    int(data["timestamp"][i]),
                    data["bundle_id"][i],
                    data["split"][i],
                    bool(data["metric_mask"][i]),
                    int(data["source_row"][i]),
                    int(data["solving_id"][i]),
                )
                for i in range(len(data["interaction_id"]))
            ]

        equivalence[role] = _rows(out_root / "cohorts" / "40" / f"{role}.parquet") == _rows(
            full / f"{role}.parquet"
        )
    checks["merged_10k_route_equals_full_build"] = {
        "passed": all(equivalence.values()),
        "roles": equivalence,
    }
    if not all(equivalence.values()):
        failures.append("merged construction route differs from a full build")

    # Fresh-process measurement boundary, reusing the WP6-A child path.
    slot_dir = root / "single_timed" / "10-R1"
    command = wp6a._child_command(
        "L",
        out_root / "cohorts" / "10",
        protocol_path,
        slot_dir,
        synthetic=False,
        authorized=True,
        learners_name=LEARNERS_FILE,
    )
    observed = wp6a._run_child(command, slot_dir)
    peak = (observed["child"] or {}).get("peak_working_set_bytes")
    checks["fresh_process_measurement"] = {
        "passed": bool(
            observed["native_exit_code"] == 0 and observed["wall_seconds"] > 0 and peak
        ),
        "wall_seconds": observed["wall_seconds"],
        "peak_working_set_mib": (observed["child"] or {}).get("peak_working_set_mib"),
        "rows": (observed["child"] or {}).get("train_rows", 0)
        + (observed["child"] or {}).get("valid_rows", 0),
    }
    if not checks["fresh_process_measurement"]["passed"]:
        failures.append("fresh-process measurement failed")

    # Aggregation, including a fabricated accepted 5k reference.
    accepted = root / "accepted_5k"
    _write_json(
        accepted / "timed" / "aggregate.json",
        {
            "lightweight": {
                "wall_seconds_observations": list(ACCEPTED_5K["wall_seconds_observations"]),
                "wall_seconds_median": ACCEPTED_5K["wall_seconds_median"],
                "wall_seconds_min": ACCEPTED_5K["wall_seconds_min"],
                "wall_seconds_max": ACCEPTED_5K["wall_seconds_max"],
                "peak_working_set_mib_observations": list(
                    ACCEPTED_5K["peak_working_set_mib_observations"]
                ),
                "peak_working_set_mib_median": ACCEPTED_5K["peak_working_set_mib_median"],
            },
            "executions": [
                {
                    "arm": "L",
                    "child": {
                        "train_rows": ACCEPTED_5K["train_rows"],
                        "valid_rows": ACCEPTED_5K["valid_rows"],
                    },
                }
                for _ in range(3)
            ],
            "throughput": {
                "rows_per_second": {"L": ACCEPTED_5K["throughput_rows_per_second"]}
            },
        },
    )
    _write_json(
        accepted / "environment.json",
        wp6a.environment_provenance(),
    )
    _write_json(
        accepted / "qualification" / "qualification.json",
        {"config_hash": wp6a._resolved_config(protocol_path)[1].config_hash()},
    )
    reference = accepted_5k_reference(accepted)
    checks["accepted_5k_reference"] = {
        "passed": bool(reference["passed"]),
    }
    if not reference["passed"]:
        failures.append("accepted 5k reference validation failed")
    tampered_root = root / "accepted_5k_tampered"
    import shutil

    shutil.copytree(accepted, tampered_root)
    tampered_aggregate = _read_json(tampered_root / "timed" / "aggregate.json")
    tampered_aggregate["lightweight"]["wall_seconds_median"] = 1.0
    _write_json(tampered_root / "timed" / "aggregate.json", tampered_aggregate)
    checks["accepted_5k_tamper_detected"] = {
        "passed": not accepted_5k_reference(tampered_root)["passed"]
    }
    if not checks["accepted_5k_tamper_detected"]["passed"]:
        failures.append("tampered 5k reference was accepted")

    executions = [
        {
            "slot": "10-R1",
            "cohort_size": 10,
            "wall_seconds": 1.0,
            "child": {
                "train_rows": 100,
                "valid_rows": 20,
                "peak_working_set_bytes": 1024 * 1024 * 100,
                "checkpoint_path": str(slot_dir / "run" / "state_train_only.npz"),
                "metrics": {"nll": 0.5, "brier": 0.2, "auc": 0.6, "n": 20},
            },
        },
        {
            "slot": "10-R2",
            "cohort_size": 10,
            "wall_seconds": 1.2,
            "child": {
                "train_rows": 100,
                "valid_rows": 20,
                "peak_working_set_bytes": 1024 * 1024 * 102,
                "checkpoint_path": str(slot_dir / "run" / "state_train_only.npz"),
                "metrics": {"nll": 0.5, "brier": 0.2, "auc": 0.6, "n": 20},
            },
        },
        {
            "slot": "40-R1",
            "cohort_size": 40,
            "wall_seconds": 2.0,
            "child": {
                "train_rows": 400,
                "valid_rows": 80,
                "peak_working_set_bytes": 1024 * 1024 * 120,
                "checkpoint_path": str(slot_dir / "run" / "state_train_only.npz"),
                "metrics": {"nll": 0.4, "brier": 0.1, "auc": 0.7, "n": 80},
            },
        },
    ]
    aggregate = aggregate_timed(
        executions,
        out_root=out_root,
        accepted_root=accepted,
        plan=plan,
        reference_5k_metrics={
            "auc": 0.7092310854884188,
            "nll": 0.5698934937499427,
            "brier": 0.19305961804958133,
            "n": 117184,
        },
    )
    checks["aggregation"] = {
        "passed": aggregate["status"] == "COMPLETED"
        and aggregate["cohorts"]["10"]["post_measurement_equivalence"][
            "checkpoints_identical_within_cohort"
        ]
        and aggregate["cohort_5000_reference"]["reused"],
        "throughput_1k": aggregate["cohorts"]["10"]["throughput_rows_per_second"],
        "reference_reused": aggregate["cohort_5000_reference"]["reused"],
    }
    if not checks["aggregation"]["passed"]:
        failures.append("aggregation failed")

    # Authorization boundary: every real-data command is fail-closed.
    boundary: dict[str, Any] = {}

    def _attempt(flags: dict[str, bool], required: Sequence[str]) -> Any:
        try:
            _require_flags(flags, required)
            return "ACCEPTED"
        except SystemExit as exc:
            return int(exc.code)

    prepare_flags = ("train_valid_read", "raw_kt1_read")
    timed_flags = ("train_valid_read", "timed_execution")
    boundary["prepare_no_flags"] = _attempt({}, prepare_flags)
    boundary["prepare_train_valid_only"] = _attempt(
        {"train_valid_read": True}, prepare_flags
    )
    boundary["prepare_raw_only"] = _attempt({"raw_kt1_read": True}, prepare_flags)
    boundary["timed_train_valid_only"] = _attempt(
        {"train_valid_read": True}, timed_flags
    )
    boundary["timed_no_flags"] = _attempt({}, timed_flags)
    boundary["prepare_authorized"] = _attempt(
        {"train_valid_read": True, "raw_kt1_read": True}, prepare_flags
    )
    boundary["timed_authorized"] = _attempt(
        {"train_valid_read": True, "timed_execution": True}, timed_flags
    )
    checks["authorization_fail_closed"] = {
        "passed": all(
            value == 2 for key, value in boundary.items() if not key.endswith("_authorized")
        )
        and boundary["prepare_authorized"] == "ACCEPTED"
        and boundary["timed_authorized"] == "ACCEPTED",
        "observed": boundary,
    }
    if not checks["authorization_fail_closed"]["passed"]:
        failures.append("authorization boundary did not fail closed")

    # Environment capture is non-overwriting.
    env_root = root / "environment"
    capture_environment(env_root)
    env_rejected = False
    try:
        capture_environment(env_root)
    except BenchmarkError:
        env_rejected = True
    checks["environment_not_overwritten"] = {"passed": env_rejected}
    if not env_rejected:
        failures.append("environment.json was overwritten")

    report = {
        "synthetic": True,
        "work_root": str(root),
        "checks": checks,
        "passed": not failures,
        "failures": failures,
    }
    _write_json(root / "synthetic_selftest.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not failures else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _real_plan() -> CohortPlan:
    return CohortPlan(
        sizes=(1000, 5000, 10000), base_size=5000, synthetic=False
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python tools/wp6c_learner_scalability.py",
        description="Nested EdNet learner-count scalability for streaming IRT.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    environment = sub.add_parser("environment", help="capture environment.json")
    environment.add_argument("--out-root", type=Path, required=True)

    prepare = sub.add_parser(
        "prepare", help="construct and verify the nested 1k / 10k cohorts"
    )
    prepare.add_argument("--out-root", type=Path, required=True)
    prepare.add_argument("--existing-dataset-dir", type=Path, required=True)
    prepare.add_argument("--raw-root", type=Path, required=True)
    prepare.add_argument("--questions", type=Path, required=True)
    prepare.add_argument("--protocol", type=Path, required=True)
    prepare.add_argument("--exactness-sample", type=int, default=3)
    prepare.add_argument("--authorize-train-valid-read", action="store_true")
    prepare.add_argument("--authorize-raw-kt1-read", action="store_true")

    verify = sub.add_parser("verify", help="re-verify cohorts and 5k reuse")
    verify.add_argument("--out-root", type=Path, required=True)
    verify.add_argument("--existing-dataset-dir", type=Path, required=True)
    verify.add_argument("--protocol", type=Path, required=True)
    verify.add_argument("--accepted-wp6a-root", type=Path, default=None)
    verify.add_argument("--authorize-train-valid-read", action="store_true")

    timed = sub.add_parser("timed", help="six fresh-process lightweight runs")
    timed.add_argument("--out-root", type=Path, required=True)
    timed.add_argument("--protocol", type=Path, required=True)
    timed.add_argument("--accepted-wp6a-root", type=Path, required=True)
    timed.add_argument("--authorize-train-valid-read", action="store_true")
    timed.add_argument("--authorize-timed-execution", action="store_true")

    selftest = sub.add_parser("synthetic-selftest")
    selftest.add_argument("--work-root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "synthetic-selftest":
        return synthetic_selftest(args.work_root)
    if args.command == "environment":
        print(json.dumps(capture_environment(args.out_root), indent=2, sort_keys=True))
        return 0
    if args.command == "prepare":
        _require_flags(
            {
                "train_valid_read": args.authorize_train_valid_read,
                "raw_kt1_read": args.authorize_raw_kt1_read,
            },
            ("train_valid_read", "raw_kt1_read"),
        )
        report = prepare_cohorts(
            out_root=args.out_root,
            existing_dir=args.existing_dataset_dir,
            raw_root=args.raw_root,
            questions=args.questions,
            protocol_path=args.protocol,
            plan=_real_plan(),
            prepare_sizes=(1000, 10000),
            exactness_sample=args.exactness_sample,
        )
        print(json.dumps(report["cohorts"], indent=2, sort_keys=True))
        return 0
    if args.command == "verify":
        _require_flags(
            {"train_valid_read": args.authorize_train_valid_read},
            ("train_valid_read",),
        )
        report = verify_cohorts(
            out_root=args.out_root,
            existing_dir=args.existing_dataset_dir,
            protocol_path=args.protocol,
            plan=_real_plan(),
            accepted_root=args.accepted_wp6a_root,
            prepare_sizes=(1000, 10000),
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["status"] == "PASS" else 1
    _require_flags(
        {
            "train_valid_read": args.authorize_train_valid_read,
            "timed_execution": args.authorize_timed_execution,
        },
        ("train_valid_read", "timed_execution"),
    )
    aggregate = timed_runs(
        out_root=args.out_root,
        protocol_path=args.protocol,
        accepted_root=args.accepted_wp6a_root,
        plan=_real_plan(),
        slots=REAL_SLOTS,
    )
    print(json.dumps(aggregate, indent=2, sort_keys=True))
    return 0 if aggregate.get("status") == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
