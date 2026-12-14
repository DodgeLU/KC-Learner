"""TRAIN/VALID problem-OOV diagnostic for the ASSISTments MAIN_V1 staging.

Purpose
-------
The OOV-01 controlled comparison (decision gate B-03) requires the exact
number of problem-OOV interactions in the populations that the two arms
would *train* on and would *select on* (TRAIN and VALID). This tool
establishes those numbers from the prepared TRAIN and VALID splits only,
with aggregate counts as its only output.

Access boundary
---------------
The tool reads exactly four files:

* ``vocabulary.json`` — the frozen TRAIN+VALID ordered vocabulary;
* ``train.parquet``   — the TRAIN split rows;
* ``valid.parquet``   — the VALID split rows;
* ``manifest.json``   — the staging provenance (identity only).

It never opens ``test.parquet``. It never loads an all-role dataset, never
materializes a logical fingerprint, never recomputes a logical hash, never
hashes the archive, and never calls the staging verifier with
``read_test=True``. The nominal TEST rows are therefore not read in any
form, and no TEST-derived value is computed.

What it counts
--------------
A row is a *problem-OOV* row when its ``item_id`` is outside the
TRAIN+VALID item vocabulary. That is the authoritative mapping rule of
``kclearner.data.adapters.assistments2017``; the tool re-derives it from
the item list rather than from the dense index, so the legitimate dense
item ``0`` (the real item ``"1"``) is never mistaken for the OOV
sentinel.

The OOV membership is therefore *verified against the frozen vocabulary*,
not read from the loader's hard-assigned ``oov_problem = False`` flag. The
tool additionally checks the learner and KC dimensions, because the
adapter's TRAIN/VALID rule requires a row to be inside the vocabulary on
*all three* dimensions, and reports the measured exceedances.

The tool reports aggregate counts only. It emits no learner identifiers,
no item identifiers, no raw rows, and no vocabulary tokens. The counts
are enough for B-03 and nothing more.

Output
------
A JSON document on stdout. It contains the per-split counts, the
provenance of the inputs (file names, byte hashes, recorded staging
digests, row counts), and the explicit access boundary that was honoured.

Usage
-----
    python tools/assistments_train_oov_diagnostic.py \
        --dataset-dir generated/assistments2017_main_v1 \
        --output <report.json>

The tool never writes into the prepared dataset directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

#: The files this tool is allowed to open. Anything else is a bug.
ALLOWED_FILES = ("vocabulary.json", "train.parquet", "valid.parquet", "manifest.json")

#: The files this tool must never open.
FORBIDDEN_FILES = ("test.parquet",)

#: The splits this tool counts.
SPLITS = ("train", "valid")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_vocabulary(root: Path) -> tuple[set[str], dict]:
    payload = json.loads((root / "vocabulary.json").read_text(encoding="utf-8"))
    items = tuple(str(item) for item in payload["item_ids"])
    if len(items) != len(set(items)):
        raise SystemExit("vocabulary.json contains duplicate item ids")
    return set(items), payload


def _read_manifest(root: Path) -> dict:
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def _count_split(
    root: Path,
    split: str,
    known_items: set[str],
    known_learners: set[str],
    kc_count: int,
) -> dict:
    """Count one split against the frozen TRAIN+VALID vocabulary.

    The OOV membership is *measured* here: the item identifier of every
    row is looked up in the frozen vocabulary item list. The loader's
    hard-assigned ``oov_problem = False`` flag is not consulted and is
    not stored in the prepared parquet.

    The learner and KC dimensions are measured as well, because the
    adapter's TRAIN/VALID rule requires a row to be inside the vocabulary
    on *all three* dimensions. The three counts are reported separately
    so that an unexpected learner- or KC-level excursion cannot hide
    behind a zero item-level count.
    """

    import pyarrow.parquet as pq

    table = pq.read_table(
        str(root / f"{split}.parquet"),
        columns=["interaction_id", "learner_id", "item_id", "kc_ids", "metric_mask"],
    )
    data = table.to_pydict()
    total = table.num_rows
    oov_rows = 0
    oov_learners: set[str] = set()
    oov_item_rows = 0
    oov_learner_rows = 0
    oov_kc_rows = 0
    metric_eligible = 0
    for index in range(total):
        item_id = str(data["item_id"][index])
        learner_id = str(data["learner_id"][index])
        item_oov = item_id not in known_items
        learner_oov = learner_id not in known_learners
        kcs = data["kc_ids"][index] or []
        kc_oov = any(
            int(tag) < 0 or int(tag) >= kc_count for tag in kcs
        )
        if item_oov:
            oov_item_rows += 1
        if learner_oov:
            oov_learner_rows += 1
        if kc_oov:
            oov_kc_rows += 1
        if item_oov or learner_oov or kc_oov:
            oov_rows += 1
            oov_learners.add(learner_id)
        if bool(data["metric_mask"][index]):
            metric_eligible += 1
    return {
        "rows": total,
        "problem_oov_rows": oov_rows,
        "problem_oov_learners": len(oov_learners),
        "problem_oov_item_rows": oov_item_rows,
        "problem_oov_learner_rows": oov_learner_rows,
        "problem_oov_kc_rows": oov_kc_rows,
        "metric_eligible_rows": metric_eligible,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "TRAIN/VALID problem-OOV diagnostic for the ASSISTments MAIN_V1 "
            "staging. Reads vocabulary.json, train.parquet, valid.parquet, "
            "and manifest.json only. Emits aggregate counts only."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="the prepared ASSISTments staging directory",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="optional path for the JSON report; the report is always printed",
    )
    arguments = parser.parse_args(argv)

    root = Path(arguments.dataset_dir)
    if not root.is_dir():
        raise SystemExit(f"prepared dataset directory does not exist: {root}")
    for name in ALLOWED_FILES:
        if not (root / name).is_file():
            raise SystemExit(f"prepared dataset directory is missing {name}")

    known_items, vocabulary = _read_vocabulary(root)
    known_learners = {str(value) for value in vocabulary["learner_ids"]}
    kc_count = int(vocabulary["kc_count"])
    manifest = _read_manifest(root)

    counts = {
        split: _count_split(root, split, known_items, known_learners, kc_count)
        for split in SPLITS
    }
    counts["total"] = {
        "rows": sum(counts[split]["rows"] for split in SPLITS),
        "problem_oov_rows": sum(counts[split]["problem_oov_rows"] for split in SPLITS),
        "problem_oov_learners": sum(
            counts[split]["problem_oov_learners"] for split in SPLITS
        ),
        "problem_oov_item_rows": sum(
            counts[split]["problem_oov_item_rows"] for split in SPLITS
        ),
        "problem_oov_learner_rows": sum(
            counts[split]["problem_oov_learner_rows"] for split in SPLITS
        ),
        "problem_oov_kc_rows": sum(
            counts[split]["problem_oov_kc_rows"] for split in SPLITS
        ),
        "metric_eligible_rows": sum(
            counts[split]["metric_eligible_rows"] for split in SPLITS
        ),
    }

    recorded_digests = manifest.get("files_sha256") or {}
    provenance: dict[str, dict] = {}
    for name in ALLOWED_FILES:
        entry: dict[str, object] = {"sha256": _file_sha256(root / name)}
        split = name.split(".")[0]
        if split in SPLITS and split in recorded_digests:
            entry["staging_recorded_sha256"] = recorded_digests[split]
            entry["matches_staging_recorded_sha256"] = (
                entry["sha256"] == recorded_digests[split]
            )
        provenance[name] = entry

    report = {
        "tool": "assistments_train_oov_diagnostic",
        "tool_version": "2",
        "dataset_dir": str(root),
        "access_boundary": {
            "files_read": list(ALLOWED_FILES),
            "files_not_read": list(FORBIDDEN_FILES),
            "all_role_loader_used": False,
            "logical_fingerprint_materialized": False,
            "logical_hash_recomputed": False,
            "archive_hashed": False,
            "staging_verifier_called": False,
            "test_content_accessed": False,
        },
        "dataset_identity": {
            "dataset_id": manifest.get("dataset_id"),
            "protocol_id": manifest.get("protocol_id"),
            "preprocessing_version": manifest.get("preprocessing_version"),
            "dataset_logical_hash": manifest.get("dataset_logical_hash"),
            "item_ids_sha256": vocabulary.get("item_ids_sha256"),
            "learner_ids_sha256": vocabulary.get("learner_ids_sha256"),
            "kc_ids_sha256": vocabulary.get("kc_ids_sha256"),
            "vocab_id": vocabulary.get("vocab_id"),
            "vocab_source_partitions": vocabulary.get("source_partitions"),
            "vocab_test_included": vocabulary.get("test_included"),
            "vocab_item_count": vocabulary.get("item_count"),
        },
        "input_provenance": provenance,
        "oov_definition": (
            "a row whose item_id, learner_id, or kc index is outside the "
            "frozen TRAIN+VALID vocabulary; this is the authoritative "
            "mapping rule of kclearner.data.adapters.assistments2017 and "
            "it is verified against the vocabulary item list rather than "
            "read from the loader's hard-assigned oov_problem flag, so "
            "the legitimate dense item index 0 is never confused with "
            "the OOV sentinel"
        ),
        "counts": counts,
        "privacy": {
            "aggregate_counts_only": True,
            "learner_identifiers_emitted": False,
            "item_identifiers_emitted": False,
            "raw_rows_emitted": False,
            "vocabulary_tokens_emitted": False,
        },
    }

    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output:
        destination = Path(arguments.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise SystemExit(
                f"refusing to overwrite an existing report: {destination}"
            )
        destination.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
