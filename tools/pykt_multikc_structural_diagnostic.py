"""G-6: structural multi-KC expansion comparison, corrected EdNet dev5000.

Preprocessing-only: reads the structural columns of the prepared splits and
applies the installed pyKT 0.0.38 ``extend_multi_concepts`` / ``expand_question``
per learner sequence. No model is constructed, no response is scored, and no
label or TEST content is read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from pykt.preprocess.split_datasets import add_qidx, extend_multi_concepts

SPLITS = ("train", "valid")
EXPECTED_ROWS = {"train": 806148, "valid": 117184}
CORRECTED_PREPROCESSING = "ednet_kt1_corrected_v1"


def _learner_sequences(path: Path) -> list[tuple[str, list[dict[str, str]]]]:
    """One ordered sequence per learner, built from structural columns only."""
    table = pq.read_table(str(path), columns=["learner_id", "item_id", "kc_ids", "order"])
    data = table.to_pydict()
    rows = []
    for index in range(table.num_rows):
        # Placeholder responses: expand_question uses only their length.
        kcs = [int(kc) for kc in data["kc_ids"][index]]
        rows.append(
            {
                "learner_id": str(data["learner_id"][index]),
                "order": int(data["order"][index]),
                "questions": str(data["item_id"][index]),
                "concepts": "_".join(str(kc) for kc in kcs) if kcs else "-1",
                "responses": "0" * max(1, len(kcs)),
            }
        )
    rank: dict[str, int] = {}
    for row in rows:
        rank.setdefault(row["learner_id"], len(rank))
    rows.sort(key=lambda row: (rank[row["learner_id"]], row["order"]))
    sequences: list[tuple[str, list[dict[str, str]]]] = []
    for row in rows:
        if not sequences or sequences[-1][0] != row["learner_id"]:
            sequences.append((row["learner_id"], []))
        sequences[-1][1].append(row)
    return sequences


def _split_stats(path: Path) -> dict:
    sequences = _learner_sequences(path)
    interactions = sum(len(rows) for _, rows in sequences)
    multi_kc = sum(1 for _, rows in sequences for row in rows if "_" in row["concepts"])

    concept_rows = 0
    repeat_rows = 0
    groups = 0
    predicted_positions = 0
    for _, rows in sequences:
        for row in rows:
            n = len(row["concepts"].split("_")) if row["concepts"] != "-1" else 1
            concept_rows += n
            repeat_rows += n - 1

        frame_rows = [{"uid": r["learner_id"], **{k: r[k] for k in ("questions", "concepts", "responses")}} for r in rows]
        extended, _ = extend_multi_concepts(_as_frame(frame_rows), {"questions", "concepts", "responses"})
        for record in extended.to_dict("records"):
            dcur = {key: str(value).split(",") for key, value in record.items() if key != "uid"}
            # Grouping is defined by add_qidx (same qidx per expanded position);
            # the evaluated path scores every position of a question group.
            qidxs, _, _ = add_qidx(dict(dcur), 0)
            groups += len(set(qidxs))
            predicted_positions += len(qidxs)

    return {
        "split": path.stem,
        "learners": len(sequences),
        "interactions": interactions,
        "multi_kc_interactions": multi_kc,
        "concept_rows": concept_rows,
        "expansion_factor": concept_rows / interactions if interactions else 0.0,
        "repeat_marker_rows": repeat_rows,
        "question_groups": groups,
        "predicted_concept_positions": predicted_positions,
    }


def _as_frame(rows: list[dict[str, str]]):
    import pandas as pd

    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.dataset_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    preprocessing = manifest.get("preprocessing_version")
    recorded = manifest.get("row_counts") or {}

    stats = []
    for split in SPLITS:
        path = root / f"{split}.parquet"
        entry = _split_stats(path)
        if int(recorded.get(split, -1)) != entry["interactions"]:
            raise SystemExit(
                f"FAIL-CLOSED: {split} actual {entry['interactions']} != manifest {recorded.get(split)}"
            )
        if preprocessing == CORRECTED_PREPROCESSING and entry["interactions"] != EXPECTED_ROWS[split]:
            raise SystemExit(
                f"FAIL-CLOSED: {split} actual {entry['interactions']} != corrected EdNet {EXPECTED_ROWS[split]}"
            )
        stats.append(entry)

    payload = {
        "cohort_id": manifest["cohort_id"],
        "cohort_hash": manifest["ordered_learner_ids_sha256"],
        "preprocessing_version": preprocessing,
        "pykt_version": "0.0.38",
        "columns_read": ["learner_id", "item_id", "kc_ids", "order"],
        "columns_not_read": ["correct", "timestamp", "metric_mask", "solving_id", "interaction_id"],
        "response_representation": "synthetic placeholder zeros of the same length; expand_question uses length only",
        "splits_read": list(SPLITS),
        "test_read": False,
        "counting_definitions": {
            "interactions": "prepared parquet rows",
            "concept_rows": "sum over interactions of the number of ordered kc_ids (repeats kept)",
            "repeat_marker_rows": "concept_rows - interactions = is_repeat='1' entries pyKT adds per expanded row",
            "question_groups": "distinct qidx values emitted by add_qidx per learner sequence",
            "predicted_concept_positions": "expanded positions scored one at a time in a question group (evaluate_model.py:683); not state updates",
        },
        "structural_vs_scored": (
            "question groups and positions are structural; selection masks only build "
            "model inputs and are not target or state-update counts"
        ),
        "kc_learner_native_note": (
            "KC-Learner keeps one row per prediction target with kc_ids as an ordered tuple "
            "that may repeat, and a bundle predict-before-update; no expansion is applied"
        ),
        "splits": stats,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
