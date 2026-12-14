"""Produce the WP2.4A synthetic formal freeze artifact.

Runs the smallest synthetic TRAIN / VALID workflow, freezes it, and writes
a run summary next to the freeze manifest. The summary carries the
synthetic-demonstration marker, so the freeze manifest schema is not
changed.

No real data is read. The synthetic TEST role file is written during data
preparation and is never opened during the formal run, the VALID replay,
or the freeze.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from kclearner.examples.synthetic_irt_workflow import (
    freeze_synthetic_irt,
    run_synthetic_irt_formal,
)

SUMMARY_NAME = "synthetic_freeze_run_summary.json"


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/synthetic_irt_freeze_demo")
    root.mkdir(parents=True, exist_ok=True)

    result = run_synthetic_irt_formal(root)
    freeze = freeze_synthetic_irt(result)

    summary = {
        "demonstration": "synthetic",
        "synthetic_demonstration": True,
        "dataset_id": "synthetic_demo_v1",
        "real_data_accessed": False,
        "test_authorization_executed": False,
        "test_evaluation_executed": False,
        "formal_dir": str(result.formal_dir),
        "run_dir": str(result.run_dir),
        "checkpoint_path": str(result.checkpoint_path),
        "freeze_manifest_path": str(freeze.manifest_path),
        "external_freeze_id": freeze.freeze_id,
        "identity_version": freeze.identity_version,
        "dataset_logical_hash": result.dataset_logical_hash,
        "dataset_contract_hash": result.dataset_contract_hash,
        "config_hash": result.config_hash,
        "implementation_hash": freeze.implementation_hash,
        "checkpoint_sha256": freeze.checkpoint_sha256,
        "valid_prediction_trace_hash": result.valid_trace_hash,
        "valid_metric_evidence": result.valid_record["valid_metric_evidence"],
        "phase_state_semantics_id": freeze.manifest["phase_state_semantics_id"],
        "validation_verification_semantics_id": freeze.manifest[
            "validation_verification_semantics_id"
        ],
        "source_mode": result.source_mode,
        "implementation_fingerprint_kind": result.implementation_fingerprint_kind,
        "implementation_fingerprint_scope": result.implementation_fingerprint_scope,
        "implementation_fingerprint_value": result.implementation_fingerprint_value,
        "restored_hyperparameters": freeze.restored_hyperparameters,
        "checkpoint_bytes_unchanged": freeze.checkpoint_bytes_unchanged,
        "test_files_read": list(freeze.test_files_read),
        "test_was_isolated": freeze.test_was_isolated,
        "sealed_test_commitment": {
            "binding": "logical_identity.json",
            "note": (
                "The sealed TEST commitment is bound through the dataset "
                "logical identity and contract hash. The freeze verifies the "
                "TRAIN and VALID split hashes against that sealed identity. "
                "The TEST rows are checked against the same commitment only "
                "at TEST authorization, which this round does not execute."
            ),
        },
    }
    summary_path = root / SUMMARY_NAME
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
