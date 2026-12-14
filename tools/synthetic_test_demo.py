"""Run the authorized synthetic TEST evaluation and persist the result.

This script reuses an existing synthetic formal freeze when one is present,
and otherwise produces a new synthetic formal run and freeze. It then runs
the authorized synthetic TEST evaluation and writes a run summary.

No real data is read. The synthetic TEST role file is written during data
preparation and is opened only after the explicit authorization.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from kclearner.examples.synthetic_irt_workflow import (
    SyntheticFormalResult,
    authorize_synthetic_test,
    freeze_synthetic_irt,
    run_synthetic_irt_formal,
)

SUMMARY_NAME = "synthetic_test_run_summary.json"
ADAPTER_SPEC = "kclearner.examples.irt_streaming_adapter:IRTStreamingAdapter"


def _load_existing(root: Path) -> SyntheticFormalResult | None:
    """Rebuild the result handle for an existing persisted freeze."""

    from kclearner.experiments.adapter_contract import adapter_provenance, load_adapter
    from kclearner.experiments.external_formal import FormalRun

    manifest_paths = sorted(root.glob("runs/formal_*/external_freeze_manifest.json"))
    if not manifest_paths:
        return None
    manifest_path = manifest_paths[-1]
    run_dir = manifest_path.parent
    formal_dir = root / "formal"

    record = json.loads(
        (run_dir / "external_formal_run.json").read_text(encoding="utf-8")
    )
    config = record["config"]
    adapter = load_adapter(ADAPTER_SPEC, config)
    provenance = adapter_provenance(adapter, config)
    run = FormalRun(
        run_dir=run_dir,
        checkpoint_path=run_dir / "checkpoint_train_only.json",
        checkpoint_sha256=record["checkpoint_sha256"],
        dataset_logical_hash=record["dataset_logical_hash"],
        dataset_contract_hash=record["dataset_contract_hash"],
        valid_trace_hash=record["valid_prediction_trace_hash"],
        valid_metrics=json.loads(record["valid_metric_evidence"]),
        provenance=provenance,
        phase_state_semantics_id=record["phase_state_semantics_id"],
        adapter_spec=record["adapter_spec"],
        config=config,
        files_read=(),
    )
    return SyntheticFormalResult(
        canonical_dir=root / "canonical",
        formal_dir=formal_dir,
        run_dir=run_dir,
        checkpoint_path=run.checkpoint_path,
        checkpoint_sha256=run.checkpoint_sha256,
        dataset_logical_hash=run.dataset_logical_hash,
        dataset_contract_hash=run.dataset_contract_hash,
        config_hash=record["config_hash"],
        provenance_hash=provenance.provenance_hash,
        implementation_fingerprint_kind=provenance.identity[
            "implementation_fingerprint_kind"
        ],
        implementation_fingerprint_scope=provenance.identity[
            "implementation_fingerprint_scope"
        ],
        implementation_fingerprint_value=provenance.identity[
            "implementation_fingerprint_value"
        ],
        source_mode=provenance.source_mode,
        formal_freeze_eligible=provenance.formal_freeze_eligible,
        valid_trace_hash=run.valid_trace_hash,
        valid_metrics=dict(run.valid_metrics),
        train_row_count=0,
        valid_row_count=0,
        files_read=(),
        test_files_read=(),
        valid_record=record,
        formal_run=run,
    )


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/synthetic_irt_freeze_demo")
    root.mkdir(parents=True, exist_ok=True)

    result = _load_existing(root)
    reused = result is not None
    if result is None:
        result = run_synthetic_irt_formal(root)
        freeze_synthetic_irt(result)

    test = authorize_synthetic_test(result, enable_test=True)

    summary = {
        "demonstration": "synthetic",
        "synthetic_demonstration": True,
        "dataset_id": "synthetic_demo_v1",
        "real_data_accessed": False,
        "existing_freeze_reused": reused,
        "freeze_manifest_path": str(result.run_dir / "external_freeze_manifest.json"),
        "test_result_artifact_path": str(test.artifact_path),
        "external_freeze_id": test.freeze_id,
        "phase_state_semantics_id": test.phase_state_semantics_id,
        "checkpoint_sha256": test.checkpoint_sha256,
        "checkpoint_bytes_unchanged": test.checkpoint_bytes_unchanged,
        "valid_replay_verified": test.valid_replay_verified,
        "test_total_rows": test.total_rows,
        "test_metric_eligible_rows": test.metric_eligible_rows,
        "test_metric_ineligible_rows": test.metric_ineligible_rows,
        "test_metrics": test.metrics,
        "test_files_read": list(test.test_files_read),
        "restored_hyperparameters": test.restored_hyperparameters,
        "source_mode": result.source_mode,
        "implementation_fingerprint_kind": result.implementation_fingerprint_kind,
        "implementation_fingerprint_scope": result.implementation_fingerprint_scope,
        "implementation_fingerprint_value": result.implementation_fingerprint_value,
    }
    summary_path = root / SUMMARY_NAME
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
