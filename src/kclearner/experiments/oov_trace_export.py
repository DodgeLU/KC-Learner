"""Private OOV-comparison trace export for the native evaluation path.

This is the integration between the native ASSISTments scoring pass and
the comparison consumer in ``tools/oov_sensitivity_pair_compare.py``.

It is deliberately small:

* The export is **off** unless the caller explicitly enables it with a
  destination directory. With it disabled nothing is collected, written,
  or printed, so the existing behaviour is unchanged.
* It only observes the trace rows of a scoring pass that has already run.
  It never reads a dataset, never replays TEST, and never changes a
  prediction, a state update, a bundle, a metric, or a checkpoint.
* It is called only after the existing identity, freeze, checkpoint and
  TEST authorization gates have passed, so it cannot cause an earlier
  TEST row access.
* Missing required evidence fails closed. Nothing is silently dropped.
* The per-interaction trace stays local and private. Nothing row-level is
  printed; only aggregate counts are returned.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

__all__ = [
    "TraceExportError",
    "TRACE_FILE_NAME",
    "export_private_trace",
    "trace_identity",
]

#: The private per-interaction file written inside one arm's run directory.
TRACE_FILE_NAME = "oov_private_trace.jsonl"


class TraceExportError(RuntimeError):
    """The private trace could not be exported completely."""


def trace_identity(
    *,
    config_hash: str,
    freeze_id: str,
    checkpoint_sha256: str,
    problem_oov_semantics_id: str,
    protocol_id: str,
    model: str,
) -> dict:
    """The arm identity the comparison consumer requires (plan 3.4)."""

    identity = {
        "config_hash": config_hash,
        "freeze_id": freeze_id,
        "checkpoint_sha256": checkpoint_sha256,
        "problem_oov_semantics_id": problem_oov_semantics_id,
        "protocol_id": protocol_id,
        "model": model,
    }
    for name, value in identity.items():
        if not isinstance(value, str) or not value:
            raise TraceExportError(f"identity {name} is not a non-empty string")
    return identity


def export_private_trace(
    output_dir: str | Path | None,
    *,
    enabled: bool,
    result,
    split: str,
    phase: str,
    metric_mask_by_interaction: Mapping[str, bool],
    problem_oov_interaction_ids: Sequence[str],
    identity: Mapping[str, object],
    learner_id_by_index: Mapping[int, str] | None = None,
    item_id_by_index: Mapping[int, str] | None = None,
) -> dict | None:
    """Export one private trace when enabled; otherwise do nothing.

    ``result`` is the native ``StreamingResult`` of the scoring pass that
    was already executed. The rows are serialised by the accepted
    ``export_streaming_trace_jsonl`` helper, so the producer and the
    consumer share one schema definition.

    Returns the aggregate summary (never row-level data), or ``None`` when
    the export is disabled.
    """

    if not enabled:
        return None
    if output_dir is None:
        raise TraceExportError("trace export is enabled but no destination was given")
    destination = Path(output_dir)
    if destination.exists():
        raise TraceExportError(
            f"private trace destination already exists: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=False)

    from tools.oov_sensitivity_pair_compare import (  # noqa: PLC0415
        REQUIRED_AR_KT,
        REQUIRED_COMMON,
        ComparisonError,
        _read_trace,
        export_streaming_trace_jsonl,
    )

    missing = sorted(
        set(("config_hash", "freeze_id", "checkpoint_sha256",
             "problem_oov_semantics_id", "protocol_id", "model"))
        - set(identity)
    )
    if missing:
        raise TraceExportError(f"identity is missing {missing}")
    model = str(identity["model"])

    trace_path = destination / TRACE_FILE_NAME
    try:
        summary = export_streaming_trace_jsonl(
            result,
            trace_path,
            split=split,
            phase=phase,
            metric_mask_by_interaction=dict(metric_mask_by_interaction),
            learner_id_by_index=(
                dict(learner_id_by_index) if learner_id_by_index is not None else None
            ),
            item_id_by_index=(
                dict(item_id_by_index) if item_id_by_index is not None else None
            ),
            problem_oov_interaction_ids=tuple(problem_oov_interaction_ids),
        )
    except ComparisonError as exc:
        raise TraceExportError(str(exc)) from exc

    # Fail closed: the exported file must satisfy the consumer's contract.
    required = REQUIRED_COMMON + (REQUIRED_AR_KT if model == "ar_kt" else ())
    try:
        _read_trace(trace_path, required)
    except ComparisonError as exc:
        raise TraceExportError(
            f"the exported trace does not satisfy the consumer contract: {exc}"
        ) from exc

    identity_path = destination / "oov_arm_identity.json"
    identity_path.write_text(
        json.dumps(dict(identity), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        **summary,
        "destination": str(destination),
        "identity_file": identity_path.name,
        "model": model,
    }
