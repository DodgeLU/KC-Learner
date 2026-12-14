"""TRAIN-only descriptive report generation for the Algebra 2005 source.

WP4-B1 scope. This module produces the aggregate diagnostics for the
authorized TRAIN member and writes them as evidence JSON. It does not
write a canonical dataset, a final vocabulary, or a logical identity.

Every emitted number is an aggregate. No learner identifier, item name,
KC name, source row or response trace is included in the output.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from kclearner.data.algebra2005_access import (
    AUTHORIZED_TRAIN_MEMBER,
    AccessLedger,
    RoleRestrictedArchiveReader,
)
from kclearner.data.algebra2005_prepare import (
    akt_embedding_requirements,
    history_length_diagnostics,
    kc_diagnostics,
    parse_algebra2005_rows,
    row_accounting,
    source_schema_report,
    time_diagnostics,
    valid_split_feasibility,
)

__all__ = [
    "TrainDiagnosticsReport",
    "compute_train_diagnostics",
    "write_train_diagnostics",
]


@dataclass(frozen=True)
class TrainDiagnosticsReport:
    """The aggregate TRAIN-side diagnostics and the access record."""

    diagnostics: dict[str, object]
    access: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "diagnostics": self.diagnostics,
            "access": self.access,
        }


def compute_train_diagnostics(
    archive_path: str | Path,
    *,
    ledger: AccessLedger | None = None,
    candidate_fractions: Sequence[float] = (0.1, 0.2, 0.3),
    candidate_windows: Sequence[int] = (50, 100, 200, 400),
    d_model: int = 64,
) -> TrainDiagnosticsReport:
    """Compute every TRAIN-side diagnostic from the authorized member.

    Only the authorized TRAIN member is opened. The ledger records what
    was actually opened.
    """

    active = ledger if ledger is not None else AccessLedger()
    reader = RoleRestrictedArchiveReader(archive_path, ledger=active)
    train_sha256 = reader.train_member_sha256()
    with reader.open_train_member() as handle:
        rows, header = parse_algebra2005_rows(handle)

    kc_report = kc_diagnostics(rows)
    diagnostics: dict[str, object] = {
        "source_schema": source_schema_report(rows, header, train_sha256=train_sha256),
        "knowledge_components": kc_report,
        "akt_embedding_requirements": akt_embedding_requirements(
            kc_report, d_model=d_model
        ),
        "time": time_diagnostics(rows),
        "valid_split_feasibility": valid_split_feasibility(
            rows, candidate_fractions=candidate_fractions
        ),
        "history_length": history_length_diagnostics(
            rows, candidate_windows=candidate_windows
        ),
        "row_accounting": row_accounting(rows).to_dict(),
    }
    return TrainDiagnosticsReport(
        diagnostics=diagnostics,
        access=active.to_dict(),
    )


def write_train_diagnostics(
    archive_path: str | Path,
    destination: str | Path,
    *,
    provenance: Mapping[str, object] | None = None,
    candidate_fractions: Sequence[float] = (0.1, 0.2, 0.3),
    candidate_windows: Sequence[int] = (50, 100, 200, 400),
    d_model: int = 64,
) -> TrainDiagnosticsReport:
    """Compute the diagnostics and write them to ``destination``."""

    report = compute_train_diagnostics(
        archive_path,
        candidate_fractions=candidate_fractions,
        candidate_windows=candidate_windows,
        d_model=d_model,
    )
    payload: dict[str, object] = {
        "authorized_train_member": AUTHORIZED_TRAIN_MEMBER,
        "provenance": dict(provenance or {}),
        **report.to_dict(),
    }
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
