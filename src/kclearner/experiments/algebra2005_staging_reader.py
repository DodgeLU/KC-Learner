"""Read a non-formal Algebra 2005 staging directory for the AKT adapter.

WP4-C-A2 scope. This module is the **writer-reader-adapter** bridge that
resolves ``WP4_C_DATA_INTERFACE_BLOCKED``.

The bridge has three responsibilities and nothing else:

1. read the canonical TRAIN / VALID rows of a staging directory;
2. read the authoritative ``step_time`` sidecar and bind it to the
   canonical ``interaction_id`` of every row;
3. refuse to open a TEST or MASTER role, before any file is opened.

Design rules
-------------

* The temporal sidecar is **identity bound**. A row's time is read from
  the record whose ``interaction_id`` equals the row's own
  ``interaction_id``. A reader can never attach one row's clock to
  another row, and a missing record is an explicit error, never a
  silently borrowed clock.
* The reader **never falls back**. When the authoritative temporal field
  is ``step_time``, a row without a temporal record is refused. The
  reader does not read the canonical ``timestamp`` field instead, does
  not use a source row index as a temporal assertion, and does not invent
  a clock.
* The reader **never opens** a TEST or MASTER role file. The refusal
  happens at the interface layer, before the path is touched.
* The reader does not train, does not evaluate and does not compute a
  predictive metric. It produces rows that the adapter can consume.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from kclearner.data.algebra2005_canonical import (
    TEMPORAL_METADATA_NAME,
    TEMPORAL_METADATA_VERSION,
)
from kclearner.data.schema import Interaction
from kclearner.experiments.akt_adapter import AKTRow

__all__ = [
    "Algebra2005StagingError",
    "StagingRole",
    "StagingReader",
    "TEMPORAL_METADATA_NAME",
    "TEMPORAL_METADATA_VERSION",
    "load_staging_role",
    "load_temporal_metadata",
]

#: The role files a non-formal staging directory holds.
TRAIN_FILE = "interactions_train.jsonl"
VALID_FILE = "interactions_valid.jsonl"

#: The roles this reader accepts.
ALLOWED_ROLES = ("train", "valid")

#: The roles this reader refuses before opening anything.
REFUSED_ROLES = ("test", "master")


class Algebra2005StagingError(ValueError):
    """A staging directory cannot be served to the adapter."""


@dataclass(frozen=True)
class StagingRole:
    """One role of a staging directory."""

    role: str
    filename: str
    rows: tuple[Interaction, ...]


def _check_role(role: str) -> str:
    if role in REFUSED_ROLES:
        raise Algebra2005StagingError(
            f"role {role!r} is refused by the Algebra 2005 staging reader. "
            "Only TRAIN and VALID may be read."
        )
    if role not in ALLOWED_ROLES:
        raise Algebra2005StagingError(
            f"role {role!r} is not a staging role; allowed roles are "
            f"{list(ALLOWED_ROLES)}"
        )
    return role


def _read_jsonl(path: Path, label: str) -> tuple[Interaction, ...]:
    if not path.is_file():
        raise Algebra2005StagingError(f"missing {label}: {path.name}")
    rows: list[Interaction] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if line.strip() == "":
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise Algebra2005StagingError(
                    f"{path.name} line {number} is not JSON"
                ) from exc
            try:
                rows.append(Interaction.from_dict(payload))
            except (TypeError, ValueError) as exc:
                raise Algebra2005StagingError(
                    f"{path.name} line {number}: {exc}"
                ) from exc
    return tuple(rows)


def load_temporal_metadata(directory: str | Path) -> dict[str, dict[str, Any]]:
    """Read the authoritative temporal sidecar of a staging directory.

    The result maps a canonical ``interaction_id`` onto its temporal
    record. The record carries the canonical ``step_time`` value and the
    source column the value came from.

    A duplicate ``interaction_id`` is an explicit error: two temporal
    records for one canonical row would make the binding ambiguous.
    """

    root = Path(directory)
    path = root / TEMPORAL_METADATA_NAME
    if not path.is_file():
        raise Algebra2005StagingError(
            f"the staging directory has no temporal sidecar: {path.name}. The "
            "authoritative step_time cannot be delivered to the adapter "
            "without it, and the reader does not fall back to another clock."
        )
    metadata: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if line.strip() == "":
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise Algebra2005StagingError(
                    f"{path.name} line {number} is not JSON"
                ) from exc
            if not isinstance(payload, dict):
                raise Algebra2005StagingError(
                    f"{path.name} line {number} must be one JSON object"
                )
            interaction_id = payload.get("interaction_id")
            step_time = payload.get("step_time")
            if not isinstance(interaction_id, str) or interaction_id == "":
                raise Algebra2005StagingError(
                    f"{path.name} line {number} has no interaction_id"
                )
            if isinstance(step_time, bool) or not isinstance(step_time, (int, float)):
                raise Algebra2005StagingError(
                    f"{path.name} line {number} has no numeric step_time"
                )
            if interaction_id in metadata:
                raise Algebra2005StagingError(
                    f"{path.name} repeats the interaction_id {interaction_id!r}; "
                    "the temporal binding would be ambiguous"
                )
            metadata[interaction_id] = payload
    return metadata


def load_staging_role(
    directory: str | Path,
    role: str,
    *,
    temporal_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[AKTRow, ...]:
    """Read one role of a staging directory as adapter-ready rows.

    Every returned row carries the authoritative ``step_time`` of its own
    canonical ``interaction_id``. A row whose temporal record is absent
    is an explicit error: the reader does not substitute another clock.
    """

    role = _check_role(role)
    root = Path(directory)
    filename = TRAIN_FILE if role == "train" else VALID_FILE
    rows = _read_jsonl(root / filename, f"the {role} role file")
    metadata = (
        load_temporal_metadata(root)
        if temporal_metadata is None
        else temporal_metadata
    )
    bound: list[AKTRow] = []
    for row in rows:
        record = metadata.get(row.interaction_id)
        if record is None:
            raise Algebra2005StagingError(
                f"the canonical row {row.interaction_id!r} has no temporal "
                "record; the authoritative step_time cannot be delivered and "
                "the reader does not fall back to another clock"
            )
        bound.append(
            AKTRow(interaction=row, step_time=float(record["step_time"]))
        )
    return tuple(bound)


class StagingReader:
    """A reader over one non-formal Algebra 2005 staging directory."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise Algebra2005StagingError(
                f"staging directory is missing: {self.directory}"
            )
        self._metadata: dict[str, dict[str, Any]] | None = None

    # ------------------------------------------------------------------
    def temporal_metadata(self) -> dict[str, dict[str, Any]]:
        """The authoritative temporal sidecar, read once."""

        if self._metadata is None:
            self._metadata = load_temporal_metadata(self.directory)
        return self._metadata

    def role(self, role: str) -> tuple[AKTRow, ...]:
        """Read one role as adapter-ready rows."""

        return load_staging_role(
            self.directory, role, temporal_metadata=self.temporal_metadata()
        )

    def vocabulary(self) -> dict[str, tuple[str, ...]]:
        """The ordered vocabularies of the staging directory.

        The order of every vocabulary file is the identity order. The
        reader does not sort and does not renumber.
        """

        def _read(name: str) -> tuple[str, ...]:
            path = self.directory / name
            if not path.is_file():
                raise Algebra2005StagingError(f"missing vocabulary file: {name}")
            with path.open("r", encoding="utf-8") as handle:
                return tuple(line.rstrip("\n") for line in handle if line.strip() != "")

        return {
            "learner_ids": _read("learner_ids.txt"),
            "item_ids": _read("item_ids.txt"),
            "composite_kc_ids": _read("composite_kc_ids.txt"),
        }

    def declaration(self) -> dict[str, Any]:
        """The staging declaration."""

        path = self.directory / "declaration.json"
        if not path.is_file():
            raise Algebra2005StagingError("missing declaration.json")
        return json.loads(path.read_text(encoding="utf-8"))
