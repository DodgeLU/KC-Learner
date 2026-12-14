"""Role-restricted non-formal staging for TRAIN and VALID.

This module is a **separate path** from
:func:`kclearner.experiments.external_formal.materialize_formal_directory`.
It does not call it, it does not reuse it, and it produces none of the
formal artefacts:

* no ``logical_identity.json``;
* no formal dataset identity;
* no TEST commitment;
* no formal freeze;
* no TEST role file, in any form.

It exists so that the engineering work in WP4-C can be exercised against
a real role layout while the formal identity chain stays sealed until an
authorised stage.

What it does produce
--------------------
* the requested role files (``train`` and/or ``valid``), copied row for
  row from the source canonical directory;
* a **row accounting** record, so the staged row count is reconciled
  against the source;
* a **source record**, so the staged rows can be traced back to the
  source split they came from;
* a **configuration fingerprint**, so the staged artefact can be tied to
  the configuration that produced it;
* a ``NON_FORMAL`` marker on every artefact.

The TEST and MASTER roles are refused **at the interface layer**, before
any file is opened. A caller that asks for a sealed role gets an error,
not an empty file and not a silent skip.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from kclearner.data.canonical_dataset import (
    CanonicalDataset,
    load_canonical_dataset,
)
from kclearner.data.logical_identity import logical_split_hash
from kclearner.data.schema import Interaction

STAGING_FORMAL_STATUS = "NON_FORMAL"
STAGING_SCHEMA_ID = "kclearner_role_staging_v1"

STAGING_TRAIN_FILE = "interactions_train.jsonl"
STAGING_VALID_FILE = "interactions_valid.jsonl"

#: The only roles this interface accepts.
ALLOWED_ROLES = ("train", "valid")

#: The roles this interface refuses at the interface layer.
REFUSED_ROLES = ("test", "master")

DECLARATION_NAME = "declaration.json"
LEARNER_IDS_NAME = "learner_ids.txt"
ITEM_IDS_NAME = "item_ids.txt"
KC_IDS_NAME = "kc_ids.txt"


class StagingError(ValueError):
    """A non-formal staging request cannot be served."""


@dataclass(frozen=True)
class StagedRole:
    """One staged role file and its accounting."""

    role: str
    filename: str
    row_count: int
    source_split_id: str
    source_split_logical_hash: str
    staged_split_logical_hash: str
    sha256: str


@dataclass(frozen=True)
class StagingResult:
    """The outcome of one non-formal staging operation."""

    staging_dir: Path
    formal_status: str
    roles: tuple[StagedRole, ...]
    row_accounting: Mapping[str, Any]
    source_record: Mapping[str, Any]
    configuration_fingerprint: str


def stage_roles(
    source_dir: str | Path,
    destination_dir: str | Path,
    *,
    roles: Sequence[str],
    config: Mapping[str, Any] | None = None,
) -> StagingResult:
    """Stage the requested TRAIN / VALID roles from a canonical directory.

    The roles must be a subset of :data:`ALLOWED_ROLES`. ``test`` and
    ``master`` are refused here, before the source directory is opened.

    The source directory is a **canonical** directory that already has
    its splits. This function does not create a canonical directory, does
    not create a split, and does not decide which rows belong to a role.
    It copies the rows that the source already assigns.
    """

    requested = _check_roles(roles)
    source = Path(source_dir)
    destination = Path(destination_dir)
    dataset = load_canonical_dataset(source)

    destination.mkdir(parents=True, exist_ok=True)
    for name in (DECLARATION_NAME, LEARNER_IDS_NAME, ITEM_IDS_NAME, KC_IDS_NAME):
        (destination / name).write_bytes((source / name).read_bytes())

    staged: list[StagedRole] = []
    total_rows = 0
    for role in requested:
        split_id = _split_id_for_role(dataset, role)
        rows = tuple(row for row in dataset.interactions if row.split == split_id)
        filename = STAGING_TRAIN_FILE if role == "train" else STAGING_VALID_FILE
        path = destination / filename
        text = "".join(
            json.dumps(row.to_dict(), ensure_ascii=False) + "\n" for row in rows
        )
        path.write_text(text, encoding="utf-8")
        staged_hash = logical_split_hash(rows)
        source_hash = _source_split_hash(dataset, split_id)
        if staged_hash != source_hash:
            raise StagingError(
                f"staged {role} rows do not reproduce the source split hash"
            )
        staged.append(
            StagedRole(
                role=role,
                filename=filename,
                row_count=len(rows),
                source_split_id=split_id,
                source_split_logical_hash=source_hash,
                staged_split_logical_hash=staged_hash,
                sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
        )
        total_rows += len(rows)

    accounting = {
        "formal_status": STAGING_FORMAL_STATUS,
        "staged_row_count": total_rows,
        "source_row_count": len(dataset.interactions),
        "per_role": {
            item.role: {
                "row_count": item.row_count,
                "source_split_id": item.source_split_id,
                "source_split_logical_hash": item.source_split_logical_hash,
                "staged_split_logical_hash": item.staged_split_logical_hash,
                "file_sha256": item.sha256,
            }
            for item in staged
        },
        "row_accounting_invariant": (
            "staged_row_count == sum(per_role[*].row_count); the source rows of "
            "the staged roles are copied, not re-derived"
        ),
    }
    if accounting["staged_row_count"] != sum(
        item["row_count"] for item in accounting["per_role"].values()
    ):
        raise StagingError("staged row accounting does not balance")

    source_record = {
        "formal_status": STAGING_FORMAL_STATUS,
        "source_directory": str(source),
        "source_dataset_logical_hash": dataset.dataset_logical_hash,
        "source_dataset_contract_hash": dataset.dataset_contract_hash,
        "source_split_roles": [
            {"split_id": split_id, "role": role} for split_id, role in dataset.split_roles
        ],
        "source_provenance": dict(dataset.provenance),
        "source_fingerprint_present": dataset.has_source_fingerprint,
    }
    fingerprint = _configuration_fingerprint(config or {})
    document = {
        "schema": STAGING_SCHEMA_ID,
        "formal_status": STAGING_FORMAL_STATUS,
        "staged_roles": [item.role for item in staged],
        "row_accounting": accounting,
        "source_record": source_record,
        "configuration_fingerprint": fingerprint,
        "formal_artefacts_present": {
            "logical_identity_json": False,
            "dataset_logical_identity": False,
            "test_commitment": False,
            "freeze_manifest": False,
            "test_role_file": False,
        },
        "notice": (
            "NON_FORMAL staging artifact. It is not a canonical dataset, it "
            "carries no formal dataset identity, no TEST commitment and no "
            "formal freeze, and it must not be used as a formal result."
        ),
    }
    _create_new(
        destination / "staging_record.json",
        json.dumps(document, indent=2, sort_keys=True) + "\n",
    )
    return StagingResult(
        staging_dir=destination,
        formal_status=STAGING_FORMAL_STATUS,
        roles=tuple(staged),
        row_accounting=accounting,
        source_record=source_record,
        configuration_fingerprint=fingerprint,
    )


def _check_roles(roles: Sequence[str]) -> tuple[str, ...]:
    if isinstance(roles, str) or not isinstance(roles, Iterable):
        raise StagingError("roles must be a sequence of role names")
    requested = tuple(str(role) for role in roles)
    if not requested:
        raise StagingError("at least one role must be requested")
    for role in requested:
        if role in REFUSED_ROLES:
            raise StagingError(
                f"role {role!r} is refused by the non-formal staging "
                "interface. Only TRAIN and VALID may be staged."
            )
        if role not in ALLOWED_ROLES:
            raise StagingError(
                f"role {role!r} is not a staging role; allowed roles are "
                f"{list(ALLOWED_ROLES)}"
            )
    if len(set(requested)) != len(requested):
        raise StagingError("a role was requested twice")
    return requested


def _split_id_for_role(dataset: CanonicalDataset, role: str) -> str:
    matches = [
        split_id
        for split_id, split_role in dataset.split_roles
        if split_role == role
    ]
    if len(matches) != 1:
        raise StagingError(
            f"the source dataset does not have exactly one split with role {role!r}"
        )
    return matches[0]


def _source_split_hash(dataset: CanonicalDataset, split_id: str) -> str:
    for split in dataset.logical_identity.splits:
        if split.split_id == split_id:
            return split.logical_hash
    raise StagingError(f"the source identity does not name split {split_id!r}")


def _configuration_fingerprint(config: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(config), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _create_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.incomplete.{uuid.uuid4().hex}")
    temporary.write_text(text, encoding="utf-8")
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        temporary.unlink(missing_ok=True)
        raise StagingError(f"staging artifact already exists: {path}") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
    finally:
        temporary.unlink(missing_ok=True)
