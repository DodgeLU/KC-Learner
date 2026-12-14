"""Formal external TRAIN, freeze, and authorized TEST.

This module does not call the reference freeze writer and does not use
``experiment_freeze_identity_v1`` or ``evaluation_semantics_v1``.

Role files are an access profile. Split hashes still use
``dataset_logical_identity_v1``. Formal TRAIN and freeze never build a
TEST path. ``authorize_external_test`` reads that file only after
identity and exact VALID checks succeed, then rejects the file unless
its split hash and row count match the sealed TEST commitment.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from kclearner.data.canonical_dataset import (
    CanonicalDataset,
    dataset_contract_hash,
    load_canonical_dataset,
)
from kclearner.data.logical_identity import (
    DatasetLogicalIdentity,
    SplitLogicalIdentity,
    canonical_dataset_json,
    dataset_logical_hash,
    logical_split_hash,
)
from kclearner.data.schema import Interaction
from kclearner.experiments.adapter_contract import (
    CAPABILITY_CONTINUE_REPLAY,
    FINGERPRINT_KIND_DISTRIBUTION,
    FINGERPRINT_SCOPE_DISTRIBUTION,
    NEURAL_BUNDLE_CONTRACT,
    ORDERED_VOCABULARY_BINDING,
    PSYCHOMETRIC_STREAMING_CONTRACT,
    AdapterContractError,
    AdapterProvenance,
    adapter_provenance,
    check_restored_configuration,
    config_hash,
    load_adapter,
    supports_capability,
)
from kclearner.experiments.external_evidence import (
    canonical_metric_json,
    valid_prediction_trace_hash,
)
from kclearner.experiments.external_execution import _align_and_score

EXTERNAL_EXPERIMENT_IDENTITY_VERSION = "external_experiment_identity_v1"
EXTERNAL_METRIC_SEMANTICS = "external_metric_semantics_v1"
PHASE_INDEPENDENT = "independent_test_state_v1"
PHASE_REPLAY_VALID = "replay_valid_before_test_v1"
VERIFICATION_EXACT = "exact_replay_v1"
_PHASE_POLICIES = (PHASE_INDEPENDENT, PHASE_REPLAY_VALID)

TRAIN_FILE = "interactions_train.jsonl"
VALID_FILE = "interactions_valid.jsonl"
TEST_FILE = "interactions_test.jsonl"
_ROLE_FILES = {"train": TRAIN_FILE, "valid": VALID_FILE, "test": TEST_FILE}
LOGICAL_NAME = "logical_identity.json"
DECLARATION_NAME = "declaration.json"
CHECKPOINT_NAME = "checkpoint_train_only.json"
RUN_NAME = "external_formal_run.json"
FREEZE_NAME = "external_freeze_manifest.json"
TEST_RESULT_NAME = "external_test_result.json"
_IMPLEMENTATION_KEYS = (
    "adapter_contract_version",
    "adapter_family",
    "module_name",
    "class_name",
    "distribution_name",
    "distribution_version",
    "implementation_fingerprint_kind",
    "implementation_fingerprint_scope",
    "implementation_fingerprint_value",
    "implementation_id",
    "checkpoint_format_id",
    "execution_semantics_id",
    "traversal_id",
    "oov_state_semantics_id",
)


class ExternalFormalError(ValueError):
    """An external formal freeze or TEST authorization cannot proceed."""


class FileRead:
    """Dataset reads used by the formal path. Tests can subclass this."""

    def __init__(self) -> None:
        self.names: list[str] = []

    def read_text(self, path: Path) -> str:
        self.names.append(path.name)
        return path.read_text(encoding="utf-8")

    def read_bytes(self, path: Path) -> bytes:
        self.names.append(path.name)
        return path.read_bytes()


@dataclass
class FormalRun:
    run_dir: Path
    checkpoint_path: Path
    checkpoint_sha256: str
    dataset_logical_hash: str
    dataset_contract_hash: str
    valid_trace_hash: str
    valid_metrics: dict[str, object]
    provenance: AdapterProvenance
    phase_state_semantics_id: str
    adapter_spec: str
    config: dict[str, Any]
    files_read: tuple[str, ...]


def materialize_formal_directory(source_dir: str | Path, dest_dir: str | Path) -> CanonicalDataset:
    """Copy one canonical directory into role files.

    The source read can see every split. Formal TRAIN does not call this.
    """

    source = Path(source_dir)
    dataset = load_canonical_dataset(source)
    destination = Path(dest_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name in (DECLARATION_NAME, "learner_ids.txt", "item_ids.txt", "kc_ids.txt"):
        (destination / name).write_bytes((source / name).read_bytes())
    for split_id, role in dataset.split_roles:
        chosen = tuple(row for row in dataset.interactions if row.split == split_id)
        _write_jsonl(destination / _ROLE_FILES[role], chosen)
    document = {
        "dataset_logical_hash": dataset.dataset_logical_hash,
        "dataset_contract_hash": dataset.dataset_contract_hash,
        "dataset_logical_identity": json.loads(canonical_dataset_json(dataset.logical_identity)),
    }
    (destination / LOGICAL_NAME).write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return dataset


def rebuild_identity_from_role_files(directory: str | Path) -> tuple[str, str]:
    """Recompute both hashes from all three role files.

    Equivalence tests use this. Formal TRAIN does not.
    """

    root = Path(directory)
    access = FileRead()
    declaration = json.loads(access.read_text(root / DECLARATION_NAME))
    rows: list[Interaction] = []
    for role in ("train", "valid", "test"):
        rows.extend(_read_jsonl(access.read_text(root / _ROLE_FILES[role])))
    identity = _identity_for_rows(declaration, tuple(rows), root, access)
    logical = dataset_logical_hash(identity)
    return logical, _contract_for(declaration, logical)


def run_external_formal(
    directory: str | Path,
    adapter_spec: str,
    config: Mapping[str, Any],
    *,
    phase_state_semantics_id: str,
    runs_dir: str | Path,
    access: FileRead | None = None,
) -> FormalRun:
    """TRAIN, persist TRAIN-only bytes, then score VALID from a new restore."""

    if phase_state_semantics_id not in _PHASE_POLICIES:
        raise ExternalFormalError(
            f"unsupported phase_state_semantics_id {phase_state_semantics_id!r}"
        )
    reader = access or FileRead()
    root = Path(directory)
    declaration, _identity, logical_hash, contract_hash = _verify_observed(
        root, reader, ("train", "valid")
    )
    train_rows = _rows_for_role(root, declaration, "train", reader)
    valid_rows = _rows_for_role(root, declaration, "valid", reader)
    adapter = load_adapter(adapter_spec, config)
    _require_phase_support(adapter, phase_state_semantics_id)
    # F-01 / PC-3: fail fast, before TRAIN, when the selected phase policy
    # needs a capability the adapter does not have.
    require_continue_replay_capability(adapter, phase_state_semantics_id)
    vocabulary = _vocabulary_of(root, reader)
    _validate_contract(adapter, declaration, vocabulary)
    _validate_vocabulary_binding(adapter, config, vocabulary)
    provenance = adapter_provenance(adapter, config)
    if not provenance.formal_freeze_eligible:
        raise ExternalFormalError("implementation is not eligible for formal freeze")
    if adapter.contract_version == PSYCHOMETRIC_STREAMING_CONTRACT:
        adapter.execute_phase(train_rows, phase="train")
    elif adapter.contract_version == NEURAL_BUNDLE_CONTRACT:
        adapter.train(train_rows)
    else:
        raise ExternalFormalError(f"unsupported contract {adapter.contract_version!r}")
    locator = hashlib.sha256(
        f"{contract_hash}:{_implementation_hash(provenance)}".encode("utf-8")
    ).hexdigest()[:16]
    run_dir = Path(runs_dir) / f"formal_{locator}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / CHECKPOINT_NAME
    _save_family_state(adapter, checkpoint)
    snapshot = checkpoint.read_bytes()
    digest = hashlib.sha256(snapshot).hexdigest()
    fresh = load_adapter(adapter_spec, config)
    _restore_family_state(fresh, checkpoint, config)
    valid_output = _replay_valid(fresh, valid_rows)
    if checkpoint.read_bytes() != snapshot:
        raise ExternalFormalError("VALID replay changed the TRAIN-only checkpoint")
    aligned, metrics = _align_and_score(valid_rows, valid_output)
    trace_hash = valid_prediction_trace_hash(
        tuple((row["interaction_id"], float(row["probability"])) for row in aligned)
    )
    record = {
        "adapter_spec": adapter_spec,
        "config": dict(config),
        "phase_state_semantics_id": phase_state_semantics_id,
        "dataset_logical_hash": logical_hash,
        "dataset_contract_hash": contract_hash,
        "checkpoint_sha256": digest,
        "valid_prediction_trace_hash": trace_hash,
        "valid_metric_evidence": canonical_metric_json(metrics),
        "implementation_hash": _implementation_hash(provenance),
        "config_hash": provenance.identity["config_hash"],
    }
    (run_dir / RUN_NAME).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return FormalRun(
        run_dir=run_dir,
        checkpoint_path=checkpoint,
        checkpoint_sha256=digest,
        dataset_logical_hash=logical_hash,
        dataset_contract_hash=contract_hash,
        valid_trace_hash=trace_hash,
        valid_metrics=dict(metrics),
        provenance=provenance,
        phase_state_semantics_id=phase_state_semantics_id,
        adapter_spec=adapter_spec,
        config=dict(config),
        files_read=_files_read(reader),
    )


def write_external_freeze(
    run: FormalRun,
    directory: str | Path,
    *,
    access: FileRead | None = None,
) -> dict[str, object]:
    """Revalidate implementation and evidence, then write one manifest."""

    reader = access or FileRead()
    destination = run.run_dir / FREEZE_NAME
    if destination.exists():
        raise ExternalFormalError(f"external freeze already exists: {destination}")
    root = Path(directory)
    current = adapter_provenance(load_adapter(run.adapter_spec, run.config), run.config)
    if not current.formal_freeze_eligible:
        raise ExternalFormalError("implementation is not eligible for formal freeze")
    if _implementation_hash(current) != _implementation_hash(run.provenance):
        raise ExternalFormalError("implementation identity changed before freeze")
    _require_config_identity(run, current)
    declaration, _identity, logical_hash, contract_hash = _verify_observed(
        root, reader, ("train", "valid")
    )
    if logical_hash != run.dataset_logical_hash or contract_hash != run.dataset_contract_hash:
        raise ExternalFormalError("dataset identity does not match the formal run")
    snapshot = reader.read_bytes(run.checkpoint_path)
    if hashlib.sha256(snapshot).hexdigest() != run.checkpoint_sha256:
        raise ExternalFormalError("TRAIN-only checkpoint hash changed before freeze")
    fresh = load_adapter(run.adapter_spec, run.config)
    _require_phase_support(fresh, run.phase_state_semantics_id)
    require_continue_replay_capability(fresh, run.phase_state_semantics_id)
    _restore_family_state(fresh, run.checkpoint_path, run.config)
    valid_rows = _rows_for_role(root, declaration, "valid", reader)
    aligned, metrics = _align_and_score(valid_rows, _replay_valid(fresh, valid_rows))
    trace_hash = valid_prediction_trace_hash(
        tuple((row["interaction_id"], float(row["probability"])) for row in aligned)
    )
    metric_json = canonical_metric_json(metrics)
    if trace_hash != run.valid_trace_hash or metric_json != canonical_metric_json(run.valid_metrics):
        raise ExternalFormalError("freeze-time VALID evidence does not match the formal run")
    if reader.read_bytes(run.checkpoint_path) != snapshot:
        raise ExternalFormalError("freeze-time VALID replay changed the checkpoint")
    manifest = _manifest(run, current, trace_hash=trace_hash, metric_json=metric_json)
    _create_new(destination, manifest)
    return manifest


def authorize_external_test(
    freeze_path: str | Path,
    directory: str | Path,
    adapter_spec: str,
    config: Mapping[str, Any],
    *,
    enable_test: bool,
    access: FileRead | None = None,
) -> dict[str, object]:
    """Open TEST only after freeze, exact VALID, and TRAIN-only bytes match.

    The TEST file is then checked against the sealed split commitment
    before any TEST metric is computed.
    """

    if enable_test is not True:
        raise ExternalFormalError("TEST execution requires enable_test=True")
    reader = access or FileRead()
    root = Path(directory)
    freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    if freeze.get("identity_version") != EXTERNAL_EXPERIMENT_IDENTITY_VERSION:
        raise ExternalFormalError("freeze is not an external experiment identity")
    _require_freeze_identity(freeze)
    _require_content_bound_freeze(freeze)
    declaration, identity, logical_hash, contract_hash = _verify_observed(
        root, reader, ("train", "valid")
    )
    if (
        logical_hash != freeze["dataset_logical_hash"]
        or contract_hash != freeze["dataset_contract_hash"]
    ):
        raise ExternalFormalError("dataset identity does not match the freeze")
    adapter = load_adapter(adapter_spec, config)
    provenance = adapter_provenance(adapter, config)
    if _implementation_hash(provenance) != freeze["implementation_hash"]:
        raise ExternalFormalError("implementation identity does not match the freeze")
    if not provenance.formal_freeze_eligible:
        raise ExternalFormalError("implementation is no longer freeze-eligible")
    if provenance.identity["config_hash"] != freeze["config_hash"]:
        raise ExternalFormalError("recipe identity does not match the freeze")
    if freeze["validation_verification_semantics_id"] != VERIFICATION_EXACT:
        raise ExternalFormalError("v1 verifies only exact_replay_v1")
    if freeze["external_metric_semantics"] != EXTERNAL_METRIC_SEMANTICS:
        raise ExternalFormalError("metric semantics do not match this evaluator")
    phase = freeze["phase_state_semantics_id"]
    if phase not in _PHASE_POLICIES:
        raise ExternalFormalError(f"unsupported phase_state_semantics_id {phase!r}")
    # F-01 / PC-3: the pre-TEST capability check. It runs before the TEST
    # role file is read, so a missing capability cannot be discovered at
    # seal-open time.
    require_continue_replay_capability(adapter, phase)
    checkpoint = Path(freeze["checkpoint_path"])
    snapshot = reader.read_bytes(checkpoint)
    checkpoint_digest = hashlib.sha256(snapshot).hexdigest()
    if checkpoint_digest != freeze["checkpoint_sha256"]:
        raise ExternalFormalError("checkpoint bytes do not match the freeze")
    _restore_family_state(adapter, checkpoint, config)
    valid_rows = _rows_for_role(root, declaration, "valid", reader)
    valid_output = _replay_valid(adapter, valid_rows)
    if hashlib.sha256(reader.read_bytes(checkpoint)).hexdigest() != checkpoint_digest:
        raise ExternalFormalError("VALID replay changed the TRAIN-only checkpoint")
    aligned, metrics = _align_and_score(valid_rows, valid_output)
    trace_hash = valid_prediction_trace_hash(
        tuple((item["interaction_id"], float(item["probability"])) for item in aligned)
    )
    if trace_hash != freeze["valid_prediction_trace_hash"]:
        raise ExternalFormalError("VALID prediction trace does not match the freeze")
    if canonical_metric_json(metrics) != freeze["valid_metric_evidence"]:
        raise ExternalFormalError("VALID metric evidence does not match the freeze")
    phase = freeze["phase_state_semantics_id"]
    if phase == PHASE_INDEPENDENT:
        adapter = load_adapter(adapter_spec, config)
        _restore_family_state(adapter, checkpoint, config)
    elif phase == PHASE_REPLAY_VALID:
        adapter._continue_verified_replay = True
    else:
        raise ExternalFormalError(f"unsupported phase_state_semantics_id {phase!r}")
    test_rows = _rows_for_role(root, declaration, "test", reader)
    _require_test_commitment(identity, declaration, test_rows)
    _aligned, test_metrics = _align_and_score(test_rows, _score_test(adapter, test_rows))
    artifact = {
        "identity_version": EXTERNAL_EXPERIMENT_IDENTITY_VERSION,
        "external_freeze_id": freeze["external_freeze_id"],
        "phase_state_semantics_id": phase,
        "publication": False,
        "formal_test": True,
        "metrics": test_metrics,
        "prediction_count": len(test_rows),
        "first_probability": _aligned[0]["probability"] if _aligned else None,
    }
    _create_new(Path(freeze_path).parent / TEST_RESULT_NAME, artifact)
    return artifact


def _replay_valid(adapter: Any, rows: tuple[Interaction, ...]):
    if adapter.contract_version == PSYCHOMETRIC_STREAMING_CONTRACT:
        return tuple(adapter.execute_phase(rows, phase="valid"))
    if adapter.contract_version == NEURAL_BUNDLE_CONTRACT:
        return tuple(adapter.replay(rows))
    raise ExternalFormalError(f"unsupported contract {adapter.contract_version!r}")


def _score_test(adapter: Any, rows: tuple[Interaction, ...]):
    if adapter.contract_version == PSYCHOMETRIC_STREAMING_CONTRACT:
        return tuple(adapter.execute_phase(rows, phase="valid"))
    if adapter.contract_version == NEURAL_BUNDLE_CONTRACT:
        if getattr(adapter, "_continue_verified_replay", False):
            return tuple(adapter.continue_replay(rows))
        return tuple(adapter.replay(rows))
    raise ExternalFormalError(f"unsupported contract {adapter.contract_version!r}")


def _require_config_identity(run: FormalRun, current: AdapterProvenance) -> None:
    """Check that the recorded config identity still describes the config.

    The freeze manifest binds the config through its ``config_hash``. That
    hash must be the hash of the configuration the formal run actually
    used. A manifest whose recorded hash no longer describes the config
    would describe a run that never happened.

    Three distinct inconsistencies are reported separately:

    1. the recomputed hash of the run config differs from the hash
       recorded in the run provenance;
    2. the recomputed hash differs from the hash the live adapter
       provenance reports for the same config;
    3. the run provenance and the live provenance disagree with each
       other.

    Nothing is corrected automatically. A mismatch is refused, the
    manifest is not written, and the recorded value is left alone.
    """

    observed = config_hash(run.config)
    recorded = str(run.provenance.identity.get("config_hash", ""))
    live = str(current.identity.get("config_hash", ""))
    if recorded != live:
        raise ExternalFormalError(
            "the formal run and the live provenance report different config "
            f"hashes ({recorded!r} against {live!r}); the config identity "
            "of the formal run is not consistent"
        )
    if observed != recorded:
        raise ExternalFormalError(
            "the configuration of the formal run does not match its recorded "
            f"config hash (recomputed {observed!r}, recorded {recorded!r}); "
            "the freeze would bind a config hash that does not describe the "
            "frozen checkpoint"
        )


def _recomputed_freeze_id(freeze: Mapping[str, Any]) -> str:
    """Recompute the freeze identity from the manifest fields.

    The freeze identity payload is the set of hash-bearing fields. The
    recorded ``external_freeze_id`` and the descriptive provenance are not
    part of it. The payload is taken from the manifest itself, so this
    recomputation uses the existing canonical serialization and the
    existing hash algorithm. Neither is reimplemented here.
    """

    identity = {
        key: value
        for key, value in freeze.items()
        if key not in ("external_freeze_id", "descriptive_provenance")
    }
    return hashlib.sha256(
        _canonical_identity_json(identity).encode("utf-8")
    ).hexdigest()


def _require_freeze_identity(freeze: Mapping[str, Any]) -> None:
    """Check that the manifest still recomputes to its recorded freeze id.

    A manifest whose recorded identity does not describe its own fields
    is refused before the TEST role file is opened and before any TEST
    metric is computed.

    The recorded id is never rewritten. A mismatch is reported, and the
    authorization stops.
    """

    recorded = freeze.get("external_freeze_id")
    if not isinstance(recorded, str) or recorded == "":
        raise ExternalFormalError(
            "the freeze manifest does not record an external_freeze_id"
        )
    try:
        recomputed = _recomputed_freeze_id(freeze)
    except (KeyError, TypeError) as exc:
        raise ExternalFormalError(
            f"the freeze manifest does not carry the identity fields: {exc}"
        ) from exc
    if recomputed != recorded:
        raise ExternalFormalError(
            "the freeze manifest does not recompute to its recorded "
            f"external_freeze_id (recomputed {recomputed!r}, recorded "
            f"{recorded!r})"
        )


def _require_content_bound_freeze(freeze: Mapping[str, Any]) -> None:
    """Refuse a new TEST authorization for a version-only freeze manifest.

    A version-only identity binds the distribution name and version, not
    the implementation content. Two legal builds may share that identity
    while carrying different implementation bytes, so a version-only
    manifest cannot authorize a new TEST execution.

    This check reads the recorded fingerprint fields of the manifest. It
    does not use the file name, a date, or a version number. It runs
    before the TEST role file is opened, so a refused authorization reads
    no TEST row.

    The read-only validation of a historical manifest is unaffected:
    :func:`_require_freeze_identity` still recomputes the recorded
    identity from the manifest fields alone.
    """

    implementation = freeze.get("implementation_identity")
    if not isinstance(implementation, Mapping):
        raise ExternalFormalError(
            "the freeze manifest does not record an implementation identity"
        )
    kind = implementation.get("implementation_fingerprint_kind")
    scope = implementation.get("implementation_fingerprint_scope")
    value = implementation.get("implementation_fingerprint_value")
    if (
        kind == FINGERPRINT_KIND_DISTRIBUTION
        and scope == FINGERPRINT_SCOPE_DISTRIBUTION
        and value is None
    ):
        raise ExternalFormalError(
            "the freeze manifest records a version-only implementation "
            "identity; it does not bind the implementation content and "
            "cannot authorize a new TEST execution"
        )


def _manifest(
    run: FormalRun,
    provenance: AdapterProvenance,
    *,
    trace_hash: str,
    metric_json: str,
) -> dict[str, object]:
    implementation = _implementation_identity(provenance)
    identity = {
        "identity_version": EXTERNAL_EXPERIMENT_IDENTITY_VERSION,
        "dataset_logical_hash": run.dataset_logical_hash,
        "dataset_contract_hash": run.dataset_contract_hash,
        "implementation_hash": _implementation_hash(provenance),
        "implementation_identity": implementation,
        "config_hash": run.provenance.identity["config_hash"],
        "external_metric_semantics": EXTERNAL_METRIC_SEMANTICS,
        "phase_state_semantics_id": run.phase_state_semantics_id,
        "validation_verification_semantics_id": VERIFICATION_EXACT,
        "checkpoint_sha256": run.checkpoint_sha256,
        "checkpoint_format_id": provenance.identity["checkpoint_format_id"],
        "checkpoint_path": str(run.checkpoint_path),
        "valid_prediction_trace_hash": trace_hash,
        "valid_metric_evidence": metric_json,
    }
    identity["external_freeze_id"] = hashlib.sha256(
        _canonical_identity_json(identity).encode("utf-8")
    ).hexdigest()
    identity["descriptive_provenance"] = {
        "module_path": provenance.module_path,
        "source_mode": provenance.source_mode,
        "observed_module_sha256": provenance.observed_module_sha256,
        "formal_freeze_eligible": provenance.formal_freeze_eligible,
        "seed": run.config.get("seed"),
    }
    return identity


def _canonical_identity_json(identity: Mapping[str, object]) -> str:
    """Hash-bearing fields only. Paths and source mode are excluded."""

    implementation = _canonical_implementation_json(identity["implementation_identity"])  # type: ignore[arg-type]
    fields = (
        ("identity_version", _json_string(str(identity["identity_version"]))),
        ("dataset_logical_hash", _json_string(str(identity["dataset_logical_hash"]))),
        ("dataset_contract_hash", _json_string(str(identity["dataset_contract_hash"]))),
        ("implementation_hash", _json_string(str(identity["implementation_hash"]))),
        ("implementation_identity", implementation),
        ("config_hash", _json_string(str(identity["config_hash"]))),
        ("external_metric_semantics", _json_string(str(identity["external_metric_semantics"]))),
        ("phase_state_semantics_id", _json_string(str(identity["phase_state_semantics_id"]))),
        (
            "validation_verification_semantics_id",
            _json_string(str(identity["validation_verification_semantics_id"])),
        ),
        ("checkpoint_sha256", _json_string(str(identity["checkpoint_sha256"]))),
        ("checkpoint_format_id", _json_string(str(identity["checkpoint_format_id"]))),
        ("valid_prediction_trace_hash", _json_string(str(identity["valid_prediction_trace_hash"]))),
        ("valid_metric_evidence", str(identity["valid_metric_evidence"])),
    )
    return "{" + ",".join(f"{_json_string(key)}:{value}" for key, value in fields) + "}"


def _implementation_identity(provenance: AdapterProvenance) -> dict[str, Any]:
    family = _family(provenance.identity["adapter_contract_version"])
    body = {
        "adapter_contract_version": provenance.identity["adapter_contract_version"],
        "adapter_family": family,
        "module_name": provenance.identity["module_name"],
        "class_name": provenance.identity["class_name"],
        "distribution_name": provenance.identity["distribution_name"],
        "distribution_version": provenance.identity["distribution_version"],
        "implementation_fingerprint_kind": provenance.identity["implementation_fingerprint_kind"],
        "implementation_fingerprint_scope": provenance.identity["implementation_fingerprint_scope"],
        "implementation_fingerprint_value": provenance.identity["implementation_fingerprint_value"],
        "implementation_id": provenance.identity["implementation_id"],
        "checkpoint_format_id": provenance.identity["checkpoint_format_id"],
        "execution_semantics_id": provenance.identity["execution_semantics_id"],
        "traversal_id": provenance.identity["traversal_id"],
        "oov_state_semantics_id": provenance.identity["oov_state_semantics_id"],
    }
    return body


def _canonical_implementation_json(identity: Mapping[str, Any]) -> str:
    fields = []
    for key in _IMPLEMENTATION_KEYS:
        fields.append(f"{_json_string(key)}:{_json_optional(identity[key])}")
    return "{" + ",".join(fields) + "}"


def _implementation_hash(provenance: AdapterProvenance) -> str:
    return hashlib.sha256(
        _canonical_implementation_json(_implementation_identity(provenance)).encode("utf-8")
    ).hexdigest()


def _family(contract_version: str) -> str:
    if contract_version == PSYCHOMETRIC_STREAMING_CONTRACT:
        return "psychometric_streaming"
    if contract_version == NEURAL_BUNDLE_CONTRACT:
        return "neural_bundle"
    raise ExternalFormalError(f"unsupported contract {contract_version!r}")


def _verify_observed(root: Path, access: FileRead, roles: Sequence[str]):
    declaration = json.loads(access.read_text(root / DECLARATION_NAME))
    sealed = json.loads(access.read_text(root / LOGICAL_NAME))
    identity = _identity_from_document(sealed["dataset_logical_identity"])
    logical_hash = dataset_logical_hash(identity)
    if logical_hash != sealed["dataset_logical_hash"]:
        raise ExternalFormalError("sealed dataset logical hash does not match its document")
    contract_hash = _contract_for(declaration, logical_hash)
    if contract_hash != sealed["dataset_contract_hash"]:
        raise ExternalFormalError("sealed dataset contract hash does not match its document")
    roles_of = {str(split_id): str(role) for split_id, role in _pairs(declaration["split_roles"])}
    split_of = {role: split_id for split_id, role in roles_of.items()}
    stored = {split.split_id: split.logical_hash for split in identity.splits}
    for role in roles:
        split_id = split_of[role]
        rows = _read_jsonl(access.read_text(root / _ROLE_FILES[role]))
        if logical_split_hash(rows) != stored[split_id]:
            raise ExternalFormalError(f"{role} rows do not match the sealed split hash")
    return declaration, identity, logical_hash, contract_hash


def _require_test_commitment(identity: DatasetLogicalIdentity, declaration: Mapping[str, Any], rows) -> None:
    """Reject TEST rows whose hash or count differs from the sealed split."""

    split_of = {str(role): str(split_id) for split_id, role in _pairs(declaration["split_roles"])}
    split_id = split_of["test"]
    expected = next((split for split in identity.splits if split.split_id == split_id), None)
    observed_hash = logical_split_hash(rows)
    observed_count = len(rows)
    expected_hash = None if expected is None else expected.logical_hash
    expected_count = None if expected is None else expected.row_count
    if observed_hash != expected_hash or observed_count != expected_count:
        raise ExternalFormalError(
            "TEST split content mismatch; "
            f"expected logical_hash={expected_hash} row_count={expected_count}; "
            f"observed logical_hash={observed_hash} row_count={observed_count}"
        )


def _rows_for_role(root: Path, declaration: Mapping[str, Any], role: str, access: FileRead):
    split_of = {str(item_role): str(split_id) for split_id, item_role in _pairs(declaration["split_roles"])}
    split_id = split_of[role]
    rows = _read_jsonl(access.read_text(root / _ROLE_FILES[role]))
    foreign = [row.interaction_id for row in rows if row.split != split_id]
    if foreign:
        raise ExternalFormalError(f"{role} file contains another split: {foreign}")
    return rows


def _identity_for_rows(declaration, rows: tuple[Interaction, ...], root: Path, access: FileRead):
    from kclearner.data.logical_identity import hash_ordered_ids

    learners = _read_ids(access.read_text(root / "learner_ids.txt"))
    items = _read_ids(access.read_text(root / "item_ids.txt"))
    kcs = _read_ids(access.read_text(root / "kc_ids.txt"))
    ordered = _ordered_split_roles(declaration)
    grouped = {split_id: [] for split_id, _role in ordered}
    for row in rows:
        grouped[row.split].append(row)
    splits = tuple(
        SplitLogicalIdentity(split_id, logical_split_hash(tuple(grouped[split_id])), len(grouped[split_id]))
        for split_id, _role in ordered
    )
    return DatasetLogicalIdentity(
        dataset_id=str(declaration["dataset_id"]),
        protocol_id=str(declaration["protocol_id"]),
        preprocessing_version=str(declaration["preprocessing_version"]),
        cohort_hash=hash_ordered_ids(learners),
        splits=splits,
        item_vocabulary_hash=hash_ordered_ids(items),
        kc_vocabulary_hash=hash_ordered_ids(kcs),
    )


def _identity_from_document(payload: Mapping[str, Any]) -> DatasetLogicalIdentity:
    return DatasetLogicalIdentity(
        dataset_id=str(payload["dataset_id"]),
        protocol_id=str(payload["protocol_id"]),
        preprocessing_version=str(payload["preprocessing_version"]),
        cohort_hash=payload.get("cohort_hash"),
        splits=tuple(
            SplitLogicalIdentity(str(item["split_id"]), str(item["logical_hash"]), int(item["row_count"]))
            for item in payload["splits"]
        ),
        item_vocabulary_hash=payload.get("item_vocabulary_hash"),
        kc_vocabulary_hash=payload.get("kc_vocabulary_hash"),
    )


def _contract_for(declaration: Mapping[str, Any], logical_hash: str) -> str:
    return dataset_contract_hash(
        dataset_logical_hash_value=logical_hash,
        canonical_schema_version=str(declaration["canonical_schema_version"]),
        bundle_semantics_id=str(declaration["bundle_semantics_id"]),
        oov_representation_semantics_id=str(declaration["oov_representation_semantics_id"]),
        metric_mask_semantics=str(declaration["metric_mask_semantics"]),
        split_roles=_ordered_split_roles(declaration),
    )


def _ordered_split_roles(declaration: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    roles = {str(split_id): str(role) for split_id, role in _pairs(declaration["split_roles"])}
    return tuple((str(split_id), roles[str(split_id)]) for split_id in declaration["split_order"])


def _pairs(value: Any) -> tuple[tuple[str, str], ...]:
    if isinstance(value, dict):
        return tuple((str(key), str(item)) for key, item in value.items())
    return tuple((str(split_id), str(role)) for split_id, role in value)


def _require_phase_support(adapter: Any, phase_state_semantics_id: str) -> None:
    supported = tuple(getattr(adapter, "supported_phase_state_semantics", ()))
    if phase_state_semantics_id not in supported:
        raise ExternalFormalError(
            f"adapter does not declare compatibility with {phase_state_semantics_id!r}"
        )


def require_continue_replay_capability(
    adapter: Any,
    phase_state_semantics_id: str,
) -> None:
    """Fail fast unless the adapter can continue a replay on one instance.

    The phase-2 policy (``replay_valid_before_test_v1``) requires the
    adapter to continue a replay over the in-memory context that the
    VALID replay left behind. A neural adapter that declares the policy
    but does not implement ``continue_replay`` would otherwise fail
    *after* the TEST role file has been read and after the TEST commitment
    has already passed. That is the most expensive moment to discover a
    contract gap.

    The check is a declared optional capability, checked at the point of
    use. It is deliberately **not** implemented by adding
    ``continue_replay`` to the mandatory neural method surface: that tuple
    applies to every neural adapter, including the ones that never need
    the continuation.

    This function reads no file. It does not open the TEST role file, and
    it does not change the TEST authorization mechanism.
    """

    if phase_state_semantics_id != PHASE_REPLAY_VALID:
        return
    if getattr(adapter, "contract_version", None) != NEURAL_BUNDLE_CONTRACT:
        return
    if supports_capability(adapter, CAPABILITY_CONTINUE_REPLAY):
        return
    raise ExternalFormalError(
        "the selected phase policy "
        f"{phase_state_semantics_id!r} requires the adapter to continue a "
        "replay on the same instance, but the adapter does not declare the "
        f"{CAPABILITY_CONTINUE_REPLAY!r} capability. The TEST role file was "
        "not opened."
    )


def _validate_contract(
    adapter: Any,
    declaration: Mapping[str, Any],
    vocabulary: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Check the dataset contract before TRAIN starts.

    The view carries the vocabulary of the dataset that the formal
    execution will use, in canonical file order. An adapter that does not
    consume the vocabulary ignores those fields. An adapter that does
    consume it can compare its own mapping against the dataset.

    The view is read-only. It does not expose the interaction rows and it
    cannot open the TEST role file.
    """

    class _View:
        oov_representation_semantics_id = declaration["oov_representation_semantics_id"]
        learner_ids = ()
        item_ids = ()
        kc_ids = ()

    if vocabulary is not None:
        _View.learner_ids = tuple(vocabulary["learner_ids"])
        _View.item_ids = tuple(vocabulary["item_ids"])
        _View.kc_ids = tuple(vocabulary["kc_ids"])

    try:
        adapter.validate_dataset_contract(_View())
    except Exception as exc:
        raise ExternalFormalError(
            f"dataset OOV representation is incompatible; TRAIN was not started: {exc}"
        ) from exc


def _validate_vocabulary_binding(
    adapter: Any,
    config: Mapping[str, Any],
    vocabulary: Mapping[str, Sequence[str]],
) -> None:
    """Bind the adapter config to the dataset vocabulary before TRAIN.

    The native checkpoint stores the model dimensions but not the ordered
    vocabulary strings. A config whose dense index space differs from the
    dataset vocabulary would therefore restore a checkpoint into permuted
    learner, item, and knowledge component positions.

    The binding is only applied to adapters that opt into it. An adapter
    declares ``vocabulary_binding = "ordered"`` when its config carries an
    ordered vocabulary mapping. An adapter without that declaration is
    not required to name ``learner_ids``, ``item_ids``, or ``kc_ids``, and
    is not rejected for not naming them.
    """

    if getattr(adapter, "vocabulary_binding", None) != ORDERED_VOCABULARY_BINDING:
        return
    for key, expected in vocabulary.items():
        if key not in config:
            raise ExternalFormalError(
                f"adapter config must declare {key!r}; the formal run would "
                "otherwise use an unbound dense index space"
            )
        observed = config[key]
        if isinstance(observed, (str, bytes)) or not isinstance(observed, Sequence):
            raise ExternalFormalError(
                f"adapter config {key!r} must be a sequence of identifiers"
            )
        observed = tuple(str(value) for value in observed)
        if observed != tuple(expected):
            raise ExternalFormalError(
                f"adapter config {key!r} does not match the dataset "
                "vocabulary, including its order; the checkpoint would be "
                "restored into a permuted index space"
            )


def _vocabulary_of(root: Path, access: FileRead) -> dict[str, tuple[str, ...]]:
    """Read the ordered vocabulary of the formal directory.

    Only the three vocabulary files are opened. The interaction role
    files are not touched, so the TEST role file cannot be read here.
    """

    return {
        "learner_ids": _read_ids(access.read_text(root / "learner_ids.txt")),
        "item_ids": _read_ids(access.read_text(root / "item_ids.txt")),
        "kc_ids": _read_ids(access.read_text(root / "kc_ids.txt")),
    }


def _save_family_state(adapter: Any, path: Path) -> None:
    if adapter.contract_version == PSYCHOMETRIC_STREAMING_CONTRACT:
        adapter.save_state(path)
        return
    adapter.save_checkpoint(path)


def _restore_family_state(
    adapter: Any,
    path: Path,
    config: Mapping[str, Any] | None = None,
) -> None:
    """Restore the adapter state and check the restored configuration.

    The native checkpoint can carry hyperparameters that overwrite the
    configured ones. The check runs before any phase executes on the
    restored state, so a mismatch is rejected instead of being run
    through.
    """

    if adapter.contract_version == PSYCHOMETRIC_STREAMING_CONTRACT:
        adapter.load_state(path)
    else:
        adapter.load_checkpoint(path)
    if config is None:
        return
    try:
        check_restored_configuration(adapter, config)
    except AdapterContractError as exc:
        raise ExternalFormalError(
            f"the restored model does not run with the effective configuration: {exc}"
        ) from exc


def _files_read(access: FileRead) -> tuple[str, ...]:
    recorded = getattr(access, "names", None)
    if recorded is None:
        return ()
    return tuple(recorded)


def _read_jsonl(text: str) -> tuple[Interaction, ...]:
    if text == "":
        return ()
    rows = []
    for line in text.splitlines():
        if line == "":
            continue
        rows.append(Interaction.from_dict(json.loads(line)))
    return tuple(rows)


def _read_ids(text: str) -> tuple[str, ...]:
    if text == "":
        return ()
    return tuple(line for line in text.splitlines() if line != "")


def _write_jsonl(path: Path, rows: Sequence[Interaction]) -> None:
    path.write_text(
        "".join(json.dumps(row.to_dict(), ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _json_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _json_optional(value: Any) -> str:
    if value is None:
        return "null"
    return _json_string(str(value))


def _create_new(path: Path, document: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.incomplete.{uuid.uuid4().hex}")
    temporary.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        temporary.unlink(missing_ok=True)
        raise ExternalFormalError(f"external artifact already exists: {path}") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(temporary.read_text(encoding="utf-8"))
    finally:
        temporary.unlink(missing_ok=True)
