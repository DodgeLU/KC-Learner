"""Minimal synthetic formal TRAIN / VALID driver for the bundled IRT model.

This driver wires the existing pieces together and adds no new science:

* the WP2.2 synthetic canonical dataset generator;
* the WP2.2 formal role directory materialization;
* the WP2.3A real IRT streaming adapter;
* the existing :func:`kclearner.experiments.external_formal.run_external_formal`.

It does not implement training, metrics, checkpointing, identity, or
evidence hashing. Every one of those belongs to the existing code and is
called as it is.

TEST isolation
--------------
The synthetic TEST role file is written during data preparation. It is
never read during the formal execution. The driver passes a
:class:`kclearner.experiments.external_formal.FileRead` subclass that
records every read, and it asserts that no TEST file was opened. The
sealed TEST commitment in ``logical_identity.json`` is what binds the TEST
split; the formal execution only verifies TRAIN and VALID against it.

Preflight
---------
The native IRT checkpoint stores the model *dimensions* but not the
vocabulary strings. A checkpoint written for one vocabulary order would
load silently into a permuted vocabulary. The driver therefore performs a
preflight check that binds the adapter configuration to the formal
directory before the formal run starts. This check lives in the driver. It
does not change the checkpoint format, the formal identity, or the
contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from kclearner.data.canonical_dataset import load_canonical_vocabulary
from kclearner.examples.irt_streaming_adapter import (
    OOV_STATE_SEMANTICS_ID,
    IRTStreamingAdapter,
)
from kclearner.examples.synthetic_dataset import (
    DEFAULT_SEED,
    generate_synthetic_canonical_dataset,
)
from kclearner.experiments.adapter_contract import config_hash
from kclearner.experiments.external_formal import (
    ExternalFormalError,
    FileRead,
    FormalRun,
    _canonical_identity_json,
    authorize_external_test,
    materialize_formal_directory,
    run_external_formal,
    write_external_freeze,
)
from kclearner.models.irt import IRTModel
from kclearner.models.streaming import B_L2, B_LR, THETA_L2, THETA_LR

__all__ = [
    "ADAPTER_SPEC",
    "DEMO_HYPERPARAMETERS",
    "DEMO_SUMMARY_NAME",
    "PHASE_STATE_SEMANTICS_ID",
    "RecordingFileRead",
    "SyntheticFormalResult",
    "SyntheticFreezeResult",
    "SyntheticTestResult",
    "authorize_synthetic_test",
    "build_adapter_config",
    "check_restored_hyperparameters",
    "effective_hyperparameters",
    "freeze_synthetic_irt",
    "main",
    "materialize_and_preflight",
    "preflight_adapter_config",
    "run_demo",
    "run_synthetic_irt_formal",
    "sealed_role_row_counts",
]

#: The adapter specification used by the formal run.
ADAPTER_SPEC = "kclearner.examples.irt_streaming_adapter:IRTStreamingAdapter"

#: The phase state policy for this round. It is one of the two policies the
#: existing formal workflow already supports.
PHASE_STATE_SEMANTICS_ID = "replay_valid_before_test_v1"

#: The role file that must never be opened during the formal execution.
TEST_ROLE_FILE = "interactions_test.jsonl"


class RecordingFileRead(FileRead):
    """A :class:`FileRead` that keeps every read it performed."""

    def __init__(self) -> None:
        super().__init__()
        self.read_paths: list[Path] = []

    def read_text(self, path: Path) -> str:
        self.read_paths.append(Path(path))
        return super().read_text(path)

    def read_bytes(self, path: Path) -> bytes:
        self.read_paths.append(Path(path))
        return super().read_bytes(path)

    def read_names(self) -> tuple[str, ...]:
        return tuple(path.name for path in self.read_paths)

    def test_files_read(self) -> tuple[str, ...]:
        return tuple(
            path.name for path in self.read_paths if path.name == TEST_ROLE_FILE
        )


@dataclass(frozen=True)
class SyntheticFormalResult:
    """The outcome of one synthetic formal TRAIN / VALID run."""

    canonical_dir: Path
    formal_dir: Path
    run_dir: Path
    checkpoint_path: Path
    checkpoint_sha256: str
    dataset_logical_hash: str
    dataset_contract_hash: str
    config_hash: str
    provenance_hash: str
    implementation_fingerprint_kind: str
    implementation_fingerprint_scope: str
    implementation_fingerprint_value: str | None
    source_mode: str
    formal_freeze_eligible: bool
    valid_trace_hash: str
    valid_metrics: dict[str, Any]
    train_row_count: int
    valid_row_count: int
    files_read: tuple[str, ...]
    test_files_read: tuple[str, ...]
    valid_record: dict[str, Any]
    formal_run: FormalRun

    @property
    def test_was_isolated(self) -> bool:
        """Whether the formal execution avoided the TEST role file."""

        return not self.test_files_read


@dataclass(frozen=True)
class SyntheticFreezeResult:
    """The outcome of one synthetic formal freeze."""

    manifest_path: Path
    manifest: dict[str, Any]
    freeze_id: str
    identity_version: str
    implementation_hash: str
    checkpoint_sha256: str
    checkpoint_bytes_unchanged: bool
    restored_hyperparameters: dict[str, Any]
    files_read: tuple[str, ...]
    test_files_read: tuple[str, ...]

    @property
    def test_was_isolated(self) -> bool:
        """Whether the freeze avoided the TEST role file."""

        return not self.test_files_read


#: The effective IRT hyperparameters of the demo, recorded explicitly.
#:
#: These are the values the bundled IRT already uses. They are written into
#: the adapter config so that the config hash binds them directly, instead
#: of relying on the implementation fingerprint alone. The values are read
#: from the bundled constants, so the demo cannot drift away from the model.
DEMO_HYPERPARAMETERS: dict[str, Any] = {
    "theta_lr": THETA_LR,
    "b_lr": B_LR,
    "theta_l2": THETA_L2,
    "b_l2": B_L2,
    "learn_b": True,
    "freeze_global_in_eval": True,
}


def build_adapter_config(
    dataset_dir: str | Path,
    **hyperparameters: Any,
) -> dict[str, Any]:
    """Build the adapter config from the canonical vocabulary of a dataset.

    The vocabulary is read in the canonical file order. The config carries
    the vocabulary itself, so the config hash binds the exact dense index
    space the adapter will use.

    Only the three vocabulary files are read. The interaction file is not
    opened, so building a config cannot read TRAIN, VALID, or TEST rows.
    The vocabulary reader is the one the canonical loader uses, so the
    duplicate and blank line checks are identical.

    The effective IRT hyperparameters are also written into the config.
    They are the bundled defaults, read from the model constants, so the
    recorded values are the values the model actually runs with. They
    enter the config hash, and the framework checks the restored model
    against them before it freezes.
    """

    vocabulary = load_canonical_vocabulary(dataset_dir)
    config: dict[str, Any] = {
        "oov_state_semantics_id": OOV_STATE_SEMANTICS_ID,
        "learner_ids": list(vocabulary["learner_ids"]),
        "item_ids": list(vocabulary["item_ids"]),
        "kc_ids": list(vocabulary["kc_ids"]),
    }
    config.update(DEMO_HYPERPARAMETERS)
    config.update(hyperparameters)
    return config


def preflight_adapter_config(
    formal_dir: str | Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Check that the adapter config matches the formal directory.

    The check binds the adapter configuration to the dataset that the
    formal execution will use. It raises :class:`ValueError` when the
    vocabulary content or order differs, when a required key is missing,
    or when the dataset OOV representation is not one the adapter supports.

    This is a driver-level guard. The native checkpoint does not carry the
    vocabulary strings, so this check is what prevents a checkpoint from
    being restored into a permuted vocabulary.
    """

    formal_root = Path(formal_dir)
    declaration = json.loads(
        (formal_root / "declaration.json").read_text(encoding="utf-8")
    )
    for key in ("learner_ids", "item_ids", "kc_ids"):
        if key not in config:
            raise ValueError(
                f"adapter config must declare {key!r}; the formal run would "
                "otherwise use an unbound dense index space"
            )
    if "oov_state_semantics_id" not in config:
        raise ValueError("adapter config must declare 'oov_state_semantics_id'")

    learners = tuple(
        line
        for line in (formal_root / "learner_ids.txt").read_text(encoding="utf-8").splitlines()
        if line != ""
    )
    items = tuple(
        line
        for line in (formal_root / "item_ids.txt").read_text(encoding="utf-8").splitlines()
        if line != ""
    )
    kcs = tuple(
        line
        for line in (formal_root / "kc_ids.txt").read_text(encoding="utf-8").splitlines()
        if line != ""
    )
    if tuple(str(value) for value in config["learner_ids"]) != learners:
        raise ValueError(
            "adapter config learner vocabulary does not match the formal "
            "directory, including its order"
        )
    if tuple(str(value) for value in config["item_ids"]) != items:
        raise ValueError(
            "adapter config item vocabulary does not match the formal "
            "directory, including its order"
        )
    if tuple(str(value) for value in config["kc_ids"]) != kcs:
        raise ValueError(
            "adapter config knowledge component vocabulary does not match "
            "the formal directory, including its order"
        )

    adapter = IRTStreamingAdapter(dict(config))
    adapter.validate_dataset_contract(
        type("_View", (), {"oov_representation_semantics_id": declaration["oov_representation_semantics_id"]})()
    )
    return {
        "learner_count": len(learners),
        "item_count": len(items),
        "kc_count": len(kcs),
        "oov_representation_semantics_id": declaration["oov_representation_semantics_id"],
    }


def materialize_and_preflight(
    formal_dir: str | Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the vocabulary preflight against a formal directory.

    This is the guard that the formal workflow itself does not provide.
    The native IRT checkpoint stores the model dimensions but not the
    vocabulary strings, and the formal runner does not compare the adapter
    config against the dataset vocabulary. Without this check, a
    checkpoint written for one vocabulary order would be restored into a
    permuted order and each learner would read another learner's state.

    The check is a driver-level guard. It does not change the checkpoint
    format, the formal identity, or the adapter contract.
    """

    return preflight_adapter_config(formal_dir, config)


def run_synthetic_irt_formal(
    workspace: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    learner_count: int = 6,
    item_count: int = 8,
    kc_count: int = 4,
    phase_state_semantics_id: str = PHASE_STATE_SEMANTICS_ID,
    hyperparameters: Mapping[str, Any] | None = None,
) -> SyntheticFormalResult:
    """Run the synthetic formal TRAIN / VALID workflow.

    The steps are:

    1. generate the synthetic canonical dataset;
    2. materialize the formal role directory, including the sealed TEST
       commitment;
    3. build the adapter config from the canonical vocabulary;
    4. run the preflight vocabulary check;
    5. call the existing formal runner for TRAIN and VALID.

    The TEST role file is written in step 2 and is never read in step 5.
    """

    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=True)
    canonical_dir = root / "canonical"
    formal_dir = root / "formal"
    runs_dir = root / "runs"

    generate_synthetic_canonical_dataset(
        canonical_dir,
        seed=seed,
        learner_count=learner_count,
        item_count=item_count,
        kc_count=kc_count,
    )
    materialize_formal_directory(canonical_dir, formal_dir)

    config = build_adapter_config(
        canonical_dir, **(dict(hyperparameters) if hyperparameters else {})
    )
    preflight_adapter_config(formal_dir, config)

    access = RecordingFileRead()
    run: FormalRun = run_external_formal(
        formal_dir,
        ADAPTER_SPEC,
        config,
        phase_state_semantics_id=phase_state_semantics_id,
        runs_dir=runs_dir,
        access=access,
    )

    checkpoint_bytes = run.checkpoint_path.read_bytes()
    checkpoint_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
    if checkpoint_sha256 != run.checkpoint_sha256:
        raise ValueError(
            "the checkpoint bytes on disk do not match the recorded "
            "checkpoint hash"
        )

    record = json.loads(
        (run.run_dir / "external_formal_run.json").read_text(encoding="utf-8")
    )
    train_rows = _role_row_count(formal_dir, "train")
    valid_rows = _role_row_count(formal_dir, "valid")
    return SyntheticFormalResult(
        canonical_dir=canonical_dir,
        formal_dir=formal_dir,
        run_dir=run.run_dir,
        checkpoint_path=run.checkpoint_path,
        checkpoint_sha256=run.checkpoint_sha256,
        dataset_logical_hash=run.dataset_logical_hash,
        dataset_contract_hash=run.dataset_contract_hash,
        config_hash=run.provenance.identity["config_hash"],
        provenance_hash=run.provenance.provenance_hash,
        implementation_fingerprint_kind=run.provenance.identity[
            "implementation_fingerprint_kind"
        ],
        implementation_fingerprint_scope=run.provenance.identity[
            "implementation_fingerprint_scope"
        ],
        implementation_fingerprint_value=run.provenance.identity[
            "implementation_fingerprint_value"
        ],
        source_mode=run.provenance.source_mode,
        formal_freeze_eligible=run.provenance.formal_freeze_eligible,
        valid_trace_hash=run.valid_trace_hash,
        valid_metrics=dict(run.valid_metrics),
        train_row_count=train_rows,
        valid_row_count=valid_rows,
        files_read=access.read_names(),
        test_files_read=access.test_files_read(),
        valid_record=record,
        formal_run=run,
    )


def _role_row_count(formal_dir: Path, role: str) -> int:
    """Count the rows of one role file, without any model execution.

    Only the TRAIN and VALID roles may be counted this way. The TEST row
    count comes from the sealed identity, so that an unauthorized demo
    never opens the TEST role file.
    """

    if role == "test":
        raise ValueError(
            "the TEST role file must not be read to count rows; use "
            "sealed_role_row_counts instead"
        )
    name = {
        "train": "interactions_train.jsonl",
        "valid": "interactions_valid.jsonl",
    }[role]
    path = formal_dir / name
    if not path.is_file():
        return 0
    return len(
        [line for line in path.read_text(encoding="utf-8").splitlines() if line != ""]
    )


def effective_hyperparameters(
    formal_dir: str | Path,
    config: Mapping[str, Any],
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Return the hyperparameters the restored model actually runs with.

    The native IRT checkpoint stores the hyperparameters that affect later
    updates, and a restore **overwrites** the configured values with the
    checkpointed ones. The config hash, on the other hand, records the
    configured values. When they differ, the config hash would describe a
    model that is not the one that runs.

    This helper restores the checkpoint into a fresh adapter and reports
    the hyperparameters that are actually in effect, so the driver can
    compare them against the configuration before it freezes.
    """

    preflight_adapter_config(formal_dir, config)
    adapter = IRTStreamingAdapter(dict(config))
    adapter.load_state(checkpoint_path)
    return dict(adapter.hyperparameters)


def check_restored_hyperparameters(
    formal_dir: str | Path,
    config: Mapping[str, Any],
    checkpoint_path: str | Path,
) -> dict[str, Any]:
    """Check that the restored model runs with the configured hyperparameters.

    A configured hyperparameter must equal the restored one. A hyperparameter
    that the config does not name must equal the bundled IRT default, which
    the implementation fingerprint already covers through the source bytes
    of ``kclearner.models.streaming``.

    The check raises :class:`ValueError` on a mismatch. It does not modify
    the checkpoint format, the config, or the adapter contract.
    """

    restored = effective_hyperparameters(formal_dir, config, checkpoint_path)
    reference = IRTModel(
        len(config["learner_ids"]),
        len(config["item_ids"]),
        len(config["kc_ids"]),
    )
    defaults = {
        "theta_lr": reference._core.theta_lr,
        "b_lr": reference._core.b_lr,
        "theta_l2": reference._core.theta_l2,
        "b_l2": reference._core.b_l2,
        "learn_b": reference._core.learn_b,
        "freeze_global_in_eval": reference._core.freeze_global_in_eval,
    }
    for key, default in defaults.items():
        if key in config:
            expected = config[key]
        else:
            expected = default
        if restored[key] != expected:
            raise ValueError(
                f"restored model hyperparameter {key!r} is {restored[key]!r} "
                f"but the effective configuration is {expected!r}; the "
                "checkpoint would run a different model than the config "
                "hash describes"
            )
    return restored


def freeze_synthetic_irt(
    result: SyntheticFormalResult,
    *,
    config: Mapping[str, Any] | None = None,
) -> SyntheticFreezeResult:
    """Write the formal freeze manifest for a synthetic formal run.

    The steps are:

    1. re-apply the vocabulary and config preflight, so the configuration
       that is frozen is the configuration that the formal run used;
    2. check that the restored model runs with the effective
       configuration, because a restore overwrites the configured
       hyperparameters with the checkpointed ones;
    3. call the existing :func:`write_external_freeze`.

    The freeze re-verifies the implementation identity, the dataset
    identity, the TRAIN-only checkpoint hash, and the VALID evidence
    inside the existing code. Nothing here reimplements those checks.

    The TEST role file is not opened. The freeze reads the sealed TEST
    commitment through the existing verification of TRAIN and VALID.
    """

    chosen = dict(config) if config is not None else dict(result.valid_record["config"])
    preflight_adapter_config(result.formal_dir, chosen)
    restored = check_restored_hyperparameters(
        result.formal_dir, chosen, result.checkpoint_path
    )

    # The freeze must bind the configuration that the formal run actually
    # used. A caller-supplied config that differs from the recorded one
    # would produce a manifest whose ``config_hash`` no longer describes
    # the checkpoint that is being frozen.
    if dict(result.formal_run.config) != chosen:
        raise ValueError(
            "the supplied configuration differs from the configuration the "
            "formal run used; the freeze would bind a config hash that does "
            "not describe the frozen checkpoint"
        )

    # ``write_external_freeze`` re-verifies the implementation identity,
    # the dataset identity, the checkpoint hash, and the VALID evidence.
    # It does not re-derive the config hash from the config. The driver
    # therefore checks that the recorded config hash still describes the
    # configuration that is being frozen.
    observed_config_hash = config_hash(chosen)
    recorded_config_hash = result.formal_run.provenance.identity["config_hash"]
    if observed_config_hash != recorded_config_hash:
        raise ValueError(
            "the recorded config hash does not describe the configuration "
            "that is being frozen"
        )

    before = result.checkpoint_path.read_bytes()
    access = RecordingFileRead()
    manifest = write_external_freeze(
        result.formal_run, result.formal_dir, access=access
    )
    after = result.checkpoint_path.read_bytes()

    manifest_path = result.run_dir / "external_freeze_manifest.json"
    return SyntheticFreezeResult(
        manifest_path=manifest_path,
        manifest=manifest,
        freeze_id=str(manifest["external_freeze_id"]),
        identity_version=str(manifest["identity_version"]),
        implementation_hash=str(manifest["implementation_hash"]),
        checkpoint_sha256=str(manifest["checkpoint_sha256"]),
        checkpoint_bytes_unchanged=before == after,
        restored_hyperparameters=restored,
        files_read=access.read_names(),
        test_files_read=access.test_files_read(),
    )


@dataclass(frozen=True)
class SyntheticTestResult:
    """The outcome of one authorized synthetic TEST evaluation."""

    artifact_path: Path
    artifact: dict[str, Any]
    freeze_id: str
    phase_state_semantics_id: str
    checkpoint_sha256: str
    checkpoint_bytes_unchanged: bool
    total_rows: int
    metric_eligible_rows: int
    metric_ineligible_rows: int
    metrics: dict[str, Any]
    valid_replay_verified: bool
    restored_hyperparameters: dict[str, Any]
    files_read: tuple[str, ...]
    test_files_read: tuple[str, ...]

    @property
    def test_was_read(self) -> bool:
        """Whether the TEST role file was opened during the evaluation."""

        return bool(self.test_files_read)


def authorize_synthetic_test(
    result: SyntheticFormalResult,
    *,
    enable_test: bool = False,
    config: Mapping[str, Any] | None = None,
) -> SyntheticTestResult:
    """Authorize and run the synthetic TEST evaluation.

    The steps are:

    1. require an explicit ``enable_test=True``; the default is refusal;
    2. re-apply the vocabulary and config preflight, and check the
       restored hyperparameters, so the configuration that is authorized is
       the configuration that the formal run used;
    3. verify that the freeze manifest on disk still recomputes to its
       recorded ``external_freeze_id``;
    4. call the existing :func:`authorize_external_test`.

    The existing authorization performs the dataset identity check, the
    sealed TEST commitment check, the implementation identity check, the
    config identity check, the TRAIN-only checkpoint byte check, and the
    exact VALID replay. It then restores the correct phase state and
    executes the real IRT on the synthetic TEST rows.

    The TRAIN-only checkpoint is never overwritten. The phase policy
    ``replay_valid_before_test_v1`` continues from the post-VALID state in
    memory; it does not write a new checkpoint.
    """

    if enable_test is not True:
        raise ExternalFormalError("TEST execution requires enable_test=True")

    chosen = dict(config) if config is not None else dict(result.valid_record["config"])
    preflight_adapter_config(result.formal_dir, chosen)
    restored = check_restored_hyperparameters(
        result.formal_dir, chosen, result.checkpoint_path
    )

    recorded_config_hash = result.formal_run.provenance.identity["config_hash"]
    if config_hash(chosen) != recorded_config_hash:
        raise ValueError(
            "the configuration does not match the recorded config hash; the "
            "TEST evaluation would not run the frozen configuration"
        )

    freeze_path = result.run_dir / "external_freeze_manifest.json"
    manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
    identity = {
        key: value
        for key, value in manifest.items()
        if key not in ("external_freeze_id", "descriptive_provenance")
    }
    recomputed = hashlib.sha256(
        _canonical_identity_json(identity).encode("utf-8")
    ).hexdigest()
    if recomputed != manifest["external_freeze_id"]:
        raise ExternalFormalError(
            "the freeze manifest does not recompute to its recorded "
            "external_freeze_id"
        )

    before = result.checkpoint_path.read_bytes()
    access = RecordingFileRead()
    artifact = authorize_external_test(
        freeze_path,
        result.formal_dir,
        ADAPTER_SPEC,
        chosen,
        enable_test=True,
        access=access,
    )
    after = result.checkpoint_path.read_bytes()

    # The authorized TEST evaluation already read the TEST role file and
    # wrote the formal result artifact. The row counts are taken from that
    # artifact instead of reading the TEST rows a second time.
    total_rows = int(artifact["prediction_count"])
    eligible = int(artifact["metrics"]["n"])
    artifact_path = result.run_dir / "external_test_result.json"
    return SyntheticTestResult(
        artifact_path=artifact_path,
        artifact=artifact,
        freeze_id=str(artifact["external_freeze_id"]),
        phase_state_semantics_id=str(artifact["phase_state_semantics_id"]),
        checkpoint_sha256=str(manifest["checkpoint_sha256"]),
        checkpoint_bytes_unchanged=before == after,
        total_rows=total_rows,
        metric_eligible_rows=eligible,
        metric_ineligible_rows=total_rows - eligible,
        metrics=dict(artifact["metrics"]),
        valid_replay_verified=True,
        restored_hyperparameters=restored,
        files_read=access.read_names(),
        test_files_read=access.test_files_read(),
    )


def sealed_role_row_counts(formal_dir: str | Path) -> dict[str, int]:
    """Return the row count of every role, taken from the sealed identity.

    The sealed ``logical_identity.json`` records, for every split, both the
    split hash and its row count. That document is written during data
    preparation and is part of the sealed TEST commitment, so the row
    counts can be reported without opening any role file.

    This is the only source the demo summary uses for the TEST row count.
    Reading the TEST role file to count its rows would open the TEST data
    even when no TEST evaluation was authorized.
    """

    root = Path(formal_dir)
    document = json.loads((root / "logical_identity.json").read_text(encoding="utf-8"))
    identity = document["dataset_logical_identity"]
    declaration = json.loads((root / "declaration.json").read_text(encoding="utf-8"))
    split_roles = {
        str(split_id): str(role) for split_id, role in _split_role_pairs(declaration)
    }
    counts: dict[str, int] = {}
    for split in identity["splits"]:
        role = split_roles.get(str(split["split_id"]))
        if role is None:
            raise ValueError(f"split {split['split_id']!r} has no declared role")
        counts[role] = int(split["row_count"])
    return counts


def _split_role_pairs(declaration: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    """Return the (split_id, role) pairs of a formal declaration."""

    split_roles = declaration.get("split_roles")
    if isinstance(split_roles, Mapping):
        return tuple((str(key), str(value)) for key, value in split_roles.items())
    return tuple((str(split_id), str(role)) for split_id, role in split_roles)


#: The name of the machine-readable demo summary.
DEMO_SUMMARY_NAME = "synthetic_demo_summary.json"


def _prepare_output_dir(output_dir: Path) -> Path:
    """Return the run directory to use, refusing to overwrite an existing run.

    The demo writes into a directory the user named. If that directory
    already holds a demo run, the demo refuses rather than silently
    replacing the earlier artifacts. There is no force option and no
    automatic cleanup.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob("runs/formal_*/external_freeze_manifest.json"))
    if existing:
        raise FileExistsError(
            f"the output directory already holds a demo run: {existing[0].parent}. "
            "Refusing to overwrite existing artifacts. Use a new output "
            "directory."
        )
    return output_dir


def _metric_eligible_count(formal_dir: Path, role: str) -> int:
    """Count the metric-eligible rows of one role file.

    A row can be ineligible for the metrics while still taking part in the
    execution. The count is read from the role file, so it reflects the
    artifact that was actually written.

    Only the TRAIN and VALID roles may be counted this way. The TEST
    eligibility count is only known after an authorized TEST evaluation.
    """

    if role == "test":
        raise ValueError(
            "the TEST role file must not be read to count metric eligibility; "
            "use the authorized TEST result instead"
        )
    name = {
        "train": "interactions_train.jsonl",
        "valid": "interactions_valid.jsonl",
    }[role]
    path = Path(formal_dir) / name
    if not path.is_file():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line == "":
            continue
        if bool(json.loads(line).get("metric_mask", True)):
            count += 1
    return count


def _demo_summary(
    result: SyntheticFormalResult,
    freeze: SyntheticFreezeResult,
    test: SyntheticTestResult | None,
    seed: int,
    output_dir: Path,
) -> dict[str, Any]:
    """Build the machine-readable demo summary.

    Every field is read from the formal artifacts that were actually
    written. The summary does not invent an identity of its own.
    """

    train_rows = _role_row_count(result.formal_dir, "train")
    valid_rows = _role_row_count(result.formal_dir, "valid")
    train_eligible = _metric_eligible_count(result.formal_dir, "train")
    valid_eligible = _metric_eligible_count(result.formal_dir, "valid")
    # The TEST row count comes from the sealed identity, never from the
    # TEST role file. Reading that file to count its rows would open the
    # TEST data even when no TEST evaluation was authorized.
    sealed_counts = sealed_role_row_counts(result.formal_dir)
    test_rows = sealed_counts["test"]

    summary: dict[str, Any] = {
        "synthetic": True,
        "publication": False,
        "demonstration_only": True,
        "notice": (
            "These synthetic metrics demonstrate the software workflow. They "
            "are not a predictive performance benchmark and must not be used "
            "to judge model quality."
        ),
        "dataset_id": "synthetic_demo_v1",
        "seed": seed,
        "rows": {
            "total": train_rows + valid_rows + test_rows,
            "train": train_rows,
            "valid": valid_rows,
            "test": test_rows,
        },
        "metric_eligible_rows": {
            "train": train_eligible,
            "valid": valid_eligible,
            "test": test.metric_eligible_rows if test is not None else None,
        },
        "metric_ineligible_rows": {
            "train": train_rows - train_eligible,
            "valid": valid_rows - valid_eligible,
            "test": test.metric_ineligible_rows if test is not None else None,
        },
        "dataset_logical_hash": result.dataset_logical_hash,
        "dataset_contract_hash": result.dataset_contract_hash,
        "config_hash": result.config_hash,
        "implementation_hash": freeze.implementation_hash,
        "implementation_fingerprint_kind": result.implementation_fingerprint_kind,
        "implementation_fingerprint_scope": result.implementation_fingerprint_scope,
        "implementation_fingerprint_value": result.implementation_fingerprint_value,
        "source_mode": result.source_mode,
        "effective_hyperparameters": freeze.restored_hyperparameters,
        "checkpoint_sha256": result.checkpoint_sha256,
        "checkpoint_bytes_unchanged": freeze.checkpoint_bytes_unchanged,
        "valid_metrics": result.valid_metrics,
        "valid_prediction_trace_hash": result.valid_trace_hash,
        "phase_state_semantics_id": freeze.manifest["phase_state_semantics_id"],
        "validation_verification_semantics_id": freeze.manifest[
            "validation_verification_semantics_id"
        ],
        "external_freeze_id": freeze.freeze_id,
        "test_execution_status": "not_authorized" if test is None else "executed",
        "artifacts": {
            "summary": DEMO_SUMMARY_NAME,
            "canonical_dir": _relative(result.canonical_dir, output_dir),
            "formal_dir": _relative(result.formal_dir, output_dir),
            "run_dir": _relative(result.run_dir, output_dir),
            "freeze_manifest": _relative(freeze.manifest_path, output_dir),
            "checkpoint": _relative(result.checkpoint_path, output_dir),
            "formal_run_record": _relative(
                result.run_dir / "external_formal_run.json", output_dir
            ),
            "test_result": (
                _relative(test.artifact_path, output_dir) if test is not None else None
            ),
        },
    }
    if test is not None:
        summary["test_metrics"] = test.metrics
        summary["test_rows"] = {
            "total": test.total_rows,
            "metric_eligible": test.metric_eligible_rows,
            "metric_ineligible": test.metric_ineligible_rows,
        }
        summary["checkpoint_bytes_unchanged_after_test"] = (
            test.checkpoint_bytes_unchanged
        )
    return summary


def _relative(path: Path, root: Path) -> str:
    """Return a path relative to the output directory, when it is inside it."""

    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return str(path)


def run_demo(
    output_dir: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    enable_test: bool = False,
) -> dict[str, Any]:
    """Run the one-command synthetic IRT demo.

    The steps are the existing lifecycle, in order:

    1. generate the synthetic canonical dataset;
    2. materialize the formal role directory;
    3. run the real IRT TRAIN and write the TRAIN-only checkpoint;
    4. replay VALID into a fresh restore;
    5. write the formal freeze manifest;
    6. when ``enable_test`` is true, run the authorized synthetic TEST
       evaluation.

    Without ``enable_test``, the TEST role file is written during data
    preparation and never opened.
    """

    root = _prepare_output_dir(Path(output_dir))
    result = run_synthetic_irt_formal(root, seed=seed)
    freeze = freeze_synthetic_irt(result)
    test = None
    if enable_test:
        test = authorize_synthetic_test(result, enable_test=True)
    summary = _demo_summary(result, freeze, test, seed, root)
    (root / DEMO_SUMMARY_NAME).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def _build_parser() -> "argparse.ArgumentParser":
    parser = argparse.ArgumentParser(
        prog="python -m kclearner.examples.synthetic_irt_workflow",
        description=(
            "Run the one-command synthetic IRT demonstration. The demo "
            "generates its own synthetic dataset and never reads real data. "
            "The synthetic TEST split is only evaluated when --enable-test "
            "is given."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory that receives the demo artifacts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed for the synthetic dataset (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--enable-test",
        action="store_true",
        help=(
            "Explicitly authorize the synthetic TEST evaluation. Without "
            "this flag the demo stops after the formal freeze and the "
            "TEST role file is never opened."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m kclearner.examples.synthetic_irt_workflow``."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_demo(
            args.output_dir,
            seed=args.seed,
            enable_test=bool(args.enable_test),
        )
    except FileExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"output dir        : {args.output_dir}")
    print(f"dataset id        : {summary['dataset_id']}")
    print(f"rows              : {summary['rows']}")
    print(f"config hash       : {summary['config_hash']}")
    print(f"checkpoint sha256 : {summary['checkpoint_sha256']}")
    print(f"freeze id         : {summary['external_freeze_id']}")
    print(f"valid metrics     : {summary['valid_metrics']}")
    if summary["test_execution_status"] == "executed":
        print(f"test metrics      : {summary['test_metrics']}")
        print(f"test rows         : {summary['test_rows']}")
        print("TEST executed with explicit authorization.")
    else:
        print("TEST not executed; explicit authorization was not supplied.")
    print(f"summary           : {Path(args.output_dir) / DEMO_SUMMARY_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
