"""Real bundled IRT streaming adapter for the external formal workflow.

This adapter connects the **real** bundled :class:`kclearner.models.irt.IRTModel`
to the existing psychometric streaming adapter contract. It owns only the
traversal, the dense index mapping, and the bundle grouping. The IRT
mathematics, the predict-before-update bundle update, and the native
checkpoint format stay in the bundled model code and are not re-implemented
here.

What this adapter does
----------------------
* maps the canonical vocabulary to the dense index space the model needs;
* traverses the rows learner-major, with the learner-local order intact, so
  that one bundle is never split and two bundles of one learner are never
  merged;
* lets :class:`kclearner.models.streaming.LegacyEdNetStreamer` perform the
  bundle predict-before-update, so every row of one bundle is predicted from
  the same pre-bundle learner state and the state is committed once;
* returns one probability per row, aligned to the original input order;
* delegates the checkpoint to the native ``IRTModel`` state file.

What this adapter does not do
-----------------------------
* It does not drop metric-ineligible rows. ``metric_mask`` is a metric
  concern and it belongs to the generic runner, not to the adapter. Every
  row the contract allows to execute is executed and gets a prediction.
* It does not open TEST and it does not select splits.
* It does not reinterpret the dataset OOV representation. The dataset
  declares ``oov_representation_semantics_id``; this adapter declares its own
  ``oov_state_semantics_id``. The two are different things.

Vocabulary
----------
The vocabulary reaches this adapter through the adapter **config**, which is
the channel :func:`kclearner.experiments.adapter_contract.load_adapter`
already uses. The config carries ``learner_ids``, ``item_ids`` and
``kc_ids`` in the canonical file order. The dense indices are the positions
in that order. Nothing is re-sorted and no knowledge component is
re-numbered.

A learner, item, or knowledge component that is not in the declared
vocabulary is **rejected**. It is never mapped to index 0 and it is never
dropped.

Timestamps
----------
The canonical dataset does not declare a timestamp unit. This adapter passes
the stored numeric value through as integer milliseconds, which is what the
reference runner does with the EdNet timestamp column. The IRT model does
not consume timestamps numerically (``use_residual=False`` and ``eta_r=0``),
so this choice does not affect any probability.

Fingerprint
-----------
The implementation fingerprint covers the source files that determine the
model behavior, not only this wrapper:

* ``kclearner.examples.irt_streaming_adapter``
* ``kclearner.models.irt``
* ``kclearner.models.streaming``
* ``kclearner.models.state``
* ``kclearner.data.schema``

The fingerprint is the SHA-256 of a canonical JSON object that maps each
logical module name to the SHA-256 of that module's source bytes. It does
not contain an absolute path, a file modification time, or the run
directory, so it is stable across machines and across runs.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from kclearner.data.schema import Interaction
from kclearner.experiments.adapter_contract import (
    FINGERPRINT_SCOPE_COMPLETE,
    ORDERED_VOCABULARY_BINDING,
    PSYCHOMETRIC_STREAMING_CONTRACT,
    RESTORED_CONFIGURATION_EFFECTIVE,
)
from kclearner.models.irt import IRTModel
from kclearner.models.streaming import (
    B_L2,
    B_LR,
    THETA_L2,
    THETA_LR,
    StreamingRow,
)

__all__ = [
    "EXECUTION_SEMANTICS_ID",
    "IRTStreamingAdapter",
    "IRTAdapterError",
    "OOV_STATE_SEMANTICS_ID",
    "SUPPORTED_OOV_REPRESENTATIONS",
    "SUPPORTED_PHASE_STATE_SEMANTICS",
    "TRAVERSAL_ID",
]

#: The adapter's own OOV **state** policy. It is not the same field as the
#: dataset's OOV **representation** semantics.
OOV_STATE_SEMANTICS_ID = "reject_unknown_vocabulary_v1"

#: Dataset OOV representations this adapter can interpret. The dataset
#: declares how an out-of-vocabulary row is represented in the canonical
#: sequence; this adapter then refuses to execute such a row because the
#: dense index space cannot name it.
SUPPORTED_OOV_REPRESENTATIONS = ("row_retained_in_canonical_sequence_v1",)

#: Phase state policies this adapter supports. The workflow, not the
#: adapter, decides which instance and which checkpoint a phase starts from.
SUPPORTED_PHASE_STATE_SEMANTICS = (
    "independent_test_state_v1",
    "replay_valid_before_test_v1",
)

TRAVERSAL_ID = "learner_major_learner_local_order_v1"
EXECUTION_SEMANTICS_ID = "irt_bundle_predict_before_update_v1"

#: The native state format of the bundled IRT model.
CHECKPOINT_FORMAT_ID = "kclearner_ednet_streaming_state_v1"

#: Source modules whose bytes determine the model behavior. The names are
#: logical module names, never file system paths.
_FINGERPRINT_MODULES = (
    "kclearner.examples.irt_streaming_adapter",
    "kclearner.models.irt",
    "kclearner.models.streaming",
    "kclearner.models.state",
    "kclearner.data.schema",
)


class IRTAdapterError(ValueError):
    """The IRT adapter cannot run on the given input."""


class IRTStreamingAdapter:
    """Bundle the real IRT model behind the psychometric streaming contract.

    The adapter is constructed from a config mapping. The config must
    declare:

    ``oov_state_semantics_id``
        Required by the contract loader. Only
        :data:`OOV_STATE_SEMANTICS_ID` is implemented.
    ``learner_ids``, ``item_ids``, ``kc_ids``
        The canonical vocabulary, in canonical file order. These fix the
        dense index space.

    The IRT hyperparameters are optional. When a hyperparameter is absent,
    the bundled IRT default is used unchanged, so the adapter never
    silently changes the model semantics. When one is supplied it is
    recorded and reaches the model.
    """

    contract_version = PSYCHOMETRIC_STREAMING_CONTRACT
    implementation_id = "irt_streaming_bundled_v1"
    checkpoint_format_id = CHECKPOINT_FORMAT_ID
    traversal_id = TRAVERSAL_ID
    execution_semantics_id = EXECUTION_SEMANTICS_ID
    oov_state_semantics_id = OOV_STATE_SEMANTICS_ID
    fingerprint_coverage = FINGERPRINT_SCOPE_COMPLETE
    #: This adapter's config carries an ordered vocabulary mapping, so the
    #: formal workflow binds it against the dataset vocabulary.
    vocabulary_binding = ORDERED_VOCABULARY_BINDING
    #: A native restore overwrites the configured hyperparameters with the
    #: checkpointed ones, so the framework checks the restored values.
    restored_configuration = RESTORED_CONFIGURATION_EFFECTIVE
    supported_oov_representations = SUPPORTED_OOV_REPRESENTATIONS
    supported_phase_state_semantics = SUPPORTED_PHASE_STATE_SEMANTICS

    def __init__(self, config: Mapping[str, object]) -> None:
        if not isinstance(config, Mapping):
            raise IRTAdapterError("IRT adapter config must be a mapping")
        oov = config.get("oov_state_semantics_id")
        if oov != OOV_STATE_SEMANTICS_ID:
            raise IRTAdapterError(
                "IRTStreamingAdapter implements only oov state semantics "
                f"{OOV_STATE_SEMANTICS_ID!r}, got {oov!r}"
            )
        self.oov_state_semantics_id = str(oov)

        self._learner_ids = _require_id_list(config, "learner_ids")
        self._item_ids = _require_id_list(config, "item_ids")
        kc_ids = _require_id_list(config, "kc_ids", allow_empty=True)
        self._kc_tokens = tuple(str(token) for token in kc_ids)

        self._learner_index = {
            learner_id: index for index, learner_id in enumerate(self._learner_ids)
        }
        self._item_index = {
            item_id: index for index, item_id in enumerate(self._item_ids)
        }
        # The canonical knowledge-component token is a decimal integer. The
        # dense index is the position in the canonical vocabulary order. The
        # integer value itself is preserved as the lookup key.
        self._kc_index: dict[int, int] = {}
        for index, token in enumerate(self._kc_tokens):
            value = _canonical_kc_value(token)
            if value in self._kc_index:
                raise IRTAdapterError(
                    f"knowledge component {token!r} appears twice in the vocabulary"
                )
            self._kc_index[value] = index

        self._hyperparameters = {
            "theta_lr": _optional_float(config, "theta_lr", THETA_LR),
            "b_lr": _optional_float(config, "b_lr", B_LR),
            "theta_l2": _optional_float(config, "theta_l2", THETA_L2),
            "b_l2": _optional_float(config, "b_l2", B_L2),
            "learn_b": _optional_bool(config, "learn_b", True),
            "freeze_global_in_eval": _optional_bool(
                config, "freeze_global_in_eval", True
            ),
        }
        self._model = IRTModel(
            len(self._learner_ids),
            len(self._item_ids),
            len(self._kc_tokens),
            **self._hyperparameters,
        )        # One dense group id per (learner, bundle) pair. The pair, not the
        # bundle identifier alone, decides the group.
        self._group_ids: dict[tuple[str, str], int] = {}

    # -- introspection -------------------------------------------------

    @property
    def learner_index(self) -> dict[str, int]:
        """The learner identifier to dense student index mapping."""

        return dict(self._learner_index)

    @property
    def item_index(self) -> dict[str, int]:
        """The item identifier to dense problem index mapping."""

        return dict(self._item_index)

    @property
    def kc_index(self) -> dict[int, int]:
        """The canonical knowledge component value to dense tag index."""

        return dict(self._kc_index)

    @property
    def hyperparameters(self) -> dict[str, Any]:
        """The hyperparameters that reach the bundled IRT model."""

        return dict(self._hyperparameters)

    @property
    def model(self) -> IRTModel:
        """The live bundled IRT model instance."""

        return self._model

    # -- contract ------------------------------------------------------

    def validate_dataset_contract(self, dataset: object) -> None:
        """Check the dataset against this adapter before any execution.

        Only the dataset OOV **representation** is read here. The dataset
        OOV representation and the adapter OOV state policy are separate
        declarations.

        When the dataset exposes its vocabulary, it must match the
        configured vocabulary exactly, including its order. A different
        order would silently give a different dense index space.
        """

        representation = getattr(dataset, "oov_representation_semantics_id", None)
        if representation not in self.supported_oov_representations:
            raise IRTAdapterError(
                "unsupported dataset OOV representation "
                f"{representation!r}; this adapter supports "
                f"{self.supported_oov_representations}"
            )
        learners = getattr(dataset, "learner_ids", None)
        if learners is not None and tuple(learners) != self._learner_ids:
            raise IRTAdapterError(
                "dataset learner vocabulary does not match the configured "
                "vocabulary, including its order"
            )
        items = getattr(dataset, "item_ids", None)
        if items is not None and tuple(items) != self._item_ids:
            raise IRTAdapterError(
                "dataset item vocabulary does not match the configured "
                "vocabulary, including its order"
            )
        kcs = getattr(dataset, "kc_ids", None)
        if kcs is not None and tuple(str(token) for token in kcs) != self._kc_tokens:
            raise IRTAdapterError(
                "dataset knowledge component vocabulary does not match the "
                "configured vocabulary, including its order"
            )

    def execute_phase(
        self,
        rows: Sequence[Interaction],
        *,
        phase: str,
    ) -> tuple[tuple[str, float], ...]:
        """Execute one phase and return one probability per input row.

        The returned tuple has the same length and the same order as
        ``rows``. Each entry is ``(interaction_id, probability)``.
        """

        if phase not in ("train", "valid"):
            raise IRTAdapterError(
                f"phase must be 'train' or 'valid', got {phase!r}"
            )
        ordered = _traversal(rows)
        groups = _bundle_groups(ordered)
        streaming_rows: list[StreamingRow] = []
        for group in groups:
            group_id = self._group_id_for(group)
            group_timestamp = _group_last_timestamp_ms(group)
            for original_index, row in group:
                streaming_rows.append(
                    StreamingRow(
                        student_idx=self._student_index(row),
                        problem_idx=self._problem_index(row),
                        group_id=group_id,
                        correct=int(row.correct),
                        tag_idxs=self._tag_indexes(row),
                        interaction_id=row.interaction_id,
                        timestamp_ms=_timestamp_ms(row),
                        group_last_timestamp_ms=group_timestamp,
                    )
                )
        if not streaming_rows:
            return ()
        result = self._model.run_streaming(
            streaming_rows,
            phase="train" if phase == "train" else "eval",
        )
        if len(result.rows) != len(ordered):
            raise IRTAdapterError(
                f"model returned {len(result.rows)} traces for {len(ordered)} rows"
            )
        output: list[tuple[str, float] | None] = [None] * len(rows)
        for (original_index, row), trace in zip(ordered, result.rows):
            if trace.interaction_id != row.interaction_id:
                raise IRTAdapterError(
                    f"model trace {trace.interaction_id!r} does not match the "
                    f"ordered row {row.interaction_id!r}"
                )
            output[original_index] = (row.interaction_id, float(trace.probability))
        if any(item is None for item in output):
            raise IRTAdapterError("model did not return a probability for every row")
        return tuple(item for item in output if item is not None)

    def save_state(self, path: str | Path) -> None:
        """Write the native IRT state file.

        The bytes are exactly the native ``IRTModel`` state file. The
        native writer appends ``.npz`` to a path that does not already end
        in ``.npz``, so the file is written under a temporary ``.npz`` name
        and the bytes are then placed at the requested path. The content is
        unchanged and it is still readable by
        :meth:`kclearner.models.irt.IRTModel.load_state`.
        """

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary_name = tempfile.mkstemp(
            suffix=".npz", prefix="irt_state_", dir=str(target.parent)
        )
        os.close(handle)
        temporary = Path(temporary_name)
        try:
            self._model.save_state(temporary)
            target.write_bytes(temporary.read_bytes())
        finally:
            if temporary.exists():
                temporary.unlink()

    def load_state(self, path: str | Path) -> None:
        """Restore the native IRT state file into the bundled model."""

        restored = IRTModel.load_state(path)
        if restored._core.n_students != len(self._learner_ids):
            raise IRTAdapterError(
                "checkpoint student count does not match the configured "
                "learner vocabulary"
            )
        if restored._core.n_problems != len(self._item_ids):
            raise IRTAdapterError(
                "checkpoint problem count does not match the configured "
                "item vocabulary"
            )
        if restored._core.n_skills != len(self._kc_tokens):
            raise IRTAdapterError(
                "checkpoint skill count does not match the configured "
                "knowledge component vocabulary"
            )
        self._model = restored
        # The checkpoint carries the hyperparameters that affect later
        # updates. The restored model owns them, so the adapter reports
        # the restored values rather than the configured ones. The values
        # are plain Python scalars, so they compare and hash like the
        # configured ones.
        self._hyperparameters = {
            "theta_lr": float(restored._core.theta_lr),
            "b_lr": float(restored._core.b_lr),
            "theta_l2": float(restored._core.theta_l2),
            "b_l2": float(restored._core.b_l2),
            "learn_b": bool(restored._core.learn_b),
            "freeze_global_in_eval": bool(restored._core.freeze_global_in_eval),
        }

    # -- fingerprint ---------------------------------------------------

    def implementation_fingerprint(self) -> str:
        """Return the complete implementation fingerprint.

        The value covers the adapter module and every bundled model module
        that determines the model behavior. It is a pure function of the
        source bytes.
        """

        return _complete_fingerprint(_FINGERPRINT_MODULES)

    # -- restored configuration ----------------------------------------

    def effective_configuration(self) -> dict[str, Any]:
        """Return the hyperparameters the model actually runs with.

        After a native restore the model owns the checkpointed
        hyperparameters, not the configured ones. This reports what is in
        effect, so the framework can compare it against the config before
        the restored model executes a phase.
        """

        return dict(self._hyperparameters)

    @property
    def default_configuration(self) -> dict[str, Any]:
        """Return the bundled IRT defaults for the restored hyperparameters.

        A config that does not name a hyperparameter is compared against
        this value, so omitting one is not an error.
        """

        reference = IRTModel(
            len(self._learner_ids),
            len(self._item_ids),
            len(self._kc_tokens),
        )
        return {
            "theta_lr": reference._core.theta_lr,
            "b_lr": reference._core.b_lr,
            "theta_l2": reference._core.theta_l2,
            "b_l2": reference._core.b_l2,
            "learn_b": reference._core.learn_b,
            "freeze_global_in_eval": reference._core.freeze_global_in_eval,
        }

    # -- internals -----------------------------------------------------

    def _group_id_for(self, group: list[tuple[int, Interaction]]) -> int:
        first = group[0][1]
        key = (first.learner_id, first.bundle_id)
        existing = self._group_ids.get(key)
        if existing is not None:
            return existing
        new_id = len(self._group_ids)
        self._group_ids[key] = new_id
        return new_id

    def _student_index(self, row: Interaction) -> int:
        index = self._learner_index.get(row.learner_id)
        if index is None:
            raise IRTAdapterError(
                f"learner {row.learner_id!r} is not in the declared vocabulary"
            )
        return index

    def _problem_index(self, row: Interaction) -> int:
        index = self._item_index.get(row.item_id)
        if index is None:
            raise IRTAdapterError(
                f"item {row.item_id!r} is not in the declared vocabulary"
            )
        return index

    def _tag_indexes(self, row: Interaction) -> tuple[int, ...]:
        tags: list[int] = []
        for kc_id in row.kc_ids:
            index = self._kc_index.get(kc_id)
            if index is None:
                raise IRTAdapterError(
                    f"knowledge component {kc_id!r} is not in the declared "
                    "vocabulary"
                )
            tags.append(index)
        return tuple(tags)


def _require_id_list(
    config: Mapping[str, object],
    key: str,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if key not in config:
        raise IRTAdapterError(
            f"IRT adapter config must declare {key!r}; the adapter does not "
            "guess a vocabulary"
        )
    value = config[key]
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise IRTAdapterError(f"config {key!r} must be a sequence of identifiers")
    items = tuple(str(item) for item in value)
    if not allow_empty and not items:
        raise IRTAdapterError(f"config {key!r} must not be empty")
    if any(item.strip() == "" for item in items):
        raise IRTAdapterError(f"config {key!r} contains an empty identifier")
    if len(set(items)) != len(items):
        raise IRTAdapterError(f"config {key!r} contains a duplicate identifier")
    return items


def _canonical_kc_value(token: str) -> int:
    """Accept one canonical decimal integer token and return its value."""

    body = token[1:] if token.startswith("-") else token
    if body == "" or not body.isdigit():
        raise IRTAdapterError(
            f"knowledge component {token!r} is not a canonical decimal integer"
        )
    if body != "0" and body[0] == "0":
        raise IRTAdapterError(
            f"knowledge component {token!r} is not a canonical decimal integer"
        )
    return int(token)


def _optional_float(
    config: Mapping[str, object],
    key: str,
    default: float,
) -> float:
    if key not in config:
        return float(default)
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise IRTAdapterError(f"config {key!r} must be a number")
    return float(value)


def _optional_bool(
    config: Mapping[str, object],
    key: str,
    default: bool,
) -> bool:
    if key not in config:
        return bool(default)
    value = config[key]
    if not isinstance(value, bool):
        raise IRTAdapterError(f"config {key!r} must be a bool")
    return value


def _traversal(
    rows: Sequence[Interaction],
) -> list[tuple[int, Interaction]]:
    """Order the rows learner-major with the learner-local order intact.

    The rule matches
    :func:`kclearner.sequence.contract.replay_bundle_pre_state`: learner
    identifiers are ordered, and inside one learner the learner-local
    ``order`` is ascending. A bundle is contiguous under that order because
    the canonical contract keeps a bundle inside one learner.
    """

    return sorted(
        enumerate(rows),
        key=lambda pair: (pair[1].learner_id, pair[1].order),
    )


def _bundle_groups(
    ordered: Sequence[tuple[int, Interaction]],
) -> list[list[tuple[int, Interaction]]]:
    """Split the ordered rows into contiguous bundles."""

    groups: list[list[tuple[int, Interaction]]] = []
    for entry in ordered:
        row = entry[1]
        if groups and groups[-1][0][1].learner_id == row.learner_id and groups[-1][0][1].bundle_id == row.bundle_id:
            groups[-1].append(entry)
            continue
        groups.append([entry])
    return groups


def _timestamp_ms(row: Interaction) -> int:
    """Return the row timestamp as integer milliseconds."""

    if row.timestamp is None:
        return 0
    return int(row.timestamp)


def _group_last_timestamp_ms(
    group: Sequence[tuple[int, Interaction]],
) -> int:
    """Return the last timestamp of one bundle."""

    stamps = [_timestamp_ms(row) for _index, row in group]
    return max(stamps)


def _complete_fingerprint(module_names: Sequence[str]) -> str:
    """Hash the source bytes of the modules that determine the behavior."""

    entries: dict[str, str] = {}
    for module_name in module_names:
        module = importlib.import_module(module_name)
        file_name = getattr(module, "__file__", None)
        if not isinstance(file_name, str) or file_name == "":
            raise IRTAdapterError(
                f"module {module_name!r} has no source file; a complete "
                "implementation fingerprint cannot be computed"
            )
        source = Path(file_name)
        if not source.is_file():
            raise IRTAdapterError(
                f"module {module_name!r} has no readable source file; a "
                "complete implementation fingerprint cannot be computed"
            )
        entries[module_name] = hashlib.sha256(source.read_bytes()).hexdigest()
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
