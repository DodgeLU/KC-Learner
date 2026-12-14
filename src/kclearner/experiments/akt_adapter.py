"""AKT bundle adapter: cross-phase state continuation and tie-group masking.

Scope
-----
This module implements the *engineering mechanism* that WP4-A-R2-Final-R1
specifies for the AKT family:

* the adapter keeps a per-learner history context in memory;
* the TRAIN-only checkpoint carries the weights, the effective
    10|  configuration, the declared semantic parameters and the TRAIN-side
  history tail;
* ``continue_replay`` continues over that in-memory context;
* a tie group (equal canonical ``step_time`` within one learner) is
  predicted with **masked response slots**, so that no member of the group
  can see another member's observed response.

It does not select any pending scientific parameter. Every scientific
choice the mechanism depends on is an **explicit configuration value**. A
missing value is a fail-closed error, never a silent default.
    20|
==========================  =========================================
pending scientific item     engineering handling in this module
==========================  =========================================
P-01 phase policy           framework-owned; the adapter only
                            declares the policies it supports
P-04 history window         required explicit ``context_window``
P-09 missing-time policy    required explicit ``missing_time_policy``
P-10 tie / bundle policy    required explicit ``tie_policy``; the
    30|                            placeholder token is required explicitly
                            and is never chosen by this module
D1  multi-KC policy         required explicit ``multi_kc_policy``
D7 / P-12 coverage          the adapter supplies a content
                            fingerprint over its own module, the
                            third-party module and the declared
                            semantic parameters
D8  hyperparameters         required explicit top-level values
E-8' clock equivalence      the adapter consumes the **declared**
                            authoritative temporal field as given and
                            never merges two source time fields
    40|canonical problem key       the adapter binds no problem-instance
                            identity of its own; item indices come
                            from the explicitly supplied ordered
                            vocabulary
==========================  =========================================

WP4-C-A1 additions
-------------------
WP4-C-A1 makes two contracts **explicit** that WP4-B2-R1 could only record as
blocked:

* the **authoritative temporal field**. The adapter must name the field it
  consumes (``temporal_field``). The canonical authoritative field is
  ``step_time``; it is consumed through :class:`AKTRow`, which carries the
  resolved ``step_time`` value next to the canonical
  :class:`~kclearner.data.schema.Interaction`. The adapter never falls back
  to ``timestamp`` on its own: ``timestamp`` is consumed only when it is
  *explicitly declared* as the temporal field. The preparation's own
  fallback clock is never substituted by the adapter, and a source row
  index is never a temporal assertion;
* the **composite KC representation** (D1 / P-05 / P-06). A row carries its
  *atomic* KC identities; the adapter applies the unordered-set projection
  (:func:`project_unordered_set`), removes duplicate atomic identities,
  serializes the composite token with the registered length-prefixed
  encoding (:func:`composite_token`), and looks the composite up in the
  **declared ordered composite vocabulary**, whose order is verified to be
  ``STRUCTURAL_NUMERIC_ORDER``. An unknown composite is handled by an
  **explicit** policy and is never silently dropped.

One interaction stays one response target: a multi-KC interaction is never
expanded into several labels, and the item identity stays separate from the
KC identity.

The adapter never opens a data file. It receives rows and returns
probabilities.

Tie-group construction
    50|----------------------
AKT's own forward pass is causal over the sequence it is given: the
prediction at position *j* is produced from the question at position *j*
and the *qa* encodings of the positions strictly before *j*. AKT never
lets a position see its own response.

The adapter therefore builds the input sequence itself, following
WP4-A-R2-Final-R1 §3.3:

* every context entry and every current row occupies one position;
* the **response slot** of every member of a tie group is replaced by the
  declared placeholder token, so that no member of the group can read
  another member's observed response;
* every response strictly before the tie group stays true;
* the tie group is read out in **one forward pass**, and only after that
  pass are the observed responses of the group appended to the context.

Equal ``step_time`` is treated as **unresolved precedence**, not as
simultaneity and not as a bundle. ``bundle_id`` is never consulted: the
adapter groups by the declared temporal field alone, so simultaneous bundle
membership is never inferred from timestamps.
"""

from __future__ import annotations

import bisect
import contextlib
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence, Union

from kclearner.data.algebra2005_canonical import (
    COMPOSITE_POLICY_ID,
    composite_token,
    project_unordered_set,
    structural_numeric_sort_key,
)
from kclearner.data.schema import Interaction
from kclearner.experiments.adapter_contract import (
    FINGERPRINT_SCOPE_COMPLETE,
    NEURAL_BUNDLE_CONTRACT,
    ORDERED_VOCABULARY_BINDING,
    RESTORED_CONFIGURATION_EFFECTIVE,
)

AKT_CHECKPOINT_FORMAT_ID = "kclearner_akt_bundle_checkpoint_v2"
AKT_EXECUTION_SEMANTICS_ID = "akt_teacher_forced_tie_masked_slots_v2"
AKT_IMPLEMENTATION_ID = "kclearner_akt_bundle_adapter_v2"

#: The format of the **recovery** checkpoint. It is a distinct format
#: from the TRAIN-only checkpoint, because it carries the optimizer state
#: and the random state, which the TRAIN-only checkpoint deliberately
#: does not.
AKT_RECOVERY_CHECKPOINT_FORMAT_ID = "kclearner_akt_recovery_checkpoint_v1"

#: Tie policies the mechanism can execute. The *selection* is P-10 and is
#: not made here; the adapter only executes the declared one.
TIE_POLICY_EQUAL_STEP_TIME = "equal_step_time_within_learner_v1"
TIE_POLICY_NONE = "none"
TIE_POLICIES = (TIE_POLICY_EQUAL_STEP_TIME, TIE_POLICY_NONE)

#: P-09 handling. ``retain`` cannot be executed without inventing a clock,
#: so it is declared and refused rather than silently approximated.
MISSING_TIME_EXCLUDE = "exclude_from_sequential_eligibility"
MISSING_TIME_RETAIN = "retain"
MISSING_TIME_POLICIES = (MISSING_TIME_EXCLUDE, MISSING_TIME_RETAIN)

#: D1 handling. Both values are executable; neither is selected here.
MULTI_KC_FIRST = "first_kc"
MULTI_KC_REJECT = "reject"
MULTI_KC_POLICIES = (MULTI_KC_FIRST, MULTI_KC_REJECT)

#: D1 in the composite representation. A multi-KC row is projected onto one
#: composite concept; it is never reduced to its first atomic identity and
#: never expanded into several response targets.
MULTI_KC_COMPOSITE = "composite_unordered_set_v1"
MULTI_KC_POLICIES = (MULTI_KC_FIRST, MULTI_KC_REJECT, MULTI_KC_COMPOSITE)

#: The authoritative temporal fields the adapter can consume. The field is
#: always declared explicitly. There is no implicit fallback: a row that
#: does not carry the declared field is a validation error.
TEMPORAL_FIELD_STEP_TIME = "step_time"
TEMPORAL_FIELD_TIMESTAMP = "timestamp"
TEMPORAL_FIELDS = (TEMPORAL_FIELD_STEP_TIME, TEMPORAL_FIELD_TIMESTAMP)

#: How the row's ``kc_ids`` field is interpreted.
#:
#: ``atomic_indices``
#:     The row carries the **atomic** KC identities. The adapter applies the
#:     approved unordered-set projection and looks the composite up in the
#:     declared composite vocabulary. This is the WP4-C-A1 representation.
#: ``composite_indices``
#:     The row already carries a **composite** index, because the upstream
#:     preparation projected it. The adapter consumes the index as it is.
KC_INPUT_MODE_ATOMIC_INDICES = "atomic_indices"
KC_INPUT_MODE_COMPOSITE_INDICES = "composite_indices"
KC_INPUT_MODES = (KC_INPUT_MODE_ATOMIC_INDICES, KC_INPUT_MODE_COMPOSITE_INDICES)

#: How an unknown composite concept is handled.
#: ``reject``
#:     The adapter refuses the row. This is the fail-closed default.
#: ``reserved_index``
#:     The row is bound to the reserved out-of-vocabulary concept index.
COMPOSITE_OOV_REJECT = "reject"
COMPOSITE_OOV_RESERVED_INDEX = "reserved_index"
COMPOSITE_OOV_POLICIES = (COMPOSITE_OOV_REJECT, COMPOSITE_OOV_RESERVED_INDEX)

#: Checkpoint formal marker. ``NON_FORMAL`` is the fail-closed default:
#: an artifact is never formal-looking unless it was declared so.
FORMAL_STATUS_FORMAL = "FORMAL"
FORMAL_STATUS_NON_FORMAL = "NON_FORMAL"
FORMAL_STATUSES = (FORMAL_STATUS_FORMAL, FORMAL_STATUS_NON_FORMAL)

SUPPORTED_OOV_REPRESENTATION = "row_retained_in_canonical_sequence_v1"
SUPPORTED_OOV_STATE = "retain_and_replay_v1"

#: The optional capability the framework checks before it opens TEST.
DECLARED_CAPABILITIES = ("continue_replay",)

_HYPERPARAMETER_KEYS = (
    "d_model",
    "n_blocks",
    "num_attn_heads",
    "d_ff",
    "dropout",
    "learning_rate",
    "epochs",
    "seed",
)

#: The optional training-loop parameter that declares how many forward
#: blocks share one optimizer step.
#:
#: ``0``
#:     One optimizer step per **epoch** -- the WP4-C-A2 recipe. The
#:     gradient is accumulated over every block of the epoch and the step
#:     is taken once, at the end. This is the value the parameter takes
#:     when it is absent.
#:
#: ``n > 0``
#:     One optimizer step per group of ``n`` blocks. The final
#:     incomplete group is updated as well, so every block of the epoch
#:     contributes to exactly one optimizer step.
#:
#: The parameter is **optional**. When it is absent the adapter keeps
#: the WP4-C-A2 behaviour, so an existing configuration and an existing
#: checkpoint stay valid. When it is present it is part of the declared
#: semantic parameters and therefore part of the implementation
#: fingerprint.
GRADIENT_ACCUMULATION_KEY = "gradient_accumulation_blocks"

#: The value that reproduces the WP4-C-A2 per-epoch optimizer step.
#:
#: The value is ``0`` and not ``1`` because a group of one block would
#: take one optimizer step per *block*, which is a different recipe from
#: the WP4-C-A2 per-epoch step. ``0`` names the per-epoch schedule
#: explicitly.
GRADIENT_ACCUMULATION_EPOCH = 0

#: The maximum number of the **current role's own rows** that one forward
#: block may carry.
#:
#: The parameter is **optional**. When it is absent, or when it is ``0``,
#: the role's rows of one learner are placed in a single forward block, which
#: is the pre-WP4-D1 behaviour.
#:
#: The bound exists because the forward block is one learner, and a learner
#: can carry thousands of rows. The attention cost of a block grows with the
#: **square** of its sequence length, so an unbounded block needs a memory
#: peak that the machine may not be able to provide. The bound is part of the
#: declared semantic parameters and therefore part of the implementation
#: fingerprint.
BLOCK_ROWS_KEY = "max_block_rows"

#: The value that leaves the block's own rows unbounded.
BLOCK_ROWS_UNLIMITED = 0


class AKTAdapterError(ValueError):
    """The AKT adapter cannot run with the supplied configuration."""


@dataclass(frozen=True)
class AKTRow:
    """One canonical interaction together with its authoritative time.

    The canonical :class:`~kclearner.data.schema.Interaction` schema
    carries a single ``timestamp`` field, and the WP4-B2 staging writes
    ``None`` into it. The authoritative temporal field of the WP4-B2
    contract is ``step_time``. :class:`AKTRow` binds the two together
    without changing the canonical schema: the interaction keeps its own
    fields, and ``step_time`` carries the resolved authoritative value.

    ``step_time`` is the value of the *resolved* ``step_time`` of the
    preparation rule. The adapter never derives it, never merges it with
    another clock, and never substitutes a fallback clock of its own.
    """

    interaction: Interaction
    step_time: float | None

    def __post_init__(self) -> None:
        if self.step_time is not None and (
            isinstance(self.step_time, bool)
            or not isinstance(self.step_time, (int, float))
        ):
            raise TypeError(
                "step_time must be int, float, or None, "
                f"got {type(self.step_time).__name__}"
            )

    @property
    def interaction_id(self) -> str:
        return self.interaction.interaction_id

    @property
    def learner_id(self) -> str:
        return self.interaction.learner_id

    @property
    def item_id(self) -> str:
        return self.interaction.item_id

    @property
    def correct(self) -> int:
        return self.interaction.correct

    @property
    def kc_ids(self) -> tuple[int, ...]:
        return self.interaction.kc_ids

    @property
    def order(self) -> int:
        return self.interaction.order

    @property
    def bundle_id(self) -> str:
        return self.interaction.bundle_id

    @property
    def timestamp(self) -> float | None:
        return self.interaction.timestamp


Row = Union[Interaction, AKTRow]


class _Entry:
    """One committed context entry."""

    __slots__ = ("concept", "response", "item", "timestamp")

    def __init__(self, concept: int, response: int, item: int, timestamp: float) -> None:
        self.concept = concept
        self.response = response
        self.item = item
        self.timestamp = timestamp


class _HistoryIndex(list):
    """The committed entries of one learner, with an indexed temporal lookup.

    The list content is the committed history in **commit order**. The
    class additionally maintains the same history in **clock order**, so
    that the entries that are admissible for a prediction at a given clock
    can be found with a binary search instead of a full scan of the
    history.

    The committed history is **not** trimmed to ``context_window`` when it
    is written. A chronological holdout can place a later role's target
    *before* the tail of the TRAIN history in time, and the entries that
    are admissible for such a target are the ones *before* it. Trimming
    the committed history globally to its tail discards exactly those
    entries, so the history is retained in full.

    The ``context_window`` bound is applied **after** the temporal
    admissibility filter, not before it. The bound is on the *admissible*
    committed history of a prediction: the most recent ``context_window``
    committed entries whose authoritative clock is not later than the
    clock of the row being predicted.

    The clock index is rebuilt **lazily**, on the first lookup after the
    history grew. The commit path therefore costs an append, and the
    rebuild is paid once per planning pass rather than once per commit.
    """

    __slots__ = ("_keys", "_ordered", "_dirty")

    def __init__(self, entries: Sequence[_Entry] = ()) -> None:
        super().__init__()
        self._keys: list[tuple[float, int]] = []
        self._ordered: list[_Entry] = []
        self._dirty = False
        for entry in entries:
            super().append(entry)
        if len(self):
            self._dirty = True

    def append(self, entry: _Entry) -> None:
        """Append one committed entry."""

        super().append(entry)
        self._dirty = True

    def _rebuild(self) -> None:
        """Rebuild the clock index from the committed history.

        The commit order is the tie-break of the index, so two entries
        that carry the same clock keep their commit order.
        """

        self._keys = [
            (float(entry.timestamp), position)
            for position, entry in enumerate(self)
        ]
        self._ordered = list(self)
        order = sorted(range(len(self)), key=lambda position: self._keys[position])
        self._keys = [self._keys[position] for position in order]
        self._ordered = [self._ordered[position] for position in order]
        self._dirty = False

    def ordered_entries(self) -> list[_Entry]:
        """The committed entries in clock order."""

        if self._dirty:
            self._rebuild()
        return list(self._ordered)

    def clone(self) -> "_HistoryIndex":
        """An independent copy of this history.

        The training loop restores the pre-training history before every
        epoch. The restore must be a **copy**, otherwise committing an
        epoch's rows would mutate the saved pre-training history and the
        next epoch would plan against a context that already holds the
        previous epoch's responses.
        """

        copy = _HistoryIndex()
        list.extend(copy, self)
        if self._dirty:
            copy._dirty = True
        else:
            copy._keys = list(self._keys)
            copy._ordered = list(self._ordered)
        return copy

    def admissible(
        self, timestamp: float, limit: int
    ) -> tuple[list[_Entry], int, int]:
        """The entries a prediction at ``timestamp`` may read.

        The first returned value holds the most recent ``limit`` committed
        entries whose authoritative clock is **not later** than
        ``timestamp``, ordered by clock. The second returned value is the
        number of admissible committed entries that the ``limit`` bound
        **withheld** -- the ones that are admissible in time but too old
        to be retained. The third returned value is the number of
        committed entries that are **not** admissible at all, because
        their clock is later: a future observation for that prediction.

        The lookup is a binary search over the clock index, so the cost
        does not grow with the size of the retained history.
        """

        if self._dirty:
            self._rebuild()
        count = len(self._keys)
        if count == 0:
            return [], 0, 0
        target = float(timestamp)
        # The upper bound of the target clock: every index below it has a
        # clock that is not later than the target.
        bound = bisect.bisect_right(self._keys, (target, float("inf")))
        future = count - bound
        if bound == 0:
            return [], 0, future
        start = bound - int(limit)
        if start < 0:
            start = 0
        return list(self._ordered[start:bound]), start, future


def _history_index(value: Any) -> _HistoryIndex:
    """The indexed view of one learner's committed history."""

    if isinstance(value, _HistoryIndex):
        return value
    return _HistoryIndex(value or ())


class _Block:
    """One forward-pass unit: a tie group, or a run of ordinary rows.

    ``times`` holds the authoritative temporal value of every row in
    ``rows``, in the same order, so that a committed context entry keeps
    the clock it was scored under.
    """

    __slots__ = ("learner", "rows", "times", "masked", "mask_timestamps", "context")

    def __init__(
        self,
        learner: str,
        rows: list[Interaction],
        times: list[float],
        masked: bool,
        mask_timestamps: frozenset[float],
        context: list[_Entry],
    ) -> None:
        self.learner = learner
        self.rows = rows
        self.times = times
        self.masked = masked
        self.mask_timestamps = mask_timestamps
        self.context = context


class AKTBundleAdapter:
    """Teacher-forced AKT with a per-learner history context.

    AKT has no persistent per-learner vector, so "state continuation"
    means "the adapter keeps the sequence and feeds it to the next
    forward pass".
    """

    contract_version = NEURAL_BUNDLE_CONTRACT
    implementation_id = AKT_IMPLEMENTATION_ID
    checkpoint_format_id = AKT_CHECKPOINT_FORMAT_ID
    recovery_checkpoint_format_id = AKT_RECOVERY_CHECKPOINT_FORMAT_ID
    traversal_id = "recorded_split_order"
    execution_semantics_id = AKT_EXECUTION_SEMANTICS_ID
    fingerprint_coverage = FINGERPRINT_SCOPE_COMPLETE
    vocabulary_binding = ORDERED_VOCABULARY_BINDING
    restored_configuration = RESTORED_CONFIGURATION_EFFECTIVE
    supported_oov_representations = (SUPPORTED_OOV_REPRESENTATION,)
    supported_phase_state_semantics = (
        "independent_test_state_v1",
        "replay_valid_before_test_v1",
    )
    declared_capabilities = DECLARED_CAPABILITIES

    def __init__(self, config: Mapping[str, Any]) -> None:
        oov = config.get("oov_state_semantics_id")
        if oov != SUPPORTED_OOV_STATE:
            raise AKTAdapterError(
                "AKTBundleAdapter implements only oov state semantics "
                f"{SUPPORTED_OOV_STATE!r}, got {oov!r}"
            )
        self.oov_state_semantics_id = str(oov)

        self.formal_status = str(
            config.get("formal_status", FORMAL_STATUS_NON_FORMAL)
        )
        if self.formal_status not in FORMAL_STATUSES:
            raise AKTAdapterError(
                f"formal_status must be one of {FORMAL_STATUSES}, "
                f"got {self.formal_status!r}"
            )
        self.context_window = _require_positive_int("context_window", config)
        self.tie_policy = _require_choice("tie_policy", config, TIE_POLICIES)
        self.multi_kc_policy = _require_choice(
            "multi_kc_policy", config, MULTI_KC_POLICIES
        )
        self.missing_time_policy = _require_choice(
            "missing_time_policy", config, MISSING_TIME_POLICIES
        )
        if self.missing_time_policy == MISSING_TIME_RETAIN:
            raise AKTAdapterError(
                "missing_time_policy 'retain' would place a row with no "
                "step_time into the learner's sequence, which requires an "
                "invented clock. It is declared and refused; "
                "'exclude_from_sequential_eligibility' is executable."
            )
        if self.tie_policy == TIE_POLICY_EQUAL_STEP_TIME:
            token = config.get("tie_placeholder_response_token")
            if token is None:
                raise AKTAdapterError(
                    "tie_policy 'equal_step_time_within_learner_v1' requires an "
                    "explicit tie_placeholder_response_token; the adapter does "
                    "not choose one"
                )
            if isinstance(token, bool) or not isinstance(token, int):
                raise AKTAdapterError("tie_placeholder_response_token must be an int")
            if token not in (0, 1):
                raise AKTAdapterError(
                    "tie_placeholder_response_token must be 0 or 1; the AKT "
                    "interaction embedding has exactly two response tokens"
                )
            self.tie_placeholder_response_token = int(token)
        else:
            if "tie_placeholder_response_token" in config:
                raise AKTAdapterError(
                    "tie_placeholder_response_token is declared while tie_policy "
                    f"is {self.tie_policy!r}; the placeholder would be unused"
                )
            self.tie_placeholder_response_token = None

        # -- the hyperparameters ------------------------------------------
        # These are validated before the vocabularies, so that a missing
        # hyperparameter is always reported as a missing hyperparameter.
        self.hyperparameters: dict[str, Any] = {}
        for key in _HYPERPARAMETER_KEYS:
            if key not in config:
                raise AKTAdapterError(
                    f"config must declare {key!r}; the adapter does not supply "
                    "a default for a model hyperparameter"
                )
            self.hyperparameters[key] = config[key]

        # -- the optimizer-update schedule ------------------------------
        # The parameter is optional. When it is absent the adapter keeps
        # the WP4-C-A2 recipe of one optimizer step per epoch, so an
        # existing configuration and an existing checkpoint stay valid.
        accumulation = config.get(GRADIENT_ACCUMULATION_KEY)
        if accumulation is None:
            self.gradient_accumulation_blocks = GRADIENT_ACCUMULATION_EPOCH
        else:
            if isinstance(accumulation, bool) or not isinstance(accumulation, int):
                raise AKTAdapterError(
                    f"{GRADIENT_ACCUMULATION_KEY!r} must be an int, got "
                    f"{type(accumulation).__name__}"
                )
            if accumulation < 0:
                raise AKTAdapterError(
                    f"{GRADIENT_ACCUMULATION_KEY!r} must not be negative, got "
                    f"{accumulation}. Use 0 for one optimizer step per epoch."
                )
            self.gradient_accumulation_blocks = int(accumulation)

        # -- the forward-block row bound ----------------------------------
        # The parameter is optional, for the same reason the
        # optimizer-update schedule is optional: a configuration that does
        # not name it keeps the pre-WP4-D1 behaviour, so an existing
        # configuration and an existing checkpoint stay valid.
        block_rows = config.get(BLOCK_ROWS_KEY)
        if block_rows is None:
            self.max_block_rows = BLOCK_ROWS_UNLIMITED
        else:
            if isinstance(block_rows, bool) or not isinstance(block_rows, int):
                raise AKTAdapterError(
                    f"{BLOCK_ROWS_KEY!r} must be an int, got "
                    f"{type(block_rows).__name__}"
                )
            if block_rows < 0:
                raise AKTAdapterError(
                    f"{BLOCK_ROWS_KEY!r} must not be negative, got {block_rows}. "
                    f"Use {BLOCK_ROWS_UNLIMITED} for an unbounded block."
                )
            self.max_block_rows = int(block_rows)

        # -- the authoritative temporal field --------------------------
        self.temporal_field = _require_choice(
            "temporal_field", config, TEMPORAL_FIELDS
        )

        # -- the KC representation --------------------------------------
        self.kc_input_mode = _require_choice(
            "kc_input_mode", config, KC_INPUT_MODES
        )
        self.composite_oov_policy = _require_choice(
            "composite_oov_policy", config, COMPOSITE_OOV_POLICIES
        )

        self.kc_ids = self._build_kc_vocabulary(config)
        self.item_ids = _require_token_sequence(
            "item_ids", config, allow_empty=True
        )
        self.learner_ids = _require_token_sequence(
            "learner_ids", config, allow_empty=True
        )
        self._item_index_map = {token: index for index, token in enumerate(self.item_ids)}

        # The adapter's own declared defaults. The framework's
        # ``check_restored_configuration`` compares the restored
        # configuration against the config, and against these defaults
        # for a key the config does not name. The optimizer-update
        # schedule has one: its WP4-C-A2 per-epoch value.
        self.default_configuration: Mapping[str, Any] = {
            GRADIENT_ACCUMULATION_KEY: GRADIENT_ACCUMULATION_EPOCH,
            BLOCK_ROWS_KEY: BLOCK_ROWS_UNLIMITED,
        }

        self._model: Any = None
        #: The live optimizer of the last :meth:`train` call. It is kept
        #: so that the recovery checkpoint can carry the **live** Adam
        #: state, which is the state that a continuation must resume.
        self._optimizer: Any = None
        self._context: dict[str, _HistoryIndex] = {}
        self._train_context: dict[str, list[_Entry]] = {}
        #: The committed context that existed **before** the training
        #: started. Every epoch plans its blocks against this context, so
        #: a TRAIN response is never both committed history and a target.
        #: It is captured at the start of :meth:`train` and is carried by
        #: the recovery checkpoint, so a resumed run plans against the
        #: same context as an uninterrupted run.
        self._pre_training_context: dict[str, list[_Entry]] = {}
        self._train_excluded_missing_time_count = 0
        self._replayed = False
        self.excluded_missing_time_count = 0
        self.scored_row_count = 0
        self.tie_group_count = 0
        #: How many committed context entries were withheld from a
        #: prediction because their authoritative clock was not strictly
        #: earlier than the clock of the row being predicted. A non-zero
        #: value means the two phases interleave in time and the causal
        #: contract actually excluded a future observation.
        self.future_context_excluded_count = 0
        #: The number of optimizer steps the last :meth:`train` call took,
        #: per epoch. A list with one entry per epoch.
        self.optimizer_update_counts: list[int] = []
        #: The training loss of each epoch of the last :meth:`train` call.
        #: The value is the mean per-target loss over the epoch's valid
        #: targets, which is the declared objective's per-target value.
        self.epoch_losses: list[float] = []

    # ------------------------------------------------------------------
    # vocabulary
    # ------------------------------------------------------------------
    def _build_kc_vocabulary(self, config: Mapping[str, Any]) -> tuple[str, ...]:
        """Build the model-side concept vocabulary.

        Two modes are executable and both are explicit.

        ``composite_indices``
            The upstream preparation already projected the row onto one
            composite concept, so the config declares the **ordered**
            concept vocabulary directly.

        ``atomic_indices``
            The row carries atomic KC identities and the adapter performs
            the approved projection itself. The config declares the
            ordered composite vocabulary as atomic-index tuples. The
            declared order is verified to be ``STRUCTURAL_NUMERIC_ORDER``,
            and the composite token of every tuple is derived with the
            registered encoding.
        """

        if self.kc_input_mode == KC_INPUT_MODE_COMPOSITE_INDICES:
            kc_ids = _require_token_sequence("kc_ids", config)
            if "composite_vocabulary" in config:
                raise AKTAdapterError(
                    "composite_vocabulary is declared while kc_input_mode is "
                    f"{self.kc_input_mode!r}; the upstream preparation already "
                    "projected the row"
                )
            self._atomic_kc_ids: tuple[str, ...] = ()
            self._composite_index: dict[tuple[int, ...], int] = {}
            self._composite_tuples: tuple[tuple[int, ...], ...] = ()
            self._composite_oov_index: int | None = None
            return kc_ids

        # -- atomic_indices ------------------------------------------------
        if self.multi_kc_policy != MULTI_KC_COMPOSITE:
            raise AKTAdapterError(
                "kc_input_mode 'atomic_indices' implements the approved "
                "composite representation, so multi_kc_policy must be "
                f"{MULTI_KC_COMPOSITE!r}; {self.multi_kc_policy!r} would "
                "discard the composite concept identity"
            )
        atomic_kc_ids = _require_token_sequence(
            "atomic_kc_ids", config, allow_empty=True
        )
        self._atomic_kc_ids = atomic_kc_ids
        tuples = _require_composite_vocabulary(config, atomic_kc_ids)
        self._composite_tuples = tuples
        self._composite_index = {
            key: index for index, key in enumerate(tuples)
        }
        if self.composite_oov_policy == COMPOSITE_OOV_RESERVED_INDEX:
            self._composite_oov_index = len(tuples)
        else:
            self._composite_oov_index = None

        tokens = [_composite_token_for(tuple_, atomic_kc_ids) for tuple_ in tuples]
        if self.composite_oov_policy == COMPOSITE_OOV_RESERVED_INDEX:
            tokens.append(_composite_oov_token())
        if len(set(tokens)) != len(tokens):
            raise AKTAdapterError(
                "the composite encoding is not injective over the declared "
                "composite vocabulary"
            )
        declared = config.get("kc_ids")
        if declared is not None:
            declared_tokens = _require_token_sequence("kc_ids", config)
            if declared_tokens != tuple(tokens):
                raise AKTAdapterError(
                    "the declared kc_ids do not match the composite vocabulary "
                    "that the declared atomic identities produce; the model "
                    "would consume a permuted concept index space"
                )
        return tuple(tokens)

    # ------------------------------------------------------------------
    # vocabulary binding
    # ------------------------------------------------------------------
    def composite_vocabulary_tuples(self) -> tuple[tuple[int, ...], ...]:
        """The declared composite vocabulary as atomic-index tuples."""

        return self._composite_tuples

    def atomic_kc_ids(self) -> tuple[str, ...]:
        """The declared atomic KC identities."""

        return self._atomic_kc_ids

    # ------------------------------------------------------------------
    # identity
    # ------------------------------------------------------------------
    def declared_semantic_parameters(self) -> dict[str, Any]:
        """The semantic parameters this adapter's result depends on."""

        return {
            "execution_semantics_id": self.execution_semantics_id,
            "checkpoint_format_id": self.checkpoint_format_id,
            "tie_policy": self.tie_policy,
            "tie_placeholder_response_token": self.tie_placeholder_response_token,
            "multi_kc_policy": self.multi_kc_policy,
            "missing_time_policy": self.missing_time_policy,
            "context_window": self.context_window,
            "item_index_space": (
                "explicit_ordered_item_vocabulary" if self.item_ids else "concept_only"
            ),
            "response_channel": "teacher_forced_true_observed_response",
            "replay_updates_parameters": False,
            "tie_group_semantics": "unresolved_precedence_not_simultaneity",
            "temporal_field": self.temporal_field,
            "temporal_field_fallback": "none",
            "kc_input_mode": self.kc_input_mode,
            "composite_policy_id": COMPOSITE_POLICY_ID,
            "composite_vocabulary_size": len(self._composite_tuples),
            "composite_oov_policy": self.composite_oov_policy,
            "composite_oov_index": self._composite_oov_index,
            "bundle_semantics": "bundle_id_is_never_used_for_grouping",
            "one_interaction_is_one_response_target": True,
            "gradient_accumulation_blocks": self.gradient_accumulation_blocks,
            "max_block_rows": self.max_block_rows,
            "optimizer_update_schedule": (
                "one optimizer step per group of gradient_accumulation_blocks "
                "forward blocks; the final incomplete group is updated as well"
            ),
            "declared_loss_reduction": (
                "sum over blocks of the per-block mean binary cross entropy "
                "over the block's valid targets, plus the AKT difficulty "
                "regularisation once per block"
            ),
            "group_gradient_scaling": (
                "the group's gradient is the gradient of the sum of its block "
                "losses, divided by the number of blocks in the group"
            ),
        }

    def implementation_fingerprint(self) -> str:
        """Content fingerprint over adapter module, third-party module, semantics."""

        payload = {
            "adapter_module_sha256": _module_sha256(Path(__file__)),
            "third_party_module_sha256": _pykt_akt_sha256(),
            "declared_semantic_parameters": self.declared_semantic_parameters(),
        }
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def effective_configuration(self) -> dict[str, Any]:
        """The configuration that actually runs, after any restore."""

        effective = dict(self.hyperparameters)
        effective[GRADIENT_ACCUMULATION_KEY] = self.gradient_accumulation_blocks
        effective[BLOCK_ROWS_KEY] = self.max_block_rows
        return effective

    # ------------------------------------------------------------------
    # dataset contract
    # ------------------------------------------------------------------
    def validate_dataset_contract(self, dataset: Any) -> None:
        representation = getattr(dataset, "oov_representation_semantics_id", None)
        if representation not in self.supported_oov_representations:
            raise AKTAdapterError(
                f"unsupported dataset OOV representation {representation!r}; "
                f"this adapter supports {self.supported_oov_representations}"
            )
        if not self.kc_ids:
            raise AKTAdapterError("the concept vocabulary is empty")

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def train(
        self,
        rows: Sequence[Row],
        *,
        on_epoch: Any = None,
        start_epoch: int = 0,
        optimizer_state: Mapping[str, Any] | None = None,
        rng_state: Mapping[str, Any] | None = None,
        stop_after_epoch: int | None = None,
        on_progress: Any = None,
    ) -> tuple[tuple[str, float], ...]:
        """Fit the parameters, then read out the TRAIN-side predictions.

        The loss uses the true observed responses as targets and the
        masked input sequence as input, so the fitted model is
        teacher-forced on the observed responses and never sees a tie
        member's response through its input.

        The optimizer-update schedule
        ------------------------------

        The gradients are accumulated and one optimizer step is taken per
        *group* of forward blocks. The group size is the declared
        ``gradient_accumulation_blocks`` parameter:

        ``0``
            One optimizer step per **epoch** -- the WP4-C-A2 recipe. The
            gradient is accumulated over every block of the epoch and
            the step is taken once, at the end. The parameter takes this
            value when it is absent from the configuration.

        ``n > 0``
            One optimizer step per group of ``n`` blocks. The final
            incomplete group is updated as well, so every block of the
            epoch contributes to exactly one optimizer step.

        The gradients are cleared before every accumulation group, so a
        group never carries the previous group's gradient into its own
        update.

        Why the backward pass runs per block rather than on one summed
        scalar: summing the block losses and calling ``backward()`` once
        computes the same gradient, but it retains the autograd graph of
        every block until the call returns. On the real Algebra 2005
        staging that retention is not affordable: the TRAIN role is cut
        into one forward block per learner, and a single learner can
        carry several thousand rows, so the retained graph reaches
        several gigabytes and the process dies before the epoch ends.
        The backward pass therefore runs once per block, so only one
        block's graph is alive at a time. The gradients of the blocks of
        a group are still accumulated into the same ``.grad`` buffers, so
        the group's gradient is unchanged.

        The loss and the target accounting
        ----------------------------------

        The declared objective is the **sum over blocks** of the
        per-block mean binary cross entropy over that block's valid
        targets, plus the AKT difficulty regularisation that the model
        returns for each block. The per-block mean is the declared
        reduction, so a block with many targets and a block with few
        targets contribute in proportion to their own target count.

        The regularisation term is the model's ``c_reg_loss``. It is a
        function of the difficulty embedding of the block's items, and
        the installed AKT computes it over the **whole** sequence it was
        given, which is the block's context plus its own rows. It is
        therefore added once per block, exactly as the WP4-C-A2 recipe
        added it.

        The group scaling
        -----------------

        In the per-epoch schedule the accumulated gradient is the
        gradient of the **sum** of the epoch's block losses, which is the
        declared objective, so no scaling factor is applied.

        In the per-group schedule the group's accumulated gradient is
        the gradient of the sum of its blocks' losses. When the group
        holds ``m`` blocks, that sum is ``m`` times the group's mean, so
        the group gradient is divided by ``m`` before the backward pass.
        The division is by the number of blocks in the group, **not** by
        the number of targets, because the declared reduction is already
        per block: the per-target weighting inside a block is carried by
        the per-block mean, and the blocks of a group are weighted
        equally.

        The division applies to the block's whole declared objective,
        that is to the per-block cross entropy **and** the per-block
        regularisation together, because the group's gradient is the
        mean of the member blocks' declared objectives. Under the
        frozen AKT configuration the regularisation is identically zero,
        so this choice has no numerical effect there.

        The number of blocks in the final, incomplete group is known
        before the group runs, because the blocks of the epoch are known
        before the epoch starts. The scaling factor is therefore fixed
        before the first backward pass of the group, and the group's
        losses never have to be held in memory.

        This is a deliberate training-recipe change when the group size
        is greater than zero. It is **not** claimed to be mathematically
        equivalent to a single optimizer step over the whole epoch: an
        optimizer step over the whole epoch sees the gradient of the
        whole epoch at once, while a group step sees only the group's
        gradient and then updates the parameters before the next group
        is evaluated.

        The counters
        ------------

        ``optimizer_update_counts`` holds the number of optimizer steps
        that each epoch actually took, and ``epoch_losses`` holds each
        epoch's training loss. The training loss is reported as the
        mean per-target loss over the epoch's valid targets, which is
        the declared objective expressed per target.

        The epochs
        ----------

        The optimizer is created **once**, before the first epoch, so
        Adam's moment estimates carry from one epoch into the next. A
        fresh optimizer per epoch would silently discard the optimizer
        state and change the recipe.

        The committed context is **restored before each epoch**. Each
        epoch plans its forward blocks against the context that existed
        before the training started. Without the restore, the second
        epoch would plan its blocks against a context that already holds
        the first epoch's TRAIN responses, so every TRAIN response would
        appear twice in the forward sequence: once as committed history
        and once as a target. That is neither the declared objective nor
        the declared causal contract.

        The ``on_epoch`` callback runs after the epoch's TRAIN rows have
        been committed and after the TRAIN readout, so the callback sees
        the committed context that a following epoch's VALID replay would
        see.

        Resumption
        ----------
        The method can continue an interrupted run. ``start_epoch`` is the
        number of **already completed** epochs, so the loop runs from
        ``start_epoch`` to ``epochs - 1`` and a completed epoch is never
        repeated. ``optimizer_state`` restores Adam's moment estimates
        and ``rng_state`` restores the random state, so the continuation
        follows the same recipe as an uninterrupted run.

        The random state is restored **before** the first forward pass of
        the resumed run and **after** the model is built, because the
        model builder seeds the generator. The restored state therefore
        governs the resumed epochs exactly as the saved state governed the
        epochs that followed it in the uninterrupted run.
        """

        import torch

        context_before = {
            learner: entries.clone() for learner, entries in self._context.items()
        }
        if start_epoch > 0:
            # A resumed run must plan against the context that existed
            # **before** the training started, exactly as the uninterrupted
            # run does. The committed context that the recovery checkpoint
            # carries holds the completed epochs' responses, so it is not
            # the planning context.
            context_before = {
                learner: _HistoryIndex(entries)
                for learner, entries in self._pre_training_context.items()
            }
        else:
            self._pre_training_context = {
                learner: list(entries) for learner, entries in context_before.items()
            }
        model = self._ensure_model()
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(self.hyperparameters["learning_rate"]),
        )
        # The optimizer is kept on the adapter, so the recovery checkpoint
        # can carry the **live** Adam state rather than a rebuilt one.
        self._optimizer = optimizer
        group_size = int(self.gradient_accumulation_blocks)
        epochs = int(self.hyperparameters["epochs"])
        start_epoch = int(start_epoch)
        if start_epoch < 0:
            raise AKTAdapterError("start_epoch must not be negative")
        if start_epoch > epochs:
            raise AKTAdapterError(
                f"start_epoch {start_epoch} exceeds the declared epoch count {epochs}"
            )
        if optimizer_state is not None:
            self.restore_optimizer_state(optimizer, optimizer_state)
        if rng_state is not None:
            # The random state is restored after the model is built,
            # because the model builder seeds the generator.
            _restore_rng_state(rng_state)
        update_counts: list[int] = list(self.optimizer_update_counts)
        epoch_losses: list[float] = list(self.epoch_losses)
        # The counters of the completed epochs are already recorded, so a
        # resumed run keeps the earlier epochs' record and only appends.
        del update_counts[start_epoch:]
        del epoch_losses[start_epoch:]
        output: tuple[tuple[str, float], ...] = ()
        # The per-epoch schedule holds every block of the epoch in one
        # group. It takes one optimizer step over the whole epoch, which
        # is the WP4-C-A2 reference recipe.
        per_epoch = group_size == 0
        for epoch in range(start_epoch, epochs):
            # Each epoch plans its blocks against the context that
            # existed before the training started, so a TRAIN response is
            # never both committed history and a target.
            self._context = {
                learner: entries.clone()
                for learner, entries in context_before.items()
            }
            blocks = self._plan(rows)
            # A block without rows has no valid target, so it carries no
            # loss and contributes to no group. The block list is known
            # before the epoch starts, so the size of every group --
            # including the final incomplete group -- is known before the
            # first backward pass.
            active = [block for block in blocks if block.rows]
            if not active:
                update_counts.append(0)
                epoch_losses.append(0.0)
                self.optimizer_update_counts = list(update_counts)
                self.epoch_losses = list(epoch_losses)
                if on_epoch is not None:
                    on_epoch(epoch + 1, self)
                continue
            if per_epoch:
                groups = [active]
            else:
                groups = [
                    active[start : start + group_size]
                    for start in range(0, len(active), group_size)
                ]
            model.train()
            updates = 0
            epoch_loss_total = 0.0
            epoch_targets = 0
            total_groups = len(groups)
            for group_index, group in enumerate(groups):
                # The gradients are cleared before every accumulation
                # group, so a group never carries the previous group's
                # gradient into its own update.
                optimizer.zero_grad()
                # The group's gradient is the mean of the member blocks'
                # declared objectives, so the group's block count is the
                # scaling denominator. The per-epoch schedule accumulates
                # the declared sum and applies no scaling.
                scale = 1.0 if per_epoch else 1.0 / len(group)
                for block in group:
                    predictions, reg, positions = self._forward_block(
                        block, grad=True
                    )
                    if not positions:
                        continue
                    targets = torch.tensor(
                        [float(row.correct) for row in block.rows],
                        dtype=predictions.dtype,
                    )
                    # The declared per-block reduction is the mean over the
                    # block's valid targets.
                    loss = torch.nn.functional.binary_cross_entropy(
                        predictions[positions], targets
                    )
                    if isinstance(reg, torch.Tensor) and float(reg.detach()) != 0.0:
                        loss = loss + reg
                    epoch_loss_total += float(loss.detach())
                    epoch_targets += len(targets)
                    # The backward pass runs on this block alone, so only
                    # this block's autograd graph is alive at a time. The
                    # gradient is accumulated into the group's buffers.
                    self._backward_block(loss, scale)
                optimizer.step()
                updates += 1
                if on_progress is not None:
                    on_progress(
                        epoch + 1,
                        group_index + 1,
                        total_groups,
                        self,
                    )
            update_counts.append(updates)
            epoch_losses.append(
                epoch_loss_total / epoch_targets if epoch_targets else 0.0
            )
            # The counters are published before the callback runs, so the
            # callback can read the epoch's own update count and loss.
            self.optimizer_update_counts = list(update_counts)
            self.epoch_losses = list(epoch_losses)
            model.eval()
            readout: list[tuple[str, float]] = []
            with torch.no_grad():
                for block in blocks:
                    predictions, _reg, positions = self._forward_block(
                        block, grad=False
                    )
                    for row, position in zip(block.rows, positions):
                        readout.append(
                            (row.interaction_id, float(predictions[position]))
                        )
            output = tuple(readout)
            self._commit(blocks)
            if on_epoch is not None:
                on_epoch(epoch + 1, self)
            if stop_after_epoch is not None and (epoch + 1) >= stop_after_epoch:
                # The run stops after a **completed** epoch. The epoch's
                # state is complete: its optimizer step was taken, its
                # rows are committed and its metrics are recorded, so the
                # recovery checkpoint can be written and the run can be
                # continued from the next epoch.
                break
        self.optimizer_update_counts = update_counts
        self.epoch_losses = epoch_losses
        model.eval()
        # The TRAIN-only checkpoint freezes the TRAIN-side history tail. The
        # replay-extended context stays in adapter memory, so the file
        # remains byte-identical across a replay.
        self._train_context = {
            learner: list(entries)
            for learner, entries in self._context.items()
        }
        self._train_excluded_missing_time_count = self.excluded_missing_time_count
        self.scored_row_count += len(output)
        return output

    def train_epochs(
        self,
        rows: Sequence[Row],
        *,
        on_epoch: Any = None,
    ) -> tuple[tuple[str, float], ...]:
        """Fit the parameters for the declared number of epochs.

        The method is a thin wrapper over :meth:`train`, which runs the
        declared number of epochs itself. After each epoch the callback
        ``on_epoch(epoch_index, adapter)`` is called with the one-based
        epoch index and the adapter itself, so the caller can evaluate the
        VALID role, record the epoch's metrics and save a checkpoint
        **between** epochs.

        The callback runs while the model is in evaluation mode and after
        the epoch's TRAIN rows have been committed to the context, so the
        callback sees the same committed context that a following epoch
        would see.
        """

        return self.train(rows, on_epoch=on_epoch)

    def _backward_group(self, losses: Sequence[Any]) -> None:
        """Accumulate a group's gradient into ``.grad``.

        The group's gradient is the gradient of the **sum** of its block
        losses, so it is divided by the number of blocks in the group
        before the backward pass.

        The division is by the number of **blocks**, not by the number of
        targets. The declared reduction is already per block -- the
        per-block binary cross entropy is the mean over that block's
        valid targets -- so the per-target weighting inside a block is
        carried by that mean, and the blocks of the group are weighted
        equally. Dividing by the target count instead would silently
        re-weight a group whose blocks have different sizes.

        The backward pass runs on the group's **sum** in one call, so the
        autograd graph of the group is released as soon as the call
        returns and the graphs of the earlier groups are not retained.

        This helper is the *reference* implementation of the group's
        gradient. :meth:`train` uses the equivalent streaming form, which
        runs the backward pass once per block so that only one block's
        autograd graph is alive at a time; the two forms produce the
        same gradient.
        """

        if not losses:
            return
        total = losses[0]
        for extra in losses[1:]:
            total = total + extra
        (total / len(losses)).backward()

    def _backward_block(self, loss: Any, scale: float) -> None:
        """Accumulate one block's scaled gradient into ``.grad``.

        The backward pass runs on this block alone, so only this block's
        autograd graph is alive at a time. The gradient is accumulated
        into the group's ``.grad`` buffers, so the group's gradient is
        the same as the one the reference :meth:`_backward_group` form
        produces.
        """

        (loss * scale).backward()

    # ------------------------------------------------------------------
    # replay
    # ------------------------------------------------------------------
    def replay(self, rows: Sequence[Row]) -> tuple[tuple[str, float], ...]:
        """Score rows from the current context, then commit their responses.

        This is the VALID lifecycle: no parameter is updated, and the
        observed responses are committed so that a later phase can be
        replayed over them.
        """

        output = self._predict(self._plan(rows), commit=True)
        self._replayed = True
        return output

    def predict_next(self, rows: Sequence[Row]) -> tuple[tuple[str, float], ...]:
        """Score the next response(s) without committing them.

        The prediction is produced against the current committed context
        and the rows themselves, exactly as in :meth:`replay`, but the
        observed responses are **not** appended to the context. The
        adapter's history is therefore unchanged by this call.
        """

        return self._predict(self._plan(rows), commit=False)

    def continue_replay(self, rows: Sequence[Row]) -> tuple[tuple[str, float], ...]:
        """Continue over the in-memory context left by the previous replay."""

        if not self._replayed:
            raise AKTAdapterError(
                "continue_replay requires a preceding replay on this instance; "
                "there is no verified context to continue"
            )
        return self.replay(rows)

    # ------------------------------------------------------------------
    # input tensors
    # ------------------------------------------------------------------
    def build_input_tensors(self, rows: Sequence[Row]) -> tuple[dict[str, Any], ...]:
        """Return the input tensors the adapter would feed to the AKT model.

        One entry is returned per forward-pass block. Every entry carries
        the ``q`` (concept), ``t`` (response) and ``p`` (item) tensors and
        the readout positions of the block's own rows.

        This method plans the rows, so it advances the
        ``excluded_missing_time_count`` counter exactly as a scoring call
        would. It never updates a parameter and never commits a response.
        """

        blocks = self._plan(rows)
        out: list[dict[str, Any]] = []
        for block in blocks:
            q, t, p = self._tensors_for(block)
            out.append(
                {
                    "q": q,
                    "t": t,
                    "p": p,
                    "positions": list(
                        range(len(block.context), len(block.context) + len(block.rows))
                    ),
                    "masked": block.masked,
                    "learner_id": block.learner,
                    "row_ids": [row.interaction_id for row in block.rows],
                }
            )
        return tuple(out)

    # ------------------------------------------------------------------
    # checkpoint
    # ------------------------------------------------------------------
    def save_checkpoint(self, path: str | Path) -> None:
        """Write the TRAIN-only checkpoint.

        The checkpoint carries the weights, the effective configuration,
        the declared semantic parameters and the TRAIN-side history tail.
        It does not carry a replay cursor: the cursor is adapter memory, so
        the file stays byte-identical across a replay.
        """

        model = self._ensure_model()
        payload = {
            "format_id": self.checkpoint_format_id,
            "formal_status": self.formal_status,
            "implementation_id": self.implementation_id,
            "execution_semantics_id": self.execution_semantics_id,
            "hyperparameters": dict(self.hyperparameters),
            "gradient_accumulation_blocks": self.gradient_accumulation_blocks,
            "max_block_rows": self.max_block_rows,
            "declared_semantic_parameters": self.declared_semantic_parameters(),
            "implementation_fingerprint": self.implementation_fingerprint(),
            "vocabulary": {
                "kc_ids": list(self.kc_ids),
                "item_ids": list(self.item_ids),
                "learner_ids": list(self.learner_ids),
            },
            "composite_vocabulary": [list(key) for key in self._composite_tuples],
            "atomic_kc_ids": list(self._atomic_kc_ids),
            "temporal_field": self.temporal_field,
            "kc_input_mode": self.kc_input_mode,
            "composite_oov_policy": self.composite_oov_policy,
            "state_dict": _encode_state_dict(model.state_dict()),
            "context": {
                learner: [
                    [entry.concept, entry.response, entry.item, entry.timestamp]
                    for entry in entries
                ]
                for learner, entries in sorted(self._train_context.items())
            },
            "excluded_missing_time_count": self._train_excluded_missing_time_count,
        }
        Path(path).write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore the checkpoint and verify its content."""

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_id") != self.checkpoint_format_id:
            raise AKTAdapterError(
                "checkpoint format_id does not match this adapter: "
                f"{payload.get('format_id')!r} != {self.checkpoint_format_id!r}"
            )
        if payload.get("formal_status") != self.formal_status:
            raise AKTAdapterError(
                "checkpoint formal_status does not match this adapter: "
                f"{payload.get('formal_status')!r} != {self.formal_status!r}"
            )
        if payload.get("implementation_id") != self.implementation_id:
            raise AKTAdapterError("checkpoint implementation_id does not match")
        if payload.get("execution_semantics_id") != self.execution_semantics_id:
            raise AKTAdapterError("checkpoint execution_semantics_id does not match")
        hyperparameters = payload.get("hyperparameters")
        if not isinstance(hyperparameters, dict):
            raise AKTAdapterError("checkpoint does not carry its hyperparameters")
        missing = [key for key in _HYPERPARAMETER_KEYS if key not in hyperparameters]
        if missing:
            raise AKTAdapterError(f"checkpoint hyperparameters are missing {missing}")
        vocabulary = payload.get("vocabulary")
        if not isinstance(vocabulary, dict):
            raise AKTAdapterError("checkpoint does not carry its vocabulary")
        for key, expected in (
            ("kc_ids", self.kc_ids),
            ("item_ids", self.item_ids),
            ("learner_ids", self.learner_ids),
        ):
            observed = tuple(str(item) for item in vocabulary.get(key, ()))
            if observed != tuple(expected):
                raise AKTAdapterError(
                    f"checkpoint {key} does not match the configured vocabulary; "
                    "the checkpoint would be restored into a permuted index space"
                )
        for key, expected in (
            ("temporal_field", self.temporal_field),
            ("kc_input_mode", self.kc_input_mode),
            ("composite_oov_policy", self.composite_oov_policy),
        ):
            observed = payload.get(key)
            if observed != expected:
                raise AKTAdapterError(
                    f"checkpoint {key} does not match the configured value: "
                    f"{observed!r} != {expected!r}"
                )
        state = payload.get("state_dict")
        if not isinstance(state, dict):
            raise AKTAdapterError("checkpoint does not carry its state_dict")
        # The restored hyperparameters overwrite the configured ones, and the
        # model is built with the restored dimensions, so a checkpoint is
        # never restored into a differently shaped model. The framework's
        # check_restored_configuration compares the restored values against
        # the config afterwards.
        self.hyperparameters = {
            key: hyperparameters[key] for key in _HYPERPARAMETER_KEYS
        }
        # The optimizer-update schedule is restored from the checkpoint too,
        # so a restored adapter runs the same recipe that produced the
        # checkpoint. A checkpoint written before the parameter existed
        # carries no value, and it keeps the WP4-C-A2 schedule.
        restored_accumulation = payload.get("gradient_accumulation_blocks")
        if restored_accumulation is None:
            self.gradient_accumulation_blocks = GRADIENT_ACCUMULATION_EPOCH
        else:
            if isinstance(restored_accumulation, bool) or not isinstance(
                restored_accumulation, int
            ):
                raise AKTAdapterError(
                    "checkpoint gradient_accumulation_blocks must be an int"
                )
            if restored_accumulation < 0:
                raise AKTAdapterError(
                    "checkpoint gradient_accumulation_blocks must not be negative"
                )
            self.gradient_accumulation_blocks = int(restored_accumulation)
        # The forward-block row bound is restored from the checkpoint too,
        # so a restored adapter runs the same block structure that produced
        # the checkpoint. A checkpoint written before the parameter existed
        # carries no value, and it keeps the unbounded behaviour.
        restored_block_rows = payload.get("max_block_rows")
        if restored_block_rows is None:
            self.max_block_rows = BLOCK_ROWS_UNLIMITED
        else:
            if isinstance(restored_block_rows, bool) or not isinstance(
                restored_block_rows, int
            ):
                raise AKTAdapterError("checkpoint max_block_rows must be an int")
            if restored_block_rows < 0:
                raise AKTAdapterError(
                    "checkpoint max_block_rows must not be negative"
                )
            self.max_block_rows = int(restored_block_rows)
        model = self._ensure_model()
        _decode_state_dict(model, state)
        self._context = {}
        context = payload.get("context") or {}
        if not isinstance(context, dict):
            raise AKTAdapterError("checkpoint context must be an object")
        for learner, entries in context.items():
            restored = _HistoryIndex()
            for item in entries:
                concept, response, item_index, timestamp = item
                restored.append(
                    _Entry(int(concept), int(response), int(item_index), float(timestamp))
                )
            self._context[str(learner)] = restored
        # The restored context is the TRAIN-side tail.
        self._train_context = {
            learner: list(entries) for learner, entries in self._context.items()
        }
        self.excluded_missing_time_count = int(
            payload.get("excluded_missing_time_count") or 0
        )
        self._train_excluded_missing_time_count = self.excluded_missing_time_count
        self._replayed = False

    # ------------------------------------------------------------------
    # recovery checkpoint
    # ------------------------------------------------------------------
    def save_recovery_checkpoint(
        self,
        path: str | Path,
        *,
        completed_epoch: int,
        optimizer: Any = None,
        epoch_metrics: Sequence[Mapping[str, Any]] = (),
        best_state: Mapping[str, Any] | None = None,
    ) -> None:
        """Write the latest completed-epoch recovery checkpoint.

        The recovery checkpoint is a **separate artefact** from the best
        VALID-NLL checkpoint. The best checkpoint is the scientific
        selection and is never overwritten; the recovery checkpoint is
        the operational "resume from here" state and is rewritten after
        every completed epoch.

        It carries everything that is needed to continue the training
        *exactly* where it stopped:

        * the model weights;
        * the Adam optimizer state, so Adam's moment estimates continue
          instead of restarting;
        * the number of completed epochs, so a completed epoch is never
          repeated;
        * the Python, NumPy and PyTorch random states, so the run's
          random stream continues;
        * the epoch metrics recorded so far, so the resumed run keeps
          the earlier epochs' record;
        * the best-checkpoint selection state, so a resumed run keeps
          the same selection;
        * the effective configuration and the vocabulary bindings, so an
          incompatible resume is rejected;
        * the committed context, so the continuation sees the same
          history.
        """

        import torch

        model = self._ensure_model()
        if optimizer is None:
            optimizer = self._optimizer
        if optimizer is None:
            raise AKTAdapterError(
                "the recovery checkpoint needs the optimizer state, but no "
                "optimizer was supplied and this adapter has not run a "
                "training"
            )
        payload = {
            "format_id": self.recovery_checkpoint_format_id,
            "formal_status": self.formal_status,
            "implementation_id": self.implementation_id,
            "execution_semantics_id": self.execution_semantics_id,
            "completed_epoch": int(completed_epoch),
            "hyperparameters": dict(self.hyperparameters),
            "gradient_accumulation_blocks": self.gradient_accumulation_blocks,
            "max_block_rows": self.max_block_rows,
            "declared_semantic_parameters": self.declared_semantic_parameters(),
            "implementation_fingerprint": self.implementation_fingerprint(),
            "vocabulary": {
                "kc_ids": list(self.kc_ids),
                "item_ids": list(self.item_ids),
                "learner_ids": list(self.learner_ids),
            },
            "composite_vocabulary": [list(key) for key in self._composite_tuples],
            "atomic_kc_ids": list(self._atomic_kc_ids),
            "temporal_field": self.temporal_field,
            "kc_input_mode": self.kc_input_mode,
            "composite_oov_policy": self.composite_oov_policy,
            "state_dict": _encode_state_dict(model.state_dict()),
            "optimizer_state": _encode_optimizer_state(optimizer),
            "rng_state": _capture_rng_state(),
            "epoch_metrics": [dict(item) for item in epoch_metrics],
            "best_state": dict(best_state) if best_state is not None else None,
            "context": {
                learner: [
                    [entry.concept, entry.response, entry.item, entry.timestamp]
                    for entry in entries
                ]
                for learner, entries in sorted(self._context.items())
            },
            "pre_training_context": {
                learner: [
                    [entry.concept, entry.response, entry.item, entry.timestamp]
                    for entry in entries
                ]
                for learner, entries in sorted(self._pre_training_context.items())
            },
            "excluded_missing_time_count": self.excluded_missing_time_count,
            "optimizer_update_counts": list(self.optimizer_update_counts),
            "epoch_losses": list(self.epoch_losses),
            "tie_group_count": int(self.tie_group_count),
            "future_context_excluded_count": int(self.future_context_excluded_count),
            "scored_row_count": int(self.scored_row_count),
        }
        _write_json_atomically(Path(path), payload)

    def load_recovery_checkpoint(self, path: str | Path) -> dict[str, Any]:
        """Restore the recovery checkpoint and return its carried state.

        The restore is **fail-closed**. A checkpoint that was written by
        a different implementation, under a different formal status, with
        a different execution semantics, with a different vocabulary, or
        with different hyperparameters is refused: resuming such a
        checkpoint would silently change the recipe.
        """

        import torch

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_id") != self.recovery_checkpoint_format_id:
            raise AKTAdapterError(
                "recovery checkpoint format_id does not match this adapter: "
                f"{payload.get('format_id')!r} != {self.recovery_checkpoint_format_id!r}"
            )
        if payload.get("formal_status") != self.formal_status:
            raise AKTAdapterError(
                "recovery checkpoint formal_status does not match this adapter: "
                f"{payload.get('formal_status')!r} != {self.formal_status!r}"
            )
        if payload.get("implementation_id") != self.implementation_id:
            raise AKTAdapterError(
                "recovery checkpoint implementation_id does not match this adapter"
            )
        if payload.get("execution_semantics_id") != self.execution_semantics_id:
            raise AKTAdapterError(
                "recovery checkpoint execution_semantics_id does not match this adapter"
            )
        hyperparameters = payload.get("hyperparameters")
        if not isinstance(hyperparameters, dict):
            raise AKTAdapterError(
                "recovery checkpoint does not carry its hyperparameters"
            )
        missing = [key for key in _HYPERPARAMETER_KEYS if key not in hyperparameters]
        if missing:
            raise AKTAdapterError(
                f"recovery checkpoint hyperparameters are missing {missing}"
            )
        # The hyperparameters must match the configured ones exactly. A
        # resume that changed a hyperparameter would be a different
        # experiment, not a continuation of this one.
        for key in _HYPERPARAMETER_KEYS:
            if hyperparameters[key] != self.hyperparameters[key]:
                raise AKTAdapterError(
                    f"recovery checkpoint hyperparameter {key!r} does not match "
                    f"the configured value: {hyperparameters[key]!r} != "
                    f"{self.hyperparameters[key]!r}"
                )
        accumulation = payload.get("gradient_accumulation_blocks")
        if accumulation is None:
            accumulation = GRADIENT_ACCUMULATION_EPOCH
        if accumulation != self.gradient_accumulation_blocks:
            raise AKTAdapterError(
                "recovery checkpoint gradient_accumulation_blocks does not match "
                f"the configured value: {accumulation!r} != "
                f"{self.gradient_accumulation_blocks!r}"
            )
        block_rows = payload.get("max_block_rows")
        if block_rows is None:
            block_rows = BLOCK_ROWS_UNLIMITED
        if block_rows != self.max_block_rows:
            raise AKTAdapterError(
                "recovery checkpoint max_block_rows does not match the "
                f"configured value: {block_rows!r} != {self.max_block_rows!r}"
            )
        vocabulary = payload.get("vocabulary")
        if not isinstance(vocabulary, dict):
            raise AKTAdapterError(
                "recovery checkpoint does not carry its vocabulary"
            )
        for key, expected in (
            ("kc_ids", self.kc_ids),
            ("item_ids", self.item_ids),
            ("learner_ids", self.learner_ids),
        ):
            observed = tuple(str(item) for item in vocabulary.get(key, ()))
            if observed != tuple(expected):
                raise AKTAdapterError(
                    f"recovery checkpoint {key} does not match the configured "
                    "vocabulary; the checkpoint would be restored into a permuted "
                    "index space"
                )
        for key, expected in (
            ("temporal_field", self.temporal_field),
            ("kc_input_mode", self.kc_input_mode),
            ("composite_oov_policy", self.composite_oov_policy),
        ):
            observed = payload.get(key)
            if observed != expected:
                raise AKTAdapterError(
                    f"recovery checkpoint {key} does not match the configured "
                    f"value: {observed!r} != {expected!r}"
                )
        state = payload.get("state_dict")
        if not isinstance(state, dict):
            raise AKTAdapterError("recovery checkpoint does not carry its state_dict")
        optimizer_state = payload.get("optimizer_state")
        if not isinstance(optimizer_state, dict):
            raise AKTAdapterError(
                "recovery checkpoint does not carry its optimizer_state"
            )
        rng_state = payload.get("rng_state")
        if not isinstance(rng_state, dict):
            raise AKTAdapterError(
                "recovery checkpoint does not carry its rng_state"
            )
        completed_epoch = payload.get("completed_epoch")
        if isinstance(completed_epoch, bool) or not isinstance(completed_epoch, int):
            raise AKTAdapterError(
                "recovery checkpoint completed_epoch must be an int"
            )
        if completed_epoch < 0:
            raise AKTAdapterError(
                "recovery checkpoint completed_epoch must not be negative"
            )
        if completed_epoch > int(self.hyperparameters["epochs"]):
            raise AKTAdapterError(
                f"recovery checkpoint completed_epoch {completed_epoch} exceeds "
                f"the declared epoch count {self.hyperparameters['epochs']}"
            )

        model = self._ensure_model()
        _decode_state_dict(model, state)
        self._context = {}
        context = payload.get("context") or {}
        if not isinstance(context, dict):
            raise AKTAdapterError("recovery checkpoint context must be an object")
        for learner, entries in context.items():
            restored = _HistoryIndex()
            for item in entries:
                concept, response, item_index, timestamp = item
                restored.append(
                    _Entry(int(concept), int(response), int(item_index), float(timestamp))
                )
            self._context[str(learner)] = restored
        self._pre_training_context = {}
        pre_training = payload.get("pre_training_context") or {}
        if not isinstance(pre_training, dict):
            raise AKTAdapterError(
                "recovery checkpoint pre_training_context must be an object"
            )
        for learner, entries in pre_training.items():
            restored = []
            for item in entries:
                concept, response, item_index, timestamp = item
                restored.append(
                    _Entry(int(concept), int(response), int(item_index), float(timestamp))
                )
            self._pre_training_context[str(learner)] = restored
        self._train_context = {
            learner: list(entries) for learner, entries in self._context.items()
        }
        self.optimizer_update_counts = [
            int(value) for value in payload.get("optimizer_update_counts") or []
        ]
        self.epoch_losses = [float(value) for value in payload.get("epoch_losses") or []]
        self.tie_group_count = int(payload.get("tie_group_count") or 0)
        self.future_context_excluded_count = int(
            payload.get("future_context_excluded_count") or 0
        )
        self.scored_row_count = int(payload.get("scored_row_count") or 0)
        self.excluded_missing_time_count = int(
            payload.get("excluded_missing_time_count") or 0
        )
        self._train_excluded_missing_time_count = self.excluded_missing_time_count
        self._replayed = False
        # The random state is restored **last**, so that the restore
        # itself consumes no randomness before the state is put back.
        _restore_rng_state(rng_state)
        return {
            "completed_epoch": int(completed_epoch),
            "optimizer_state": optimizer_state,
            "epoch_metrics": [dict(item) for item in payload.get("epoch_metrics") or []],
            "best_state": (
                dict(payload["best_state"])
                if isinstance(payload.get("best_state"), dict)
                else None
            ),
        }

    def restore_optimizer_state(self, optimizer: Any, encoded: Mapping[str, Any]) -> None:
        """Restore the Adam optimizer state into ``optimizer``."""

        _decode_optimizer_state(optimizer, encoded)

    # ------------------------------------------------------------------
    # model
    # ------------------------------------------------------------------
    def _ensure_model(self) -> Any:
        """Build the third-party AKT model once, from the effective config."""

        if self._model is not None:
            return self._model
        import torch
        from pykt.models.akt import AKT

        torch.manual_seed(int(self.hyperparameters["seed"]))
        model = AKT(
            n_question=len(self.kc_ids),
            n_pid=len(self.item_ids),
            d_model=int(self.hyperparameters["d_model"]),
            n_blocks=int(self.hyperparameters["n_blocks"]),
            dropout=float(self.hyperparameters["dropout"]),
            d_ff=int(self.hyperparameters["d_ff"]),
            num_attn_heads=int(self.hyperparameters["num_attn_heads"]),
            separate_qa=False,
            emb_type="qid",
        )
        model.eval()
        self._model = model
        return model

    # ------------------------------------------------------------------
    # planning
    # ------------------------------------------------------------------
    def _plan(self, rows: Sequence[Row]) -> list[_Block]:
        """Build the forward-pass blocks for one role's rows.

        The sequence of one learner is the concatenation of the committed
        context and the current rows, ordered by the canonical ``order``.
        It is cut into *temporal groups*: maximal runs of entries that
        share one value of the **declared authoritative temporal field**.

        * A group with more than one member is a **tie group**. Under
          ``equal_step_time_within_learner_v1`` it becomes its own
          forward-pass block and every response slot in it is masked.
        * A group with one member is an ordinary row.

        The prefix that a block sees is the sequence strictly before it,
        with the tie group's own members masked when the block belongs to
        a tie group. The observed responses of a tie group enter the
        prefix only **after** the group has been predicted.

        Three properties are load-bearing and are enforced here:

        * the committed context is carried into the prefix in full. A
          committed group that holds no current row is still part of the
          learner's history and must reach the forward sequence, or the
          prediction would not condition on the history at all;
        * the prefix of a block holds only the entries **strictly before**
          that block. The block's own rows are appended once, by
          :meth:`_forward_block`, and are never also part of the prefix.
          A row that appeared twice would put its own true response at an
          earlier position than the readout position, and the installed
          pyKT AKT reads response slots ``[0 .. i-1]`` into output ``i``,
          so the row would see its own response;
        * a committed entry whose authoritative temporal value is **not
          strictly earlier** than the block's own temporal value does not
          enter the prefix. A chronological holdout can interleave the
          two roles in time -- a TRAIN row may carry a later clock than
          the VALID row that is being scored -- and such a TRAIN row is
          a *future* observation for that VALID row. Leaving it in the
          prefix would let a later response move an earlier prediction.
          The exclusion is by the declared temporal value, not by the
          role, so it does not depend on how the roles were carved.

        ``bundle_id`` is never consulted, and simultaneous bundle
        membership is never inferred from the temporal field.
        """

        by_learner: dict[str, list[tuple[float, Interaction]]] = {}
        self.validate_temporal_field(rows)
        for row in rows:
            interaction = _interaction_of(row)
            value = self._temporal_value(row)
            if value is None:
                if self.missing_time_policy == MISSING_TIME_EXCLUDE:
                    self.excluded_missing_time_count += 1
                    continue
                raise AKTAdapterError(
                    "a row without the declared temporal field reached the "
                    "sequence builder"
                )
            by_learner.setdefault(interaction.learner_id, []).append(
                (value, interaction)
            )

        blocks: list[_Block] = []
        for learner in sorted(by_learner):
            learner_rows = sorted(by_learner[learner], key=lambda pair: pair[1].order)
            # The committed history is carried in full. It is *not* trimmed
            # to ``context_window`` before the temporal filter, because a
            # VALID target can occur before the tail of the TRAIN history
            # in time, and a global trim would discard the entries that are
            # admissible for that target.
            #
            # The ``context_window`` bound is applied to the *committed*
            # part of a block's history, after the strict temporal
            # admissibility filter. The rows of the current role are not
            # committed entries, so they are not subject to the bound: the
            # bound is on the carried history, not on the block's own
            # rows.
            history = _history_index(self._context.get(learner))
            context = history.ordered_entries()
            groups = _timestamp_groups(context, learner_rows)

            prefix: list[_Entry] = []
            pending: list[Interaction] = []
            pending_times: list[float] = []
            pending_timestamps: set[float] = set()

            def flush() -> None:
                nonlocal pending, pending_times, pending_timestamps
                if not pending:
                    return
                # The block's own clock is the earliest clock of its own
                # rows: the rows are ordered by the canonical ``order``,
                # and the groups are ordered by the authoritative value.
                # A committed entry whose clock is later than that is a
                # *future* observation for this block and is withheld from
                # its prefix.
                block_timestamp = min(pending_times)
                admissible = _admissible_context(prefix, block_timestamp)
                self.future_context_excluded_count += len(prefix) - len(admissible)
                blocks.append(
                    _Block(
                        learner,
                        list(pending),
                        list(pending_times),
                        False,
                        frozenset(pending_timestamps),
                        _bounded_admissible(admissible, self.context_window),
                    )
                )
                if self.max_block_rows > 0:
                    # The block is bounded, so the learner continues in a
                    # further block. The flushed rows become the history
                    # of the following blocks of the same learner: they are
                    # the learner's own earlier responses, so the later
                    # rows are conditioned on them exactly as the rows
                    # inside one unbounded block would be.
                    for row, timestamp in zip(pending, pending_times):
                        prefix.append(
                            _Entry(
                                self._concept_index(row),
                                int(row.correct),
                                self._item_index(row),
                                float(timestamp),
                            )
                        )
                pending = []
                pending_times = []
                pending_timestamps = set()

            for group in groups:
                group_rows = list(group["rows"])
                group_times = list(group["times"])
                group_context = list(group["context"])
                timestamp = group["timestamp"]
                tied = len(group["members"]) > 1

                if tied and self.tie_policy == TIE_POLICY_EQUAL_STEP_TIME:
                    flush()
                    # A committed entry whose clock is not strictly earlier
                    # than the group's own clock is a *future* observation
                    # for this group and must not reach its prediction.
                    admissible = _admissible_context(group_context, timestamp)
                    self.future_context_excluded_count += len(group_context) - len(
                        admissible
                    )
                    blocks.append(
                        _Block(
                            learner,
                            group_rows,
                            group_times,
                            True,
                            frozenset({timestamp}),
                            _bounded_admissible(
                                list(prefix) + admissible, self.context_window
                            ),
                        )
                    )
                    self.tie_group_count += 1
                    prefix.extend(group_context)
                    for row in group_rows:
                        prefix.append(
                            _Entry(
                                self._concept_index(row),
                                int(row.correct),
                                self._item_index(row),
                                float(timestamp),
                            )
                        )
                    continue

                # Not a tie group, or the declared policy treats the tie
                # as an ordinary consecutive run. Either way the observed
                # responses are true.
                #
                # The group's committed entries belong to the history that
                # precedes this block, so they enter the prefix now. The
                # group's *current* rows do not: they are the block's own
                # rows and are appended once, by _forward_block.
                #
                # A committed entry whose clock is *later* than this
                # group's clock is a future observation for this block and
                # must not enter its prefix. The exclusion is applied when
                # the block is flushed, because the block's own clock is
                # only known there.
                #
                # The block's own rows are bounded. When the pending rows
                # would exceed the bound, the block is flushed **before**
                # this group's committed entries enter the prefix. The
                # flush appends the flushed rows to the prefix, and the
                # flushed rows are strictly earlier than this group's
                # committed entries, so the prefix stays in chronological
                # order. The order is load-bearing: the installed AKT reads
                # the response slots *before* the readout position, so a
                # prefix that was not in chronological order would let a
                # later observation sit in front of an earlier one.
                if (
                    self.max_block_rows > 0
                    and pending
                    and len(pending) + len(group_rows) > self.max_block_rows
                ):
                    flush()
                prefix.extend(group_context)
                pending.extend(group_rows)
                pending_times.extend(group_times)
                pending_timestamps.add(timestamp)
            flush()
        return blocks

    def _commit(self, blocks: Sequence[_Block]) -> None:
        """Append the observed responses of the scored rows to the context.

        The committed history is retained **in full**. It is not trimmed
        to ``context_window`` here, because a chronological holdout can
        place a later role's target *before* the tail of this history in
        time, and a global trim to the tail would discard the entries
        that are admissible for that target.

        The ``context_window`` bound is applied at *read* time, after the
        strict temporal admissibility filter, by
        :meth:`_HistoryIndex.admissible`.
        """

        for block in blocks:
            history = self._context.setdefault(block.learner, _HistoryIndex())
            for row, timestamp in zip(block.rows, block.times):
                history.append(
                    _Entry(
                        self._concept_index(row),
                        int(row.correct),
                        self._item_index(row),
                        float(timestamp),
                    )
                )

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    def _predict(
        self, blocks: Sequence[_Block], *, commit: bool
    ) -> tuple[tuple[str, float], ...]:
        if not blocks:
            return ()
        import torch

        model = self._ensure_model()
        model.eval()
        output: list[tuple[str, float]] = []
        with torch.no_grad():
            for block in blocks:
                predictions, _reg, positions = self._forward_block(block, grad=False)
                for row, position in zip(block.rows, positions):
                    output.append((row.interaction_id, float(predictions[position])))
        if commit:
            self._commit(blocks)
        self.scored_row_count += len(output)
        return tuple(output)

    def _forward_block(self, block: _Block, *, grad: bool):
        """Run one forward pass and read out the block's positions."""

        import torch

        model = self._ensure_model()
        q, t, p = self._tensors_for(block)
        with _pykt_cpu_device():
            if grad:
                predictions, reg = model(q, t, p)
            else:
                with torch.no_grad():
                    predictions, reg = model(q, t, p)
        positions = list(range(len(block.context), len(block.context) + len(block.rows)))
        return predictions[0], reg, positions

    def _tensors_for(self, block: _Block):
        """Build the ``(q, t, p)`` input tensors of one block."""

        import torch

        placeholder = self.tie_placeholder_response_token

        concepts: list[int] = []
        responses: list[int] = []
        items: list[int] = []
        for entry in block.context:
            concepts.append(entry.concept)
            items.append(entry.item)
            if block.masked and entry.timestamp in block.mask_timestamps:
                if placeholder is None:
                    raise AKTAdapterError(
                        "a tie group was reached without a declared placeholder token"
                    )
                responses.append(placeholder)
            else:
                responses.append(entry.response)
        for row in block.rows:
            concepts.append(self._concept_index(row))
            items.append(self._item_index(row))
            if block.masked:
                if placeholder is None:
                    raise AKTAdapterError(
                        "a tie group was reached without a declared placeholder token"
                    )
                responses.append(placeholder)
            else:
                responses.append(int(row.correct))

        q = torch.tensor([concepts], dtype=torch.long)
        t = torch.tensor([responses], dtype=torch.long)
        p = torch.tensor([items], dtype=torch.long)
        return q, t, p

    # ------------------------------------------------------------------
    # temporal
    # ------------------------------------------------------------------
    def validate_temporal_field(self, rows: Sequence[Row]) -> None:
        """Check that every row carries the declared authoritative temporal field.

        This is the explicit validation boundary of the temporal contract.
        A row that does not carry the declared field is a **validation
        error**, not a row that is silently dropped and not a row that
        silently borrows a different clock. The adapter never falls back
        to ``timestamp`` when ``step_time`` is declared, and it never uses
        a source row index as a temporal assertion.
        """

        for row in rows:
            if self.temporal_field == TEMPORAL_FIELD_STEP_TIME:
                if not isinstance(row, AKTRow):
                    raise AKTAdapterError(
                        "the authoritative temporal field 'step_time' is not "
                        f"supplied by row {row.interaction_id!r}; the adapter "
                        "does not fall back to 'timestamp' and does not invent "
                        "a clock"
                    )
                if row.step_time is None:
                    continue
            else:
                if row.timestamp is None:
                    continue

    def _temporal_value(self, row: Row) -> float | None:
        """The authoritative temporal value of one row.

        The field is the **declared** one. There is no fallback: when the
        declared field is ``step_time`` and the row does not carry it, the
        adapter raises a validation error instead of reading
        ``timestamp`` or inventing a clock.
        """

        if self.temporal_field == TEMPORAL_FIELD_STEP_TIME:
            if not isinstance(row, AKTRow):
                raise AKTAdapterError(
                    "the authoritative temporal field 'step_time' is not "
                    f"supplied by row {row.interaction_id!r}; the adapter does "
                    "not fall back to 'timestamp' and does not invent a clock"
                )
            return row.step_time
        # The declared field is 'timestamp'. It is read from the canonical
        # interaction, because that is where the canonical schema carries
        # it. This is an explicit declaration, not an implicit fallback.
        return row.timestamp

    # ------------------------------------------------------------------
    # indexing
    # ------------------------------------------------------------------
    def _concept_index(self, row: Interaction) -> int:
        """The model-side concept index of one row.

        In ``composite_indices`` mode the row already carries the
        composite index. In ``atomic_indices`` mode the row carries the
        atomic KC identities and the approved unordered-set projection is
        applied here, so that ``(5, 7)`` and ``(7, 5)`` reach the same
        composite concept and a repeated atomic identity is removed.
        """

        if self.kc_input_mode == KC_INPUT_MODE_COMPOSITE_INDICES:
            kc_ids = row.kc_ids
            if len(kc_ids) == 0:
                raise AKTAdapterError(
                    f"row {row.interaction_id!r} carries no knowledge component; "
                    "the adapter cannot bind a concept index"
                )
            if len(kc_ids) > 1 and self.multi_kc_policy == MULTI_KC_REJECT:
                raise AKTAdapterError(
                    f"row {row.interaction_id!r} carries {len(kc_ids)} knowledge "
                    "components and multi_kc_policy is 'reject'"
                )
            index = int(kc_ids[0])
            if index < 0 or index >= len(self.kc_ids):
                raise AKTAdapterError(
                    f"row {row.interaction_id!r} carries the concept index "
                    f"{index}, which is outside the configured ordered vocabulary"
                )
            return index

        # -- atomic_indices ---------------------------------------------
        kc_ids = row.kc_ids
        if len(kc_ids) == 0:
            raise AKTAdapterError(
                f"row {row.interaction_id!r} carries no knowledge component; the "
                "adapter cannot bind a concept index"
            )
        if len(set(kc_ids)) > 1 and self.multi_kc_policy == MULTI_KC_REJECT:
            raise AKTAdapterError(
                f"row {row.interaction_id!r} carries {len(set(kc_ids))} distinct "
                "knowledge components and multi_kc_policy is 'reject'"
            )
        for value in kc_ids:
            if value < 0 or (
                self._atomic_kc_ids and value >= len(self._atomic_kc_ids)
            ):
                raise AKTAdapterError(
                    f"row {row.interaction_id!r} carries the atomic KC index "
                    f"{value}, which is outside the declared atomic vocabulary"
                )
        # The approved projection: duplicate atomic identities are removed
        # and the remainder is ordered, so that (5, 7) and (7, 5) reach the
        # same composite concept.
        key = tuple(sorted(set(kc_ids)))
        index = self._composite_index.get(key)
        if index is None:
            if self.composite_oov_policy == COMPOSITE_OOV_REJECT:
                raise AKTAdapterError(
                    f"row {row.interaction_id!r} carries the atomic knowledge "
                    f"components {list(key)}, which are not a declared composite "
                    "concept; composite_oov_policy is 'reject'"
                )
            assert self._composite_oov_index is not None
            return self._composite_oov_index
        return index

    def _item_index(self, row: Interaction) -> int:
        if not self.item_ids:
            return 0
        index = self._item_index_map.get(row.item_id)
        if index is None:
            raise AKTAdapterError(
                f"item {row.item_id!r} is not in the configured ordered vocabulary"
            )
        return index

    # ------------------------------------------------------------------
    # parameter digest
    # ------------------------------------------------------------------
    def parameter_digest(self) -> str:
        """A digest of the current parameter bytes, for stability checks."""

        import torch

        model = self._ensure_model()
        state = model.state_dict()
        digest = hashlib.sha256()
        for name in sorted(state):
            tensor = state[name]
            digest.update(name.encode("utf-8"))
            digest.update(str(tuple(tensor.shape)).encode("utf-8"))
            digest.update(
                tensor.detach().to(torch.float64).numpy().tobytes()
            )
        return digest.hexdigest()


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def composite_vocabulary_config(
    vocabulary: Any,
    *,
    atomic_kc_ids: Sequence[str],
    oov_policy: str = COMPOSITE_OOV_RESERVED_INDEX,
) -> dict[str, Any]:
    """Bind a WP4-B2 :class:`CompositeVocabulary` to an adapter config.

    The WP4-B2 preparation builds the composite vocabulary in
    ``STRUCTURAL_NUMERIC_ORDER`` over the atomic-index tuples and assigns
    index ``0`` to the reserved out-of-vocabulary representation. This
    helper turns that object into the explicit adapter configuration:

    * ``kc_input_mode`` is ``atomic_indices``, because the adapter itself
      applies the approved unordered-set projection to the row;
    * ``composite_vocabulary`` carries the atomic-index tuples in the
      registered order;
    * ``atomic_kc_ids`` carries the atomic identities in the same order
      the preparation used, so that the index space is identical;
    * ``kc_ids`` carries the composite tokens the adapter will derive,
      including the reserved OOV token when the OOV policy reserves an
      index.

    The helper never renumbers and never re-sorts: the preparation's order
    is the order the adapter consumes.
    """

    tokens = tuple(getattr(vocabulary, "tokens", ()))
    index_of_token = dict(getattr(vocabulary, "index_of_token", {}))
    oov_index = int(getattr(vocabulary, "oov_index", 0))
    oov_token = str(getattr(vocabulary, "oov_token", ""))

    # The preparation assigns the real tokens the indices 1..n, in the
    # registered order. The adapter's composite index space is the same
    # list, so the adapter's tuple list is the preparation's tokens in
    # ascending index order.
    ordered = sorted(
        tokens, key=lambda token: index_of_token.get(token, oov_index)
    )
    if [index_of_token.get(token, oov_index) for token in ordered] != list(
        range(oov_index + 1, oov_index + 1 + len(ordered))
    ):
        raise AKTAdapterError(
            "the composite vocabulary does not assign a contiguous index range "
            "after the reserved OOV index"
        )

    # Recover the atomic-index tuple of every composite token from the
    # registered encoding, so that the adapter can verify the vocabulary.
    tuples: list[tuple[int, ...]] = []
    atomic_names = tuple(str(name) for name in atomic_kc_ids)
    name_index = {name: index for index, name in enumerate(atomic_names)}
    for token in ordered:
        parts = token.split("|")
        names: list[str] = []
        for part in parts:
            length_text, _, name = part.partition(":")
            names.append(name)
        indices: list[int] = []
        for name in names:
            if name not in name_index:
                raise AKTAdapterError(
                    f"the composite token {token!r} names the atomic identity "
                    f"{name!r}, which is not in the declared atomic vocabulary"
                )
            indices.append(name_index[name])
        tuples.append(tuple(sorted(indices)))

    config: dict[str, Any] = {
        "kc_input_mode": KC_INPUT_MODE_ATOMIC_INDICES,
        "multi_kc_policy": MULTI_KC_COMPOSITE,
        "composite_oov_policy": oov_policy,
        "atomic_kc_ids": list(atomic_names),
        "composite_vocabulary": [list(key) for key in tuples],
    }
    return config


def _interaction_of(row: Row) -> Interaction:
    """The canonical interaction of a row."""

    if isinstance(row, AKTRow):
        return row.interaction
    return row


def _bounded_admissible(
    admissible: Sequence[_Entry],
    limit: int,
) -> list[_Entry]:
    """The admissible history of a block, bounded to ``context_window``.

    The bound is applied **after** the temporal admissibility filter. The
    most recent ``limit`` *admissible* entries are retained, and an entry
    that is not admissible for the block's clock never enters the retained
    set, no matter how recent it is.

    The retained entries keep the order of the admissible list, so the
    in-plan prefix keeps its place and the committed history that follows
    it keeps its place. The same-time response isolation and the
    exclusion of future responses are properties of the admissibility
    filter, and they are unchanged by this bound.
    """

    if limit <= 0 or len(admissible) <= limit:
        return list(admissible)
    return list(admissible[len(admissible) - limit :])


def _admissible_context(
    context: Sequence[_Entry],
    timestamp: float,
) -> list[_Entry]:
    """The committed entries that a prediction at ``timestamp`` may read.

    A committed entry is admissible only when its authoritative temporal
    value is **not later** than the value of the row being predicted. An
    entry that carries the same value is a same-time observation; it is
    kept here and handled by the tie masking of the block. An entry that
    carries a later value is a *future* observation and is withheld.

    The comparison is on the declared authoritative temporal field. It
    never consults the role, the row index or the bundle identity.
    """

    return [entry for entry in context if float(entry.timestamp) <= timestamp]


def _timestamp_groups(
    context: Sequence[_Entry],
    rows: Sequence[tuple[float, Interaction]],
) -> list[dict[str, Any]]:
    """Group the committed context and the current rows by the temporal value.

    The combined sequence is **sorted by the authoritative temporal
    value** before it is grouped. The sort is stable, so entries that
    share a value keep their relative order: the committed history comes
    before the current rows.

    The sort is what makes the causal contract hold. The committed context
    and the current rows are two different phases, and a chronological
    holdout can interleave them in time: a committed row may carry a
    later clock than the row that is currently being scored. Sorting by
    the authoritative value puts every strictly earlier observation in
    front of the row that may read it, and keeps every later observation
    behind it.

    A group is a maximal run of entries that share one value of the
    declared authoritative temporal field. ``members`` counts every entry
    in the group, ``rows`` holds the current rows, ``times`` holds their
    authoritative temporal values, and ``context`` holds the committed
    entries. A group with more than one member is a tie group.

    Because the combined sequence is sorted, a group is a maximal set of
    entries that share the value, not merely a maximal *run*: a
    committed entry and a current row that carry the same value are in
    the same group even when other groups lie between them in the
    unsorted input. That is what keeps a same-time response on one side
    of a phase boundary out of the other side's prediction.

    A group that holds only committed entries and no current row is
    **kept**. It is part of the learner's history and must reach the
    forward sequence; dropping it would silently remove the history from
    the prediction.
    """

    combined: list[tuple[float, Any]] = []
    for entry in context:
        combined.append((float(entry.timestamp), entry))
    for value, row in rows:
        combined.append((float(value), row))
    combined.sort(key=lambda item: item[0])

    groups: list[dict[str, Any]] = []
    index = 0
    while index < len(combined):
        timestamp = combined[index][0]
        end = index
        while end + 1 < len(combined) and combined[end + 1][0] == timestamp:
            end += 1
        members = combined[index : end + 1]
        group_rows = [item for _, item in members if isinstance(item, Interaction)]
        group_times = [
            value
            for value, item in members
            if isinstance(item, Interaction)
        ]
        group_context = [item for _, item in members if isinstance(item, _Entry)]
        groups.append(
            {
                "rows": group_rows,
                "times": group_times,
                "context": group_context,
                "members": members,
                "timestamp": timestamp,
            }
        )
        index = end + 1
    return groups


def _require_choice(name: str, config: Mapping[str, Any], allowed: Sequence[str]) -> str:
    value = config.get(name)
    if value is None:
        raise AKTAdapterError(
            f"config must declare {name!r}; the adapter does not choose one of "
            f"{tuple(allowed)}"
        )
    if value not in allowed:
        raise AKTAdapterError(
            f"{name} must be one of {tuple(allowed)}, got {value!r}"
        )
    return str(value)


def _require_positive_int(name: str, config: Mapping[str, Any]) -> int:
    value = config.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise AKTAdapterError(f"{name} must be an int")
    if value <= 0:
        raise AKTAdapterError(f"{name} must be positive")
    return int(value)


def _require_token_sequence(
    name: str,
    config: Mapping[str, Any],
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    value = config.get(name)
    if value is None:
        raise AKTAdapterError(f"config must declare {name!r}")
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise AKTAdapterError(f"{name} must be a sequence of identifiers")
    tokens = tuple(str(item) for item in value)
    if not tokens and not allow_empty:
        raise AKTAdapterError(f"{name} must not be empty")
    if len(set(tokens)) != len(tokens):
        raise AKTAdapterError(f"{name} repeats an identifier")
    return tokens


def _require_composite_vocabulary(
    config: Mapping[str, Any],
    atomic_kc_ids: Sequence[str],
) -> tuple[tuple[int, ...], ...]:
    """Read and verify the declared ordered composite vocabulary.

    The vocabulary is a sequence of atomic-index tuples. Every tuple must
    be in canonical form: distinct indices in ascending order. The
    sequence must be in ``STRUCTURAL_NUMERIC_ORDER``, so the mapping is
    deterministic and independent of the source-row iteration order.
    """

    value = config.get("composite_vocabulary")
    if value is None:
        raise AKTAdapterError(
            "config must declare 'composite_vocabulary'; the adapter does not "
            "derive a composite vocabulary from the rows"
        )
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise AKTAdapterError("composite_vocabulary must be a sequence of tuples")
    tuples: list[tuple[int, ...]] = []
    for entry in value:
        if isinstance(entry, (str, bytes)) or not isinstance(entry, Sequence):
            raise AKTAdapterError(
                "every composite_vocabulary entry must be a sequence of atomic "
                "KC indices"
            )
        indices: list[int] = []
        for item in entry:
            if isinstance(item, bool) or not isinstance(item, int):
                raise AKTAdapterError(
                    "every atomic KC index must be an int, "
                    f"got {type(item).__name__}"
                )
            indices.append(int(item))
        if not indices:
            raise AKTAdapterError(
                "a composite_vocabulary entry must carry at least one atomic KC "
                "index"
            )
        if len(set(indices)) != len(indices):
            raise AKTAdapterError(
                "a composite_vocabulary entry repeats an atomic KC index"
            )
        if indices != sorted(indices):
            raise AKTAdapterError(
                "a composite_vocabulary entry must list its atomic KC indices in "
                "ascending order"
            )
        for index in indices:
            if index < 0 or (atomic_kc_ids and index >= len(atomic_kc_ids)):
                raise AKTAdapterError(
                    f"the atomic KC index {index} is outside the declared atomic "
                    "vocabulary"
                )
        tuples.append(tuple(indices))
    if len(set(tuples)) != len(tuples):
        raise AKTAdapterError("composite_vocabulary repeats a composite concept")
    keys = [structural_numeric_sort_key(key) for key in tuples]
    if keys != sorted(keys):
        raise AKTAdapterError(
            "composite_vocabulary must be in STRUCTURAL_NUMERIC_ORDER"
        )
    return tuple(tuples)


def _composite_token_for(
    tuple_: Sequence[int], atomic_kc_ids: Sequence[str]
) -> str:
    """The registered composite token of one atomic-index tuple."""

    if atomic_kc_ids:
        names = tuple(atomic_kc_ids[index] for index in tuple_)
    else:
        names = tuple(str(index) for index in tuple_)
    projection = project_unordered_set(names)
    return composite_token(projection.atomic_sorted_unique)


def _composite_oov_token() -> str:
    """The reserved out-of-vocabulary composite token."""

    return composite_token(("<OOV>",))


def _module_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pykt_akt_sha256() -> str:
    import pykt.models.akt as akt_module

    origin = getattr(akt_module, "__file__", None)
    if not isinstance(origin, str) or origin == "":
        raise AKTAdapterError("the third-party AKT module has no source file")
    return _module_sha256(Path(origin))


#: The attribute of ``pykt.models.akt`` that decides where the module puts
#: its attention masks and positional tensors. pyKT 0.0.38 sets it once, at
#: import time, to CUDA whenever ``torch.cuda.is_available()``.
_PYKT_DEVICE_ATTRIBUTE = "device"


@contextlib.contextmanager
def _pykt_cpu_device() -> Iterator[None]:
    """Pin pyKT's module-global device to CPU for one forward pass.

    The AKT adapter is CPU-only: it builds every parameter and input
    tensor on CPU and never requests CUDA. pyKT 0.0.38, however, places
    the attention mask on its import-time global device, so on a machine
    with a CUDA build of PyTorch a CPU forward pass fails with
    ``expected self and mask to be on the same device``.

    The override is scoped to the ``with`` block and restores the previous
    value on exit, including on error. It is not an import-order trick: it
    is applied around exactly the third-party call it protects.

    Limitations, stated explicitly:

    * it changes a process-global attribute of a third-party module, so it
      is not safe to run AKT forwards concurrently from several threads;
    * it does not change the adapter's supported device (CPU) and does not
      make AKT run on CUDA.
    """

    try:
        import pykt.models.akt as akt_module
    except ImportError:  # pragma: no cover - the caller reports the error
        yield
        return
    import torch

    missing = object()
    previous = getattr(akt_module, _PYKT_DEVICE_ATTRIBUTE, missing)
    akt_module.device = torch.device("cpu")
    try:
        yield
    finally:
        if previous is missing:
            try:
                del akt_module.device
            except AttributeError:
                pass
        else:
            akt_module.device = previous


def _encode_state_dict(state: Mapping[str, Any]) -> dict[str, Any]:
    encoded: dict[str, Any] = {}
    for name in sorted(state):
        tensor = state[name]
        encoded[name] = {
            "shape": list(tensor.shape),
            "values": [float(value) for value in tensor.detach().reshape(-1).tolist()],
        }
    return encoded


def _decode_state_dict(model: Any, encoded: Mapping[str, Any]) -> None:
    import torch

    current = model.state_dict()
    if sorted(current) != sorted(encoded):
        raise AKTAdapterError(
            "checkpoint state_dict does not describe this model: "
            f"{sorted(set(encoded) ^ set(current))}"
        )
    restored: dict[str, Any] = {}
    for name, item in encoded.items():
        shape = tuple(int(value) for value in item["shape"])
        values = item["values"]
        expected = 1
        for dimension in shape:
            expected *= dimension
        if len(values) != expected:
            raise AKTAdapterError(
                f"checkpoint tensor {name!r} has {len(values)} values but shape "
                f"{list(shape)} needs {expected}"
            )
        restored[name] = torch.tensor(
            values, dtype=current[name].dtype
        ).reshape(shape)
    model.load_state_dict(restored)


def _encode_optimizer_state(optimizer: Any) -> dict[str, Any]:
    """Encode an optimizer's state as plain JSON-safe data.

    The optimizer state holds tensors, so the encoding is the same
    shape/values encoding that the model weights use.
    """

    state = optimizer.state_dict()
    encoded_groups: list[dict[str, Any]] = []
    for group in state.get("param_groups", []):
        encoded_group = {}
        for key, value in group.items():
            if isinstance(value, (list, tuple)):
                encoded_group[key] = list(value)
            elif isinstance(value, (str, int, float, bool)) or value is None:
                encoded_group[key] = value
            else:
                encoded_group[key] = repr(value)
        encoded_groups.append(encoded_group)
    encoded_state: dict[str, Any] = {}
    for identifier, entry in state.get("state", {}).items():
        encoded_entry: dict[str, Any] = {}
        for key, value in entry.items():
            if hasattr(value, "detach") and hasattr(value, "reshape"):
                encoded_entry[key] = {
                    "shape": list(value.shape),
                    "values": [
                        float(number) for number in value.detach().reshape(-1).tolist()
                    ],
                }
            elif isinstance(value, (list, tuple)):
                encoded_entry[key] = list(value)
            elif isinstance(value, (str, int, float, bool)) or value is None:
                encoded_entry[key] = value
            else:
                encoded_entry[key] = repr(value)
        encoded_state[str(identifier)] = encoded_entry
    return {
        "param_groups": encoded_groups,
        "state": encoded_state,
        "state_keys_are_parameter_indices": True,
    }


def _decode_optimizer_state(optimizer: Any, encoded: Mapping[str, Any]) -> None:
    """Restore an optimizer state that :func:`_encode_optimizer_state` wrote.

    The optimizer's parameter order is the order of its parameter groups,
    and the encoded state is keyed by the **parameter index**, so the
    restoration does not depend on the parameter objects' identity.
    """

    import torch

    if not isinstance(encoded, dict):
        raise AKTAdapterError("optimizer state must be an object")
    encoded_groups = encoded.get("param_groups")
    encoded_state = encoded.get("state")
    if not isinstance(encoded_groups, list) or not isinstance(encoded_state, dict):
        raise AKTAdapterError("optimizer state must carry param_groups and state")

    parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]
    if len(encoded_groups) != len(optimizer.param_groups):
        raise AKTAdapterError(
            "optimizer state has a different number of parameter groups than the "
            f"optimizer: {len(encoded_groups)} != {len(optimizer.param_groups)}"
        )
    for group, encoded_group in zip(optimizer.param_groups, encoded_groups):
        for key, value in encoded_group.items():
            if key == "params":
                continue
            if isinstance(value, str):
                # ``repr``-encoded values are restored verbatim, so a
                # non-primitive hyperparameter keeps its exact identity.
                group[key] = value
            else:
                group[key] = value

    state: dict[int, dict[str, Any]] = {}
    for identifier, encoded_entry in encoded_state.items():
        try:
            index = int(identifier)
        except (TypeError, ValueError) as exc:
            raise AKTAdapterError(
                f"optimizer state key {identifier!r} is not a parameter index"
            ) from exc
        if index < 0 or index >= len(parameters):
            raise AKTAdapterError(
                f"optimizer state refers to parameter index {index}, but the "
                f"optimizer holds {len(parameters)} parameters"
            )
        parameter = parameters[index]
        restored: dict[str, Any] = {}
        for key, value in encoded_entry.items():
            if isinstance(value, dict) and "shape" in value and "values" in value:
                shape = tuple(int(number) for number in value["shape"])
                numbers = value["values"]
                expected = 1
                for dimension in shape:
                    expected *= dimension
                if len(numbers) != expected:
                    raise AKTAdapterError(
                        f"optimizer state tensor {key!r} has {len(numbers)} values "
                        f"but shape {list(shape)} needs {expected}"
                    )
                restored[key] = torch.tensor(
                    numbers, dtype=parameter.dtype
                ).reshape(shape)
            else:
                restored[key] = value
        state[index] = restored
    # PyTorch's optimizer state is keyed by the **parameter object**, so
    # the decoded index-keyed state is re-keyed onto the live parameters.
    optimizer.state = {
        parameters[index]: entry for index, entry in state.items()
    }


def _encode_numpy_rng_state(state: Any) -> dict[str, Any]:
    """Encode NumPy's legacy global random state as JSON-safe data."""

    name, keys, position, has_gauss, cached_gaussian = state
    return {
        "name": str(name),
        "keys": [int(value) for value in keys],
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _decode_numpy_rng_state(encoded: Mapping[str, Any]) -> Any:
    """Decode the NumPy random state that :func:`_encode_numpy_rng_state` wrote."""

    import numpy as np

    if not isinstance(encoded, dict):
        raise AKTAdapterError("recovery checkpoint numpy rng_state is malformed")
    required = ("name", "keys", "position", "has_gauss", "cached_gaussian")
    missing = [key for key in required if key not in encoded]
    if missing:
        raise AKTAdapterError(
            f"recovery checkpoint numpy rng_state is missing {missing}"
        )
    return (
        str(encoded["name"]),
        np.array([int(value) for value in encoded["keys"]], dtype=np.uint32),
        int(encoded["position"]),
        int(encoded["has_gauss"]),
        float(encoded["cached_gaussian"]),
    )


def _capture_rng_state() -> dict[str, Any]:
    """Capture the random state that a continued run must resume.

    The Python, NumPy and PyTorch states are captured. The CUDA states
    are captured too when a CUDA device is available, and the key is
    simply absent when it is not.
    """

    import random

    import numpy as np
    import torch

    captured: dict[str, Any] = {
        "python": list(random.getstate()),
        "numpy": _encode_numpy_rng_state(np.random.get_state()),
        "torch": [int(value) for value in torch.get_rng_state().tolist()],
    }
    if torch.cuda.is_available():
        captured["cuda"] = [
            [int(value) for value in state.tolist()]
            for state in torch.cuda.get_rng_state_all()
        ]
    return captured


def _restore_rng_state(captured: Mapping[str, Any]) -> None:
    """Restore the random state that :func:`_capture_rng_state` captured."""

    import random

    import numpy as np
    import torch

    python_state = captured.get("python")
    if not isinstance(python_state, list) or len(python_state) != 3:
        raise AKTAdapterError("recovery checkpoint python rng_state is malformed")
    random.setstate(
        (
            int(python_state[0]),
            tuple(int(value) for value in python_state[1]),
            python_state[2],
        )
    )
    numpy_state = captured.get("numpy")
    if not isinstance(numpy_state, dict):
        raise AKTAdapterError("recovery checkpoint numpy rng_state is malformed")
    np.random.set_state(_decode_numpy_rng_state(numpy_state))
    torch_state = captured.get("torch")
    if not isinstance(torch_state, list):
        raise AKTAdapterError("recovery checkpoint torch rng_state is malformed")
    torch.set_rng_state(torch.tensor([int(value) for value in torch_state], dtype=torch.uint8))
    cuda_state = captured.get("cuda")
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [
                torch.tensor([int(value) for value in state], dtype=torch.uint8)
                for state in cuda_state
            ]
        )


def _write_json_atomically(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a JSON artefact without ever leaving a half-written file.

    The recovery checkpoint is rewritten after every completed epoch, so
    a crash during the write must not destroy the previous, complete
    checkpoint. The bytes are written to a temporary file in the same
    directory and then moved into place.
    """

    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(path.parent),
        prefix=path.name + ".",
        suffix=".incomplete",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
