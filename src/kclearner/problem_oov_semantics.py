"""Problem-OOV execution semantics for the psychometric streaming path.

Two execution semantics exist for the IRT and AR-KT families:

``legacy_problem_oov_sentinel_aliasing_v1``
    The historical MAIN_V1 behaviour. A problem-OOV row is represented by the
    dense item index ``0``, which is also the dense index of the first real
    item in the lexicographic MAIN_V1 item order. The row therefore *reads*
    the difficulty of that real item. The item difficulty is not written,
    because the problem-OOV rows only exist on the nominal TEST tail, which
    runs in the evaluation phase, where the global item parameter is frozen.

``problem_oov_neutral_difficulty_v1``
    The corrected behaviour. A problem-OOV row is recognised by an explicit
    marker and reads a **fixed neutral difficulty of ``0.0``**. It never
    reads the difficulty of any real item, and it never writes any real item
    difficulty. The learner ability update, the AR-KT anchor update, the
    applicable knowledge-component residual innovation tracking, the KC
    multiplicity, the missing-KC behaviour, the shared pre-bundle prediction
    state, and the metric exclusion of the OOV row are all unchanged.

The neutral difficulty is a declared **execution convention**, not an
estimate of the true difficulty of an unknown item.

The identifier is an execution-semantics identity. It is bound into the run
configuration, the configuration hash, the freeze identity, and the
evaluation gate, so that a historical run and a corrected run can never be
confused with one another.

The identifier is deliberately **not** the general ``EVALUATION_SEMANTICS``
compatibility version: that version covers the whole evaluation contract,
while this identifier selects one OOV convention inside it.
"""

from __future__ import annotations

__all__ = [
    "LEGACY_PROBLEM_OOV_SEMANTICS_ID",
    "NEUTRAL_PROBLEM_OOV_SEMANTICS_ID",
    "PROBLEM_OOV_SEMANTICS_IDS",
    "DEFAULT_PROBLEM_OOV_SEMANTICS_ID",
    "NEUTRAL_PROBLEM_OOV_DIFFICULTY",
    "ProblemOOVSemanticsError",
    "neutral_problem_oov_difficulty",
    "resolve_problem_oov_semantics_id",
    "validate_problem_oov_semantics_id",
]

#: The historical MAIN_V1 sentinel aliasing behaviour.
LEGACY_PROBLEM_OOV_SEMANTICS_ID = "legacy_problem_oov_sentinel_aliasing_v1"

#: The corrected explicit-OOV neutral-difficulty behaviour.
NEUTRAL_PROBLEM_OOV_SEMANTICS_ID = "problem_oov_neutral_difficulty_v1"

#: Every supported problem-OOV execution semantics identifier.
PROBLEM_OOV_SEMANTICS_IDS = (
    LEGACY_PROBLEM_OOV_SEMANTICS_ID,
    NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
)

#: The semantics used when nothing is declared explicitly.
#:
#: The default is the historical behaviour, so that every existing entry
#: point keeps its result and no run changes silently. A corrected workflow
#: must select :data:`NEUTRAL_PROBLEM_OOV_SEMANTICS_ID` explicitly.
DEFAULT_PROBLEM_OOV_SEMANTICS_ID = LEGACY_PROBLEM_OOV_SEMANTICS_ID

#: The fixed difficulty a problem-OOV row reads under the corrected
#: semantics. It is a constant, not a parameter and not a trainable value.
NEUTRAL_PROBLEM_OOV_DIFFICULTY = 0.0


class ProblemOOVSemanticsError(ValueError):
    """An unknown problem-OOV execution semantics identifier was requested."""


def validate_problem_oov_semantics_id(value: object) -> str:
    """Return a supported semantics identifier, or reject the value.

    An unknown identifier is rejected. It never falls back to the
    historical behaviour and never falls back to the corrected behaviour.
    """

    if not isinstance(value, str) or value == "":
        raise ProblemOOVSemanticsError(
            "problem_oov_semantics_id must be a non-empty string"
        )
    if value not in PROBLEM_OOV_SEMANTICS_IDS:
        raise ProblemOOVSemanticsError(
            f"unknown problem_oov_semantics_id {value!r}; "
            f"supported: {list(PROBLEM_OOV_SEMANTICS_IDS)}"
        )
    return value


def resolve_problem_oov_semantics_id(value: object | None) -> str:
    """Resolve a declared semantics identifier, or the historical default.

    ``None`` means "not declared". The historical behaviour is then used,
    so that an existing entry point keeps its result unchanged.
    """

    if value is None:
        return DEFAULT_PROBLEM_OOV_SEMANTICS_ID
    return validate_problem_oov_semantics_id(value)


def neutral_problem_oov_difficulty() -> float:
    """The fixed neutral difficulty of a problem-OOV row.

    It is the same constant in every execution, so a corrected run never
    depends on the real item parameters.
    """

    return NEUTRAL_PROBLEM_OOV_DIFFICULTY
