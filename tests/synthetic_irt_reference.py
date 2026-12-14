"""Compare the synthetic IRT demonstration with its numerical reference.

Three different questions must not be confused:

* **Exact artifact integrity** - the checkpoint bytes on disk are the bytes
  whose SHA-256 is recorded in the summary and in the formal evidence, and
  the TEST evaluation does not change them. This is checked exactly, with
  hashes, in the tests and in ``tools/check_synthetic_demo.py``.
* **Same-environment repeatability** - two runs in one environment produce
  the same checkpoint hash and the same VALID trace hash. This is also
  checked exactly.
* **Cross-platform numerical reproducibility** - the decoded scientific
  state and the prediction probabilities agree with the accepted reference
  within ``atol=1e-12, rtol=1e-12``. Binary hashes of a float64 training
  result are not portable across platforms or CPU architectures, so they
  are not compared across platforms.

The reference fixture was generated from the accepted Windows reference run
of the unchanged baseline implementation, and its generation verified that
run against the recorded historical checkpoint and VALID trace hashes. The
historical hashes stay recorded as platform-specific observations.

The fixture holds synthetic data only.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

ATOL = 1e-12
RTOL = 1e-12

REFERENCE_PATH = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "synthetic_irt_reference"
    / "reference_v0_3_0.json"
)

CHECKPOINT_SCALARS = (
    "eta_r",
    "theta_lr",
    "b_lr",
    "theta_l2",
    "b_l2",
)
CHECKPOINT_BOOLEANS = ("use_residual", "learn_b", "freeze_global_in_eval")
CHECKPOINT_INTEGERS = ("n_students", "n_problems", "n_skills")
CHECKPOINT_STRINGS = ("format_id", "model_kind", "residual_update")


class ReferenceMismatch(AssertionError):
    """The observed state does not match the numerical reference."""


def load_reference(path: str | Path | None = None) -> dict[str, Any]:
    """Load the numerical reference fixture."""

    location = REFERENCE_PATH if path is None else Path(path)
    return json.loads(location.read_text(encoding="utf-8"))


def _finite(value: float, where: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ReferenceMismatch(f"{where}: non-finite value {value!r}")
    return number


def compare_floats(
    expected: Sequence[float],
    observed: Sequence[float],
    *,
    atol: float = ATOL,
    rtol: float = RTOL,
    where: str = "values",
) -> float:
    """Compare two float sequences elementwise and return the max abs diff."""

    expected_list = list(expected)
    observed_list = list(observed)
    if len(expected_list) != len(observed_list):
        raise ReferenceMismatch(
            f"{where}: length {len(observed_list)} != reference {len(expected_list)}"
        )
    maximum = 0.0
    failures: list[str] = []
    for index, (want, got) in enumerate(zip(expected_list, observed_list)):
        want_value = _finite(want, f"{where}[{index}] reference")
        got_value = _finite(got, f"{where}[{index}] observed")
        difference = abs(got_value - want_value)
        maximum = max(maximum, difference)
        if difference > atol + rtol * abs(want_value):
            failures.append(
                f"{where}[{index}]: {got_value!r} != {want_value!r} "
                f"(|diff|={difference!r})"
            )
    if failures:
        shown = "\n".join(failures[:10])
        more = "" if len(failures) <= 10 else f"\n... {len(failures) - 10} more"
        raise ReferenceMismatch(
            f"{where}: {len(failures)} value(s) exceed atol={atol}, rtol={rtol}\n"
            f"{shown}{more}"
        )
    return maximum


def _check_same(expected: Any, observed: Any, where: str) -> None:
    if observed != expected:
        raise ReferenceMismatch(f"{where}: {observed!r} != reference {expected!r}")


def compare_checkpoint(
    reference: Mapping[str, Any],
    state: Mapping[str, Any],
) -> float:
    """Compare a decoded native checkpoint state with the reference."""

    _check_same(reference["format_id"], state["format_id"], "checkpoint.format_id")
    _check_same(reference["model_kind"], state["model_kind"], "checkpoint.model_kind")
    for key in CHECKPOINT_INTEGERS:
        _check_same(reference[key], state[key], f"checkpoint.{key}")
    for key in CHECKPOINT_BOOLEANS:
        _check_same(reference[key], state[key], f"checkpoint.{key}")
    for key in CHECKPOINT_SCALARS:
        compare_floats([reference[key]], [state[key]], where=f"checkpoint.{key}")
    _check_same(
        reference["residual_update"],
        state["residual_update"],
        "checkpoint.residual_update",
    )
    theta_max = compare_floats(reference["theta"], state["theta"], where="checkpoint.theta")
    b_max = compare_floats(reference["b"], state["b"], where="checkpoint.b")
    return max(theta_max, b_max)


def compare_predictions(
    reference: Sequence[Mapping[str, Any]],
    observed: Sequence[Mapping[str, Any]],
    *,
    where: str,
) -> float:
    """Compare prediction rows: identity and order exactly, probability by tolerance."""

    reference_list = list(reference)
    observed_list = list(observed)
    if len(observed_list) != len(reference_list):
        raise ReferenceMismatch(
            f"{where}: {len(observed_list)} rows != reference {len(reference_list)}"
        )
    for index, (want, got) in enumerate(zip(reference_list, observed_list)):
        if got["interaction_id"] != want["interaction_id"]:
            raise ReferenceMismatch(
                f"{where}[{index}]: row {got['interaction_id']!r} != "
                f"reference {want['interaction_id']!r}"
            )
    return compare_floats(
        [row["probability"] for row in reference_list],
        [row["probability"] for row in observed_list],
        where=f"{where}.probability",
    )


def compare_metrics(
    reference: Mapping[str, Any],
    observed: Mapping[str, Any],
    *,
    where: str,
) -> float:
    """Compare metric dictionaries: keys exactly, values by tolerance."""

    if set(observed) != set(reference):
        raise ReferenceMismatch(
            f"{where}: keys {sorted(observed)} != reference {sorted(reference)}"
        )
    numbers = [key for key in reference if key != "n"]
    _check_same(reference["n"], observed["n"], f"{where}.n")
    return compare_floats(
        [reference[key] for key in numbers],
        [observed[key] for key in numbers],
        where=where,
    )


def summarize_comparison(
    *,
    checkpoint_max_abs_diff: float,
    valid_max_abs_diff: float,
    test_max_abs_diff: float,
    valid_metric_max_abs_diff: float,
    test_metric_max_abs_diff: float,
) -> dict[str, Any]:
    """Build the diagnostic record that is retained as evidence."""

    return {
        "reference": "synthetic_irt_numerical_reference_v0_3_0",
        "atol": ATOL,
        "rtol": RTOL,
        "checkpoint_max_abs_diff": checkpoint_max_abs_diff,
        "valid_prediction_max_abs_diff": valid_max_abs_diff,
        "test_prediction_max_abs_diff": test_max_abs_diff,
        "valid_metric_max_abs_diff": valid_metric_max_abs_diff,
        "test_metric_max_abs_diff": test_metric_max_abs_diff,
    }
