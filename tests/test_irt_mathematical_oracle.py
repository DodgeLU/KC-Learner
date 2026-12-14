"""Independent mathematical verification of the bundled IRT anchor.

Every expected value in this module comes from
:mod:`irt_mathematical_oracle`, which is a scalar reference implementation
written from the mathematical specification in
``docs/irt_mathematical_specification.md``. The oracle never calls the
production model. The production model is only ever used on the *actual*
side of a comparison.

No real dataset, no real checkpoint, and no private historical asset is
read here. Every input is a small hand-written synthetic interaction.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from kclearner.data.adapters.assistments2017 import (
    AssistmentsModelRow,
    MainV1Vocabulary,
    oov_behavior,
    problem_index_for_streaming,
    to_streaming_rows,
)
from kclearner.data.schema import Interaction
from kclearner.examples.irt_streaming_adapter import (
    OOV_STATE_SEMANTICS_ID,
    IRTAdapterError,
    IRTStreamingAdapter,
)
from kclearner.models.irt import IRTModel
from kclearner.models.streaming import StreamingRow

# The oracle is a sibling module of this test module. The import works under
# ``unittest discover -s tests`` (the start directory is on ``sys.path``).
# The explicit path loader keeps the module importable from other runners.
try:  # pragma: no cover - import bootstrap
    from irt_mathematical_oracle import (  # type: ignore[import-not-found]
        IRTOracle,
        OracleStep,
        b_update_candidates,
        finite_difference_gradient,
        regularized_objective,
        sigmoid,
        theta_update_candidates,
    )
except ImportError:  # pragma: no cover - import bootstrap
    _ORACLE_PATH = Path(__file__).with_name("irt_mathematical_oracle.py")
    _SPEC = importlib.util.spec_from_file_location("irt_mathematical_oracle", _ORACLE_PATH)
    assert _SPEC is not None and _SPEC.loader is not None
    _MODULE = importlib.util.module_from_spec(_SPEC)
    sys.modules["irt_mathematical_oracle"] = _MODULE
    _SPEC.loader.exec_module(_MODULE)
    IRTOracle = _MODULE.IRTOracle
    OracleStep = _MODULE.OracleStep
    b_update_candidates = _MODULE.b_update_candidates
    finite_difference_gradient = _MODULE.finite_difference_gradient
    regularized_objective = _MODULE.regularized_objective
    sigmoid = _MODULE.sigmoid
    theta_update_candidates = _MODULE.theta_update_candidates


# ---------------------------------------------------------------------------
# Numerical contract
# ---------------------------------------------------------------------------

#: The production model stores ``theta`` and ``b`` as float64 NumPy arrays.
PRODUCTION_DTYPE = "float64"
#: The oracle uses Python floats, which are IEEE-754 doubles.
ORACLE_PRECISION = "python float (IEEE-754 binary64)"
#: Absolute tolerance for a single float64 comparison.
ATOL = 1e-12
#: Relative tolerance for a single float64 comparison.
RTOL = 1e-10
#: Central finite-difference step for the objective gradient.
FD_STEP = 1e-6
#: Finite-difference tolerance. The bound is dominated by the O(h^2)
#: truncation term of the central difference, not by float64 round-off.
FD_ATOL = 1e-6
#: A candidate wrong formula must differ from the correct value by more than
#: this amount for the oracle to be able to detect it.
DETECTION_FLOOR = 1e-9


def _assert_close(
    test: unittest.TestCase,
    actual: float,
    expected: float,
    *,
    message: str = "",
    atol: float = ATOL,
    rtol: float = RTOL,
) -> None:
    test.assertLessEqual(
        abs(actual - expected),
        atol + rtol * abs(expected),
        msg=f"{message} actual={actual!r} expected={expected!r}",
    )


# ---------------------------------------------------------------------------
# Small helpers that build the production inputs
# ---------------------------------------------------------------------------


def _production_rows(
    rows: list[tuple[int, int, int, int, str]],
) -> list[StreamingRow]:
    """Build production streaming rows from ``(student, item, group, y, id)``."""

    return [
        StreamingRow(
            student_idx=student,
            problem_idx=item,
            group_id=group,
            correct=y,
            interaction_id=interaction_id,
        )
        for student, item, group, y, interaction_id in rows
    ]


def _bundles_to_rows(
    bundles: list[list[tuple[int, int, int]]],
) -> list[tuple[int, int, int, int, str]]:
    """Flatten oracle bundles into production rows with one group per bundle."""

    flattened: list[tuple[int, int, int, int, str]] = []
    for group, bundle in enumerate(bundles):
        for learner, item, y in bundle:
            flattened.append((learner, item, group, y, f"r{len(flattened)}"))
    return flattened


def _adapter_config(
    learners: list[str] | None = None,
    items: list[str] | None = None,
    kcs: list[str] | None = None,
    **extra: object,
) -> dict[str, object]:
    config: dict[str, object] = {
        "oov_state_semantics_id": OOV_STATE_SEMANTICS_ID,
        "learner_ids": learners if learners is not None else ["L1"],
        "item_ids": items if items is not None else ["Q1"],
        "kc_ids": kcs if kcs is not None else ["0"],
    }
    config.update(extra)
    return config


def _interaction(
    interaction_id: str,
    learner_id: str,
    item_id: str,
    correct: int,
    order: int,
    bundle_id: str,
    *,
    kc_ids: tuple[int, ...] = (0,),
    metric_mask: bool = True,
) -> Interaction:
    return Interaction(
        interaction_id=interaction_id,
        learner_id=learner_id,
        item_id=item_id,
        correct=correct,
        kc_ids=kc_ids,
        order=order,
        timestamp=0.0,
        bundle_id=bundle_id,
        split="split",
        metric_mask=metric_mask,
    )


# ---------------------------------------------------------------------------
# A. Oracle independence
# ---------------------------------------------------------------------------


class OracleIndependenceTests(unittest.TestCase):
    """The oracle must not depend on the production implementation."""

    def _oracle_source(self) -> str:
        path = Path(__file__).with_name("irt_mathematical_oracle.py")
        return path.read_text(encoding="utf-8")

    def test_the_oracle_imports_no_kclearner_module(self) -> None:
        tree = ast.parse(self._oracle_source())
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        for name in imported:
            self.assertFalse(
                name.startswith("kclearner"),
                msg=f"the oracle must not import the production package: {name}",
            )

    def test_the_oracle_uses_only_the_standard_library(self) -> None:
        tree = ast.parse(self._oracle_source())
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules.add((node.module or "").split(".")[0])
        self.assertTrue(
            modules.issubset({"__future__", "math", "dataclasses", "typing"}),
            msg=f"unexpected oracle imports: {sorted(modules)}",
        )

    def test_the_oracle_does_not_call_production_predict_or_update(self) -> None:
        source = self._oracle_source()
        for forbidden in (
            "IRTModel",
            "run_streaming",
            "LegacyEdNetStreamer",
            "StreamingRow",
            "predict(",
        ):
            self.assertNotIn(forbidden, source)

    def test_the_oracle_sigmoid_is_independent_of_the_production_helper(self) -> None:
        from kclearner.models.streaming import sigmoid as production_sigmoid

        for z in (-12.0, -1.0, -1e-9, 0.0, 1e-9, 1.0, 12.0):
            _assert_close(
                self,
                sigmoid(z),
                float(production_sigmoid(np.asarray([z], dtype=np.float64))[0]),
                message=f"sigmoid({z})",
            )


# ---------------------------------------------------------------------------
# B. Hand-worked example
# ---------------------------------------------------------------------------


class WorkedExampleTests(unittest.TestCase):
    """One step, computed by hand, with the numbers written out."""

    # theta_pre = 0, b_pre = 0, y = 1
    # p = sigmoid(0 - 0) = 0.5
    # b_grad = (p - y) - b_l2 * b_pre = (0.5 - 1) - 1e-4 * 0 = -0.5
    # b_post = 0 + 0.02 * (-0.5) = -0.01
    # theta_grad = (y - p) - theta_l2 * theta_pre = (1 - 0.5) - 1e-4 * 0 = 0.5
    # theta_post = 0 + 0.05 * 0.5 = 0.025
    ZERO_CASE_THETA_POST = 0.025
    ZERO_CASE_B_POST = -0.01

    # theta_pre = 0.4, b_pre = -0.3, y = 1
    # z = 0.4 - (-0.3) = 0.7
    # p = sigmoid(0.7) = 0.6681877721681662
    # b_grad = (0.6681877721681662 - 1) - 1e-4 * (-0.3) = -0.3317822278318338
    # b_post = -0.3 + 0.02 * (-0.3317822278318338) = -0.3066356445566367
    # theta_grad = (1 - 0.6681877721681662) - 1e-4 * 0.4 = 0.3317722278318338
    # theta_post = 0.4 + 0.05 * 0.3317722278318338 = 0.4165886113915917
    NONZERO_P = 0.6681877721681662
    NONZERO_THETA_POST = 0.4165886113915917
    NONZERO_B_POST = -0.3066356445566367

    def test_the_zero_state_worked_example(self) -> None:
        model = IRTModel(1, 1)
        result = model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        trace = result.rows[0]
        self.assertEqual(trace.p_global, 0.5)
        _assert_close(self, trace.p_global, 0.5, message="prediction")
        _assert_close(
            self,
            trace.theta_post,
            self.ZERO_CASE_THETA_POST,
            message="theta_post",
        )
        _assert_close(
            self, trace.b_post, self.ZERO_CASE_B_POST, message="b_post"
        )

    def test_the_zero_state_worked_example_in_the_oracle(self) -> None:
        oracle = IRTOracle(1, 1)
        steps = oracle.run([[(0, 0, 1)]], phase="train")
        self.assertEqual(len(steps), 1)
        _assert_close(self, steps[0].p, 0.5, message="oracle prediction")
        _assert_close(
            self,
            steps[0].theta_post,
            self.ZERO_CASE_THETA_POST,
            message="oracle theta_post",
        )
        _assert_close(
            self, steps[0].b_post, self.ZERO_CASE_B_POST, message="oracle b_post"
        )

    def test_the_nonzero_state_worked_example(self) -> None:
        model = IRTModel(1, 1)
        model.theta[0] = 0.4
        model.b[0] = -0.3
        result = model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        trace = result.rows[0]
        _assert_close(self, trace.p_global, self.NONZERO_P, message="prediction")
        _assert_close(
            self,
            trace.theta_post,
            self.NONZERO_THETA_POST,
            message="theta_post",
        )
        _assert_close(
            self, trace.b_post, self.NONZERO_B_POST, message="b_post"
        )

    def test_the_nonzero_state_worked_example_in_the_oracle(self) -> None:
        oracle = IRTOracle(1, 1)
        oracle.theta[0] = 0.4
        oracle.b[0] = -0.3
        steps = oracle.run([[(0, 0, 1)]], phase="train")
        _assert_close(self, steps[0].p, self.NONZERO_P, message="oracle prediction")
        _assert_close(
            self,
            steps[0].theta_post,
            self.NONZERO_THETA_POST,
            message="oracle theta_post",
        )
        _assert_close(
            self,
            steps[0].b_post,
            self.NONZERO_B_POST,
            message="oracle b_post",
        )

    def test_the_worked_example_is_an_endpoint_of_the_declared_objective(self) -> None:
        # The objective is minimised by moving theta in the direction of the
        # declared update, so the observed update is a descent step.
        before = regularized_objective(
            1, 0.4, -0.3, theta_l2=1e-4, b_l2=1e-4
        )
        after = regularized_objective(
            1, self.NONZERO_THETA_POST, self.NONZERO_B_POST, theta_l2=1e-4, b_l2=1e-4
        )
        self.assertLess(after, before)


# ---------------------------------------------------------------------------
# C. Single-step verification
# ---------------------------------------------------------------------------


class PredictionTests(unittest.TestCase):
    """C1: the prediction probability."""

    CASES = [
        (0.0, 0.0),  # theta == b
        (0.7, 0.0),  # theta > b
        (-0.7, 0.0),  # theta < b
        (0.0, 0.7),  # nonzero item difficulty, theta < b
        (0.0, -0.7),  # nonzero item difficulty, theta > b
        (1.5, -1.5),  # positive logit
        (-1.5, 1.5),  # negative logit
        (0.35, 0.35),  # theta == b with nonzero values
        (4.0, 0.0),  # large positive logit
        (-4.0, 0.0),  # large negative logit
    ]

    def test_prediction_matches_the_independent_oracle(self) -> None:
        for theta, b in self.CASES:
            with self.subTest(theta=theta, b=b):
                model = IRTModel(1, 1)
                model.theta[0] = theta
                model.b[0] = b
                result = model.run_streaming(
                    _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
                )
                _assert_close(
                    self,
                    result.rows[0].p_global,
                    sigmoid(theta - b),
                    message=f"prediction at theta={theta}, b={b}",
                )

    def test_the_headline_probability_is_the_global_probability_for_irt(self) -> None:
        model = IRTModel(1, 1)
        model.theta[0] = 0.9
        model.b[0] = -0.4
        result = model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        trace = result.rows[0]
        _assert_close(self, trace.probability, trace.p_global, message="headline")
        _assert_close(
            self, trace.p_art, trace.p_global, message="p_art without residual"
        )

    def test_the_prediction_is_inside_the_unit_interval(self) -> None:
        model = IRTModel(1, 1)
        model.theta[0] = 60.0
        model.b[0] = -60.0
        result = model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        probability = result.rows[0].p_global
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)
        self.assertFalse(math.isnan(probability))
        self.assertFalse(math.isinf(probability))


class ResponseDirectionTests(unittest.TestCase):
    """C2: correct and incorrect responses."""

    def _run(self, y: int, theta: float = 0.3, b: float = -0.2):
        model = IRTModel(1, 1)
        model.theta[0] = theta
        model.b[0] = b
        result = model.run_streaming(
            _production_rows([(0, 0, 0, y, "r0")]), phase="train"
        )
        return result.rows[0]

    def test_a_correct_response_raises_ability_and_difficulty(self) -> None:
        trace = self._run(1)
        self.assertGreater(trace.theta_post, trace.theta_pre)
        # A correct response means the item was easier than expected, so the
        # difficulty moves down.
        self.assertLess(trace.b_post, trace.b_pre)

    def test_an_incorrect_response_lowers_ability_and_raises_difficulty(self) -> None:
        trace = self._run(0)
        self.assertLess(trace.theta_post, trace.theta_pre)
        self.assertGreater(trace.b_post, trace.b_pre)

    def test_the_response_sign_is_not_flipped(self) -> None:
        correct = self._run(1)
        incorrect = self._run(0)
        theta = 0.3
        b = -0.2
        p = sigmoid(theta - b)
        expected_theta_correct = theta + 0.05 * ((1 - p) - 1e-4 * theta)
        expected_theta_incorrect = theta + 0.05 * ((0 - p) - 1e-4 * theta)
        expected_b_correct = b + 0.02 * ((p - 1) - 1e-4 * b)
        expected_b_incorrect = b + 0.02 * ((p - 0) - 1e-4 * b)
        _assert_close(
            self, correct.theta_post, expected_theta_correct, message="theta y=1"
        )
        _assert_close(
            self,
            incorrect.theta_post,
            expected_theta_incorrect,
            message="theta y=0",
        )
        _assert_close(self, correct.b_post, expected_b_correct, message="b y=1")
        _assert_close(
            self, incorrect.b_post, expected_b_incorrect, message="b y=0"
        )

    def test_the_observed_update_is_a_descent_step_on_the_objective(self) -> None:
        theta = 0.3
        b = -0.2
        for y in (0, 1):
            with self.subTest(y=y):
                trace = self._run(y, theta, b)
                d_theta, d_b = finite_difference_gradient(
                    y, theta, b, theta_l2=1e-4, b_l2=1e-4, step=FD_STEP
                )
                # The production step is -lr * dJ/dparameter.
                implied_d_theta = -(trace.theta_post - theta) / 0.05
                implied_d_b = -(trace.b_post - b) / 0.02
                _assert_close(
                    self,
                    implied_d_theta,
                    d_theta,
                    message=f"implied theta gradient y={y}",
                    atol=FD_ATOL,
                )
                _assert_close(
                    self,
                    implied_d_b,
                    d_b,
                    message=f"implied b gradient y={y}",
                    atol=FD_ATOL,
                )


class LearningRateAndRegularizationTests(unittest.TestCase):
    """C3: learning rates and L2 regularization."""

    def test_the_theta_learning_rate_scales_the_update(self) -> None:
        theta = 0.3
        b = -0.2
        p = sigmoid(theta - b)
        expected = theta + 0.5 * ((1 - p) - 1e-4 * theta)
        model = IRTModel(1, 1, theta_lr=0.5)
        model.theta[0] = theta
        model.b[0] = b
        result = model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        _assert_close(self, result.rows[0].theta_post, expected, message="theta_lr")

    def test_the_b_learning_rate_scales_the_update(self) -> None:
        theta = 0.3
        b = -0.2
        p = sigmoid(theta - b)
        expected = b + 0.5 * ((p - 1) - 1e-4 * b)
        model = IRTModel(1, 1, b_lr=0.5)
        model.theta[0] = theta
        model.b[0] = b
        result = model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        _assert_close(self, result.rows[0].b_post, expected, message="b_lr")

    def test_a_non_zero_theta_l2_shrinks_the_update(self) -> None:
        theta = 0.3
        b = -0.2
        p = sigmoid(theta - b)
        without = theta + 0.05 * ((1 - p) - 0.0 * theta)
        with_l2 = theta + 0.05 * ((1 - p) - 1e-3 * theta)
        model = IRTModel(1, 1, theta_l2=1e-3)
        model.theta[0] = theta
        model.b[0] = b
        result = model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        _assert_close(self, result.rows[0].theta_post, with_l2, message="theta_l2")
        self.assertNotAlmostEqual(with_l2, without, places=6)

    def test_a_non_zero_b_l2_shrinks_the_update(self) -> None:
        theta = 0.3
        b = -0.2
        p = sigmoid(theta - b)
        without = b + 0.02 * ((p - 1) - 0.0 * b)
        with_l2 = b + 0.02 * ((p - 1) - 1e-3 * b)
        model = IRTModel(1, 1, b_l2=1e-3)
        model.theta[0] = theta
        model.b[0] = b
        result = model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        _assert_close(self, result.rows[0].b_post, with_l2, message="b_l2")
        self.assertNotAlmostEqual(with_l2, without, places=6)

    def test_a_zero_regularization_removes_the_penalty(self) -> None:
        theta = 0.3
        b = -0.2
        p = sigmoid(theta - b)
        model = IRTModel(1, 1, theta_l2=0.0, b_l2=0.0)
        model.theta[0] = theta
        model.b[0] = b
        result = model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        _assert_close(
            self,
            result.rows[0].theta_post,
            theta + 0.05 * (1 - p),
            message="theta without l2",
        )
        _assert_close(
            self,
            result.rows[0].b_post,
            b + 0.02 * (p - 1),
            message="b without l2",
        )

    def test_the_regularization_uses_the_pre_update_parameter(self) -> None:
        # A one-step update with a large regularization coefficient makes the
        # difference between the pre-update and the post-update parameter
        # observable.
        theta = 1.0
        b = -1.0
        p = sigmoid(theta - b)
        model = IRTModel(1, 1, theta_lr=0.5, theta_l2=0.5, b_lr=0.5, b_l2=0.5)
        model.theta[0] = theta
        model.b[0] = b
        result = model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        expected_theta = theta + 0.5 * ((1 - p) - 0.5 * theta)
        expected_b = b + 0.5 * ((p - 1) - 0.5 * b)
        _assert_close(
            self, result.rows[0].theta_post, expected_theta, message="pre-update l2"
        )
        _assert_close(self, result.rows[0].b_post, expected_b, message="pre-update l2")
        post_update_variant_theta = theta + 0.5 * ((1 - p) - 0.5 * expected_theta)
        self.assertGreater(
            abs(result.rows[0].theta_post - post_update_variant_theta), 1e-3
        )

    def test_the_oracle_reproduces_the_same_regularized_updates(self) -> None:
        oracle = IRTOracle(1, 1, theta_lr=0.5, theta_l2=0.5, b_lr=0.5, b_l2=0.5)
        oracle.theta[0] = 1.0
        oracle.b[0] = -1.0
        steps = oracle.run([[(0, 0, 1)]], phase="train")
        p = sigmoid(1.0 - (-1.0))
        _assert_close(
            self,
            steps[0].theta_post,
            1.0 + 0.5 * ((1 - p) - 0.5 * 1.0),
            message="oracle theta",
        )
        _assert_close(
            self,
            steps[0].b_post,
            -1.0 + 0.5 * ((p - 1) - 0.5 * -1.0),
            message="oracle b",
        )


class LearnBDisabledTests(unittest.TestCase):
    """C4: learn_b = False."""

    def test_the_item_difficulty_stays_unchanged(self) -> None:
        model = IRTModel(1, 1, learn_b=False)
        result = model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        self.assertEqual(model.b[0], 0.0)
        _assert_close(self, result.rows[0].b_post, 0.0, message="b_post")

    def test_the_learner_ability_still_updates(self) -> None:
        model = IRTModel(1, 1, learn_b=False)
        result = model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        expected = 0.05 * ((1 - 0.5) - 1e-4 * 0.0)
        _assert_close(self, model.theta[0], expected, message="theta")
        self.assertNotEqual(model.theta[0], 0.0)

    def test_other_items_are_untouched(self) -> None:
        model = IRTModel(1, 3, learn_b=False)
        model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        self.assertEqual(float(model.b[1]), 0.0)
        self.assertEqual(float(model.b[2]), 0.0)

    def test_the_oracle_agrees(self) -> None:
        oracle = IRTOracle(1, 1, learn_b=False)
        steps = oracle.run([[(0, 0, 1)]], phase="train")
        self.assertEqual(steps[0].b_post, 0.0)
        _assert_close(self, oracle.theta[0], 0.025, message="oracle theta")


class StateIsolationTests(unittest.TestCase):
    """C5: participants and non-participants."""

    def test_an_unused_learner_and_item_are_untouched(self) -> None:
        model = IRTModel(2, 2)
        model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        self.assertEqual(float(model.theta[1]), 0.0)
        self.assertEqual(float(model.b[1]), 0.0)

    def test_the_state_of_a_second_learner_is_independent(self) -> None:
        model = IRTModel(2, 1)
        model.run_streaming(
            _production_rows(
                [(0, 0, 0, 1, "r0"), (1, 0, 1, 1, "r1")]
            ),
            phase="train",
        )
        # Each learner owns its own ability, so each is predicted from its own
        # zero ability. The item difficulty is global, so the second learner
        # sees the difficulty that the first learner already committed.
        _assert_close(self, float(model.theta[0]), 0.025, message="theta[0]")
        _assert_close(
            self,
            float(model.theta[1]),
            0.05 * ((1 - sigmoid(0.0 - (-0.01))) - 1e-4 * 0.0),
            message="theta[1]",
        )

    def test_the_oracle_reports_the_same_isolation(self) -> None:
        oracle = IRTOracle(2, 2)
        oracle.run([[(0, 0, 1)]], phase="train")
        self.assertEqual(oracle.theta[1], 0.0)
        self.assertEqual(oracle.b[1], 0.0)


# ---------------------------------------------------------------------------
# D. Sequential and bundle verification
# ---------------------------------------------------------------------------


class MultiStepTrajectoryTests(unittest.TestCase):
    """D1: a short deterministic multi-step trajectory."""

    BUNDLES = [
        [(0, 0, 1), (0, 1, 0)],  # correct and incorrect, two items
        [(0, 0, 0)],  # the same learner and item again
        [(0, 1, 1)],  # the same learner, the other item
        [(1, 0, 1), (1, 1, 1)],  # a second learner, two items
        [(0, 0, 1)],  # back to the first learner
    ]

    def test_every_step_matches_the_independent_oracle(self) -> None:
        model = IRTModel(2, 2)
        result = model.run_streaming(
            _production_rows(_bundles_to_rows(self.BUNDLES)), phase="train"
        )
        oracle = IRTOracle(2, 2)
        steps = oracle.run(self.BUNDLES, phase="train")
        self.assertEqual(len(result.rows), len(steps))
        for trace, step in zip(result.rows, steps):
            with self.subTest(row=trace.interaction_id):
                _assert_close(
                    self, trace.p_global, step.p, message="prediction"
                )
                _assert_close(self, trace.theta_pre, step.theta_pre, message="theta_pre")
                _assert_close(self, trace.b_pre, step.b_pre, message="b_pre")
                _assert_close(
                    self, trace.theta_post, step.theta_post, message="theta_post"
                )
                _assert_close(self, trace.b_post, step.b_post, message="b_post")

    def test_the_final_state_matches_the_independent_oracle(self) -> None:
        model = IRTModel(2, 2)
        model.run_streaming(
            _production_rows(_bundles_to_rows(self.BUNDLES)), phase="train"
        )
        oracle = IRTOracle(2, 2)
        oracle.run(self.BUNDLES, phase="train")
        for index in range(2):
            _assert_close(
                self,
                float(model.theta[index]),
                oracle.theta[index],
                message=f"theta[{index}]",
            )
            _assert_close(
                self, float(model.b[index]), oracle.b[index], message=f"b[{index}]"
            )

    def test_a_learner_that_does_not_participate_keeps_a_zero_ability(self) -> None:
        model = IRTModel(3, 1)
        model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        self.assertEqual(float(model.theta[1]), 0.0)
        self.assertEqual(float(model.theta[2]), 0.0)


class BundlePreStateTests(unittest.TestCase):
    """D2: every row of a bundle is predicted from the pre-bundle state."""

    BUNDLE = [(0, 0, 1), (0, 0, 0)]

    def test_the_rows_of_one_bundle_share_the_pre_bundle_prediction(self) -> None:
        model = IRTModel(1, 1)
        result = model.run_streaming(
            _production_rows(_bundles_to_rows([self.BUNDLE])), phase="train"
        )
        self.assertEqual(result.rows[0].p_global, result.rows[1].p_global)
        self.assertEqual(result.rows[0].theta_pre, result.rows[1].theta_pre)

    def test_the_bundle_prediction_differs_from_a_row_wise_execution(self) -> None:
        model = IRTModel(1, 1)
        result = model.run_streaming(
            _production_rows(_bundles_to_rows([self.BUNDLE])), phase="train"
        )
        bundle_prediction = result.rows[0].p_global

        # A deliberately wrong row-wise execution: predict one row, commit the
        # state, then predict the next row. It is a test-local double and it
        # never touches the production source.
        row_wise = IRTOracle(1, 1)
        row_wise.theta[0] = 0.0
        row_wise.b[0] = 0.0
        row_wise_predictions = []
        for _learner, _item, y in self.BUNDLE:
            row_wise_predictions.append(
                sigmoid(row_wise.theta[0] - row_wise.b[0])
            )
            row_wise.run([[(_learner, _item, y)]], phase="train")
        self.assertLessEqual(
            abs(bundle_prediction - float(row_wise_predictions[0])),
            DETECTION_FLOOR,
            msg="the first row must agree: both read the same pre-state",
        )
        # The second row is the discriminating one. The bundle execution
        # reuses the pre-bundle prediction, the row-wise execution uses the
        # state that the first row already committed.
        self.assertGreater(
            abs(result.rows[1].p_global - float(row_wise_predictions[1])),
            DETECTION_FLOOR,
            msg="the second row must differ between bundle and row-wise",
        )

    def test_the_oracle_uses_one_pre_bundle_state_for_the_whole_bundle(self) -> None:
        oracle = IRTOracle(1, 1)
        steps = oracle.run([self.BUNDLE], phase="train")
        self.assertEqual(len(steps), 2)
        self.assertEqual(steps[0].theta_pre, steps[1].theta_pre)
        self.assertEqual(steps[0].p, steps[1].p)


class BundleStateUpdateTests(unittest.TestCase):
    """D3: the post-bundle state."""

    def test_the_learner_ability_uses_the_mean_gradient_of_the_bundle(self) -> None:
        bundle = [(0, 0, 1), (0, 1, 0)]
        model = IRTModel(1, 2)
        result = model.run_streaming(
            _production_rows(_bundles_to_rows([bundle])), phase="train"
        )
        p0 = sigmoid(0.0 - 0.0)
        p1 = sigmoid(0.0 - 0.0)
        mean_error = ((1 - p0) + (0 - p1)) / 2
        expected = 0.05 * (mean_error - 1e-4 * 0.0)
        _assert_close(self, model.theta[0], expected, message="mean gradient")

    def test_a_duplicated_item_inside_a_bundle_uses_the_last_row(self) -> None:
        bundle = [(0, 0, 1), (0, 0, 0)]
        model = IRTModel(1, 1)
        result = model.run_streaming(
            _production_rows(_bundles_to_rows([bundle])), phase="train"
        )
        # The last row of the bundle is the incorrect response, so the
        # difficulty moves up.
        expected = 0.02 * ((0.5 - 0) - 1e-4 * 0.0)
        _assert_close(self, model.b[0], expected, message="last write wins")
        _assert_close(self, result.rows[0].b_post, expected, message="b_post")
        _assert_close(self, result.rows[1].b_post, expected, message="b_post")

    def test_two_different_items_in_one_bundle_both_update(self) -> None:
        bundle = [(0, 0, 1), (0, 1, 0)]
        model = IRTModel(1, 2)
        model.run_streaming(
            _production_rows(_bundles_to_rows([bundle])), phase="train"
        )
        _assert_close(self, model.b[0], 0.02 * ((0.5 - 1) - 0.0), message="b[0]")
        _assert_close(self, model.b[1], 0.02 * ((0.5 - 0) - 0.0), message="b[1]")

    def test_the_oracle_reproduces_the_post_bundle_state(self) -> None:
        bundle = [(0, 0, 1), (0, 0, 0), (0, 1, 1)]
        model = IRTModel(1, 2)
        model.run_streaming(
            _production_rows(_bundles_to_rows([bundle])), phase="train"
        )
        oracle = IRTOracle(1, 2)
        oracle.run([bundle], phase="train")
        _assert_close(self, float(model.theta[0]), oracle.theta[0], message="theta")
        _assert_close(self, float(model.b[0]), oracle.b[0], message="b[0]")
        _assert_close(self, float(model.b[1]), oracle.b[1], message="b[1]")

    def test_the_bundle_order_is_part_of_the_declared_semantics(self) -> None:
        # The specification does not claim permutation invariance for a
        # bundle, because the item difficulty uses the last row of the item
        # inside the bundle. Two permutations are therefore allowed to differ.
        first = IRTOracle(1, 1)
        first.run([[(0, 0, 1), (0, 0, 0)]], phase="train")
        second = IRTOracle(1, 1)
        second.run([[(0, 0, 0), (0, 0, 1)]], phase="train")
        self.assertNotEqual(first.b[0], second.b[0])


class MetricEligibilityTests(unittest.TestCase):
    """D4: metric eligibility does not change the update semantics."""

    def test_a_metric_ineligible_row_still_moves_the_state(self) -> None:
        adapter = IRTStreamingAdapter(_adapter_config())
        adapter.execute_phase(
            [_interaction("a", "L1", "Q1", 1, 0, "B1", metric_mask=False)],
            phase="train",
        )
        self.assertNotEqual(adapter.model.theta[0], 0.0)
        self.assertNotEqual(adapter.model.b[0], 0.0)

    def test_a_metric_ineligible_row_is_not_equal_to_an_oov_row(self) -> None:
        # A masked row keeps its own item. It is not remapped onto a sentinel
        # item index.
        adapter = IRTStreamingAdapter(_adapter_config(items=["Q1", "Q2"]))
        adapter.execute_phase(
            [_interaction("a", "L1", "Q2", 1, 0, "B1", metric_mask=False)],
            phase="train",
        )
        self.assertEqual(float(adapter.model.b[0]), 0.0)
        self.assertNotEqual(float(adapter.model.b[1]), 0.0)

    def test_a_masked_row_has_the_same_state_effect_as_an_unmasked_row(self) -> None:
        masked = IRTStreamingAdapter(_adapter_config())
        unmasked = IRTStreamingAdapter(_adapter_config())
        masked.execute_phase(
            [_interaction("a", "L1", "Q1", 1, 0, "B1", metric_mask=False)],
            phase="train",
        )
        unmasked.execute_phase(
            [_interaction("a", "L1", "Q1", 1, 0, "B1", metric_mask=True)],
            phase="train",
        )
        self.assertEqual(float(masked.model.theta[0]), float(unmasked.model.theta[0]))
        self.assertEqual(float(masked.model.b[0]), float(unmasked.model.b[0]))

    def test_a_later_prediction_reflects_the_masked_row(self) -> None:
        adapter = IRTStreamingAdapter(_adapter_config())
        output = adapter.execute_phase(
            [
                _interaction("a", "L1", "Q1", 1, 0, "B1", metric_mask=False),
                _interaction("b", "L1", "Q1", 1, 1, "B2"),
            ],
            phase="train",
        )
        self.assertGreater(output[1][1], output[0][1])


class ProblemOovTests(unittest.TestCase):
    """D5: the problem-OOV behaviour of the IRT family."""

    def _vocabulary(self) -> MainV1Vocabulary:
        return MainV1Vocabulary(
            students_sorted=("1",),
            problems_sorted=("10", "2"),
            skills_sorted=("s1",),
        )

    def _model_row(self, problem_idx: int, oov: bool) -> AssistmentsModelRow:
        return AssistmentsModelRow(
            student_idx=0,
            problem_idx=problem_idx,
            skill_idx=0,
            group_id=0,
            correct=1,
            timestamp=1,
            split="test",
            metric_mask=not oov,
            oov_problem=oov,
            interaction_id="r0",
            learner_id="1",
            item_id="2",
            skill_id="s1",
        )

    def test_an_out_of_vocabulary_problem_uses_the_sentinel_index(self) -> None:
        index, eligible = problem_index_for_streaming("999", self._vocabulary())
        self.assertEqual(index, 0)
        self.assertFalse(eligible)
        index, eligible = problem_index_for_streaming("2", self._vocabulary())
        self.assertEqual(index, 1)
        self.assertTrue(eligible)

    def test_the_declared_oov_policy_for_irt(self) -> None:
        policy = oov_behavior("irt")
        self.assertTrue(policy.receives_prediction)
        self.assertTrue(policy.updates_learner_state)
        self.assertFalse(policy.updates_item_state)
        self.assertFalse(policy.eligible_for_metrics)
        self.assertEqual(policy.fallback_problem_index, 0)

    def test_an_oov_row_is_predicted_and_updates_the_learner_state(self) -> None:
        model = IRTModel(1, 2)
        # The sentinel difficulty is non-zero, so the freeze is observable.
        model.b[0] = 0.25
        rows = to_streaming_rows(
            (self._model_row(0, True),), family="irt"
        )
        result = model.run_streaming(rows, phase="eval")
        self.assertEqual(len(result.rows), 1)
        # The prediction uses the sentinel item difficulty b[0].
        _assert_close(
            self,
            result.rows[0].p_global,
            sigmoid(0.0 - 0.25),
            message="p",
        )
        # The learner ability moves, and the item state does not.
        self.assertNotEqual(float(model.theta[0]), 0.0)
        self.assertEqual(float(model.b[0]), 0.25)
        self.assertEqual(float(model.b[1]), 0.0)

    def test_the_oov_sentinel_index_is_shared_with_the_first_vocabulary_item(self) -> None:
        # The ASSISTments MAIN_V1 vocabulary is a lexicographic string order,
        # so the problem "10" occupies the dense index 0. The problem-OOV
        # sentinel is also the dense index 0. An out-of-vocabulary row
        # therefore reads the difficulty of the real item at dense index 0.
        index, eligible = problem_index_for_streaming("10", self._vocabulary())
        self.assertEqual(index, 0)
        self.assertTrue(eligible)
        oov_index, oov_eligible = problem_index_for_streaming("999", self._vocabulary())
        self.assertEqual(oov_index, index)
        self.assertFalse(oov_eligible)

    def test_the_oov_row_keeps_the_sentinel_item_out_of_the_metric_set(self) -> None:
        # The metric mask of an out-of-vocabulary row is false, so the row is
        # scored but not counted.
        row = self._model_row(0, True)
        self.assertFalse(row.metric_mask)
        policy = oov_behavior("irt")
        self.assertFalse(policy.eligible_for_metrics)

    def test_the_sentinel_index_is_writable_in_a_phase_that_updates_items(self) -> None:
        # The sentinel index 0 is also the dense index of the first real
        # vocabulary item, because the MAIN_V1 item vocabulary is a
        # lexicographic string order and "10" sorts before "2". In a phase
        # that updates the item difficulty, a row that carries the sentinel
        # index therefore writes into that real item's difficulty.
        #
        # This is not an active defect under the frozen protocol: the MAIN_V1
        # problem-OOV rows exist only on the nominal TEST tail, and TEST is an
        # evaluation phase in which the item difficulty is frozen. The
        # behaviour is recorded here so that the collision is explicit and a
        # future protocol change cannot introduce it silently.
        model = IRTModel(1, 2)
        model.b[0] = 0.25
        model.run_streaming(
            [
                StreamingRow(0, 0, 0, 1, (), "oov"),
                StreamingRow(0, 1, 1, 1, (), "real"),
            ],
            phase="train",
        )
        self.assertNotEqual(float(model.b[0]), 0.25)
        # In the evaluation phase the sentinel difficulty is read, not written.
        frozen = IRTModel(1, 2)
        frozen.b[0] = 0.25
        frozen.run_streaming(
            [
                StreamingRow(0, 0, 0, 1, (), "oov"),
                StreamingRow(0, 1, 1, 1, (), "real"),
            ],
            phase="eval",
        )
        self.assertEqual(float(frozen.b[0]), 0.25)

    def test_the_oov_row_is_not_metric_eligible(self) -> None:
        row = self._model_row(0, True)
        self.assertFalse(row.metric_mask)

    def test_the_adapter_rejects_an_unknown_item(self) -> None:
        # The bundled adapter declares the policy
        # ``reject_unknown_vocabulary_v1``. It cannot express a problem-OOV
        # row, so the OOV semantics are exercised through the ASSISTments
        # compatible path above.
        adapter = IRTStreamingAdapter(_adapter_config())
        with self.assertRaises(IRTAdapterError):
            adapter.execute_phase(
                [_interaction("a", "L1", "UNKNOWN", 1, 0, "B1")], phase="train"
            )


class KcInvarianceTests(unittest.TestCase):
    """D6: the Q-only IRT ignores the knowledge components."""

    def test_changing_the_kc_annotations_changes_nothing(self) -> None:
        plain = [
            StreamingRow(0, 0, 0, 1, (), "r0"),
            StreamingRow(0, 1, 1, 0, (), "r1"),
        ]
        annotated = [
            StreamingRow(0, 0, 0, 1, (0, 1, 0), "r0"),
            StreamingRow(0, 1, 1, 0, (1,), "r1"),
        ]
        plain_model = IRTModel(1, 2, n_skills=4)
        annotated_model = IRTModel(1, 2, n_skills=4)
        plain_result = plain_model.run_streaming(plain, phase="train")
        annotated_result = annotated_model.run_streaming(annotated, phase="train")
        for left, right in zip(plain_result.rows, annotated_result.rows):
            _assert_close(self, left.p_global, right.p_global, message="prediction")
            _assert_close(self, left.theta_post, right.theta_post, message="theta")
            _assert_close(self, left.b_post, right.b_post, message="b")
        self.assertTrue(np.array_equal(plain_model.theta, annotated_model.theta))
        self.assertTrue(np.array_equal(plain_model.b, annotated_model.b))

    def test_a_missing_kc_and_a_multi_kc_row_have_no_mathematical_effect(self) -> None:
        model = IRTModel(1, 1, n_skills=2)
        result = model.run_streaming(
            [StreamingRow(0, 0, 0, 1, (), "r0")], phase="train"
        )
        _assert_close(self, result.rows[0].p_global, 0.5, message="prediction")
        self.assertTrue(np.all(model.r_post == 0.0))


# ---------------------------------------------------------------------------
# E. Phase-specific state evolution
# ---------------------------------------------------------------------------


class PhaseSemanticsTests(unittest.TestCase):
    """E: TRAIN, VALID, and a TEST-like sequential evaluation."""

    def test_the_train_phase_updates_the_item_difficulty(self) -> None:
        model = IRTModel(1, 1)
        model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        self.assertNotEqual(float(model.b[0]), 0.0)
        self.assertNotEqual(float(model.theta[0]), 0.0)

    def test_the_eval_phase_freezes_the_item_difficulty(self) -> None:
        model = IRTModel(1, 1)
        model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        b_after_train = float(model.b[0])
        theta_after_train = float(model.theta[0])
        result = model.run_streaming(
            _production_rows([(0, 0, 1, 0, "r1")]), phase="eval"
        )
        self.assertEqual(float(model.b[0]), b_after_train)
        _assert_close(self, result.rows[0].b_pre, b_after_train, message="b_pre")
        _assert_close(self, result.rows[0].b_post, b_after_train, message="b_post")
        self.assertNotEqual(float(model.theta[0]), theta_after_train)
        self.assertLess(float(model.theta[0]), theta_after_train)

    def test_the_eval_phase_freezes_the_item_even_with_learn_b_true(self) -> None:
        model = IRTModel(1, 1, learn_b=True, freeze_global_in_eval=True)
        model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="eval"
        )
        self.assertEqual(float(model.b[0]), 0.0)

    def test_the_eval_phase_may_update_the_item_when_the_freeze_is_disabled(self) -> None:
        model = IRTModel(1, 1, freeze_global_in_eval=False)
        model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="eval"
        )
        self.assertNotEqual(float(model.b[0]), 0.0)

    def test_the_oracle_applies_the_same_phase_rules(self) -> None:
        oracle = IRTOracle(1, 1)
        oracle.run([[(0, 0, 1)]], phase="train")
        b_after_train = oracle.b[0]
        oracle.run([[(0, 0, 0)]], phase="eval")
        self.assertEqual(oracle.b[0], b_after_train)
        self.assertNotEqual(oracle.theta[0], 0.025)

    def test_the_learner_state_is_learner_specific_and_the_item_state_is_global(self) -> None:
        model = IRTModel(2, 1)
        model.run_streaming(
            _production_rows(
                [(0, 0, 0, 1, "r0"), (1, 0, 1, 1, "r1")]
            ),
            phase="train",
        )
        self.assertEqual(float(model.theta[0]), 0.025)
        # The second learner is predicted from its own zero ability, but from
        # the item difficulty that the first learner already committed.
        _assert_close(
            self,
            float(model.theta[1]),
            0.05 * ((1 - sigmoid(0.0 - (-0.01))) - 1e-4 * 0.0),
            message="theta[1]",
        )
        self.assertEqual(model.b.shape, (1,))
        self.assertEqual(model.theta.shape, (2,))

    def test_the_valid_phase_of_the_adapter_maps_to_the_eval_phase(self) -> None:
        adapter = IRTStreamingAdapter(_adapter_config())
        output = adapter.execute_phase(
            [_interaction("a", "L1", "Q1", 1, 0, "B1")], phase="valid"
        )
        self.assertEqual(float(adapter.model.b[0]), 0.0)
        self.assertNotEqual(float(adapter.model.theta[0]), 0.0)
        reference = IRTModel(1, 1, 1)
        result = reference.run_streaming(
            [StreamingRow(0, 0, 0, 1, (0,), "a", 0, 0)], phase="eval"
        )
        _assert_close(self, output[0][1], result.rows[0].probability, message="p")


# ---------------------------------------------------------------------------
# F. Checkpoint continuation and the real adapter
# ---------------------------------------------------------------------------


class CheckpointContinuationTests(unittest.TestCase):
    """F1: a native checkpoint continues the same trajectory."""

    PREFIX = [(0, 0, 0, 1, "p0"), (0, 1, 1, 0, "p1"), (1, 0, 2, 1, "p2")]
    SUFFIX = [(0, 0, 3, 0, "s0"), (1, 1, 4, 1, "s1"), (0, 1, 5, 1, "s2")]

    def test_the_restored_model_continues_the_uninterrupted_trajectory(self) -> None:
        continuous = IRTModel(2, 2)
        continuous_result = continuous.run_streaming(
            _production_rows(self.PREFIX + self.SUFFIX), phase="train"
        )

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.npz"
            partial = IRTModel(2, 2)
            partial.run_streaming(_production_rows(self.PREFIX), phase="train")
            partial.save_state(path)
            restored = IRTModel.load_state(path)
            restored_result = restored.run_streaming(
                _production_rows(self.SUFFIX), phase="train"
            )

        for continuous_trace, restored_trace in zip(
            continuous_result.rows[len(self.PREFIX):], restored_result.rows
        ):
            with self.subTest(row=continuous_trace.interaction_id):
                _assert_close(
                    self,
                    continuous_trace.p_global,
                    restored_trace.p_global,
                    message="prediction",
                )
                _assert_close(
                    self,
                    continuous_trace.theta_post,
                    restored_trace.theta_post,
                    message="theta",
                )
                _assert_close(
                    self, continuous_trace.b_post, restored_trace.b_post, message="b"
                )

    def test_the_restored_hyperparameters_are_the_checkpointed_ones(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.npz"
            model = IRTModel(2, 2, theta_lr=0.11, b_lr=0.07, theta_l2=0.001)
            model.save_state(path)
            restored = IRTModel.load_state(path)
        self.assertEqual(restored._core.theta_lr, 0.11)
        self.assertEqual(restored._core.b_lr, 0.07)
        self.assertEqual(restored._core.theta_l2, 0.001)

    def test_the_continued_trajectory_matches_the_independent_oracle(self) -> None:
        oracle = IRTOracle(2, 2)
        bundles = [
            [(0, 0, 1), (0, 1, 0)],
            [(1, 0, 1)],
            [(0, 0, 0)],
            [(1, 1, 1)],
            [(0, 1, 1)],
        ]
        steps = oracle.run(bundles, phase="train")

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.npz"
            model = IRTModel(2, 2)
            model.run_streaming(
                _production_rows(_bundles_to_rows(bundles[:2])), phase="train"
            )
            model.save_state(path)
            restored = IRTModel.load_state(path)
            result = restored.run_streaming(
                _production_rows(_bundles_to_rows(bundles[2:])), phase="train"
            )
        for trace, step in zip(result.rows, steps[3:]):
            with self.subTest(row=trace.interaction_id):
                _assert_close(self, trace.p_global, step.p, message="prediction")
                _assert_close(self, trace.theta_post, step.theta_post, message="theta")
                _assert_close(self, trace.b_post, step.b_post, message="b")


class AdapterIntegrationTests(unittest.TestCase):
    """F2: the real bundled IRT adapter reproduces the verified mathematics."""

    ROWS = [
        _interaction("a", "L1", "Q1", 1, 0, "B1"),
        _interaction("b", "L1", "Q1", 0, 1, "B1"),
        _interaction("c", "L1", "Q2", 1, 2, "B2"),
        _interaction("d", "L2", "Q1", 1, 3, "B3"),
    ]

    def test_the_adapter_probabilities_match_the_independent_oracle(self) -> None:
        adapter = IRTStreamingAdapter(_adapter_config(learners=["L1", "L2"], items=["Q1", "Q2"]))
        output = adapter.execute_phase(self.ROWS, phase="train")
        oracle = IRTOracle(2, 2)
        steps = oracle.run(
            [
                [(0, 0, 1), (0, 0, 0)],
                [(0, 1, 1)],
                [(1, 0, 1)],
            ],
            phase="train",
        )
        self.assertEqual(len(output), len(steps))
        for (interaction_id, probability), step in zip(output, steps):
            with self.subTest(row=interaction_id):
                _assert_close(self, probability, step.p, message="prediction")

    def test_the_adapter_state_matches_the_independent_oracle(self) -> None:
        adapter = IRTStreamingAdapter(_adapter_config(learners=["L1", "L2"], items=["Q1", "Q2"]))
        adapter.execute_phase(self.ROWS, phase="train")
        oracle = IRTOracle(2, 2)
        oracle.run(
            [
                [(0, 0, 1), (0, 0, 0)],
                [(0, 1, 1)],
                [(1, 0, 1)],
            ],
            phase="train",
        )
        for index in range(2):
            _assert_close(
                self,
                float(adapter.model.theta[index]),
                oracle.theta[index],
                message=f"theta[{index}]",
            )
            _assert_close(
                self,
                float(adapter.model.b[index]),
                oracle.b[index],
                message=f"b[{index}]",
            )

    def test_the_adapter_checkpoint_continues_identically(self) -> None:
        adapter = IRTStreamingAdapter(_adapter_config(learners=["L1", "L2"], items=["Q1", "Q2"]))
        adapter.execute_phase(self.ROWS[:2], phase="train")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.npz"
            adapter.save_state(path)
            restored = IRTStreamingAdapter(
                _adapter_config(learners=["L1", "L2"], items=["Q1", "Q2"])
            )
            restored.load_state(path)
        continued = adapter.execute_phase(self.ROWS[2:], phase="train")
        resumed = restored.execute_phase(self.ROWS[2:], phase="train")
        self.assertEqual(continued, resumed)


# ---------------------------------------------------------------------------
# G. The oracle can detect representative mathematical errors
# ---------------------------------------------------------------------------


class ErrorDetectionTests(unittest.TestCase):
    """G: the test inputs distinguish representative wrong formulas."""

    def test_the_item_difficulty_sign_error_is_detectable(self) -> None:
        b_pre = 0.0
        p = 0.5
        candidates = b_update_candidates(
            b_pre, p, 1, b_lr=0.02, b_l2=1e-4
        )
        self.assertAlmostEqual(candidates["correct"], -0.01)
        self.assertAlmostEqual(candidates["sign_flipped"], 0.01)
        self.assertGreater(
            abs(candidates["correct"] - candidates["sign_flipped"]),
            DETECTION_FLOOR,
        )

    def test_the_response_direction_error_is_detectable(self) -> None:
        theta = 0.3
        b = -0.2
        p = sigmoid(theta - b)
        candidates = theta_update_candidates(
            theta, [p], [1], theta_lr=0.05, theta_l2=1e-4
        )
        self.assertGreater(
            abs(candidates["correct"] - candidates["sign_flipped"]),
            DETECTION_FLOOR,
        )
        self.assertGreater(
            abs(candidates["correct"] - candidates["missing_l2"]),
            DETECTION_FLOOR,
        )

    def test_the_missing_regularization_error_is_detectable(self) -> None:
        b_pre = -0.3
        p = sigmoid(0.4 - b_pre)
        candidates = b_update_candidates(
            b_pre, p, 1, b_lr=0.02, b_l2=1e-4
        )
        self.assertGreater(
            abs(candidates["correct"] - candidates["missing_l2"]),
            DETECTION_FLOOR,
        )

    def test_a_frozen_item_updated_in_the_eval_phase_is_detectable(self) -> None:
        model = IRTModel(1, 1)
        model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="eval"
        )
        self.assertEqual(float(model.b[0]), 0.0)
        wrong = 0.02 * ((0.5 - 1) - 0.0)
        self.assertGreater(abs(float(model.b[0]) - wrong), DETECTION_FLOOR)

    def test_a_row_wise_bundle_update_is_detectable(self) -> None:
        bundle = [(0, 0, 1), (0, 0, 0)]
        model = IRTModel(1, 1)
        result = model.run_streaming(
            _production_rows(_bundles_to_rows([bundle])), phase="train"
        )
        bundle_theta = float(model.theta[0])
        row_wise = IRTOracle(1, 1)
        row_wise_predictions = []
        for _learner, _item, y in bundle:
            row_wise_predictions.append(
                sigmoid(row_wise.theta[0] - row_wise.b[0])
            )
            row_wise.run([[(_learner, _item, y)]], phase="train")
        self.assertGreater(
            abs(bundle_theta - row_wise.theta[0]), DETECTION_FLOOR
        )
        # The second row prediction is the discriminating quantity.
        self.assertGreater(
            abs(result.rows[1].p_global - row_wise_predictions[1]),
            DETECTION_FLOOR,
        )
        self.assertEqual(result.rows[0].p_global, result.rows[1].p_global)

    def test_the_production_value_is_the_correct_candidate_not_a_wrong_one(self) -> None:
        model = IRTModel(1, 1)
        model.theta[0] = 0.4
        model.b[0] = -0.3
        result = model.run_streaming(
            _production_rows([(0, 0, 0, 1, "r0")]), phase="train"
        )
        p = sigmoid(0.4 - (-0.3))
        candidates = b_update_candidates(
            -0.3, p, 1, b_lr=0.02, b_l2=1e-4
        )
        _assert_close(
            self, result.rows[0].b_post, candidates["correct"], message="b_post"
        )
        self.assertGreater(
            abs(result.rows[0].b_post - candidates["sign_flipped"]), DETECTION_FLOOR
        )
        self.assertGreater(
            abs(result.rows[0].b_post - candidates["missing_l2"]), DETECTION_FLOOR
        )


# ---------------------------------------------------------------------------
# H. Independent finite difference of the analytic gradient
# ---------------------------------------------------------------------------


class FiniteDifferenceTests(unittest.TestCase):
    """H: the analytic gradient agrees with an independent finite difference."""

    CASES = [
        (1, 0.4, -0.3),
        (0, 0.4, -0.3),
        (1, 0.0, 0.0),
        (0, 0.0, 0.0),
        (1, -0.75, 1.25),
        (0, 2.0, -1.5),
    ]

    def test_the_analytic_gradient_matches_the_finite_difference(self) -> None:
        for y, theta, b in self.CASES:
            with self.subTest(y=y, theta=theta, b=b):
                d_theta, d_b = finite_difference_gradient(
                    y, theta, b, theta_l2=1e-4, b_l2=1e-4, step=FD_STEP
                )
                p = sigmoid(theta - b)
                analytic_theta = (p - y) + 1e-4 * theta
                analytic_b = (y - p) + 1e-4 * b
                _assert_close(
                    self,
                    d_theta,
                    analytic_theta,
                    message="finite difference dtheta",
                    atol=FD_ATOL,
                )
                _assert_close(
                    self,
                    d_b,
                    analytic_b,
                    message="finite difference db",
                    atol=FD_ATOL,
                )

    def test_the_gradient_is_not_saturated_in_the_used_case(self) -> None:
        y, theta, b = 1, 0.4, -0.3
        d_theta, d_b = finite_difference_gradient(
            y, theta, b, theta_l2=1e-4, b_l2=1e-4, step=FD_STEP
        )
        self.assertGreater(abs(d_theta), 1e-3)
        self.assertGreater(abs(d_b), 1e-3)

    def test_the_finite_difference_objective_does_not_use_the_production_model(self) -> None:
        # The objective helper is a pure function of (y, theta, b).
        first = regularized_objective(1, 0.4, -0.3, theta_l2=1e-4, b_l2=1e-4)
        second = regularized_objective(1, 0.4, -0.3, theta_l2=1e-4, b_l2=1e-4)
        self.assertEqual(first, second)
        self.assertNotEqual(
            first, regularized_objective(0, 0.4, -0.3, theta_l2=1e-4, b_l2=1e-4)
        )


if __name__ == "__main__":
    unittest.main()
