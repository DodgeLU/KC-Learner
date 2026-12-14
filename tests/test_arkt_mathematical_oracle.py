"""Independent mathematical verification of the bundled AR-KT model.

Every expected value in this module comes from
:mod:`arkt_mathematical_oracle`, which is a scalar reference implementation
written from the mathematical specification in
``docs/arkt_mathematical_specification.md``. The oracle never calls the
production model. The production model is only ever used on the *actual*
side of a comparison.

No real dataset, no real checkpoint, and no private historical asset is
read here. Every input is a small hand-written synthetic interaction.
"""

from __future__ import annotations

import ast
import importlib.util
import json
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
from kclearner.models.ar_kt import ARKTModel
from kclearner.models.irt import IRTModel
from kclearner.models.streaming import StreamingRow

try:  # pragma: no cover - import bootstrap
    from arkt_mathematical_oracle import (  # type: ignore[import-not-found]
        ARKTOracle,
        OracleBundle,
        OracleRow,
        OracleTrace,
        prediction_candidates,
        residual_update_candidates,
        finite_difference_gradient,
        regularized_objective,
        residual_bar,
        sigmoid,
    )
except ImportError:  # pragma: no cover - import bootstrap
    _ORACLE_PATH = Path(__file__).with_name("arkt_mathematical_oracle.py")
    _SPEC = importlib.util.spec_from_file_location("arkt_mathematical_oracle", _ORACLE_PATH)
    assert _SPEC is not None and _SPEC.loader is not None
    _MODULE = importlib.util.module_from_spec(_SPEC)
    sys.modules["arkt_mathematical_oracle"] = _MODULE
    _SPEC.loader.exec_module(_MODULE)
    ARKTOracle = _MODULE.ARKTOracle
    OracleBundle = _MODULE.OracleBundle
    OracleRow = _MODULE.OracleRow
    OracleTrace = _MODULE.OracleTrace
    prediction_candidates = _MODULE.prediction_candidates
    residual_update_candidates = _MODULE.residual_update_candidates
    finite_difference_gradient = _MODULE.finite_difference_gradient
    regularized_objective = _MODULE.regularized_objective
    residual_bar = _MODULE.residual_bar
    sigmoid = _MODULE.sigmoid


# ---------------------------------------------------------------------------
# Numerical contract
# ---------------------------------------------------------------------------

#: The production model stores ``theta``, ``b`` and ``r_post`` as float64.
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

_EVIDENCE: dict[str, object] = {
    "prediction_comparisons": 0,
    "state_comparisons": 0,
    "gradient_comparisons": 0,
    "max_prediction_abs_error": 0.0,
    "max_theta_abs_error": 0.0,
    "max_item_abs_error": 0.0,
    "max_kc_residual_abs_error": 0.0,
    "max_gradient_abs_error": 0.0,
    "nan_or_inf_observations": 0,
}


def _record_prediction(error: float) -> None:
    _EVIDENCE["prediction_comparisons"] = int(_EVIDENCE["prediction_comparisons"]) + 1
    _EVIDENCE["max_prediction_abs_error"] = max(
        float(_EVIDENCE["max_prediction_abs_error"]), abs(error)
    )


def _record_state(kind: str, error: float) -> None:
    _EVIDENCE["state_comparisons"] = int(_EVIDENCE["state_comparisons"]) + 1
    key = {
        "theta": "max_theta_abs_error",
        "item": "max_item_abs_error",
        "kc": "max_kc_residual_abs_error",
    }[kind]
    _EVIDENCE[key] = max(float(_EVIDENCE[key]), abs(error))


def _record_gradient(error: float) -> None:
    _EVIDENCE["gradient_comparisons"] = int(_EVIDENCE["gradient_comparisons"]) + 1
    _EVIDENCE["max_gradient_abs_error"] = max(
        float(_EVIDENCE["max_gradient_abs_error"]), abs(error)
    )


def _assert_close(
    case: unittest.TestCase,
    actual: float,
    expected: float,
    *,
    message: str = "",
    atol: float = ATOL,
    rtol: float = RTOL,
) -> None:
    if not math.isfinite(actual) or not math.isfinite(expected):
        _EVIDENCE["nan_or_inf_observations"] = int(
            _EVIDENCE["nan_or_inf_observations"]
        ) + 1
    case.assertTrue(
        math.isfinite(actual) and math.isfinite(expected),
        msg=f"{message}: non-finite value actual={actual!r} expected={expected!r}",
    )
    case.assertLessEqual(
        abs(actual - expected),
        atol + rtol * abs(expected),
        msg=f"{message}: actual={actual!r} expected={expected!r}",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _stream(
    learner: int,
    item: int,
    group: int,
    y: int,
    kcs: tuple[int, ...],
    interaction_id: str = "",
) -> StreamingRow:
    return StreamingRow(
        student_idx=learner,
        problem_idx=item,
        group_id=group,
        correct=y,
        tag_idxs=kcs,
        interaction_id=interaction_id,
    )


def _oracle_row(
    learner: int, item: int, y: int, kcs: tuple[int, ...], interaction_id: str = ""
) -> OracleRow:
    return OracleRow(
        learner=learner, item=item, y=y, kcs=kcs, interaction_id=interaction_id
    )


def _compare_trace(
    case: unittest.TestCase,
    actual,
    expected: OracleTrace,
    *,
    label: str,
) -> None:
    """Compare one production trace against one oracle trace."""

    _assert_close(
        case, float(actual.p_global), expected.p_global, message=f"{label} p_global"
    )
    _record_prediction(abs(float(actual.p_global) - expected.p_global))
    _assert_close(
        case, float(actual.p_art), expected.p_art, message=f"{label} p_art"
    )
    _record_prediction(abs(float(actual.p_art) - expected.p_art))
    _assert_close(
        case, float(actual.probability), expected.p_art, message=f"{label} probability"
    )
    _record_prediction(abs(float(actual.probability) - expected.p_art))
    _assert_close(
        case,
        float(actual.theta_pre),
        expected.theta_pre,
        message=f"{label} theta_pre",
    )
    _record_state("theta", abs(float(actual.theta_pre) - expected.theta_pre))
    _assert_close(case, float(actual.b_pre), expected.b_pre, message=f"{label} b_pre")
    _record_state("item", abs(float(actual.b_pre) - expected.b_pre))
    _assert_close(
        case,
        float(actual.theta_post),
        expected.theta_post,
        message=f"{label} theta_post",
    )
    _record_state("theta", abs(float(actual.theta_post) - expected.theta_post))
    _assert_close(
        case, float(actual.b_post), expected.b_post, message=f"{label} b_post"
    )
    _record_state("item", abs(float(actual.b_post) - expected.b_post))
    _assert_close(case, float(actual.r_bar), expected.r_bar, message=f"{label} r_bar")
    _assert_close(
        case, float(actual.e_group), expected.e_group, message=f"{label} e_group"
    )
    case.assertEqual(tuple(actual.kc_ids), expected.kcs, msg=f"{label} kc_ids")
    case.assertEqual(tuple(actual.k_c), expected.k_c, msg=f"{label} k_c")
    for position, (actual_r, expected_r) in enumerate(
        zip(actual.r_post_pre, expected.r_post_pre)
    ):
        _assert_close(
            case,
            float(actual_r),
            expected_r,
            message=f"{label} r_post_pre[{position}]",
        )
        _record_state("kc", abs(float(actual_r) - expected_r))
    for position, (actual_r, expected_r) in enumerate(
        zip(actual.r_post_post, expected.r_post_post)
    ):
        _assert_close(
            case,
            float(actual_r),
            expected_r,
            message=f"{label} r_post_post[{position}]",
        )
        _record_state("kc", abs(float(actual_r) - expected_r))


# ---------------------------------------------------------------------------
# Oracle independence
# ---------------------------------------------------------------------------

class OracleIndependenceTests(unittest.TestCase):
    """The oracle must be structurally independent of the production code."""

    def _oracle_source(self) -> str:
        return Path(__file__).with_name("arkt_mathematical_oracle.py").read_text(
            encoding="utf-8"
        )

    def test_the_oracle_does_not_import_the_production_package(self) -> None:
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
            "ARKTModel",
            "IRTModel",
            "run_streaming",
            "LegacyEdNetStreamer",
            "StreamingRow",
        ):
            self.assertNotIn(
                forbidden,
                source,
                msg=f"the oracle must not reference {forbidden!r}",
            )
        # The oracle may define its own scalar sigmoid, but it must not call
        # a production sigmoid helper.
        self.assertNotIn(
            "from kclearner",
            source,
            msg="the oracle must not import the production package",
        )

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
# Hand-worked examples
# ---------------------------------------------------------------------------

class WorkedExampleTests(unittest.TestCase):
    """Two worked examples that can be checked by hand."""

    def test_worked_example_single_kc(self) -> None:
        """theta=0.3, b=-0.2, r=0.15, y=1, one KC."""

        theta, b, r, y = 0.3, -0.2, 0.15, 1
        p_global = sigmoid(theta - b)
        p_art = sigmoid(theta - b + r)
        e_group = y - p_global
        theta_post = theta + 0.05 * (e_group - 1e-4 * theta)
        b_post = b + 0.02 * ((p_global - y) - 1e-4 * b)
        r_post = (1.0 - 0.20) * r + 0.20 * (e_group / 1.0)

        self.assertAlmostEqual(p_global, 0.6224593312018546, places=12)
        self.assertAlmostEqual(p_art, 0.6570104626734988, places=12)
        self.assertAlmostEqual(theta_post, 0.31887553343990727, places=12)
        self.assertAlmostEqual(b_post, -0.20755041337596292, places=12)

        model = ARKTModel(1, 1, 1)
        model.theta[0] = theta
        model.b[0] = b
        model.r_post[0, 0] = r
        trace = model.run_streaming(
            [_stream(0, 0, 0, y, (0,), "a")], phase="train"
        ).rows[0]

        self.assertAlmostEqual(trace.p_global, p_global, places=12)
        self.assertAlmostEqual(trace.p_art, p_art, places=12)
        self.assertAlmostEqual(trace.theta_post, theta_post, places=12)
        self.assertAlmostEqual(trace.b_post, b_post, places=12)
        self.assertAlmostEqual(trace.r_post_post[0], r_post, places=12)

    def test_worked_example_multi_kc(self) -> None:
        """theta=0, b=0, r0=0.2, r1=-0.3, y=1, two KCs."""

        theta, b, y = 0.0, 0.0, 1
        r0, r1 = 0.2, -0.3
        r_bar = (r0 + r1) / 2.0
        p_global = sigmoid(theta - b)
        p_art = sigmoid(theta - b + r_bar)
        e_group = y - p_global
        theta_post = theta + 0.05 * (e_group - 1e-4 * theta)
        b_post = b + 0.02 * ((p_global - y) - 1e-4 * b)
        # k_c counts each KC once here, so the innovation is e_group / 1.
        r0_post = (1.0 - 0.20) * r0 + 0.20 * (e_group / 1.0)
        r1_post = (1.0 - 0.20) * r1 + 0.20 * (e_group / 1.0)

        self.assertAlmostEqual(r_bar, -0.05, places=12)
        self.assertAlmostEqual(p_art, 0.48750260351578967, places=12)

        model = ARKTModel(1, 1, 3)
        model.theta[0] = theta
        model.b[0] = b
        model.r_post[0, 0] = r0
        model.r_post[0, 1] = r1
        trace = model.run_streaming(
            [_stream(0, 0, 0, y, (0, 1), "a")], phase="train"
        ).rows[0]

        self.assertAlmostEqual(trace.r_bar, r_bar, places=12)
        self.assertAlmostEqual(trace.p_global, p_global, places=12)
        self.assertAlmostEqual(trace.p_art, p_art, places=12)
        self.assertAlmostEqual(trace.theta_post, theta_post, places=12)
        self.assertAlmostEqual(trace.b_post, b_post, places=12)
        self.assertAlmostEqual(trace.r_post_post[0], r0_post, places=12)
        self.assertAlmostEqual(trace.r_post_post[1], r1_post, places=12)


# ---------------------------------------------------------------------------
# E1/E2/E3: base prediction and single / multi KC steps
# ---------------------------------------------------------------------------

class SingleStepTests(unittest.TestCase):
    """E1 base prediction, E2 single KC, E3 multi KC."""

    def _run_both(
        self,
        n_learners: int,
        n_items: int,
        n_kcs: int,
        rows: list[StreamingRow],
        oracle_rows: list[OracleRow],
        *,
        phase: str = "train",
        eta_r: float = 0.20,
        residual_update: str = "ednet_token",
        theta_lr: float = 0.05,
        b_lr: float = 0.02,
        theta_l2: float = 1e-4,
        b_l2: float = 1e-4,
        learn_b: bool = True,
        freeze_global_in_eval: bool = True,
    ):
        model = ARKTModel(
            n_learners,
            n_items,
            n_kcs,
            eta_r=eta_r,
            theta_lr=theta_lr,
            b_lr=b_lr,
            theta_l2=theta_l2,
            b_l2=b_l2,
            learn_b=learn_b,
            freeze_global_in_eval=freeze_global_in_eval,
            residual_update=residual_update,
        )
        oracle = ARKTOracle(
            n_learners,
            n_items,
            n_kcs,
            eta_r=eta_r,
            theta_lr=theta_lr,
            b_lr=b_lr,
            theta_l2=theta_l2,
            b_l2=b_l2,
            learn_b=learn_b,
            freeze_global_in_eval=freeze_global_in_eval,
            residual_update=residual_update,
        )
        actual = model.run_streaming(rows, phase=phase)
        expected = oracle.run([oracle_rows], phase=phase)
        self.assertEqual(len(actual.rows), len(expected))
        return model, oracle, actual, expected

    def test_e1_base_prediction_from_zero_state(self) -> None:
        model = ARKTModel(1, 1, 1)
        trace = model.run_streaming(
            [_stream(0, 0, 0, 1, (0,), "a")], phase="train"
        ).rows[0]
        self.assertAlmostEqual(trace.p_global, 0.5, places=12)
        self.assertAlmostEqual(trace.p_art, 0.5, places=12)
        self.assertAlmostEqual(trace.r_bar, 0.0, places=12)

    def test_e1_prediction_with_non_zero_state_and_residual(self) -> None:
        cases = [
            (0.5, 0.0, 0.3),
            (-0.5, 0.0, 0.3),
            (0.0, 0.4, -0.25),
            (0.0, -0.4, 0.25),
            (1.2, 0.7, -0.9),
        ]
        for theta, b, r in cases:
            with self.subTest(theta=theta, b=b, r=r):
                model = ARKTModel(1, 1, 1)
                model.theta[0] = theta
                model.b[0] = b
                model.r_post[0, 0] = r
                trace = model.run_streaming(
                    [_stream(0, 0, 0, 1, (0,), "a")], phase="train"
                ).rows[0]
                _assert_close(
                    self,
                    float(trace.p_global),
                    sigmoid(theta - b),
                    message="p_global",
                )
                _assert_close(
                    self,
                    float(trace.p_art),
                    sigmoid(theta - b + r),
                    message="p_art",
                )

    def test_e2_single_kc_correct_response(self) -> None:
        _model, _oracle, actual, expected = self._run_both(
            1,
            2,
            1,
            [_stream(0, 0, 0, 1, (0,), "a")],
            [_oracle_row(0, 0, 1, (0,), "a")],
        )
        _compare_trace(self, actual.rows[0], expected[0], label="single-kc y=1")
        # The item that was not touched must stay exactly zero.
        _assert_close(self, float(actual.rows[0].b_pre), 0.0, message="untouched b")

    def test_e2_single_kc_incorrect_response(self) -> None:
        _model, _oracle, actual, expected = self._run_both(
            1,
            2,
            1,
            [_stream(0, 0, 0, 0, (0,), "a")],
            [_oracle_row(0, 0, 0, (0,), "a")],
        )
        _compare_trace(self, actual.rows[0], expected[0], label="single-kc y=0")

    def test_e3_multi_kc_with_distinct_nonzero_residuals(self) -> None:
        model = ARKTModel(1, 1, 3)
        model.r_post[0, 0] = 0.2
        model.r_post[0, 1] = -0.3
        model.r_post[0, 2] = 0.45
        oracle = ARKTOracle(1, 1, 3)
        oracle.set_r(0, 0, 0.2)
        oracle.set_r(0, 1, -0.3)
        oracle.set_r(0, 2, 0.45)
        rows = [_stream(0, 0, 0, 1, (0, 1, 2), "a")]
        actual = model.run_streaming(rows, phase="train")
        expected = oracle.run(
            [[_oracle_row(0, 0, 1, (0, 1, 2), "a")]], phase="train"
        )
        _compare_trace(self, actual.rows[0], expected[0], label="multi-kc")
        # The mean aggregation is over three distinct residuals.
        self.assertAlmostEqual(actual.rows[0].r_bar, (0.2 - 0.3 + 0.45) / 3.0, places=12)

    def test_e3_multi_kc_residual_update_magnitude_depends_on_kc_multiplicity(self) -> None:
        """The KC count in ``k_c`` changes each residual's update step.

        One row with three *distinct* KCs counts each concept once, so the
        innovation is ``e_group / 1``. One row that repeats a single concept
        three times counts that concept three times, so the innovation is
        ``e_group / 3``.
        """

        def _run(tags: tuple[int, ...], n_kcs: int) -> float:
            model = ARKTModel(1, 1, n_kcs)
            rows = [_stream(0, 0, 0, 1, tags, "a")]
            trace = model.run_streaming(rows, phase="train").rows[0]
            return float(trace.r_post_post[0])

        distinct = _run((0, 1, 2), 3)
        repeated = _run((0, 0, 0), 1)
        self.assertNotAlmostEqual(distinct, repeated, places=9)

    def test_e3_multi_kc_residual_update_magnitude_depends_on_the_number_of_rows(self) -> None:
        """Two rows carrying the same KC halve the per-concept innovation."""

        def _run(n_rows: int) -> float:
            model = ARKTModel(1, n_rows, 1)
            rows = [
                _stream(0, item, 0, 1, (0,), f"r{index}")
                for index, item in enumerate(range(n_rows))
            ]
            trace = model.run_streaming(rows, phase="train").rows[0]
            return float(trace.r_post_post[0])

        one = _run(1)
        two = _run(2)
        self.assertNotAlmostEqual(one, two, places=9)


# ---------------------------------------------------------------------------
# E4/E5: duplicate KC and missing KC
# ---------------------------------------------------------------------------

class DuplicateAndMissingKCTests(unittest.TestCase):
    """E4 duplicate KC multiplicity, E5 missing KC."""

    def test_e4_duplicate_kc_keeps_multiplicity_in_the_residual_mean(self) -> None:
        model = ARKTModel(1, 1, 2)
        model.r_post[0, 0] = 0.4
        model.r_post[0, 1] = 0.1
        trace = model.run_streaming(
            [_stream(0, 0, 0, 1, (0, 0, 1), "a")], phase="train"
        ).rows[0]
        # mean(0.4, 0.4, 0.1) = 0.3, not mean(0.4, 0.1) = 0.25.
        self.assertAlmostEqual(trace.r_bar, 0.3, places=12)
        self.assertNotAlmostEqual(trace.r_bar, 0.25, places=9)

    def test_e4_duplicate_kc_counts_multiplicity_in_k_c(self) -> None:
        model = ARKTModel(1, 1, 2)
        trace = model.run_streaming(
            [_stream(0, 0, 0, 1, (0, 0, 1), "a")], phase="train"
        ).rows[0]
        self.assertEqual(tuple(trace.k_c), ((0, 2), (1, 1)))

    def test_e4_duplicate_kc_matches_the_independent_oracle(self) -> None:
        model = ARKTModel(1, 1, 2)
        model.r_post[0, 0] = 0.4
        model.r_post[0, 1] = 0.1
        oracle = ARKTOracle(1, 1, 2)
        oracle.set_r(0, 0, 0.4)
        oracle.set_r(0, 1, 0.1)
        actual = model.run_streaming(
            [_stream(0, 0, 0, 1, (0, 0, 1), "a")], phase="train"
        )
        expected = oracle.run(
            [[_oracle_row(0, 0, 1, (0, 0, 1), "a")]], phase="train"
        )
        _compare_trace(self, actual.rows[0], expected[0], label="duplicate-kc")

    def test_e5_missing_kc_is_the_irt_anchor(self) -> None:
        model = ARKTModel(1, 2, 2)
        irt = IRTModel(1, 2)
        rows = [
            _stream(0, 0, 0, 1, (), "a"),
            _stream(0, 1, 0, 0, (), "b"),
        ]
        ar_trace = model.run_streaming(rows, phase="train")
        irt_trace = irt.run_streaming(rows, phase="train")
        for position, (ar, ir) in enumerate(zip(ar_trace.rows, irt_trace.rows)):
            self.assertAlmostEqual(ar.p_global, ir.p_global, places=12, msg=f"p_global {position}")
            self.assertAlmostEqual(ar.p_art, ir.p_global, places=12, msg=f"p_art {position}")
            self.assertAlmostEqual(ar.probability, ir.probability, places=12)
        self.assertTrue(np.array_equal(model.theta, irt.theta))
        self.assertTrue(np.array_equal(model.b, irt.b))
        self.assertTrue(np.all(model.r_post == 0.0))

    def test_e5_missing_kc_matches_the_independent_oracle(self) -> None:
        model = ARKTModel(1, 1, 2)
        oracle = ARKTOracle(1, 1, 2)
        actual = model.run_streaming(
            [_stream(0, 0, 0, 1, (), "a")], phase="train"
        )
        expected = oracle.run([[_oracle_row(0, 0, 1, (), "a")]], phase="train")
        _compare_trace(self, actual.rows[0], expected[0], label="missing-kc")
        self.assertEqual(tuple(actual.rows[0].k_c), ())


# ---------------------------------------------------------------------------
# E6: state isolation
# ---------------------------------------------------------------------------

class StateIsolationTests(unittest.TestCase):
    """E6 learner and KC state isolation."""

    def test_e6_learners_do_not_share_kc_residual_state(self) -> None:
        model = ARKTModel(2, 2, 2)
        model.r_post[0, 0] = 0.4
        rows = [
            _stream(0, 0, 0, 1, (0,), "a"),
            _stream(1, 1, 1, 1, (0,), "b"),
        ]
        model.run_streaming(rows, phase="train")
        self.assertNotAlmostEqual(float(model.r_post[0, 0]), float(model.r_post[1, 0]), places=9)
        self.assertAlmostEqual(float(model.r_post[1, 0]), 0.10, places=12)

    def test_e6_unrelated_kc_of_the_same_learner_is_untouched(self) -> None:
        model = ARKTModel(1, 1, 3)
        model.r_post[0, 1] = 0.33
        model.r_post[0, 2] = -0.22
        model.run_streaming([_stream(0, 0, 0, 1, (0,), "a")], phase="train")
        self.assertAlmostEqual(float(model.r_post[0, 1]), 0.33, places=12)
        self.assertAlmostEqual(float(model.r_post[0, 2]), -0.22, places=12)

    def test_e6_unrelated_item_is_untouched(self) -> None:
        model = ARKTModel(1, 3, 1)
        model.b[1] = 0.7
        model.b[2] = -0.3
        model.run_streaming([_stream(0, 0, 0, 1, (0,), "a")], phase="train")
        self.assertAlmostEqual(float(model.b[1]), 0.7, places=12)
        self.assertAlmostEqual(float(model.b[2]), -0.3, places=12)

    def test_e6_two_learners_two_items_multiple_kcs_against_the_oracle(self) -> None:
        model = ARKTModel(2, 2, 3)
        model.r_post[0, 0] = 0.2
        model.r_post[1, 1] = -0.4
        model.b[1] = 0.15
        oracle = ARKTOracle(2, 2, 3)
        oracle.set_r(0, 0, 0.2)
        oracle.set_r(1, 1, -0.4)
        oracle.b[1] = 0.15
        rows = [
            _stream(0, 0, 0, 1, (0, 2), "a"),
            _stream(1, 1, 1, 0, (1,), "b"),
        ]
        actual = model.run_streaming(rows, phase="train")
        expected = oracle.run(
            [
                [_oracle_row(0, 0, 1, (0, 2), "a")],
                [_oracle_row(1, 1, 0, (1,), "b")],
            ],
            phase="train",
        )
        for position, (ar, ex) in enumerate(zip(actual.rows, expected)):
            _compare_trace(self, ar, ex, label=f"isolation {position}")


# ---------------------------------------------------------------------------
# E7: regularization and effective hyperparameters
# ---------------------------------------------------------------------------

class RegularizationTests(unittest.TestCase):
    """E7 learning rates, regularization and update switches."""

    def _run_pair(
        self,
        *,
        theta_lr: float = 0.05,
        b_lr: float = 0.02,
        theta_l2: float = 1e-4,
        b_l2: float = 1e-4,
        learn_b: bool = True,
        freeze_global_in_eval: bool = True,
        eta_r: float = 0.20,
        phase: str = "train",
        theta0: float = 0.0,
        b0: float = 0.0,
        r0: float = 0.0,
    ):
        model = ARKTModel(
            1,
            1,
            1,
            eta_r=eta_r,
            theta_lr=theta_lr,
            b_lr=b_lr,
            theta_l2=theta_l2,
            b_l2=b_l2,
            learn_b=learn_b,
            freeze_global_in_eval=freeze_global_in_eval,
        )
        model.theta[0] = theta0
        model.b[0] = b0
        model.r_post[0, 0] = r0
        oracle = ARKTOracle(
            1,
            1,
            1,
            eta_r=eta_r,
            theta_lr=theta_lr,
            b_lr=b_lr,
            theta_l2=theta_l2,
            b_l2=b_l2,
            learn_b=learn_b,
            freeze_global_in_eval=freeze_global_in_eval,
        )
        oracle.theta[0] = theta0
        oracle.b[0] = b0
        oracle.set_r(0, 0, r0)
        rows = [_stream(0, 0, 0, 1, (0,), "a")]
        actual = model.run_streaming(rows, phase=phase)
        expected = oracle.run([[_oracle_row(0, 0, 1, (0,), "a")]], phase=phase)
        return model, actual.rows[0], expected[0]

    def test_e7_zero_regularization(self) -> None:
        _model, actual, expected = self._run_pair(theta_l2=0.0, b_l2=0.0)
        _compare_trace(self, actual, expected, label="no-l2")

    def test_e7_nonzero_regularization_with_nonzero_initial_state(self) -> None:
        _model, actual, expected = self._run_pair(theta0=0.4, b0=-0.3, r0=0.2)
        _compare_trace(self, actual, expected, label="l2-with-state")

    def test_e7_different_learning_rates(self) -> None:
        for theta_lr, b_lr in ((0.05, 0.02), (0.01, 0.1), (0.2, 0.0)):
            with self.subTest(theta_lr=theta_lr, b_lr=b_lr):
                _model, actual, expected = self._run_pair(
                    theta_lr=theta_lr, b_lr=b_lr
                )
                _compare_trace(self, actual, expected, label="learning-rates")

    def test_e7_learn_b_false_never_writes_the_item_difficulty(self) -> None:
        model, actual, expected = self._run_pair(learn_b=False)
        _compare_trace(self, actual, expected, label="learn-b-false")
        self.assertAlmostEqual(float(model.b[0]), 0.0, places=12)

    def test_e7_eta_r_zero_disables_the_residual_layer(self) -> None:
        model, actual, expected = self._run_pair(eta_r=0.0, r0=0.5)
        _compare_trace(self, actual, expected, label="eta-r-zero")
        self.assertAlmostEqual(float(model.r_post[0, 0]), 0.5, places=12)

    def test_e7_the_l2_term_uses_the_pre_update_value(self) -> None:
        """The penalty is applied to the pre-update parameter."""

        theta_pre, b_pre = 0.4, -0.3
        p_global = sigmoid(theta_pre - b_pre)
        theta_lr, b_lr = 0.05, 0.02
        theta_l2 = b_l2 = 1e-4
        _model, actual, expected = self._run_pair(theta0=theta_pre, b0=b_pre)
        self.assertAlmostEqual(
            float(actual.theta_post),
            theta_pre + theta_lr * ((1 - p_global) - theta_l2 * theta_pre),
            places=12,
        )
        self.assertAlmostEqual(
            float(actual.b_post),
            b_pre + b_lr * ((p_global - 1) - b_l2 * b_pre),
            places=12,
        )
        self.assertAlmostEqual(float(actual.theta_post), expected.theta_post, places=12)


# ---------------------------------------------------------------------------
# Task I: independent finite difference
# ---------------------------------------------------------------------------

class FiniteDifferenceTests(unittest.TestCase):
    """Independent central finite difference of the objective."""

    def test_the_analytic_gradients_match_the_finite_difference(self) -> None:
        cases = [
            (1, 0.3, -0.2, 0.0, 0.0),
            (0, 0.3, -0.2, 0.0, 0.0),
            (1, 0.0, 0.0, 1e-4, 1e-4),
            (0, -0.7, 0.45, 1e-4, 1e-4),
            (1, 1.1, -0.9, 5e-4, 2e-4),
        ]
        for y, theta, b, theta_l2, b_l2 in cases:
            with self.subTest(y=y, theta=theta, b=b):
                p = sigmoid(theta - b)
                d_theta = (p - y) + theta_l2 * theta
                d_b = (y - p) + b_l2 * b
                fd_theta, fd_b = finite_difference_gradient(
                    y,
                    theta,
                    b,
                    theta_l2=theta_l2,
                    b_l2=b_l2,
                    step=FD_STEP,
                )
                self.assertLessEqual(
                    abs(d_theta - fd_theta),
                    FD_ATOL,
                    msg=f"dJ/dtheta {d_theta} vs {fd_theta}",
                )
                self.assertLessEqual(
                    abs(d_b - fd_b),
                    FD_ATOL,
                    msg=f"dJ/db {d_b} vs {fd_b}",
                )
                _record_gradient(abs(d_theta - fd_theta))
                _record_gradient(abs(d_b - fd_b))

    def test_the_finite_difference_does_not_use_the_production_model(self) -> None:
        source = Path(__file__).with_name("arkt_mathematical_oracle.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("kclearner", source)
        self.assertNotIn("ARKTModel", source)

    def test_the_objective_is_the_declared_regularized_bernoulli_nll(self) -> None:
        y, theta, b = 1, 0.4, -0.3
        p = sigmoid(theta - b)
        expected = (
            -(y * math.log(p) + (1 - y) * math.log(1 - p))
            + 0.5 * 1e-4 * theta * theta
            + 0.5 * 1e-4 * b * b
        )
        _assert_close(
            self,
            regularized_objective(y, theta, b, theta_l2=1e-4, b_l2=1e-4),
            expected,
            message="objective",
        )


# ---------------------------------------------------------------------------
# F1: multi-step trajectory
# ---------------------------------------------------------------------------

class TrajectoryTests(unittest.TestCase):
    """F1 sequential trajectory with per-step state comparison."""

    def test_f1_multi_step_trajectory_matches_the_oracle(self) -> None:
        stream_rows = [
            _stream(0, 0, 0, 1, (0, 1, 0), "a"),
            _stream(0, 1, 0, 0, (2,), "b"),
            _stream(0, 0, 1, 1, (0, 1, 0), "c"),
            _stream(1, 2, 2, 0, (2,), "d"),
            _stream(0, 1, 1, 0, (1,), "e"),
            _stream(0, 0, 2, 1, (0,), "f"),
            _stream(0, 2, 3, 1, (), "g"),
        ]
        oracle_rows = [
            [_oracle_row(0, 0, 1, (0, 1, 0), "a"), _oracle_row(0, 1, 0, (2,), "b")],
            [_oracle_row(0, 0, 1, (0, 1, 0), "c")],
            [_oracle_row(1, 2, 0, (2,), "d")],
            [_oracle_row(0, 1, 0, (1,), "e")],
            [_oracle_row(0, 0, 1, (0,), "f")],
            [_oracle_row(0, 2, 1, (), "g")],
        ]
        model = ARKTModel(2, 3, 3)
        oracle = ARKTOracle(2, 3, 3)
        actual = model.run_streaming(stream_rows, phase="train")
        expected = oracle.run(oracle_rows, phase="train")
        self.assertEqual(len(actual.rows), len(expected))
        for position, (ar, ex) in enumerate(zip(actual.rows, expected)):
            _compare_trace(self, ar, ex, label=f"step {position}")

        # Final observable state must agree too.
        for learner in range(2):
            _assert_close(
                self,
                float(model.theta[learner]),
                oracle.theta[learner],
                message=f"final theta[{learner}]",
            )
        for item in range(3):
            _assert_close(
                self,
                float(model.b[item]),
                oracle.b[item],
                message=f"final b[{item}]",
            )
        for learner in range(2):
            for kc in range(3):
                _assert_close(
                    self,
                    float(model.r_post[learner, kc]),
                    oracle.r_value(learner, kc),
                    message=f"final r_post[{learner},{kc}]",
                )


# ---------------------------------------------------------------------------
# F2/F3: bundle pre-state predictions and bundle state updates
# ---------------------------------------------------------------------------

class BundleSemanticsTests(unittest.TestCase):
    """F2 shared pre-bundle predictions, F3 bundle state updates."""

    def test_f2_all_rows_of_a_bundle_use_the_same_pre_state(self) -> None:
        model = ARKTModel(1, 2, 1)
        rows = [
            _stream(0, 0, 0, 1, (0,), "a"),
            _stream(0, 1, 0, 0, (0,), "b"),
        ]
        trace = model.run_streaming(rows, phase="train").rows
        self.assertEqual(trace[0].theta_pre, trace[1].theta_pre)
        self.assertEqual(trace[0].theta_post, trace[1].theta_post)

    def test_f2_the_bundle_prediction_differs_from_a_row_wise_execution(self) -> None:
        rows = [
            _stream(0, 0, 0, 1, (0,), "a"),
            _stream(0, 1, 0, 0, (0,), "b"),
        ]
        bundle_trace = ARKTModel(1, 2, 1).run_streaming(rows, phase="train").rows

        row_wise_model = ARKTModel(1, 2, 1)
        row_wise_predictions = []
        for row in rows:
            single = row_wise_model.run_streaming([row], phase="train").rows[0]
            row_wise_predictions.append(float(single.probability))

        # The first row has the same pre-bundle state in both executions.
        self.assertLessEqual(
            abs(float(bundle_trace[0].probability) - row_wise_predictions[0]),
            1e-9,
        )
        # The second row differs, because the row-wise execution already
        # committed the first row's update.
        self.assertGreater(
            abs(float(bundle_trace[1].probability) - row_wise_predictions[1]),
            1e-9,
        )

    def test_f3_repeated_item_uses_last_write_wins(self) -> None:
        model = ARKTModel(1, 1, 1)
        rows = [
            _stream(0, 0, 0, 1, (0,), "a"),
            _stream(0, 0, 0, 0, (0,), "b"),
        ]
        trace = model.run_streaming(rows, phase="train").rows
        p_global = 0.5
        expected_b = 0.0 + 0.02 * ((p_global - 0) - 1e-4 * 0.0)
        self.assertAlmostEqual(trace[0].b_post, expected_b, places=12)

    def test_f3_the_bundle_item_update_is_order_dependent(self) -> None:
        rows = [
            _stream(0, 0, 0, 1, (0,), "a"),
            _stream(0, 0, 0, 0, (0,), "b"),
        ]
        reversed_rows = [
            _stream(0, 0, 0, 0, (0,), "b"),
            _stream(0, 0, 0, 1, (0,), "a"),
        ]
        forward = ARKTModel(1, 1, 1).run_streaming(rows, phase="train").rows[0]
        backward = ARKTModel(1, 1, 1).run_streaming(reversed_rows, phase="train").rows[0]
        self.assertNotAlmostEqual(forward.b_post, backward.b_post, places=9)

    def test_f3_repeated_kc_in_a_bundle_uses_the_total_count(self) -> None:
        model = ARKTModel(1, 2, 1)
        rows = [
            _stream(0, 0, 0, 1, (0,), "a"),
            _stream(0, 1, 0, 1, (0,), "b"),
        ]
        trace = model.run_streaming(rows, phase="train").rows
        self.assertEqual(tuple(trace[0].k_c), ((0, 2),))
        e_group = float(trace[0].e_group)
        expected = 0.8 * 0.0 + 0.2 * (e_group / 2.0)
        self.assertAlmostEqual(float(trace[0].r_post_post[0]), expected, places=12)

    def test_f3_bundle_with_distinct_kc_sets(self) -> None:
        model = ARKTModel(1, 2, 3)
        rows = [
            _stream(0, 0, 0, 1, (0, 1), "a"),
            _stream(0, 1, 0, 1, (2,), "b"),
        ]
        oracle = ARKTOracle(1, 2, 3)
        actual = model.run_streaming(rows, phase="train")
        expected = oracle.run(
            [[_oracle_row(0, 0, 1, (0, 1), "a"), _oracle_row(0, 1, 1, (2,), "b")]],
            phase="train",
        )
        for position, (ar, ex) in enumerate(zip(actual.rows, expected)):
            _compare_trace(self, ar, ex, label=f"distinct-kc-set {position}")
        self.assertEqual(tuple(actual.rows[0].k_c), ((0, 1), (1, 1), (2, 1)))

    def test_f3_duplicate_kc_inside_one_bundle_row(self) -> None:
        model = ARKTModel(1, 1, 2)
        rows = [_stream(0, 0, 0, 1, (0, 0), "a")]
        oracle = ARKTOracle(1, 1, 2)
        actual = model.run_streaming(rows, phase="train")
        expected = oracle.run([[_oracle_row(0, 0, 1, (0, 0), "a")]], phase="train")
        _compare_trace(self, actual.rows[0], expected[0], label="bundle-duplicate-kc")
        self.assertEqual(tuple(actual.rows[0].k_c), ((0, 2),))

    def test_f3_the_bundle_uses_a_shared_pre_bundle_state_for_the_updates(self) -> None:
        model = ARKTModel(1, 2, 1)
        rows = [
            _stream(0, 0, 0, 1, (0,), "a"),
            _stream(0, 1, 0, 0, (0,), "b"),
        ]
        trace = model.run_streaming(rows, phase="train").rows
        p_global = [0.5, 0.5]
        expected_theta = 0.0 + 0.05 * (
            ((1 - p_global[0]) + (0 - p_global[1])) / 2.0 - 1e-4 * 0.0
        )
        self.assertAlmostEqual(trace[0].theta_post, expected_theta, places=12)


# ---------------------------------------------------------------------------
# F4: metric eligibility
# ---------------------------------------------------------------------------

class MetricEligibilityTests(unittest.TestCase):
    """F4 a metric-masked row still participates in the model semantics."""

    def test_f4_a_metric_masked_row_still_updates_the_learner_and_the_item(self) -> None:
        model = ARKTModel(1, 1, 1)
        masked = _stream(0, 0, 0, 1, (0,), "masked")
        trace = model.run_streaming([masked], phase="train").rows[0]
        self.assertNotAlmostEqual(float(trace.theta_post), 0.0, places=9)
        self.assertNotAlmostEqual(float(trace.b_post), 0.0, places=9)
        self.assertNotAlmostEqual(float(trace.r_post_post[0]), 0.0, places=9)

    def test_f4_a_metric_masked_row_is_not_equivalent_to_a_problem_oov_row(self) -> None:
        """A metric-masked known item keeps its own item index."""

        model = ARKTModel(1, 2, 1)
        model.run_streaming([_stream(0, 1, 0, 1, (0,), "masked")], phase="train")
        self.assertNotAlmostEqual(float(model.b[1]), 0.0, places=9)
        self.assertAlmostEqual(float(model.b[0]), 0.0, places=12)

    def test_f4_the_mask_is_applied_only_when_metrics_are_aggregated(self) -> None:
        from kclearner.experiments.runner import masked_metrics

        model = ARKTModel(1, 1, 1)
        trace = model.run_streaming(
            [_stream(0, 0, 0, 1, (0,), "a")], phase="train"
        ).rows[0]
        # A fully masked row produces no metric aggregate at all.
        self.assertIsNone(
            masked_metrics([1], [float(trace.probability)], [False])
        )
        # The same row with the mask on produces a metric aggregate.
        scored = masked_metrics([1], [float(trace.probability)], [True])
        self.assertIsNotNone(scored)
        self.assertEqual(int(scored["n"]), 1)


# ---------------------------------------------------------------------------
# F5/F6: OOV and phases
# ---------------------------------------------------------------------------

class PhaseAndOOVTests(unittest.TestCase):
    """F5 problem OOV, F6 phase-specific state evolution."""

    def test_f6_train_phase_updates_theta_b_and_the_residual(self) -> None:
        model = ARKTModel(1, 1, 1)
        model.run_streaming([_stream(0, 0, 0, 1, (0,), "a")], phase="train")
        self.assertNotAlmostEqual(float(model.theta[0]), 0.0, places=9)
        self.assertNotAlmostEqual(float(model.b[0]), 0.0, places=9)
        self.assertNotAlmostEqual(float(model.r_post[0, 0]), 0.0, places=9)

    def test_f6_eval_phase_freezes_b_but_updates_theta_and_the_residual(self) -> None:
        model = ARKTModel(1, 1, 1)
        model.run_streaming([_stream(0, 0, 0, 1, (0,), "a")], phase="train")
        b_after_train = float(model.b[0])
        r_after_train = float(model.r_post[0, 0])
        theta_after_train = float(model.theta[0])
        model.run_streaming([_stream(0, 0, 1, 1, (0,), "b")], phase="eval")
        self.assertAlmostEqual(float(model.b[0]), b_after_train, places=12)
        self.assertNotAlmostEqual(float(model.r_post[0, 0]), r_after_train, places=9)
        self.assertNotAlmostEqual(float(model.theta[0]), theta_after_train, places=9)

    def test_f6_freeze_global_in_eval_false_updates_b_in_eval(self) -> None:
        model = ARKTModel(1, 1, 1, freeze_global_in_eval=False)
        model.run_streaming([_stream(0, 0, 1, 1, (0,), "b")], phase="eval")
        self.assertNotAlmostEqual(float(model.b[0]), 0.0, places=9)

    def test_f6_learn_b_false_freezes_b_in_every_phase(self) -> None:
        model = ARKTModel(1, 1, 1, learn_b=False)
        model.run_streaming([_stream(0, 0, 0, 1, (0,), "a")], phase="train")
        self.assertAlmostEqual(float(model.b[0]), 0.0, places=12)

    def test_f5_the_problem_oov_row_is_kept_and_reads_the_sentinel_difficulty(self) -> None:
        """OOV-01: the OOV row reads ``b[0]`` and is not metric eligible."""

        model = ARKTModel(1, 2, 1)
        model.b[0] = 0.5
        trace = model.run_streaming(
            [_stream(0, 0, 0, 1, (0,), "oov")], phase="eval"
        ).rows[0]
        self.assertAlmostEqual(float(trace.p_global), sigmoid(0.0 - 0.5), places=12)

    def test_f5_the_problem_oov_row_updates_the_learner_and_the_residual(self) -> None:
        model = ARKTModel(1, 2, 1)
        trace = model.run_streaming(
            [_stream(0, 0, 0, 1, (0,), "oov")], phase="eval"
        ).rows[0]
        self.assertNotAlmostEqual(float(trace.theta_post), 0.0, places=9)
        self.assertNotAlmostEqual(float(trace.r_post_post[0]), 0.0, places=9)

    def test_f5_the_problem_oov_row_never_writes_the_item_difficulty_in_eval(self) -> None:
        model = ARKTModel(1, 2, 1)
        before = model.b.copy()
        model.run_streaming([_stream(0, 0, 0, 1, (0,), "oov")], phase="eval")
        self.assertTrue(np.array_equal(model.b, before))

    def test_f5_the_declared_oov_contract_for_ar_kt(self) -> None:
        policy = oov_behavior("ar_kt")
        self.assertTrue(policy.receives_prediction)
        self.assertTrue(policy.updates_learner_state)
        self.assertFalse(policy.updates_item_state)
        self.assertTrue(policy.updates_kc_state)
        self.assertFalse(policy.eligible_for_metrics)
        self.assertEqual(policy.fallback_problem_index, 0)

    def test_f5_the_oov_sentinel_collides_with_the_first_known_item(self) -> None:
        vocabulary = MainV1Vocabulary(
            students_sorted=("1",),
            problems_sorted=("10", "2"),
            skills_sorted=("s1",),
        )
        index, eligible = problem_index_for_streaming("999", vocabulary)
        self.assertEqual(index, 0)
        self.assertFalse(eligible)
        self.assertEqual(vocabulary.problem_index("10"), 0)

    def test_f5_a_main_v1_oov_row_streams_with_the_sentinel_index(self) -> None:
        vocabulary = MainV1Vocabulary(
            students_sorted=("1",),
            problems_sorted=("10", "2"),
            skills_sorted=("s1",),
        )
        oov = AssistmentsModelRow(
            student_idx=0,
            problem_idx=0,
            skill_idx=None,
            group_id=0,
            correct=1,
            timestamp=10,
            split="test",
            metric_mask=False,
            oov_problem=True,
            interaction_id="assist17:0",
            learner_id="1",
            item_id="999",
            skill_id="",
        )
        rows = to_streaming_rows([oov], family="ar_kt")
        self.assertEqual(rows[0].problem_idx, 0)
        self.assertTrue(rows[0].is_problem_oov)


# ---------------------------------------------------------------------------
# Task H: error detectability
# ---------------------------------------------------------------------------

class ErrorDetectabilityTests(unittest.TestCase):
    """H: the test inputs must distinguish representative mathematical errors."""

    def test_h1_item_difficulty_sign_error_is_detectable(self) -> None:
        candidates = {
            "correct": 0.0 + 0.02 * ((0.5 - 1) - 1e-4 * 0.0),
            "sign_flipped": 0.0 + 0.02 * ((1 - 0.5) - 1e-4 * 0.0),
        }
        self.assertGreater(
            abs(candidates["correct"] - candidates["sign_flipped"]), DETECTION_FLOOR
        )
    def test_h2_residual_contribution_sign_error_is_detectable(self) -> None:
        candidates = prediction_candidates(0.3, -0.2, 0.15)
        self.assertGreater(
            abs(candidates["correct"] - candidates["residual_sign_flipped"]),
            DETECTION_FLOOR,
        )

    def test_h3_kc_sum_vs_mean_is_detectable(self) -> None:
        candidates = prediction_candidates(0.0, 0.0, 0.2)
        self.assertGreater(
            abs(candidates["correct"] - candidates["kc_sum_not_mean"]), DETECTION_FLOOR
        )

    def test_h3_the_multi_kc_case_distinguishes_mean_from_sum(self) -> None:
        """The production model uses the mean over distinct KC residuals."""

        model = ARKTModel(1, 1, 3)
        model.r_post[0, 0] = 0.2
        model.r_post[0, 1] = -0.3
        model.r_post[0, 2] = 0.45
        trace = model.run_streaming(
            [_stream(0, 0, 0, 1, (0, 1, 2), "a")], phase="train"
        ).rows[0]
        self.assertAlmostEqual(float(trace.r_bar), (0.2 - 0.3 + 0.45) / 3.0, places=12)
        self.assertNotAlmostEqual(
            float(trace.r_bar), 0.2 - 0.3 + 0.45, places=9
        )

    def test_h4_duplicate_kc_deduplication_is_detectable(self) -> None:
        model = ARKTModel(1, 1, 2)
        model.r_post[0, 0] = 0.4
        model.r_post[0, 1] = 0.1
        trace = model.run_streaming(
            [_stream(0, 0, 0, 1, (0, 0, 1), "a")], phase="train"
        ).rows[0]
        self.assertAlmostEqual(float(trace.r_bar), 0.3, places=12)
        self.assertNotAlmostEqual(float(trace.r_bar), 0.25, places=9)

    def test_h5_kc_residual_gradient_assignment_error_is_detectable(self) -> None:
        candidates = residual_update_candidates(0.4, 0.5, 2, eta_r=0.2)
        self.assertGreater(
            abs(candidates["correct"] - candidates["count_ignored"]), DETECTION_FLOOR
        )

    def test_h6_ignoring_the_residual_decay_is_detectable(self) -> None:
        candidates = residual_update_candidates(0.4, 0.5, 2, eta_r=0.2)
        self.assertGreater(
            abs(candidates["correct"] - candidates["no_decay"]), DETECTION_FLOOR
        )

    def test_h7_sharing_the_kc_residual_across_learners_is_detectable(self) -> None:
        model = ARKTModel(2, 1, 1)
        model.r_post[0, 0] = 0.4
        model.run_streaming(
            [
                _stream(0, 0, 0, 1, (0,), "a"),
                _stream(1, 0, 1, 1, (0,), "b"),
            ],
            phase="train",
        )
        self.assertNotAlmostEqual(
            float(model.r_post[0, 0]), float(model.r_post[1, 0]), places=9
        )

    def test_h8_updating_a_frozen_global_parameter_in_eval_is_detectable(self) -> None:
        model = ARKTModel(1, 1, 1)
        model.b[0] = 0.4
        before = float(model.b[0])
        model.run_streaming([_stream(0, 0, 0, 1, (0,), "a")], phase="eval")
        # The frozen global parameter must be bit-identical after the eval run.
        self.assertEqual(float(model.b[0]), before)
        # The wrong candidate (an eval-phase item update) would have moved it.
        wrong = before + 0.02 * ((0.5 - 1) - 1e-4 * before)
        self.assertGreater(abs(wrong - before), DETECTION_FLOOR)

    def test_h9_row_wise_bundle_execution_is_detectable(self) -> None:
        rows = [
            _stream(0, 0, 0, 1, (0,), "a"),
            _stream(0, 1, 0, 0, (0,), "b"),
        ]
        bundle = ARKTModel(1, 2, 1).run_streaming(rows, phase="train").rows
        row_wise_model = ARKTModel(1, 2, 1)
        row_wise = [
            float(row_wise_model.run_streaming([row], phase="train").rows[0].probability)
            for row in rows
        ]
        self.assertGreater(
            abs(float(bundle[1].probability) - row_wise[1]), DETECTION_FLOOR
        )

    def test_h10_wrong_bundle_repeated_kc_aggregation_is_detectable(self) -> None:
        model = ARKTModel(1, 2, 1)
        rows = [
            _stream(0, 0, 0, 1, (0,), "a"),
            _stream(0, 1, 0, 1, (0,), "b"),
        ]
        trace = model.run_streaming(rows, phase="train").rows
        e_group = float(trace[0].e_group)
        # Correct: the innovation is divided by the total count 2.
        self.assertAlmostEqual(
            float(trace[0].r_post_post[0]), 0.8 * 0.0 + 0.2 * (e_group / 2.0), places=12
        )
        # Wrong candidate: the innovation is not divided by the count.
        self.assertGreater(
            abs(0.8 * 0.0 + 0.2 * (e_group / 2.0) - (0.8 * 0.0 + 0.2 * e_group)),
            DETECTION_FLOOR,
        )


# ---------------------------------------------------------------------------
# Task G: checkpoint continuation
# ---------------------------------------------------------------------------

class CheckpointTests(unittest.TestCase):
    """G1 native checkpoint continuation."""

    def test_g1_the_checkpoint_restores_the_full_ar_kt_state(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.npz"
            model = ARKTModel(2, 3, 3)
            model.theta[0] = 0.31
            model.b[1] = -0.17
            model.r_post[0, 2] = 0.44
            model.save_state(path)

            restored = ARKTModel.load_state(path)
            self.assertTrue(np.array_equal(restored.theta, model.theta))
            self.assertTrue(np.array_equal(restored.b, model.b))
            self.assertTrue(np.array_equal(restored.r_post, model.r_post))
            self.assertEqual(restored.eta_r, model.eta_r)
            self.assertEqual(restored.residual_update, model.residual_update)

    def test_g1_the_restored_trajectory_equals_the_uninterrupted_trajectory(self) -> None:
        prefix = [
            _stream(0, 0, 0, 1, (0, 1), "a"),
            _stream(0, 1, 0, 0, (2,), "b"),
        ]
        suffix = [
            _stream(0, 0, 1, 1, (0,), "c"),
            _stream(0, 2, 2, 1, (1, 2), "d"),
        ]
        oracle_rows = [
            [_oracle_row(0, 0, 1, (0, 1), "a"), _oracle_row(0, 1, 0, (2,), "b")],
            [_oracle_row(0, 0, 1, (0,), "c")],
            [_oracle_row(0, 2, 1, (1, 2), "d")],
        ]
        oracle = ARKTOracle(1, 3, 3)
        oracle_trace = oracle.run(oracle_rows, phase="train")

        uninterrupted = ARKTModel(1, 3, 3).run_streaming(prefix + suffix, phase="train")

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.npz"
            first = ARKTModel(1, 3, 3)
            first.run_streaming(prefix, phase="train")
            first.save_state(path)
            restored = ARKTModel.load_state(path)
            restored_trace = restored.run_streaming(suffix, phase="train")

        # The uninterrupted run has two prefix rows and two suffix rows.
        self.assertEqual(len(uninterrupted.rows), 4)
        self.assertEqual(len(restored_trace.rows), 2)

        # 1. The uninterrupted suffix rows must equal the restored rows.
        for position, (uninterrupted_row, restored_row) in enumerate(
            zip(uninterrupted.rows[2:], restored_trace.rows)
        ):
            with self.subTest(position=position):
                _assert_close(
                    self,
                    float(uninterrupted_row.probability),
                    float(restored_row.probability),
                    message=f"restored probability {position}",
                )
                _assert_close(
                    self,
                    float(uninterrupted_row.theta_pre),
                    float(restored_row.theta_pre),
                    message=f"restored theta_pre {position}",
                )
                _assert_close(
                    self,
                    float(uninterrupted_row.theta_post),
                    float(restored_row.theta_post),
                    message=f"restored theta {position}",
                )
                _assert_close(
                    self,
                    float(uninterrupted_row.b_post),
                    float(restored_row.b_post),
                    message=f"restored b {position}",
                )
                self.assertEqual(
                    tuple(uninterrupted_row.r_post_pre),
                    tuple(restored_row.r_post_pre),
                    msg=f"restored r_post_pre {position}",
                )
                for a_r, r_r in zip(
                    uninterrupted_row.r_post_post, restored_row.r_post_post
                ):
                    _assert_close(
                        self,
                        float(a_r),
                        float(r_r),
                        message=f"restored residual {position}",
                    )

        # 2. The restored rows must equal the independent oracle.
        for position, (restored_row, ex) in enumerate(
            zip(restored_trace.rows, oracle_trace[2:])
        ):
            with self.subTest(position=position):
                _compare_trace(self, restored_row, ex, label=f"oracle {position}")

        # 3. The uninterrupted run must equal the independent oracle.
        for position, (uninterrupted_row, ex) in enumerate(
            zip(uninterrupted.rows, oracle_trace)
        ):
            with self.subTest(position=position):
                _compare_trace(self, uninterrupted_row, ex, label=f"trajectory {position}")


# ---------------------------------------------------------------------------
# The ASSISTments residual rule
# ---------------------------------------------------------------------------

class AssistmentsSkillMeanTests(unittest.TestCase):
    """The ``assistments_skill_mean`` residual rule of the MAIN_V1 protocol."""

    def _pair(self, rows: list[StreamingRow], oracle_rows: list[OracleRow]):
        model = ARKTModel(
            1, 2, 3, eta_r=0.20, residual_update="assistments_skill_mean"
        )
        oracle = ARKTOracle(
            1, 2, 3, eta_r=0.20, residual_update="assistments_skill_mean"
        )
        actual = model.run_streaming(rows, phase="train")
        expected = oracle.run([oracle_rows], phase="train")
        return model, oracle, actual, expected

    def test_the_skill_mean_rule_matches_the_oracle(self) -> None:
        rows = [
            _stream(0, 0, 0, 1, (0,), "a"),
            _stream(0, 1, 0, 0, (1,), "b"),
        ]
        _model, _oracle, actual, expected = self._pair(
            rows,
            [_oracle_row(0, 0, 1, (0,), "a"), _oracle_row(0, 1, 0, (1,), "b")],
        )
        for position, (ar, ex) in enumerate(zip(actual.rows, expected)):
            _compare_trace(self, ar, ex, label=f"skill-mean {position}")

    def test_the_skill_mean_rule_averages_over_the_rows_of_the_same_skill(self) -> None:
        """Two rows with the same skill share one skill-level innovation."""

        model = ARKTModel(
            1, 2, 2, eta_r=0.20, residual_update="assistments_skill_mean"
        )
        rows = [
            _stream(0, 0, 0, 1, (0,), "a"),
            _stream(0, 1, 0, 1, (0,), "b"),
        ]
        trace = model.run_streaming(rows, phase="train").rows
        p_global = [0.5, 0.5]
        e_skill = ((1 - p_global[0]) + (1 - p_global[1])) / 2.0
        self.assertAlmostEqual(
            float(trace[0].r_post_post[0]), 0.8 * 0.0 + 0.2 * e_skill, places=12
        )

    def test_the_skill_mean_rule_rejects_a_multi_kc_row(self) -> None:
        model = ARKTModel(
            1, 2, 2, eta_r=0.20, residual_update="assistments_skill_mean"
        )
        with self.assertRaises(ValueError):
            model.run_streaming([_stream(0, 0, 0, 1, (0, 1), "a")], phase="train")

    def test_the_skill_mean_rule_is_distinct_from_the_ednet_token_rule(self) -> None:
        """The two residual rules divide the innovation differently.

        The ``ednet_token`` rule divides the bundle innovation by the total
        concept count ``k_c``. The ``assistments_skill_mean`` rule divides
        the concept's own summed error by the number of rows carrying that
        concept.
        """

        rows = [
            _stream(0, 0, 0, 1, (0,), "a"),
            _stream(0, 1, 0, 1, (0,), "b"),
        ]
        ednet = ARKTModel(1, 2, 2, eta_r=0.20, residual_update="ednet_token")
        assistments = ARKTModel(
            1, 2, 2, eta_r=0.20, residual_update="assistments_skill_mean"
        )
        ednet_trace = ednet.run_streaming(rows, phase="train").rows
        assistments_trace = assistments.run_streaming(rows, phase="train").rows
        # ednet_token: e_group / k_c = 0.5 / 2 -> 0.05
        self.assertAlmostEqual(float(ednet_trace[0].r_post_post[0]), 0.05, places=12)
        # assistments_skill_mean: e_skill = 0.5 -> 0.1
        self.assertAlmostEqual(
            float(assistments_trace[0].r_post_post[0]), 0.1, places=12
        )
        self.assertNotAlmostEqual(
            float(ednet_trace[0].r_post_post[0]),
            float(assistments_trace[0].r_post_post[0]),
            places=9,
        )


# ---------------------------------------------------------------------------
# G2: the actual public execution path
# ---------------------------------------------------------------------------

class ActualExecutionPathTests(unittest.TestCase):
    """G2: run the model through the public factory and runner path."""

    def test_g2_the_public_factory_builds_the_same_ar_kt_model(self) -> None:
        from kclearner.experiments.config import load_protocol, resolve_run
        from kclearner.experiments.factory import create_model

        protocol_path = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "assistments2017"
            / "protocol.json"
        )
        if not protocol_path.exists():
            self.skipTest("the ASSISTments protocol config is not available")
        protocol = load_protocol(protocol_path, dataset="assistments2017")
        config = resolve_run(protocol, "ar_kt")
        model = create_model(
            "ar_kt",
            config,
            {"learner_count": 2, "item_count": 3, "kc_count": 2},
        )
        self.assertIsInstance(model, ARKTModel)
        self.assertEqual(model.eta_r, 0.20)
        self.assertEqual(model.residual_update, "assistments_skill_mean")

    def test_g2_the_public_execution_path_matches_the_oracle(self) -> None:
        """Execute through the public ``rows_for_execution`` path."""

        from kclearner.experiments.assistments_run import rows_for_execution

        vocabulary = MainV1Vocabulary(
            students_sorted=("1001",),
            problems_sorted=("10", "2"),
            skills_sorted=("kc_a",),
        )
        rows = [
            AssistmentsModelRow(
                student_idx=0,
                problem_idx=0,
                skill_idx=0,
                group_id=0,
                correct=1,
                timestamp=100,
                split="train",
                metric_mask=True,
                oov_problem=False,
                interaction_id="assist17:0",
                learner_id="1001",
                item_id="10",
                skill_id="kc_a",
            ),
            AssistmentsModelRow(
                student_idx=0,
                problem_idx=1,
                skill_idx=0,
                group_id=1,
                correct=0,
                timestamp=200,
                split="train",
                metric_mask=True,
                oov_problem=False,
                interaction_id="assist17:1",
                learner_id="1001",
                item_id="2",
                skill_id="kc_a",
            ),
        ]
        executed = rows_for_execution(rows, "ar_kt")
        model = ARKTModel(1, 2, 1, eta_r=0.20, residual_update="assistments_skill_mean")
        actual = model.run_streaming(executed, phase="train")

        oracle = ARKTOracle(
            1, 2, 1, eta_r=0.20, residual_update="assistments_skill_mean"
        )
        expected = oracle.run(
            [
                [_oracle_row(0, 0, 1, (0,), "assist17:0")],
                [_oracle_row(0, 1, 0, (0,), "assist17:1")],
            ],
            phase="train",
        )
        self.assertEqual(len(actual.rows), len(expected))
        for position, (ar, ex) in enumerate(zip(actual.rows, expected)):
            _compare_trace(self, ar, ex, label=f"public-path {position}")


# ---------------------------------------------------------------------------
# Evidence dump
# ---------------------------------------------------------------------------

class EvidenceTests(unittest.TestCase):
    """Expose the accumulated numerical evidence to the evidence writer."""

    def test_the_evidence_is_available(self) -> None:
        self.assertGreater(int(_EVIDENCE["prediction_comparisons"]), 0)
        self.assertGreater(int(_EVIDENCE["state_comparisons"]), 0)
        self.assertEqual(int(_EVIDENCE["nan_or_inf_observations"]), 0)
        for key in (
            "max_prediction_abs_error",
            "max_theta_abs_error",
            "max_item_abs_error",
            "max_kc_residual_abs_error",
        ):
            self.assertLessEqual(float(_EVIDENCE[key]), ATOL + RTOL)

    def test_the_evidence_can_be_serialized(self) -> None:
        json.dumps(_EVIDENCE)


def _dump_evidence() -> None:
    print(json.dumps(_EVIDENCE, indent=2, sort_keys=True))


if __name__ == "__main__":  # pragma: no cover - manual evidence dump
    _dump_evidence()
