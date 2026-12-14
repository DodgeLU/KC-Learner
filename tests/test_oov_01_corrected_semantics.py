"""Synthetic verification of the corrected problem-OOV execution semantics.

This module verifies the approved corrected OOV design
(``problem_oov_neutral_difficulty_v1``) against the **independent** scalar
mathematical oracles in :mod:`tests.irt_mathematical_oracle` and
:mod:`tests.arkt_mathematical_oracle`. It never derives an expected value
from a production call.

The conditions follow the WP3.6-R assignment:

* **E1** historical behaviour remains reproducible;
* **E2** corrected OOV is invariant to an unrelated ``b[0]``;
* **E3** a known item at dense index 0 remains valid;
* **E4** the historical / corrected difference matches the independent
  formula;
* **E5** an ordinary metric-masked known item is not treated as OOV;
* **E6** bundle semantics, including mixed bundles;
* **E7** AR-KT knowledge-component behaviour;
* **E8** no-OOV equivalence between the two modes.

No real dataset, no real checkpoint, and no private historical asset is read
here. Every input is a small hand-written synthetic interaction.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

from kclearner.models.ar_kt import ARKTModel
from kclearner.models.irt import IRTModel
from kclearner.models.streaming import StreamingRow
from kclearner.problem_oov_semantics import (
    LEGACY_PROBLEM_OOV_SEMANTICS_ID,
    NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
    PROBLEM_OOV_SEMANTICS_IDS,
    ProblemOOVSemanticsError,
    resolve_problem_oov_semantics_id,
    validate_problem_oov_semantics_id,
)


def _load_sibling(name: str):
    """Load a sibling oracle module without requiring it on ``sys.path``."""

    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_IRT_ORACLE = _load_sibling("irt_mathematical_oracle")
_ARKT_ORACLE = _load_sibling("arkt_mathematical_oracle")

IRTOracle = _IRT_ORACLE.IRTOracle
OracleRow4 = _IRT_ORACLE.OracleRow4
oracle_sigmoid = _IRT_ORACLE.sigmoid
NEUTRAL_OOV_DIFFICULTY = _IRT_ORACLE.NEUTRAL_OOV_DIFFICULTY

ARKTOracle = _ARKT_ORACLE.ARKTOracle
ArktBundle = _ARKT_ORACLE.OracleBundle
ArktRow = _ARKT_ORACLE.OracleRow
EDNET_TOKEN = _ARKT_ORACLE.EDNET_TOKEN
ASSISTMENTS_SKILL_MEAN = _ARKT_ORACLE.ASSISTMENTS_SKILL_MEAN


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _irt_model(n_students: int, n_problems: int, **kwargs) -> IRTModel:
    return IRTModel(
        n_students=n_students,
        n_problems=n_problems,
        n_skills=kwargs.pop("n_skills", 2),
        theta_lr=kwargs.pop("theta_lr", 0.05),
        b_lr=kwargs.pop("b_lr", 0.02),
        theta_l2=kwargs.pop("theta_l2", 1e-4),
        b_l2=kwargs.pop("b_l2", 1e-4),
        learn_b=kwargs.pop("learn_b", True),
        freeze_global_in_eval=kwargs.pop("freeze_global_in_eval", True),
        problem_oov_semantics_id=kwargs.pop("problem_oov_semantics_id", None),
    )


def _arkt_model(n_students: int, n_problems: int, n_skills: int, **kwargs) -> ARKTModel:
    return ARKTModel(
        n_students=n_students,
        n_problems=n_problems,
        n_skills=n_skills,
        eta_r=kwargs.pop("eta_r", 0.20),
        theta_lr=kwargs.pop("theta_lr", 0.05),
        b_lr=kwargs.pop("b_lr", 0.02),
        theta_l2=kwargs.pop("theta_l2", 1e-4),
        b_l2=kwargs.pop("b_l2", 1e-4),
        learn_b=kwargs.pop("learn_b", True),
        freeze_global_in_eval=kwargs.pop("freeze_global_in_eval", True),
        residual_update=kwargs.pop("residual_update", EDNET_TOKEN),
        problem_oov_semantics_id=kwargs.pop("problem_oov_semantics_id", None),
    )


def _irt_oracle(n_students: int, n_problems: int, **kwargs) -> IRTOracle:
    return IRTOracle(
        n_learners=n_students,
        n_items=n_problems,
        theta_lr=kwargs.pop("theta_lr", 0.05),
        b_lr=kwargs.pop("b_lr", 0.02),
        theta_l2=kwargs.pop("theta_l2", 1e-4),
        b_l2=kwargs.pop("b_l2", 1e-4),
        learn_b=kwargs.pop("learn_b", True),
        freeze_global_in_eval=kwargs.pop("freeze_global_in_eval", True),
    )


def _arkt_oracle(n_students: int, n_problems: int, n_kcs: int, **kwargs) -> ARKTOracle:
    return ARKTOracle(
        n_learners=n_students,
        n_items=n_problems,
        n_kcs=n_kcs,
        eta_r=kwargs.pop("eta_r", 0.20),
        theta_lr=kwargs.pop("theta_lr", 0.05),
        b_lr=kwargs.pop("b_lr", 0.02),
        theta_l2=kwargs.pop("theta_l2", 1e-4),
        b_l2=kwargs.pop("b_l2", 1e-4),
        learn_b=kwargs.pop("learn_b", True),
        freeze_global_in_eval=kwargs.pop("freeze_global_in_eval", True),
        residual_update=kwargs.pop("residual_update", EDNET_TOKEN),
    )


def _row(
    learner: int,
    item: int,
    y: int,
    *,
    group: int = 0,
    is_problem_oov: bool = False,
    tag_idxs: tuple[int, ...] = (),
) -> StreamingRow:
    return StreamingRow(
        student_idx=learner,
        problem_idx=item,
        group_id=group,
        correct=y,
        tag_idxs=tag_idxs,
        is_problem_oov=is_problem_oov,
    )


def _assert_close(test: unittest.TestCase, actual: float, expected: float, delta: float = 1e-12) -> None:
    test.assertAlmostEqual(actual, expected, delta=delta)


# --------------------------------------------------------------------------
# Semantics identifier contract
# --------------------------------------------------------------------------

class TestSemanticsIdentifiers(unittest.TestCase):
    def test_identifier_values(self) -> None:
        self.assertEqual(
            LEGACY_PROBLEM_OOV_SEMANTICS_ID,
            "legacy_problem_oov_sentinel_aliasing_v1",
        )
        self.assertEqual(
            NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
            "problem_oov_neutral_difficulty_v1",
        )
        self.assertEqual(
            set(PROBLEM_OOV_SEMANTICS_IDS),
            {LEGACY_PROBLEM_OOV_SEMANTICS_ID, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID},
        )

    def test_unknown_identifier_rejected(self) -> None:
        with self.assertRaises(ProblemOOVSemanticsError) as ctx:
            validate_problem_oov_semantics_id("problem_oov_magic_v9")
        self.assertIn("problem_oov_magic_v9", str(ctx.exception))

    def test_resolve_none_is_legacy_default(self) -> None:
        self.assertEqual(
            resolve_problem_oov_semantics_id(None),
            LEGACY_PROBLEM_OOV_SEMANTICS_ID,
        )

    def test_default_is_legacy_not_neutral(self) -> None:
        """A corrected identifier must never silently fall back to legacy."""

        self.assertNotEqual(
            LEGACY_PROBLEM_OOV_SEMANTICS_ID, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        self.assertEqual(
            _irt_model(1, 1).problem_oov_semantics_id,
            LEGACY_PROBLEM_OOV_SEMANTICS_ID,
        )
        self.assertEqual(
            _arkt_model(1, 1, 1).problem_oov_semantics_id,
            LEGACY_PROBLEM_OOV_SEMANTICS_ID,
        )
        self.assertEqual(
            _irt_model(
                1, 1, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
            ).problem_oov_semantics_id,
            NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
        )
        self.assertEqual(
            _arkt_model(
                1, 1, 1, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
            ).problem_oov_semantics_id,
            NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
        )

    def test_unknown_identifier_rejected_by_model(self) -> None:
        with self.assertRaises(ProblemOOVSemanticsError):
            _irt_model(1, 1, problem_oov_semantics_id="problem_oov_magic_v9")
        with self.assertRaises(ProblemOOVSemanticsError):
            _arkt_model(1, 1, 1, problem_oov_semantics_id="problem_oov_magic_v9")


# --------------------------------------------------------------------------
# E1 -- Historical behaviour remains reproducible
# --------------------------------------------------------------------------

class TestE1HistoricalReproducible(unittest.TestCase):
    def test_historical_oracle_reads_real_b0(self) -> None:
        oracle = _irt_oracle(1, 2)
        oracle.b[0] = 0.5
        steps = oracle.run([[(0, 0, 1)]], phase="train")
        _assert_close(self, steps[0].p, oracle_sigmoid(0.0 - 0.5))
        _assert_close(self, steps[0].p, 0.3775406687981454)

    def test_historical_production_reads_real_b0(self) -> None:
        model = _irt_model(1, 2)
        model.b[0] = 0.5
        result = model.run_streaming([_row(0, 0, 1)], phase="eval")
        _assert_close(self, result.rows[0].p_global, 0.3775406687981454)

    def test_historical_mode_is_default(self) -> None:
        self.assertEqual(
            _irt_model(1, 2).problem_oov_semantics_id,
            LEGACY_PROBLEM_OOV_SEMANTICS_ID,
        )
        self.assertEqual(
            _arkt_model(1, 2, 1).problem_oov_semantics_id,
            LEGACY_PROBLEM_OOV_SEMANTICS_ID,
        )

    def test_historical_arkt_reads_real_b0(self) -> None:
        model = _arkt_model(1, 2, 1)
        model.b[0] = 0.5
        result = model.run_streaming([_row(0, 0, 1, tag_idxs=(0,))], phase="eval")
        _assert_close(self, result.rows[0].p_global, oracle_sigmoid(0.0 - 0.5))
        _assert_close(self, result.rows[0].p_art, oracle_sigmoid(0.0 - 0.5))


# --------------------------------------------------------------------------
# E2 -- Corrected OOV is invariant to an unrelated b[0]
# --------------------------------------------------------------------------

class TestE2InvariantToB0(unittest.TestCase):
    B0_VALUES = (0.0, 0.5, -0.7, 2.5)

    def test_irt_oov_prediction_invariant(self) -> None:
        for b0 in self.B0_VALUES:
            with self.subTest(b0=b0):
                model = _irt_model(
                    1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
                )
                model.b[0] = b0
                result = model.run_streaming(
                    [_row(0, 0, 1, is_problem_oov=True)], phase="eval"
                )
                _assert_close(self, result.rows[0].p_global, 0.5)
                _assert_close(self, result.rows[0].probability, 0.5)

    def test_irt_oov_prediction_invariant_oracle(self) -> None:
        for b0 in self.B0_VALUES:
            with self.subTest(b0=b0):
                oracle = _irt_oracle(1, 3)
                oracle.b[0] = b0
                steps = oracle.run_corrected_oov(
                    [[OracleRow4(learner=0, item=0, y=1, is_problem_oov=True)]],
                    phase="eval",
                )
                _assert_close(self, steps[0].p, 0.5)
                _assert_close(self, steps[0].effective_difficulty, 0.0)

    def test_arkt_oov_prediction_invariant(self) -> None:
        for b0 in self.B0_VALUES:
            with self.subTest(b0=b0):
                model = _arkt_model(
                    1, 3, 2, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
                )
                model.b[0] = b0
                result = model.run_streaming(
                    [_row(0, 0, 1, tag_idxs=(0,), is_problem_oov=True)], phase="eval"
                )
                _assert_close(self, result.rows[0].p_global, 0.5)
                _assert_close(self, result.rows[0].p_art, 0.5)

    def test_arkt_oov_prediction_invariant_oracle(self) -> None:
        for b0 in self.B0_VALUES:
            with self.subTest(b0=b0):
                oracle = _arkt_oracle(1, 3, 2)
                oracle.b[0] = b0
                traces = oracle.run_corrected_oov(
                    [
                        ArktBundle(
                            learner=0,
                            group_id=0,
                            rows=(ArktRow(0, 0, 1, (0,), is_problem_oov=True),),
                        )
                    ],
                    phase="eval",
                )
                _assert_close(self, traces[0].p_global, 0.5)
                _assert_close(self, traces[0].p_art, 0.5)
                _assert_close(self, traces[0].effective_difficulty, 0.0)

    def test_full_state_invariant_across_b0(self) -> None:
        """Post-OOV theta, residual state and downstream prediction are equal."""

        def run(b0: float) -> dict:
            model = _arkt_model(
                1, 4, 2, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
            )
            model.b[0] = b0
            model.b[1] = 0.25
            rows = [
                _row(0, 0, 1, group=0, tag_idxs=(0,), is_problem_oov=True),
                _row(0, 1, 1, group=1, tag_idxs=(1,)),
            ]
            result = model.run_streaming(rows, phase="eval")
            return {
                "oov_p": result.rows[0].p_global,
                "oov_p_art": result.rows[0].p_art,
                "theta_post": float(result.rows[0].theta_post),
                "r_post": model.r_post.copy(),
                "downstream_p": result.rows[1].p_global,
                "downstream_p_art": result.rows[1].p_art,
                "b": model.b.copy(),
            }

        a = run(0.0)
        for other in (0.5, -0.7, 2.5):
            with self.subTest(b0=other):
                b = run(other)
                for key in (
                    "oov_p",
                    "oov_p_art",
                    "theta_post",
                    "downstream_p",
                    "downstream_p_art",
                ):
                    _assert_close(self, a[key], b[key])
                # The residual state must be identical.
                np.testing.assert_allclose(a["r_post"], b["r_post"], rtol=0, atol=1e-15)
                # The item difficulties of the *known* items must be identical.
                # ``b[0]`` legitimately differs, because it was seeded
                # differently; what matters is that the corrected OOV row did
                # not write into it, so it still holds its seeded value.
                np.testing.assert_allclose(a["b"][1:], b["b"][1:], rtol=0, atol=1e-15)
                _assert_close(self, float(b["b"][0]), other)
                _assert_close(self, float(a["b"][0]), 0.0)

    def test_irt_state_invariant_across_b0(self) -> None:
        def run(b0: float) -> dict:
            model = _irt_model(
                1, 4, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
            )
            model.b[0] = b0
            model.b[1] = 0.25
            rows = [
                _row(0, 0, 1, group=0, is_problem_oov=True),
                _row(0, 1, 1, group=1),
            ]
            result = model.run_streaming(rows, phase="eval")
            return {
                "oov_p": result.rows[0].p_global,
                "theta_post": float(result.rows[0].theta_post),
                "downstream_p": result.rows[1].p_global,
                "b": model.b.copy(),
            }

        a = run(0.0)
        for other in (0.5, -0.7, 2.5):
            with self.subTest(b0=other):
                b = run(other)
                for key in ("oov_p", "theta_post", "downstream_p"):
                    _assert_close(self, a[key], b[key])
                # ``b[0]`` was seeded differently, so it differs; the known
                # item difficulties must be identical.
                np.testing.assert_allclose(a["b"][1:], b["b"][1:], rtol=0, atol=1e-15)
                _assert_close(self, float(b["b"][0]), other)
                _assert_close(self, float(a["b"][0]), 0.0)


# --------------------------------------------------------------------------
# E3 -- Known item at dense index 0 remains valid
# --------------------------------------------------------------------------

class TestE3KnownIndexZero(unittest.TestCase):
    def test_known_item_zero_reads_its_own_b0(self) -> None:
        model = _irt_model(
            1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        result = model.run_streaming([_row(0, 0, 1)], phase="eval")
        _assert_close(self, result.rows[0].p_global, oracle_sigmoid(0.0 - 0.5))

    def test_known_item_zero_arkt_reads_its_own_b0(self) -> None:
        model = _arkt_model(
            1, 3, 2, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        result = model.run_streaming([_row(0, 0, 1, tag_idxs=(0,))], phase="eval")
        _assert_close(self, result.rows[0].p_global, oracle_sigmoid(0.0 - 0.5))

    def test_known_item_zero_changes_with_b0(self) -> None:
        """The known item must still react to its own difficulty."""

        preds = []
        for b0 in (0.0, 0.5, -0.5):
            model = _irt_model(
                1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
            )
            model.b[0] = b0
            result = model.run_streaming([_row(0, 0, 1)], phase="eval")
            preds.append(result.rows[0].p_global)
        # A harder item (larger b) must yield a lower probability.
        self.assertGreater(preds[2], preds[0])
        self.assertGreater(preds[0], preds[1])
        _assert_close(self, preds[0], 0.5)
        _assert_close(self, preds[1], oracle_sigmoid(-0.5))
        _assert_close(self, preds[2], oracle_sigmoid(0.5))

    def test_known_item_zero_receives_its_own_update(self) -> None:
        model = _irt_model(
            1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        model.run_streaming([_row(0, 0, 1)], phase="train")
        expected = 0.5 + 0.02 * ((oracle_sigmoid(-0.5) - 1.0) - 1e-4 * 0.5)
        _assert_close(self, float(model.b[0]), expected)
        _assert_close(self, float(model.b[1]), 0.0)


# --------------------------------------------------------------------------
# E4 -- Historical versus corrected difference
# --------------------------------------------------------------------------

class TestE4HistoricalVersusCorrected(unittest.TestCase):
    def _legacy_irt(self, b0: float) -> float:
        model = _irt_model(1, 3)
        model.b[0] = b0
        result = model.run_streaming([_row(0, 0, 1, is_problem_oov=True)], phase="eval")
        return result.rows[0].p_global

    def _corrected_irt(self, b0: float) -> float:
        model = _irt_model(
            1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = b0
        result = model.run_streaming([_row(0, 0, 1, is_problem_oov=True)], phase="eval")
        return result.rows[0].p_global

    def test_probability_difference_matches_formula(self) -> None:
        b0 = 0.5
        legacy = self._legacy_irt(b0)
        corrected = self._corrected_irt(b0)
        _assert_close(self, legacy, oracle_sigmoid(-b0))
        _assert_close(self, corrected, oracle_sigmoid(0.0))
        self.assertGreater(abs(legacy - corrected), 1e-9)

    def test_theta_difference_matches_formula(self) -> None:
        def theta(b0: float, semantics) -> float:
            model = _irt_model(1, 3, problem_oov_semantics_id=semantics)
            model.b[0] = b0
            result = model.run_streaming(
                [_row(0, 0, 1, is_problem_oov=True)], phase="eval"
            )
            return float(result.rows[0].theta_post)

        legacy = theta(0.5, None)
        corrected = theta(0.5, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        expected_legacy = 0.0 + 0.05 * ((1.0 - oracle_sigmoid(-0.5)) - 1e-4 * 0.0)
        expected_corrected = 0.0 + 0.05 * ((1.0 - 0.5) - 1e-4 * 0.0)
        _assert_close(self, legacy, expected_legacy)
        _assert_close(self, corrected, expected_corrected)
        self.assertGreater(abs(legacy - corrected), 1e-9)

    def test_residual_difference_matches_formula(self) -> None:
        def residual(b0: float, semantics) -> np.ndarray:
            model = _arkt_model(1, 3, 2, problem_oov_semantics_id=semantics)
            model.b[0] = b0
            model.run_streaming(
                [_row(0, 0, 1, tag_idxs=(0,), is_problem_oov=True)], phase="eval"
            )
            return model.r_post.copy()

        legacy = residual(0.5, None)
        corrected = residual(0.5, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        expected_legacy = 0.20 * ((1.0 - oracle_sigmoid(-0.5)) / 1.0)
        expected_corrected = 0.20 * ((1.0 - 0.5) / 1.0)
        _assert_close(self, float(legacy[0, 0]), expected_legacy)
        _assert_close(self, float(corrected[0, 0]), expected_corrected)
        self.assertGreater(abs(float(legacy[0, 0]) - float(corrected[0, 0])), 1e-9)

    def test_downstream_difference_matches_formula(self) -> None:
        def downstream(b0: float, semantics) -> float:
            model = _irt_model(1, 3, problem_oov_semantics_id=semantics)
            model.b[0] = b0
            model.b[1] = 0.25
            rows = [
                _row(0, 0, 1, group=0, is_problem_oov=True),
                _row(0, 1, 1, group=1),
            ]
            result = model.run_streaming(rows, phase="eval")
            return result.rows[1].p_global

        legacy = downstream(0.5, None)
        corrected = downstream(0.5, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        self.assertGreater(abs(legacy - corrected), 1e-9)
        theta_c = 0.05 * (1.0 - 0.5)
        _assert_close(self, corrected, oracle_sigmoid(theta_c - 0.25))

    def test_zero_b0_makes_the_two_modes_agree(self) -> None:
        """With b[0] == 0 the historical alias and the neutral value coincide."""

        _assert_close(self, self._legacy_irt(0.0), self._corrected_irt(0.0))

    def test_zero_b0_makes_the_two_modes_agree_state(self) -> None:
        def run(semantics) -> tuple:
            model = _arkt_model(1, 3, 2, problem_oov_semantics_id=semantics)
            model.b[0] = 0.0
            model.b[1] = 0.25
            rows = [
                _row(0, 0, 1, group=0, tag_idxs=(0,)),
                _row(0, 1, 1, group=1, tag_idxs=(1,)),
            ]
            result = model.run_streaming(rows, phase="eval")
            return (
                float(result.rows[0].theta_post),
                float(result.rows[1].p_global),
                model.r_post.copy(),
            )

        legacy = run(None)
        corrected = run(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        _assert_close(self, legacy[0], corrected[0])
        _assert_close(self, legacy[1], corrected[1])
        np.testing.assert_allclose(legacy[2], corrected[2], rtol=0, atol=1e-15)

    def test_zero_b0_with_train_phase_item_update_differs_by_design(self) -> None:
        """In a train phase the two modes differ in the item write.

        The historical mode writes the problem-OOV row's gradient into the
        real item at dense index 0. The corrected mode never writes a real
        item difficulty for a problem-OOV row. With ``b[0] == 0`` the two
        modes therefore agree on every *prediction* but not on ``b[0]``.
        """

        def b_after(semantics) -> np.ndarray:
            model = _irt_model(1, 3, problem_oov_semantics_id=semantics)
            model.b[0] = 0.0
            model.b[1] = 0.25
            rows = [
                _row(0, 0, 1, group=0, is_problem_oov=True),
                _row(0, 1, 1, group=1),
            ]
            model.run_streaming(rows, phase="train")
            return model.b.copy()

        legacy = b_after(None)
        corrected = b_after(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        # b[1] is identical: it is a known item in both modes.
        _assert_close(self, float(legacy[1]), float(corrected[1]))
        # b[0] differs: the legacy mode writes into it, the corrected mode
        # does not.
        self.assertGreater(abs(float(legacy[0]) - float(corrected[0])), 1e-9)
        _assert_close(self, float(corrected[0]), 0.0)


# --------------------------------------------------------------------------
# E5 -- Ordinary metric-masked known item
# --------------------------------------------------------------------------

class TestE5OrdinaryMetricMask(unittest.TestCase):
    def test_metric_masked_known_item_uses_its_own_difficulty(self) -> None:
        """A known item excluded from metrics is not an OOV row.

        The metric mask lives outside the streaming contract, so the model
        sees an ordinary known row. It must keep its own difficulty, its own
        state evolution and, in a train phase, its own item update.
        """

        model = _irt_model(
            1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        model.b[1] = -0.25
        rows = [
            _row(0, 0, 1, group=0),
            _row(0, 1, 0, group=1),
        ]
        result = model.run_streaming(rows, phase="train")
        _assert_close(self, result.rows[0].p_global, oracle_sigmoid(-0.5))
        expected_b0 = 0.5 + 0.02 * ((oracle_sigmoid(-0.5) - 1.0) - 1e-4 * 0.5)
        _assert_close(self, float(model.b[0]), expected_b0)
        # The second bundle predicts from the theta committed by the first
        # bundle, so its item update uses that updated ability.
        theta_1 = result.rows[0].theta_post
        expected_b1 = -0.25 + 0.02 * (
            (oracle_sigmoid(theta_1 - (-0.25)) - 0.0) - 1e-4 * -0.25
        )
        _assert_close(self, float(model.b[1]), expected_b1)

    def test_metric_masked_known_item_is_not_oov(self) -> None:
        """The corrected mode must not infer OOV from anything but the marker."""

        model = _irt_model(
            1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        result = model.run_streaming([_row(0, 0, 1)], phase="eval")
        _assert_close(self, result.rows[0].p_global, oracle_sigmoid(-0.5))
        self.assertGreater(abs(result.rows[0].p_global - 0.5), 1e-9)


# --------------------------------------------------------------------------
# E6 -- Bundle semantics
# --------------------------------------------------------------------------

class TestE6BundleSemantics(unittest.TestCase):
    def test_mixed_bundle_known_item_update_preserved(self) -> None:
        """A known item at index 0 keeps its update next to an OOV at index 0."""

        model = _irt_model(
            1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        model.b[1] = 0.25
        rows = [
            _row(0, 0, 1, group=0),
            _row(0, 0, 1, group=0, is_problem_oov=True),
        ]
        result = model.run_streaming(rows, phase="train")
        _assert_close(self, result.rows[0].p_global, oracle_sigmoid(-0.5))
        _assert_close(self, result.rows[1].p_global, 0.5)
        expected_b0 = 0.5 + 0.02 * ((oracle_sigmoid(-0.5) - 1.0) - 1e-4 * 0.5)
        _assert_close(self, float(model.b[0]), expected_b0)

    def test_mixed_bundle_oov_does_not_write_item_difficulty(self) -> None:
        """Only the OOV row in a bundle: no real item difficulty changes."""

        model = _irt_model(
            1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        model.b[1] = 0.25
        model.run_streaming([_row(0, 0, 1, is_problem_oov=True)], phase="train")
        _assert_close(self, float(model.b[0]), 0.5)
        _assert_close(self, float(model.b[1]), 0.25)

    def test_oov_and_known_item_across_bundles(self) -> None:
        model = _irt_model(
            1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        model.b[1] = 0.25
        rows = [
            _row(0, 0, 1, group=0, is_problem_oov=True),
            _row(0, 1, 1, group=1),
        ]
        result = model.run_streaming(rows, phase="train")
        _assert_close(self, result.rows[0].p_global, 0.5)
        _assert_close(self, float(model.b[0]), 0.5)
        _assert_close(
            self,
            result.rows[1].p_global,
            oracle_sigmoid(result.rows[1].theta_pre - 0.25),
        )

    def test_multiple_oov_rows_in_one_bundle(self) -> None:
        model = _irt_model(
            1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        rows = [
            _row(0, 0, 1, group=0, is_problem_oov=True),
            _row(0, 0, 0, group=0, is_problem_oov=True),
            _row(0, 0, 1, group=0, is_problem_oov=True),
        ]
        result = model.run_streaming(rows, phase="train")
        for trace in result.rows:
            _assert_close(self, trace.p_global, 0.5)
        _assert_close(self, float(model.b[0]), 0.5)

    def test_correct_and_incorrect_oov_responses(self) -> None:
        def theta(y: int) -> float:
            model = _irt_model(
                1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
            )
            model.b[0] = 0.5
            result = model.run_streaming(
                [_row(0, 0, y, is_problem_oov=True)], phase="eval"
            )
            return float(result.rows[0].theta_post)

        correct = theta(1)
        incorrect = theta(0)
        _assert_close(self, correct, 0.05 * (1.0 - 0.5))
        _assert_close(self, incorrect, 0.05 * (0.0 - 0.5))
        self.assertGreater(abs(correct - incorrect), 1e-9)

    def test_shared_pre_bundle_prediction_state(self) -> None:
        """All rows of one bundle predict from the pre-bundle state."""

        model = _irt_model(
            1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        model.b[1] = 0.25
        rows = [
            _row(0, 1, 1, group=0),
            _row(0, 0, 1, group=0, is_problem_oov=True),
        ]
        result = model.run_streaming(rows, phase="eval")
        _assert_close(self, float(result.rows[0].theta_pre), 0.0)
        _assert_close(self, float(result.rows[1].theta_pre), 0.0)
        self.assertEqual(result.rows[0].theta_post, result.rows[1].theta_post)

    def test_post_bundle_theta_update_uses_bundle_mean(self) -> None:
        model = _irt_model(
            1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        model.b[1] = 0.25
        rows = [
            _row(0, 1, 1, group=0),
            _row(0, 0, 0, group=0, is_problem_oov=True),
        ]
        result = model.run_streaming(rows, phase="eval")
        p0 = oracle_sigmoid(0.0 - 0.25)
        p1 = 0.5
        expected = 0.05 * (((1.0 - p0) + (0.0 - p1)) / 2.0)
        _assert_close(self, float(result.rows[0].theta_post), expected)

    def test_mixed_bundle_matches_oracle(self) -> None:
        model = _irt_model(
            1, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        model.b[1] = 0.25
        rows = [
            _row(0, 0, 1, group=0),
            _row(0, 0, 0, group=0, is_problem_oov=True),
            _row(0, 1, 1, group=0),
        ]
        result = model.run_streaming(rows, phase="train")

        oracle = _irt_oracle(1, 3)
        oracle.b[0] = 0.5
        oracle.b[1] = 0.25
        steps = oracle.run_corrected_oov(
            [
                [
                    OracleRow4(learner=0, item=0, y=1, is_problem_oov=False),
                    OracleRow4(learner=0, item=0, y=0, is_problem_oov=True),
                    OracleRow4(learner=0, item=1, y=1, is_problem_oov=False),
                ]
            ],
            phase="train",
        )
        for prod, ref in zip(result.rows, steps):
            _assert_close(self, prod.p_global, ref.p)
            _assert_close(self, float(prod.theta_post), ref.theta_post)
        np.testing.assert_allclose(model.b, oracle.b, rtol=0, atol=1e-15)


# --------------------------------------------------------------------------
# E7 -- AR-KT knowledge-component behaviour
# --------------------------------------------------------------------------

class TestE7ArktKcBehaviour(unittest.TestCase):
    def test_single_kc(self) -> None:
        model = _arkt_model(
            1, 3, 2, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        result = model.run_streaming(
            [_row(0, 0, 1, tag_idxs=(0,), is_problem_oov=True)], phase="eval"
        )
        self.assertEqual(result.rows[0].k_c, ((0, 1),))
        _assert_close(self, result.rows[0].r_bar, 0.0)
        _assert_close(self, float(model.r_post[0, 0]), 0.20 * 0.5)
        _assert_close(self, float(model.r_post[0, 1]), 0.0)

    def test_multi_kc(self) -> None:
        model = _arkt_model(
            1, 3, 2, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        result = model.run_streaming(
            [_row(0, 0, 1, tag_idxs=(0, 1), is_problem_oov=True)], phase="eval"
        )
        self.assertEqual(result.rows[0].k_c, ((0, 1), (1, 1)))
        _assert_close(self, result.rows[0].r_bar, 0.0)

    def test_duplicate_kc_multiplicity(self) -> None:
        model = _arkt_model(
            1, 3, 2, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        result = model.run_streaming(
            [_row(0, 0, 1, tag_idxs=(0, 0), is_problem_oov=True)], phase="eval"
        )
        self.assertEqual(result.rows[0].k_c, ((0, 2),))
        _assert_close(self, float(model.r_post[0, 0]), 0.20 * (0.5 / 2.0))

    def test_missing_kc(self) -> None:
        model = _arkt_model(
            1, 3, 2, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.5
        result = model.run_streaming(
            [_row(0, 0, 1, tag_idxs=(), is_problem_oov=True)], phase="eval"
        )
        self.assertEqual(result.rows[0].kc_ids, ())
        _assert_close(self, result.rows[0].r_bar, 0.0)
        self.assertEqual(result.rows[0].k_c, ())
        _assert_close(self, float(np.abs(model.r_post).max()), 0.0)

    def test_ednet_token_mode_matches_oracle(self) -> None:
        model = _arkt_model(
            1, 3, 2,
            residual_update=EDNET_TOKEN,
            problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
        )
        model.b[0] = 0.5
        rows = [_row(0, 0, 1, tag_idxs=(0, 1), is_problem_oov=True)]
        result = model.run_streaming(rows, phase="eval")

        oracle = _arkt_oracle(1, 3, 2, residual_update=EDNET_TOKEN)
        oracle.b[0] = 0.5
        traces = oracle.run_corrected_oov(
            [
                ArktBundle(
                    learner=0,
                    group_id=0,
                    rows=(ArktRow(0, 0, 1, (0, 1), is_problem_oov=True),),
                )
            ],
            phase="eval",
        )
        _assert_close(self, result.rows[0].p_global, traces[0].p_global)
        _assert_close(self, result.rows[0].p_art, traces[0].p_art)
        _assert_close(self, result.rows[0].r_bar, traces[0].r_bar)
        _assert_close(self, result.rows[0].e_group, traces[0].e_group)
        _assert_close(self, float(model.r_post[0, 0]), traces[0].r_post_post[0])
        _assert_close(self, float(model.r_post[0, 1]), traces[0].r_post_post[1])

    def test_assistments_skill_mean_mode_matches_oracle(self) -> None:
        model = _arkt_model(
            1, 3, 2,
            residual_update=ASSISTMENTS_SKILL_MEAN,
            problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
        )
        model.b[0] = 0.5
        rows = [_row(0, 0, 1, tag_idxs=(0,), is_problem_oov=True)]
        result = model.run_streaming(rows, phase="eval")

        oracle = _arkt_oracle(1, 3, 2, residual_update=ASSISTMENTS_SKILL_MEAN)
        oracle.b[0] = 0.5
        traces = oracle.run_corrected_oov(
            [
                ArktBundle(
                    learner=0,
                    group_id=0,
                    rows=(ArktRow(0, 0, 1, (0,), is_problem_oov=True),),
                )
            ],
            phase="eval",
        )
        _assert_close(self, result.rows[0].p_global, traces[0].p_global)
        _assert_close(self, result.rows[0].p_art, traces[0].p_art)
        _assert_close(self, float(model.r_post[0, 0]), traces[0].r_post_post[0])

    def test_both_residual_modes_use_the_same_corrected_e_group(self) -> None:
        """The KC innovation rule is not changed by the OOV correction."""

        for mode in (EDNET_TOKEN, ASSISTMENTS_SKILL_MEAN):
            with self.subTest(mode=mode):
                model = _arkt_model(
                    1, 3, 2,
                    residual_update=mode,
                    problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
                )
                model.b[0] = 0.5
                model.run_streaming(
                    [_row(0, 0, 1, tag_idxs=(0,), is_problem_oov=True)], phase="eval"
                )
                # e_group = 1 - p_g = 1 - 0.5 = 0.5 in both modes.
                _assert_close(self, float(model.r_post[0, 0]), 0.20 * 0.5)

    def test_corrected_oov_only_changes_difficulty_selection(self) -> None:
        """With b[0] == 0 the corrected OOV row matches the legacy row."""

        model = _arkt_model(
            1, 3, 2, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        model.b[0] = 0.0
        rows = [_row(0, 0, 1, tag_idxs=(0,), is_problem_oov=True)]
        result = model.run_streaming(rows, phase="eval")

        legacy = _arkt_model(1, 3, 2)
        legacy.b[0] = 0.0
        legacy_result = legacy.run_streaming(
            [_row(0, 0, 1, tag_idxs=(0,))], phase="eval"
        )
        self.assertEqual(result.rows[0].r_post_post, legacy_result.rows[0].r_post_post)
        _assert_close(self, result.rows[0].p_art, legacy_result.rows[0].p_art)


# --------------------------------------------------------------------------
# E8 -- No-OOV equivalence
# --------------------------------------------------------------------------

class TestE8NoOovEquivalence(unittest.TestCase):
    def test_irt_no_oov_equivalence(self) -> None:
        rows = [
            _row(0, 0, 1, group=0),
            _row(0, 1, 0, group=0),
            _row(0, 2, 1, group=1),
            _row(1, 0, 0, group=2),
        ]
        legacy = _irt_model(2, 3)
        legacy.b[0] = 0.5
        legacy.b[1] = -0.25
        legacy_result = legacy.run_streaming(rows, phase="train")

        corrected = _irt_model(
            2, 3, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        corrected.b[0] = 0.5
        corrected.b[1] = -0.25
        corrected_result = corrected.run_streaming(rows, phase="train")

        for a, b in zip(legacy_result.rows, corrected_result.rows):
            self.assertEqual(a.p_global, b.p_global)
            self.assertEqual(a.theta_pre, b.theta_pre)
            self.assertEqual(a.theta_post, b.theta_post)
        np.testing.assert_array_equal(legacy.b, corrected.b)
        np.testing.assert_array_equal(legacy.theta, corrected.theta)

    def test_arkt_no_oov_equivalence(self) -> None:
        rows = [
            _row(0, 0, 1, group=0, tag_idxs=(0, 1)),
            _row(0, 1, 0, group=0, tag_idxs=(0,)),
            _row(0, 2, 1, group=1, tag_idxs=(1,)),
        ]
        legacy = _arkt_model(1, 3, 2)
        legacy.b[0] = 0.5
        legacy.b[1] = -0.25
        legacy_result = legacy.run_streaming(rows, phase="train")

        corrected = _arkt_model(
            1, 3, 2, problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        corrected.b[0] = 0.5
        corrected.b[1] = -0.25
        corrected_result = corrected.run_streaming(rows, phase="train")

        for a, b in zip(legacy_result.rows, corrected_result.rows):
            self.assertEqual(a.p_global, b.p_global)
            self.assertEqual(a.p_art, b.p_art)
            self.assertEqual(a.r_bar, b.r_bar)
            self.assertEqual(a.e_group, b.e_group)
            self.assertEqual(a.r_post_post, b.r_post_post)
        np.testing.assert_array_equal(legacy.b, corrected.b)
        np.testing.assert_array_equal(legacy.r_post, corrected.r_post)

    def test_no_oov_equivalence_for_both_residual_modes(self) -> None:
        for mode in (EDNET_TOKEN, ASSISTMENTS_SKILL_MEAN):
            with self.subTest(mode=mode):
                rows = [
                    _row(0, 0, 1, group=0, tag_idxs=(0,)),
                    _row(0, 1, 0, group=1, tag_idxs=(0,)),
                ]
                legacy = _arkt_model(1, 3, 2, residual_update=mode)
                legacy.b[0] = 0.5
                legacy.run_streaming(rows, phase="train")

                corrected = _arkt_model(
                    1, 3, 2,
                    residual_update=mode,
                    problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
                )
                corrected.b[0] = 0.5
                corrected.run_streaming(rows, phase="train")

                np.testing.assert_array_equal(legacy.b, corrected.b)
                np.testing.assert_array_equal(legacy.r_post, corrected.r_post)
                np.testing.assert_array_equal(legacy.theta, corrected.theta)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
