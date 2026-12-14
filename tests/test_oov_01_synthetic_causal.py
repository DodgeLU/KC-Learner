"""OOV-01: problem-OOV sentinel and known-item difficulty aliasing.

This module formally registers issue ``OOV-01`` and verifies it with a
minimal, deterministic, ASSISTments-compatible synthetic execution case.

The issue is a **read** aliasing:

* the ASSISTments MAIN_V1 problem-OOV sentinel is the dense item index ``0``;
* the MAIN_V1 item vocabulary is a lexicographic **string** order, so the
  first real item also occupies the dense index ``0``;
* an OOV row therefore *reads* the difficulty of the real item at index
  ``0``;
* in the evaluation phase the item difficulty is frozen, so the OOV row
  never *writes* it, but the aliased read still shifts the OOV prediction,
  which shifts the innovation ``y - p``, which shifts the learner ability
  update and the knowledge-component residual update, which shifts every
  later metric-eligible prediction of the same learner.

Freezing the item difficulty prevents the write. It does not prevent the
read from changing the learner state.

The synthetic case is built from the public execution path only. No real
dataset, no real checkpoint, and no private historical asset is read.
"""

from __future__ import annotations

import unittest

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

#: The dense item index of the MAIN_V1 problem-OOV sentinel.
OOV_SENTINEL_INDEX = 0

#: The MAIN_V1 item vocabulary uses a lexicographic string order, so the
#: item "10" precedes the item "2" and occupies the dense index 0.
MAIN_V1_FIRST_KNOWN_ITEM_ID = "10"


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


def _assemblements_vocabulary() -> MainV1Vocabulary:
    """A MAIN_V1-shaped vocabulary whose dense index 0 is a real item."""

    return MainV1Vocabulary(
        students_sorted=("1001", "1002"),
        problems_sorted=(MAIN_V1_FIRST_KNOWN_ITEM_ID, "2", "3"),
        skills_sorted=("kc_a", "kc_b"),
    )


class OOV01RegistrationTests(unittest.TestCase):
    """B1: the confirmed implementation facts."""

    def test_b1_the_problem_oov_sentinel_is_the_dense_item_index_zero(self) -> None:
        vocabulary = _assemblements_vocabulary()
        index, eligible = problem_index_for_streaming("99999", vocabulary)
        self.assertEqual(index, OOV_SENTINEL_INDEX)
        self.assertFalse(eligible)

    def test_b1_the_first_known_item_also_occupies_the_dense_item_index_zero(self) -> None:
        vocabulary = _assemblements_vocabulary()
        self.assertEqual(
            vocabulary.problem_index(MAIN_V1_FIRST_KNOWN_ITEM_ID), OOV_SENTINEL_INDEX
        )
        self.assertNotEqual(vocabulary.problem_index("2"), OOV_SENTINEL_INDEX)

    def test_b1_the_collision_is_a_property_of_the_lexicographic_order(self) -> None:
        # "10" sorts before "2" as a string.
        self.assertLess(MAIN_V1_FIRST_KNOWN_ITEM_ID, "2")

    def test_b1_the_oov_flag_does_not_guard_the_prediction_read(self) -> None:
        """The OOV marker is metadata; it does not change the prediction path."""

        vocabulary = _assemblements_vocabulary()
        oov_row = AssistmentsModelRow(
            student_idx=0,
            problem_idx=OOV_SENTINEL_INDEX,
            skill_idx=None,
            group_id=0,
            correct=1,
            timestamp=10,
            split="test",
            metric_mask=False,
            oov_problem=True,
            interaction_id="assist17:0",
            learner_id="1001",
            item_id="99999",
            skill_id="",
        )
        # The dense row carries the sentinel index and the OOV marker.
        self.assertEqual(oov_row.problem_idx, OOV_SENTINEL_INDEX)
        self.assertTrue(oov_row.oov_problem)
        self.assertFalse(oov_row.metric_mask)

        # The streaming row carries the explicit OOV marker. It is the
        # only signal that identifies a problem-OOV row downstream.
        streamed = to_streaming_rows([oov_row], family="ar_kt")
        self.assertEqual(streamed[0].problem_idx, OOV_SENTINEL_INDEX)
        self.assertTrue(streamed[0].is_problem_oov)
        self.assertFalse(hasattr(streamed[0], "metric_mask"))
        # A missing knowledge component is an empty tag tuple.
        self.assertEqual(streamed[0].tag_idxs, ())

    def test_b1_the_declared_oov_contract_for_irt_and_ar_kt(self) -> None:
        irt = oov_behavior("irt")
        ar = oov_behavior("ar_kt")
        for policy in (irt, ar):
            self.assertTrue(policy.receives_prediction)
            self.assertTrue(policy.updates_learner_state)
            self.assertFalse(policy.updates_item_state)
            self.assertFalse(policy.eligible_for_metrics)
            self.assertEqual(policy.fallback_problem_index, OOV_SENTINEL_INDEX)
        # The families differ exactly in the knowledge-component state.
        self.assertFalse(irt.updates_kc_state)
        self.assertTrue(ar.updates_kc_state)

    def test_b1_the_test_tail_semantics_are_declared_on_the_nominal_test_split(self) -> None:
        """The MAIN_V1 adapter declares OOV on the nominal TEST split."""

        import kclearner.data.adapters.assistments2017 as adapter

        with open(adapter.__file__, "r", encoding="utf-8") as handle:
            text = handle.read()
        # The docstring states that problem OOV exists on the nominal TEST tail.
        self.assertIn("Problem OOV exists on the nominal TEST tail", text)
        # A problem-OOV row on TRAIN or VALID is a hard error.
        self.assertIn(
            "TRAIN/VALID row fell outside the TRAIN+VALID vocabulary", text
        )


class OOV01CausalCounterexampleTests(unittest.TestCase):
    """B2: the minimal synthetic causal counterexample."""

    def _counterexample(self, b0: float, family: str):
        """Execute the two-bundle case with ``b[0] = b0``.

        Bundle 0 carries the problem-OOV interaction on the sentinel index.
        Bundle 1 carries a later metric-eligible known-item interaction on a
        *different* dense item index, so that the known-item prediction does
        not read ``b[0]`` directly.
        """

        if family == "ar_kt":
            model = ARKTModel(1, 2, 1)
        else:
            model = IRTModel(1, 2)
        model.b[0] = b0
        rows = [
            # Bundle 0: the problem-OOV row, dense item index 0.
            _stream(0, OOV_SENTINEL_INDEX, 0, 1, (0,), "oov"),
            # Bundle 1: a later metric-eligible known item on dense index 1.
            _stream(0, 1, 1, 1, (0,), "known"),
        ]
        result = model.run_streaming(rows, phase="eval")
        return model, result

    def test_b2_irt_the_oov_prediction_reads_the_aliased_difficulty(self) -> None:
        _model_a, run_a = self._counterexample(0.0, "irt")
        _model_b, run_b = self._counterexample(0.5, "irt")
        oov_a = run_a.rows[0]
        oov_b = run_b.rows[0]
        self.assertNotAlmostEqual(
            float(oov_a.p_global), float(oov_b.p_global), places=9
        )
        # Condition A: p = sigmoid(0 - 0) = 0.5
        self.assertAlmostEqual(float(oov_a.p_global), 0.5, places=12)
        # Condition B: p = sigmoid(0 - 0.5)
        self.assertAlmostEqual(
            float(oov_b.p_global), 1.0 / (1.0 + np.exp(0.5)), places=12
        )

    def test_b2_irt_the_oov_row_updates_theta_through_the_aliased_difficulty(self) -> None:
        _model_a, run_a = self._counterexample(0.0, "irt")
        _model_b, run_b = self._counterexample(0.5, "irt")
        self.assertNotAlmostEqual(
            float(run_a.rows[0].theta_post), float(run_b.rows[0].theta_post), places=9
        )

    def test_b2_irt_the_item_parameters_stay_frozen_during_eval(self) -> None:
        for b0 in (0.0, 0.5):
            with self.subTest(b0=b0):
                model, _result = self._counterexample(b0, "irt")
                self.assertEqual(float(model.b[0]), b0)
                self.assertEqual(float(model.b[1]), 0.0)

    def test_b2_irt_a_later_metric_eligible_prediction_changes(self) -> None:
        _model_a, run_a = self._counterexample(0.0, "irt")
        _model_b, run_b = self._counterexample(0.5, "irt")
        known_a = run_a.rows[1]
        known_b = run_b.rows[1]
        # The known item is on dense index 1, whose difficulty is 0 in both
        # conditions. Only the learner state carries the OOV effect.
        self.assertAlmostEqual(float(known_a.b_pre), 0.0, places=12)
        self.assertAlmostEqual(float(known_b.b_pre), 0.0, places=12)
        self.assertNotAlmostEqual(
            float(known_a.p_global), float(known_b.p_global), places=9
        )

    def test_b2_arkt_the_oov_prediction_reads_the_aliased_difficulty(self) -> None:
        _model_a, run_a = self._counterexample(0.0, "ar_kt")
        _model_b, run_b = self._counterexample(0.5, "ar_kt")
        oov_a = run_a.rows[0]
        oov_b = run_b.rows[0]
        self.assertNotAlmostEqual(float(oov_a.p_art), float(oov_b.p_art), places=9)
        self.assertAlmostEqual(float(oov_a.p_art), 0.5, places=12)

    def test_b2_arkt_the_oov_row_updates_theta_and_the_kc_residual(self) -> None:
        _model_a, run_a = self._counterexample(0.0, "ar_kt")
        _model_b, run_b = self._counterexample(0.5, "ar_kt")
        self.assertNotAlmostEqual(
            float(run_a.rows[0].theta_post), float(run_b.rows[0].theta_post), places=9
        )
        self.assertNotAlmostEqual(
            float(run_a.rows[0].r_post_post[0]),
            float(run_b.rows[0].r_post_post[0]),
            places=9,
        )

    def test_b2_arkt_the_item_parameters_stay_frozen_during_eval(self) -> None:
        for b0 in (0.0, 0.5):
            with self.subTest(b0=b0):
                model, _result = self._counterexample(b0, "ar_kt")
                self.assertEqual(float(model.b[0]), b0)
                self.assertEqual(float(model.b[1]), 0.0)

    def test_b2_arkt_a_later_metric_eligible_prediction_changes(self) -> None:
        _model_a, run_a = self._counterexample(0.0, "ar_kt")
        _model_b, run_b = self._counterexample(0.5, "ar_kt")
        known_a = run_a.rows[1]
        known_b = run_b.rows[1]
        self.assertAlmostEqual(float(known_a.b_pre), 0.0, places=12)
        self.assertAlmostEqual(float(known_b.b_pre), 0.0, places=12)
        self.assertNotAlmostEqual(float(known_a.p_art), float(known_b.p_art), places=9)

    def test_b2_the_same_bundle_also_carries_the_oov_contribution(self) -> None:
        """The aliasing also propagates inside one semantic bundle."""

        def _run(b0: float):
            model = ARKTModel(1, 2, 1)
            model.b[0] = b0
            rows = [
                _stream(0, OOV_SENTINEL_INDEX, 0, 1, (0,), "oov"),
                _stream(0, 1, 0, 1, (0,), "known"),
            ]
            return model.run_streaming(rows, phase="eval").rows

        same_a = _run(0.0)
        same_b = _run(0.5)
        # The second row of the bundle is on dense index 1 in both cases.
        self.assertAlmostEqual(float(same_a[1].b_pre), 0.0, places=12)
        self.assertAlmostEqual(float(same_b[1].b_pre), 0.0, places=12)
        self.assertNotAlmostEqual(
            float(same_a[0].p_art), float(same_b[0].p_art), places=9
        )
        # The bundle's shared pre-bundle theta differs across conditions.
        self.assertNotAlmostEqual(
            float(same_a[1].theta_post), float(same_b[1].theta_post), places=9
        )

    def test_b2_the_oov_row_is_not_metric_eligible_but_still_moves_the_state(self) -> None:
        """Metric exclusion does not imply state exclusion."""

        model = ARKTModel(1, 2, 1)
        model.b[0] = 0.5
        rows = [
            _stream(0, OOV_SENTINEL_INDEX, 0, 1, (0,), "oov"),
            _stream(0, 1, 1, 1, (0,), "known"),
        ]
        result = model.run_streaming(rows, phase="eval")
        self.assertNotAlmostEqual(float(result.rows[0].theta_post), 0.0, places=9)
        self.assertNotAlmostEqual(float(result.rows[0].r_post_post[0]), 0.0, places=9)
        # The item difficulty is untouched.
        self.assertEqual(float(model.b[0]), 0.5)


class OOV01CandidateSemanticsTests(unittest.TestCase):
    """B3: an illustrative comparison of candidate semantics.

    These candidates are **not** approved protocol changes. They only show
    that the choice is scientifically consequential, and that the three
    candidate semantics are numerically distinguishable.
    """

    def _run_with_oov_difficulty(
        self, b0: float, oov_difficulty: float, family: str
    ) -> float:
        """Return the later metric-eligible probability.

        ``oov_difficulty`` is the difficulty the OOV row is *allowed to
        read*. Under the historical aliasing it is ``b0`` itself. Under the
        neutral candidate it is ``0.0``. Under the dedicated-state candidate
        it is an independent parameter.
        """

        model = ARKTModel(1, 2, 1) if family == "ar_kt" else IRTModel(1, 2)
        model.b[0] = oov_difficulty
        rows = [
            _stream(0, OOV_SENTINEL_INDEX, 0, 1, (0,), "oov"),
            _stream(0, 1, 1, 1, (0,), "known"),
        ]
        return float(model.run_streaming(rows, phase="eval").rows[1].probability)

    def test_b3_the_candidates_produce_different_downstream_predictions(self) -> None:
        aliasing = self._run_with_oov_difficulty(0.5, 0.5, "ar_kt")
        neutral = self._run_with_oov_difficulty(0.5, 0.0, "ar_kt")
        self.assertNotAlmostEqual(aliasing, neutral, places=9)

    def test_b3_the_historical_aliasing_is_not_the_neutral_semantics(self) -> None:
        """The neutral candidate is not simply the historical behaviour."""

        aliasing = self._run_with_oov_difficulty(0.5, 0.5, "irt")
        neutral = self._run_with_oov_difficulty(0.5, 0.0, "irt")
        self.assertNotAlmostEqual(aliasing, neutral, places=9)
        # The neutral semantics is invariant to the real item 0 difficulty.
        neutral_again = self._run_with_oov_difficulty(0.25, 0.0, "irt")
        self.assertAlmostEqual(neutral, neutral_again, places=9)

    def test_b3_a_dedicated_oov_state_would_be_independent_of_the_real_item(self) -> None:
        """A dedicated OOV difficulty is a third, distinct semantics."""

        dedicated_a = self._run_with_oov_difficulty(0.5, 0.0, "irt")
        dedicated_b = self._run_with_oov_difficulty(0.25, 0.0, "irt")
        self.assertAlmostEqual(dedicated_a, dedicated_b, places=9)

    def test_b3_the_historical_aliasing_depends_on_the_real_item_difficulty(self) -> None:
        aliasing_a = self._run_with_oov_difficulty(0.5, 0.5, "irt")
        aliasing_b = self._run_with_oov_difficulty(0.25, 0.25, "irt")
        self.assertNotAlmostEqual(aliasing_a, aliasing_b, places=9)


class OOV01WriteHazardTests(unittest.TestCase):
    """The write side of the sentinel collision."""

    def test_the_sentinel_writes_into_the_real_item_in_an_item_updating_phase(self) -> None:
        """The write aliasing exists and is excluded only by the phase rule."""

        model = ARKTModel(1, 2, 1)
        model.b[0] = 0.5
        model.run_streaming(
            [_stream(0, OOV_SENTINEL_INDEX, 0, 1, (0,), "oov")], phase="train"
        )
        # The train phase updates the item difficulty, so the sentinel write
        # lands on the real item at dense index 0.
        self.assertNotAlmostEqual(float(model.b[0]), 0.5, places=9)

    def test_the_sentinel_write_is_blocked_in_eval(self) -> None:
        model = ARKTModel(1, 2, 1)
        model.b[0] = 0.5
        before = model.b.copy()
        model.run_streaming(
            [_stream(0, OOV_SENTINEL_INDEX, 0, 1, (0,), "oov")], phase="eval"
        )
        self.assertTrue(np.array_equal(model.b, before))


class OOV01LearnerStateIsolationTests(unittest.TestCase):
    """The OOV effect is confined to the learner's own state."""

    def test_the_oov_effect_does_not_leak_into_another_learner(self) -> None:
        def _run(b0: float) -> float:
            model = IRTModel(2, 2)
            model.b[0] = b0
            rows = [
                _stream(0, OOV_SENTINEL_INDEX, 0, 1, (), "oov"),
                _stream(1, 1, 1, 1, (), "other"),
            ]
            return float(model.run_streaming(rows, phase="eval").rows[1].p_global)

        self.assertAlmostEqual(_run(0.0), _run(0.5), places=12)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
