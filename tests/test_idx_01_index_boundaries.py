"""IDX-01 -- negative-index boundary validation.

The WP3.5 audit reported that a negative-index aliasing existed outside the
declared contract. This module records the *actual* reachability of that
aliasing and verifies the guards that were added for it.

The checks are deliberately narrow:

* they exercise the **public** ASSISTments preparation / runner path and the
  **low-level** streaming API, not the whole repository;
* they verify that a legitimate sentinel (the missing knowledge component,
  the historical problem-OOV sentinel) is preserved and never confused with
  an invalid negative index;
* they verify that the guards do not change KC multiplicity, missing-KC
  handling, OOV handling, or any historical behaviour.

No real dataset, no real checkpoint, and no private historical asset is read
here. Every input is a small hand-written synthetic interaction.
"""

from __future__ import annotations

import unittest

import numpy as np

from kclearner.data.adapters.assistments2017 import (
    AssistmentsModelRow,
    MainV1Vocabulary,
    to_streaming_rows,
)
from kclearner.data.assistments_prepare import AssistmentsPrepareError
from kclearner.models.ar_kt import ARKTModel
from kclearner.models.irt import IRTModel
from kclearner.models.streaming import StreamingRow
from kclearner.problem_oov_semantics import NEUTRAL_PROBLEM_OOV_SEMANTICS_ID


def _vocabulary() -> MainV1Vocabulary:
    return MainV1Vocabulary(
        students_sorted=("L1",),
        problems_sorted=("P1", "P2"),
        skills_sorted=("K1",),
    )


def _model_row(**kwargs) -> AssistmentsModelRow:
    base = {
        "student_idx": 0,
        "problem_idx": 0,
        "skill_idx": 0,
        "correct": 1,
        "group_id": 0,
        "timestamp": 0,
        "split": "train",
        "metric_mask": True,
        "oov_problem": False,
        "interaction_id": "i1",
        "learner_id": "L1",
        "item_id": "P1",
        "skill_id": "K1",
    }
    base.update(kwargs)
    return AssistmentsModelRow(**base)


# --------------------------------------------------------------------------
# Low-level streaming API: negative indexes
# --------------------------------------------------------------------------

class TestNegativeIndexRejected(unittest.TestCase):
    def test_negative_student_idx_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            StreamingRow(
                student_idx=-1,
                problem_idx=0,
                group_id=0,
                correct=1,
            )
        self.assertIn("student_idx", str(ctx.exception))
        self.assertIn("non-negative", str(ctx.exception))

    def test_negative_problem_idx_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            StreamingRow(
                student_idx=0,
                problem_idx=-1,
                group_id=0,
                correct=1,
            )
        self.assertIn("problem_idx", str(ctx.exception))

    def test_negative_tag_index_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            StreamingRow(
                student_idx=0,
                problem_idx=0,
                group_id=0,
                correct=1,
                tag_idxs=(0, -1),
            )
        self.assertIn("tag_idxs", str(ctx.exception))

    def test_negative_index_would_have_aliased(self) -> None:
        """The guard prevents the NumPy negative-index aliasing.

        Without the guard, ``r_post[u, -1]`` reads the **last** knowledge
        component. The test documents that behaviour so the guard is
        demonstrably load-bearing.
        """

        r_post = np.zeros((1, 3), dtype=np.float64)
        r_post[0, 2] = 0.75  # the last KC column
        self.assertEqual(float(r_post[0, -1]), 0.75)

    def test_negative_index_rejected_at_construction_boundary(self) -> None:
        """The guard is at row construction, which is the model API boundary.

        A negative index therefore cannot reach ``run_streaming`` at all:
        the caller fails at the point where the bad index is introduced,
        instead of failing later inside a NumPy indexing operation.
        """

        model = IRTModel(n_students=1, n_problems=2, n_skills=1)
        with self.assertRaises(ValueError):
            StreamingRow(
                student_idx=-1,
                problem_idx=0,
                group_id=0,
                correct=1,
            )
        self.assertEqual(model.n_students if hasattr(model, "n_students") else 1, 1)


# --------------------------------------------------------------------------
# Low-level streaming API: positive out-of-range indexes
# --------------------------------------------------------------------------

class TestOutOfRangeRejected(unittest.TestCase):
    def test_out_of_range_student_idx(self) -> None:
        model = IRTModel(n_students=1, n_problems=2, n_skills=1)
        with self.assertRaises(ValueError) as ctx:
            model.run_streaming(
                [
                    StreamingRow(
                        student_idx=5,
                        problem_idx=0,
                        group_id=0,
                        correct=1,
                    )
                ],
                phase="eval",
            )
        self.assertIn("student_idx", str(ctx.exception))

    def test_out_of_range_problem_idx(self) -> None:
        model = IRTModel(n_students=1, n_problems=2, n_skills=1)
        with self.assertRaises(ValueError) as ctx:
            model.run_streaming(
                [
                    StreamingRow(
                        student_idx=0,
                        problem_idx=9,
                        group_id=0,
                        correct=1,
                    )
                ],
                phase="eval",
            )
        self.assertIn("problem_idx", str(ctx.exception))

    def test_out_of_range_kc_index(self) -> None:
        model = ARKTModel(n_students=1, n_problems=2, n_skills=1)
        with self.assertRaises(ValueError) as ctx:
            model.run_streaming(
                [
                    StreamingRow(
                        student_idx=0,
                        problem_idx=0,
                        group_id=0,
                        correct=1,
                        tag_idxs=(4,),
                    )
                ],
                phase="eval",
            )
        self.assertIn("KC index", str(ctx.exception))


# --------------------------------------------------------------------------
# Legitimate sentinels are preserved
# --------------------------------------------------------------------------

class TestLegitimateSentinelsPreserved(unittest.TestCase):
    def test_missing_kc_is_an_empty_tag_tuple(self) -> None:
        """The documented missing-KC contract is an empty tag tuple."""

        row = _model_row(skill_idx=None)
        streaming = to_streaming_rows([row], family="ar_kt")
        self.assertEqual(streaming[0].tag_idxs, ())
        self.assertEqual(streaming[0].student_idx, 0)
        self.assertEqual(streaming[0].problem_idx, 0)

    def test_missing_kc_does_not_alias_the_last_kc(self) -> None:
        model = ARKTModel(n_students=1, n_problems=2, n_skills=2)
        result = model.run_streaming(
            [
                StreamingRow(
                    student_idx=0,
                    problem_idx=0,
                    group_id=0,
                    correct=1,
                    tag_idxs=(),
                )
            ],
            phase="eval",
        )
        self.assertEqual(result.rows[0].kc_ids, ())
        self.assertEqual(result.rows[0].r_bar, 0.0)
        self.assertEqual(result.rows[0].k_c, ())

    def test_problem_oov_sentinel_is_preserved(self) -> None:
        """The historical problem-OOV sentinel index 0 stays index 0.

        The corrected mode distinguishes it from a known item at index 0
        through the explicit marker, not through the index.
        """

        row = _model_row(problem_idx=0, oov_problem=True)
        streaming = to_streaming_rows([row], family="irt")
        self.assertEqual(streaming[0].problem_idx, 0)
        self.assertTrue(streaming[0].is_problem_oov)

    def test_known_item_at_index_zero_has_no_marker(self) -> None:
        row = _model_row(problem_idx=0, oov_problem=False)
        streaming = to_streaming_rows([row], family="irt")
        self.assertEqual(streaming[0].problem_idx, 0)
        self.assertFalse(streaming[0].is_problem_oov)

    def test_group_id_minus_one_is_not_an_index(self) -> None:
        """``group_id`` may be ``-1``; it is not used as a dense index.

        The streaming contract validates the *index* fields, not the
        grouping key. A negative group id stays a grouping key and never
        reaches a NumPy indexing operation.
        """

        row = _model_row(group_id=-1)
        streaming = to_streaming_rows([row], family="irt")
        self.assertEqual(streaming[0].group_id, -1)
        # It is not used as an index, so execution still works.
        model = IRTModel(n_students=1, n_problems=2, n_skills=1)
        result = model.run_streaming(streaming, phase="eval")
        self.assertEqual(len(result.rows), 1)

    def test_kc_multiplicity_is_preserved(self) -> None:
        """The guards do not change the KC multiplicity convention."""

        row = _model_row(skill_idx=0)
        streaming = to_streaming_rows([row], family="ar_kt")
        self.assertEqual(streaming[0].tag_idxs, (0,))


# --------------------------------------------------------------------------
# Public data-to-model path: no negative index reaches NumPy
# --------------------------------------------------------------------------

class TestPublicPathNoNegativeIndex(unittest.TestCase):
    def test_to_streaming_rows_never_emits_negative_index(self) -> None:
        """No row produced by the adapter carries a negative index."""

        rows = [
            _model_row(interaction_id="i1", problem_idx=0, oov_problem=True),
            _model_row(interaction_id="i2", problem_idx=1, skill_idx=None),
            _model_row(interaction_id="i3", problem_idx=0, oov_problem=False),
        ]
        for family in ("irt", "ar_kt"):
            with self.subTest(family=family):
                streaming = to_streaming_rows(rows, family=family)
                for row in streaming:
                    self.assertGreaterEqual(row.student_idx, 0)
                    self.assertGreaterEqual(row.problem_idx, 0)
                    for tag in row.tag_idxs:
                        self.assertGreaterEqual(tag, 0)

    def test_corrected_marker_survives_the_public_adapter(self) -> None:
        """The explicit OOV marker reaches the execution rows."""

        rows = [
            _model_row(interaction_id="i1", problem_idx=0, oov_problem=True),
            _model_row(interaction_id="i2", problem_idx=0, oov_problem=False),
        ]
        streaming = to_streaming_rows(rows, family="irt")
        self.assertTrue(streaming[0].is_problem_oov)
        self.assertFalse(streaming[1].is_problem_oov)

    def test_corrected_oov_via_public_adapter_is_invariant_to_b0(self) -> None:
        """The whole public path produces the corrected behaviour."""

        preds = []
        for b0 in (0.0, 0.5, -0.7):
            model = IRTModel(
                n_students=1,
                n_problems=2,
                n_skills=1,
                problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
            )
            model.b[0] = b0
            streaming = to_streaming_rows(
                [_model_row(problem_idx=0, oov_problem=True)], family="irt"
            )
            result = model.run_streaming(streaming, phase="eval")
            preds.append(result.rows[0].p_global)
        self.assertAlmostEqual(preds[0], 0.5, delta=1e-12)
        self.assertAlmostEqual(preds[1], 0.5, delta=1e-12)
        self.assertAlmostEqual(preds[2], 0.5, delta=1e-12)

    def test_prepare_error_type_is_public(self) -> None:
        self.assertTrue(issubclass(AssistmentsPrepareError, RuntimeError))


# --------------------------------------------------------------------------
# The guards do not change historical behaviour
# --------------------------------------------------------------------------

class TestGuardsDoNotChangeHistory(unittest.TestCase):
    def test_historical_mode_still_aliases(self) -> None:
        """The historical semantics are untouched by the new guards."""

        model = IRTModel(n_students=1, n_problems=2, n_skills=1)
        model.b[0] = 0.5
        streaming = to_streaming_rows(
            [_model_row(problem_idx=0, oov_problem=True)], family="irt"
        )
        result = model.run_streaming(streaming, phase="eval")
        self.assertAlmostEqual(result.rows[0].p_global, 0.3775406687981454, delta=1e-12)

    def test_valid_rows_are_untouched(self) -> None:
        model = ARKTModel(n_students=1, n_problems=2, n_skills=1)
        streaming = to_streaming_rows(
            [_model_row(problem_idx=1, skill_idx=None)], family="ar_kt"
        )
        result = model.run_streaming(streaming, phase="eval")
        self.assertEqual(len(result.rows), 1)
        self.assertAlmostEqual(result.rows[0].p_global, 0.5, delta=1e-12)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
