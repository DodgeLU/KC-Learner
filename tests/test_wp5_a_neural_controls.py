"""Synthetic OOV controls through the native filter, factory and replay APIs."""

import json
import unittest
from dataclasses import replace

from optional_dependencies import TORCH_SKIP_REASON, module_present

if module_present("torch"):
    import torch
else:  # torch is an optional extra; the whole module needs it.
    torch = None

from kclearner.data.adapters.assistments2017 import AssistmentsModelRow
from kclearner.experiments.assistments_run import rows_for_execution
from kclearner.experiments.config import resolve_run
from kclearner.experiments.factory import create_model
from kclearner.protocols import protocol_text


def fixture():
    return tuple(
        AssistmentsModelRow(
            student_idx=0, problem_idx=problem, skill_idx=skill,
            group_id=index, correct=correct, timestamp=index + 1,
            split="valid", metric_mask=not oov, oov_problem=oov,
            interaction_id=identity, learner_id="synthetic-learner",
            item_id="unknown" if oov else str(problem), skill_id=str(skill),
        )
        for index, (identity, problem, skill, correct, oov) in enumerate((
            ("known-zero", 0, 0, 1, False),
            ("distinct-oov", 0, 1, 0, True),
            ("subsequent-one", 1, 1, 0, False),
            ("subsequent-zero", 0, 0, 1, False),
        ))
    )


@unittest.skipUnless(torch is not None, TORCH_SKIP_REASON)
class TestNeuralExecutionControls(unittest.TestCase):
    def check_family(self, family):
        torch.manual_seed(42)
        arms = [resolve_run(json.loads(protocol_text(key)), family, 42)
                for key in ("assistments2017", "assistments2017_oov_neutral")]
        models = [create_model(family, arm, {
            "learner_count": 1, "item_count": 2, "kc_count": 2,
        }) for arm in arms]
        models[1].backend.load_state_dict(models[0].backend.state_dict())
        for model in models:
            model.backend.eval()
        source = fixture()
        expected = ["known-zero", "subsequent-one", "subsequent-zero"]
        is_dkt = family.startswith("dkt_")

        def state(replay):
            return replay.final_state if is_dkt else replay.final_memory

        def assert_state_equal(left, right):
            self.assertEqual(set(left), set(right))
            for learner in left:
                a = left[learner] if is_dkt else (left[learner],)
                b = right[learner] if is_dkt else (right[learner],)
                for x, y in zip(a, b):
                    self.assertTrue(torch.equal(x, y))

        # Prefixes expose actual full h/c or memory before/after every bundle,
        # including the prefix that ends at the filtered OOV interaction.
        for length in range(1, len(source) + 1):
            prefix = source[:length]
            omitted = tuple(row for row in prefix if not row.oov_problem)
            executed = [rows_for_execution(prefix, arm.model) for arm in arms]
            reference_rows = rows_for_execution(omitted, family)
            self.assertEqual(executed[0], executed[1])
            self.assertEqual(executed[0], reference_rows)
            self.assertEqual([row.interaction_id for row in executed[0]],
                             [row.interaction_id for row in omitted])
            replay = [model.replay(rows) for model, rows in zip(models, executed)]
            reference = models[0].replay(reference_rows)
            self.assertEqual(replay[0].rows, replay[1].rows)
            self.assertEqual(replay[0].rows, reference.rows)
            assert_state_equal(state(replay[0]), state(replay[1]))
            assert_state_equal(state(replay[0]), state(reference))
            if length == 1:
                before_oov = state(replay[0])
            if length == 2:
                assert_state_equal(before_oov, state(replay[0]))
        self.assertEqual([row.interaction_id for row in executed[0]], expected)
        self.assertEqual(executed[0][0].problem_idx, 0)
        self.assertTrue(all(torch.isfinite(torch.tensor(row.probability))
                            for row in replay[0].rows))
        # Show the fixture can detect an accidental sentinel write: deliberately
        # exposing the distinct OOV response as known must change dynamic state.
        exposed = tuple(replace(row, oov_problem=False, metric_mask=True)
                        for row in source)
        wrong = state(models[0].replay(rows_for_execution(exposed, family)))
        actual = state(replay[0])
        actual_tensors = actual[0] if is_dkt else (actual[0],)
        wrong_tensors = wrong[0] if is_dkt else (wrong[0],)
        self.assertTrue(any(not torch.equal(a, b)
                            for a, b in zip(actual_tensors, wrong_tensors)))

    def test_dkt_q(self):
        self.check_family("dkt_q")

    def test_dkt_qc(self):
        self.check_family("dkt_qc")

    def test_dkvmn_q(self):
        self.check_family("dkvmn_q")

    def test_dkvmn_qc(self):
        self.check_family("dkvmn_qc")
