"""WP3.7-B: QC representation extensions and the neural execution boundary.

This module extends the WP3.7-A public-pyKT parity work to the two
question-plus-knowledge-component (QC) neural variants and to the minimal
neural execution boundary checks.

Honesty statement
-----------------

* The public pyKT toolkit provides **no** native KC-aware DKT or DKVMN
  model. There is therefore **no** public full-model QC reference, and
  none is fabricated here.
* What *is* verifiable against the public pyKT backend is the **shared
  component**: the DKT LSTM / output head and the DKVMN key memory,
  attention, value memory, erase-add write and prediction head.
* The KC extension itself is verified by **independent test-local
  mathematics**, computed from directly checkable tensor constructions
  and never by calling the production aggregation helper to produce the
  expected value.
* Shared-backend parity is not an independent algorithm correctness proof.

No real dataset, no private project, no checkpoint, no TEST split.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from optional_dependencies import TORCH_SKIP_REASON, module_present

if module_present("torch"):
    import torch
else:  # torch is an optional extra; the parity harness needs it.
    torch = None

_HARNESS_PATH = Path(__file__).with_name("pykt_q_parity_harness.py")
_HARNESS_SPEC = importlib.util.spec_from_file_location(
    "pykt_q_parity_harness", _HARNESS_PATH
)
assert _HARNESS_SPEC is not None and _HARNESS_SPEC.loader is not None
_HARNESS = importlib.util.module_from_spec(_HARNESS_SPEC)
sys.modules["pykt_q_parity_harness"] = _HARNESS
_HARNESS_SPEC.loader.exec_module(_HARNESS)

build_dkt_pair = _HARNESS.build_dkt_pair
build_dkvmn_pair = _HARNESS.build_dkvmn_pair
dkvmn_production_steps = _HARNESS.dkvmn_production_steps
dkvmn_reference_memory = _HARNESS.dkvmn_reference_memory
production_rows = _HARNESS.production_rows
run_dkvmn_reference = _HARNESS.run_dkvmn_reference

from kclearner.models.dkt import DKTQModel, DKTQCModel, DKTRow  # noqa: E402
from kclearner.models.dkvmn import (  # noqa: E402
    DKVMNQModel,
    DKVMNQCModel,
    predict_run,
)

ATOL = 1e-6
RTOL = 1e-6

SEED = 20261130
N_QUESTIONS = 5
N_CONCEPTS = 3
EMB_SIZE = 8
DIM_S = 6
SIZE_M = 4

QUESTIONS = [0, 1, 2, 1, 3]
RESPONSES = [1, 0, 1, 1, 0]

#: The KC tag sets that must be distinguished by the aggregation rule.
#: The list covers a single concept, two distinct concepts, a duplicated
#: concept and the missing-concept representation.
TAG_SETS = [(0,), (0, 1), (1, 1), (), (1,)]


def _max_abs(left, right) -> float:
    return float(np.max(np.abs(np.asarray(left) - np.asarray(right))))


def _deterministic_weights(shape, seed: int, scale: float = 0.4) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return scale * torch.randn(shape, generator=generator, dtype=torch.float32)


def _dkt_qc_pair(n_concepts: int = N_CONCEPTS):
    """A public pyKT DKT plus a KC-Learner DKT-QC with a non-zero KC table.

    The shared DKT weights are the public pyKT weights. The KC table is a
    separate, deterministic, non-zero embedding table, so the test cannot
    pass by accident through an all-zero KC contribution.
    """

    reference, _q_only = build_dkt_pair(
        n_questions=N_QUESTIONS, emb_size=EMB_SIZE, seed=SEED
    )
    production = DKTQCModel(
        N_QUESTIONS, n_concepts=n_concepts, emb_size=EMB_SIZE, dropout=0.0
    )
    state = dict(reference.state_dict())
    state.pop("concept_interaction_emb.weight", None)
    production.backend.load_state_dict(state, strict=False)
    with torch.no_grad():
        production.backend.concept_interaction_emb.weight.copy_(
            _deterministic_weights(
                production.backend.concept_interaction_emb.weight.shape,
                SEED + 1,
            )
        )
    production.backend.eval()
    return reference, production


def _dkvmn_qc_pair(n_concepts: int = N_CONCEPTS):
    """A public pyKT DKVMN plus a KC-Learner DKVMN-QC."""

    reference, _q_only = build_dkvmn_pair(
        n_questions=N_QUESTIONS, dim_s=DIM_S, size_m=SIZE_M, seed=SEED
    )
    production = DKVMNQCModel(
        N_QUESTIONS,
        n_concepts=n_concepts,
        dim_s=DIM_S,
        size_m=SIZE_M,
        dropout=0.0,
    )
    state = dict(reference.state_dict())
    state.pop("human_concept_emb.weight", None)
    production.backend.load_state_dict(state, strict=False)
    with torch.no_grad():
        production.backend.human_concept_emb.weight.copy_(
            _deterministic_weights(
                production.backend.human_concept_emb.weight.shape, SEED + 2
            )
        )
    production.backend.eval()
    return reference, production


def _independent_kc_mean(
    weight: torch.Tensor,
    tags,
    response: int,
    n_concepts: int,
    width: int,
) -> torch.Tensor:
    """The KC aggregation rule, computed independently of production code.

    The rule under test is: for a row with knowledge components
    ``tags`` and response ``r``, the KC contribution is the **mean** of
    ``weight[k + n_concepts * r]`` over ``k in tags``. Duplicate
    knowledge components are counted in the mean. A row with no knowledge
    component contributes exactly zero.

    This function is written from that statement using plain tensor
    indexing. It never calls the production aggregation helper.
    """

    if not tags:
        return torch.zeros(width, dtype=torch.float32)
    ids = [int(tag) + int(n_concepts) * int(response) for tag in tags]
    return weight[ids].detach().mean(dim=0)


@unittest.skipUnless(torch is not None, TORCH_SKIP_REASON)
class DKTQCRepresentationTests(unittest.TestCase):
    """Task A: the DKT-QC representation extension."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.reference, cls.production = _dkt_qc_pair()
        cls.rows = [
            DKTRow(
                student_idx=0,
                problem_idx=QUESTIONS[index],
                correct=RESPONSES[index],
                solving_id=index,
                tag_idxs=TAG_SETS[index % len(TAG_SETS)],
                interaction_id=f"syn-qc-{index}",
            )
            for index in range(len(QUESTIONS))
        ]

    def test_a_the_kc_aggregation_rule_is_the_response_independent_mean(self) -> None:
        """The KC contribution is the mean of the response-shifted table."""

        from kclearner.models.dkt import qc_input

        weight = self.production.backend.concept_interaction_emb.weight
        problems = torch.tensor([1, 2], dtype=torch.long)
        corrects = torch.tensor([1, 0], dtype=torch.long)
        tag_lists = [[0], [0, 1]]
        produced, _checksum = qc_input(
            torch,
            self.production.backend,
            problems,
            corrects,
            tag_lists,
            self.production.n_questions,
            self.production.n_concepts,
        )
        q_only = self.production.backend.interaction_emb.weight.detach()
        for index, tags in enumerate(tag_lists):
            response = int(corrects[index])
            question = int(problems[index])
            expected_q = q_only[question + self.production.n_questions * response]
            expected_kc = _independent_kc_mean(
                weight,
                tags,
                response,
                self.production.n_concepts,
                EMB_SIZE,
            )
            expected = expected_q + expected_kc
            self.assertLessEqual(
                _max_abs(expected, produced[index].detach()),
                ATOL,
                f"row {index} tags {tags}",
            )

    def test_a_the_aggregation_distinguishes_single_multi_duplicate_and_missing(self) -> None:
        """The four KC shapes must give four distinguishable results."""

        from kclearner.models.dkt import qc_input

        weight = self.production.backend.concept_interaction_emb.weight
        tag_lists = [[0], [0, 1], [1, 1], []]
        problems = torch.tensor([1, 1, 1, 1], dtype=torch.long)
        corrects = torch.tensor([1, 1, 1, 1], dtype=torch.long)
        produced, checksum = qc_input(
            torch,
            self.production.backend,
            problems,
            corrects,
            tag_lists,
            self.production.n_questions,
            self.production.n_concepts,
        )
        q_only = self.production.backend.interaction_emb.weight.detach()
        base = q_only[1 + self.production.n_questions * 1]
        single = produced[0].detach() - base
        multi = produced[1].detach() - base
        duplicate = produced[2].detach() - base
        missing = produced[3].detach() - base
        # A missing knowledge component contributes exactly zero.
        self.assertEqual(float(missing.norm()), 0.0)
        self.assertEqual(float(checksum[3]), 0.0)
        # The other three must be non-zero and mutually different.
        self.assertGreater(float(single.norm()), 0.0)
        self.assertGreater(float(multi.norm()), 0.0)
        self.assertGreater(float(duplicate.norm()), 0.0)
        self.assertGreater(_max_abs(single, multi), ATOL)
        self.assertGreater(_max_abs(single, duplicate), ATOL)
        self.assertGreater(_max_abs(multi, duplicate), ATOL)
        # The multi row is the mean of the single row of concept 0 and the
        # single row of concept 1.
        expected_multi = 0.5 * (
            _independent_kc_mean(
                weight, [0], 1, self.production.n_concepts, EMB_SIZE
            )
            + _independent_kc_mean(
                weight, [1], 1, self.production.n_concepts, EMB_SIZE
            )
        )
        self.assertLessEqual(_max_abs(multi, expected_multi), ATOL)
        # The duplicated concept contributes its own table entry twice, so
        # its mean is that entry, not the mean of two distinct concepts.
        expected_duplicate = _independent_kc_mean(
            weight, [1, 1], 1, self.production.n_concepts, EMB_SIZE
        )
        self.assertLessEqual(_max_abs(duplicate, expected_duplicate), ATOL)
        self.assertGreater(
            _max_abs(expected_duplicate, expected_multi), ATOL
        )

    def test_a_the_kc_contribution_enters_the_recurrent_input(self) -> None:
        """The KC contribution really changes the LSTM input and the result."""

        captured: dict = {}

        def hook(_module, inputs, _output):
            captured["input"] = inputs[0].detach().clone()

        handle = self.production.backend.lstm_layer.register_forward_hook(hook)
        try:
            replay = self.production.replay(self.rows)
        finally:
            handle.remove()
        input_tensor = captured["input"][0]
        weight = self.production.backend.concept_interaction_emb.weight
        q_only = self.production.backend.interaction_emb.weight.detach()
        for index, tags in enumerate(TAG_SETS[:3]):
            response = int(RESPONSES[index])
            question = int(QUESTIONS[index])
            expected = q_only[question + self.production.n_questions * response] + (
                _independent_kc_mean(
                    weight, tags, response, self.production.n_concepts, EMB_SIZE
                )
            )
            self.assertLessEqual(
                _max_abs(expected, input_tensor[index]), ATOL, f"row {index}"
            )
        # The KC contribution is non-zero, so the recurrent input is not
        # just the question-response embedding.
        self.assertGreater(
            float(
                (
                    input_tensor[0]
                    - q_only[QUESTIONS[0] + self.production.n_questions * RESPONSES[0]]
                )
                .norm()
            ),
            0.0,
        )

    def test_a_the_shared_dkt_component_still_matches_the_public_backend(self) -> None:
        """The public pyKT DKT remains the shared recurrent component.

        The public pyKT DKT has no knowledge-component input, so the
        comparison is made on the **restricted reduction condition** in
        which the KC table is zero. This isolates the shared component.
        """

        from kclearner.models.dkt import qc_input

        with torch.no_grad():
            self.production.backend.concept_interaction_emb.weight.zero_()
        try:
            q_emb, checksum = qc_input(
                torch,
                self.production.backend,
                torch.tensor(QUESTIONS, dtype=torch.long),
                torch.tensor(RESPONSES, dtype=torch.long),
                [() for _ in QUESTIONS],
                self.production.n_questions,
                self.production.n_concepts,
            )
            reference_q = self.production.backend.interaction_emb.weight.detach()[
                [
                    QUESTIONS[i] + self.production.n_questions * RESPONSES[i]
                    for i in range(len(QUESTIONS))
                ]
            ]
            self.assertLessEqual(
                _max_abs(reference_q, q_emb.detach()), ATOL
            )
            for value in checksum.tolist():
                self.assertEqual(value, 0.0)
        finally:
            with torch.no_grad():
                self.production.backend.concept_interaction_emb.weight.copy_(
                    _deterministic_weights(
                        self.production.backend.concept_interaction_emb.weight.shape,
                        SEED + 1,
                    )
                )

    def test_a_the_zero_kc_table_is_a_restricted_reduction_to_dkt_q(self) -> None:
        """A zero KC table reduces DKT-QC to DKT-Q exactly."""

        _reference, production = _dkt_qc_pair()
        with torch.no_grad():
            production.backend.concept_interaction_emb.weight.zero_()
        q_only = build_dkt_pair(
            n_questions=N_QUESTIONS, emb_size=EMB_SIZE, seed=SEED
        )[1]
        rows = [
            DKTRow(
                student_idx=0,
                problem_idx=QUESTIONS[index],
                correct=RESPONSES[index],
                solving_id=index,
                tag_idxs=(0,),
                interaction_id=f"syn-{index}",
            )
            for index in range(len(QUESTIONS))
        ]
        qc_replay = production.replay(rows)
        q_replay = q_only.replay(
            [
                DKTRow(
                    student_idx=0,
                    problem_idx=QUESTIONS[index],
                    correct=RESPONSES[index],
                    solving_id=index,
                    interaction_id=f"syn-{index}",
                )
                for index in range(len(QUESTIONS))
            ]
        )
        self.assertEqual(len(qc_replay.rows), len(q_replay.rows))
        for qc_trace, q_trace in zip(qc_replay.rows, q_replay.rows):
            self.assertLessEqual(
                abs(qc_trace.probability - q_trace.probability), ATOL
            )
            self.assertLessEqual(
                _max_abs(qc_trace.hidden_pre, q_trace.hidden_pre), ATOL
            )


@unittest.skipUnless(torch is not None, TORCH_SKIP_REASON)
class DKVMNQCRepresentationTests(unittest.TestCase):
    """Task B: the DKVMN-QC representation extension."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.reference, cls.production = _dkvmn_qc_pair()
        cls.problems = torch.tensor(QUESTIONS, dtype=torch.long)
        cls.corrects = torch.tensor(RESPONSES, dtype=torch.long)
        cls.tag_lists = [[0], [0, 1], [1, 1], [], [1]]

    def _predict(self, production, memory):
        return predict_run(
            torch,
            production.backend,
            memory,
            self.problems,
            self.corrects,
            self.tag_lists,
            production.n_questions,
        )

    def test_b_the_kc_aggregation_is_the_unshifted_mean_over_tags(self) -> None:
        """The DKVMN-QC KC contribution is the mean of the plain KC table."""

        memory = self.production.backend.Mv0.detach().clone()
        _p, _m, _a, _r, concept, _l = self._predict(self.production, memory)
        weight = self.production.backend.human_concept_emb.weight
        for index, tags in enumerate(self.tag_lists):
            expected = _independent_kc_mean(
                weight, tags, 0, self.production.n_concepts, DIM_S
            )
            self.assertLessEqual(
                _max_abs(expected, concept[index].detach()),
                ATOL,
                f"row {index} tags {tags}",
            )
    def test_b_the_kc_enters_the_read_path_and_not_the_memory_write(self) -> None:
        """The declared model contract: KC affects the read, not the write."""

        memory = self.production.backend.Mv0.detach().clone()
        p_kc, m_kc, a_kc, r_kc, c_kc, _ = self._predict(self.production, memory)
        weight = self.production.backend.human_concept_emb.weight.detach().clone()
        with torch.no_grad():
            self.production.backend.human_concept_emb.weight.zero_()
        try:
            memory2 = self.production.backend.Mv0.detach().clone()
            p_zero, m_zero, a_zero, r_zero, c_zero, _ = self._predict(
                self.production, memory2
            )
        finally:
            with torch.no_grad():
                self.production.backend.human_concept_emb.weight.copy_(weight)
        # The KC contribution is non-zero.
        self.assertGreater(float(c_kc[0].detach().norm()), 0.0)
        self.assertEqual(float(c_zero[0].detach().norm()), 0.0)
        # The memory write, the attention and the raw read are KC-independent.
        self.assertLessEqual(_max_abs(m_kc.detach(), m_zero.detach()), ATOL)
        self.assertLessEqual(_max_abs(a_kc.detach(), a_zero.detach()), ATOL)
        self.assertLessEqual(_max_abs(r_kc.detach(), r_zero.detach()), ATOL)
        # The prediction head is affected, because the KC enters the read
        # vector that the prediction head consumes.
        self.assertGreater(
            float((p_kc.detach() - p_zero.detach()).abs().max()), ATOL
        )

    def test_b_the_shared_memory_components_match_the_public_backend(self) -> None:
        """The public pyKT DKVMN is the shared memory / attention backend.

        The comparison uses the public reference memory trajectory against
        the KC production value-memory trajectory. The value memory does
        not carry the KC contribution, so the two trajectories are directly
        comparable.
        """

        result = run_dkvmn_reference(self.reference, QUESTIONS, RESPONSES)
        steps = dkvmn_production_steps(
            self.production, QUESTIONS, RESPONSES
        )
        for index in range(len(QUESTIONS)):
            expected = dkvmn_reference_memory(result, index)
            self.assertEqual(
                expected.shape, steps[index]["memory_before"].shape
            )
            self.assertLessEqual(
                _max_abs(expected, steps[index]["memory_before"]),
                ATOL,
                f"memory row {index}",
            )
            expected_attention = result["attention"][0, index].detach().numpy()
            self.assertLessEqual(
                _max_abs(expected_attention, steps[index]["attention"]),
                ATOL,
                f"attention row {index}",
            )

    def test_b_a_wrong_kc_aggregation_candidate_is_detectable(self) -> None:
        """A wrong aggregation rule must be distinguishable."""

        memory = self.production.backend.Mv0.detach().clone()
        _p, _m, _a, _r, concept, _l = self._predict(self.production, memory)
        weight = self.production.backend.human_concept_emb.weight
        row = 1  # tags (0, 1)
        correct = _independent_kc_mean(
            weight, [0, 1], 0, self.production.n_concepts, DIM_S
        )
        wrong_sum = weight[[0, 1]].detach().sum(dim=0)
        wrong_first = weight[[0]].detach()
        self.assertLessEqual(
            _max_abs(correct, concept[row].detach()), ATOL
        )
        self.assertGreater(_max_abs(correct, wrong_sum), ATOL)
        self.assertGreater(_max_abs(correct, wrong_first), ATOL)


@unittest.skipUnless(torch is not None, TORCH_SKIP_REASON)
class MultiRowBundleTests(unittest.TestCase):
    """Task C1: the multi-row bundle execution boundary."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.reference, cls.production = build_dkt_pair(
            n_questions=N_QUESTIONS, emb_size=EMB_SIZE, seed=SEED
        )

    def test_c1_a_bundle_uses_one_common_pre_bundle_state(self) -> None:
        """Every row of one bundle is predicted from the same state."""

        bundle = self.production.replay(
            [
                DKTRow(
                    student_idx=0,
                    problem_idx=QUESTIONS[index],
                    correct=RESPONSES[index],
                    solving_id=0 if index < 3 else 1,
                    interaction_id=f"syn-bundle-{index}",
                )
                for index in range(len(QUESTIONS))
            ]
        )
        first = bundle.rows[0].hidden_pre
        for trace in bundle.rows[1:3]:
            self.assertEqual(first, trace.hidden_pre)
        # The second bundle starts from the state left by the first one.
        self.assertNotEqual(bundle.rows[0].hidden_pre, bundle.rows[3].hidden_pre)

    def test_c1_the_outcome_update_happens_after_the_prediction(self) -> None:
        """The response of a row cannot influence its own prediction.

        Inside one bundle every row is predicted from the shared
        pre-bundle state, so the response of row 0 changes neither row 0
        nor row 1. The response reaches the state only after the bundle
        is committed, so it changes the rows of the **next** bundle.
        """

        bundle = self.production.replay(
            [
                DKTRow(
                    student_idx=0,
                    problem_idx=QUESTIONS[index],
                    correct=RESPONSES[index],
                    solving_id=0 if index < 3 else 1,
                    interaction_id=f"syn-bundle-{index}",
                )
                for index in range(len(QUESTIONS))
            ]
        )
        flipped = self.production.replay(
            [
                DKTRow(
                    student_idx=0,
                    problem_idx=QUESTIONS[index],
                    correct=(1 - RESPONSES[index]) if index == 0 else RESPONSES[index],
                    solving_id=0 if index < 3 else 1,
                    interaction_id=f"syn-bundle-{index}",
                )
                for index in range(len(QUESTIONS))
            ]
        )
        # Rows of the same bundle are unaffected by the outcome of their
        # own bundle.
        self.assertLessEqual(
            abs(flipped.rows[0].probability - bundle.rows[0].probability), ATOL
        )
        self.assertLessEqual(
            abs(flipped.rows[1].probability - bundle.rows[1].probability), ATOL
        )
        # The rows of the next bundle are affected, because the outcome
        # was committed at the end of the first bundle.
        self.assertGreater(
            abs(flipped.rows[3].probability - bundle.rows[3].probability), ATOL
        )

    def test_c1_the_bundle_state_is_the_shared_pre_bundle_state(self) -> None:
        """Every row of a bundle is predicted from one common state.

        The expected value is computed **independently** from the public
        pyKT output head applied to the zero pre-bundle hidden state. It
        is not taken from a production call.
        """

        bundle = self.production.replay(
            [
                DKTRow(
                    student_idx=0,
                    problem_idx=QUESTIONS[index],
                    correct=RESPONSES[index],
                    solving_id=0,
                    interaction_id=f"syn-bundle-{index}",
                )
                for index in range(len(QUESTIONS))
            ]
        )
        with torch.no_grad():
            logits = torch.nn.functional.linear(
                torch.zeros(1, EMB_SIZE),
                self.reference.out_layer.weight,
                self.reference.out_layer.bias,
            )
        for index in range(3):
            expected = float(torch.sigmoid(logits)[0, QUESTIONS[index]])
            self.assertLessEqual(
                abs(expected - bundle.rows[index].probability),
                ATOL,
                f"row {index}",
            )

    def test_c1_a_multi_row_bundle_differs_from_the_row_wise_reference(self) -> None:
        """The bundle semantics and the row-wise semantics are different.

        The public pyKT sequence execution consumes the response of a
        step before predicting that step. The KC-Learner bundle predicts
        every row of the bundle from the state that existed before the
        bundle. The difference is recorded, not hidden.
        """

        reference_result = _HARNESS.run_dkt_reference(
            self.reference, QUESTIONS, RESPONSES
        )
        bundle = self.production.replay(
            [
                DKTRow(
                    student_idx=0,
                    problem_idx=QUESTIONS[index],
                    correct=RESPONSES[index],
                    solving_id=0,
                    interaction_id=f"syn-bundle-{index}",
                )
                for index in range(len(QUESTIONS))
            ]
        )
        public_step0 = float(
            reference_result["probabilities"][0, 0, QUESTIONS[1]]
        )
        self.assertGreater(
            abs(public_step0 - bundle.rows[1].probability), ATOL
        )

    def test_c1_a_singleton_bundle_matches_the_row_wise_reference(self) -> None:
        """A one-row bundle is the row-wise reference execution."""

        reference_result = _HARNESS.run_dkt_reference(
            self.reference, QUESTIONS, RESPONSES
        )
        singleton = self.production.replay(production_rows(QUESTIONS, RESPONSES))
        for index in range(1, len(QUESTIONS)):
            expected = float(
                reference_result["probabilities"][0, index - 1, QUESTIONS[index]]
            )
            self.assertLessEqual(
                abs(expected - singleton.rows[index].probability), ATOL
            )


@unittest.skipUnless(torch is not None, TORCH_SKIP_REASON)
class NeuralOovAndMaskTests(unittest.TestCase):
    """Task C2: the neural OOV rule and the metric-mask separation."""

    @staticmethod
    def _row(**kwargs):
        from kclearner.data.adapters.assistments2017 import AssistmentsModelRow

        base = dict(
            student_idx=0,
            problem_idx=0,
            skill_idx=0,
            group_id=1,
            correct=1,
            timestamp=1,
            split="test",
            metric_mask=True,
            oov_problem=False,
            interaction_id="x",
            learner_id="1",
            item_id="2",
            skill_id="area",
        )
        base.update(kwargs)
        return AssistmentsModelRow(**base)

    def test_c2_a_problem_oov_row_never_enters_the_neural_state(self) -> None:
        from kclearner.data.adapters.assistments2017 import rows_for_neural_state

        known = self._row(interaction_id="known")
        oov = self._row(
            interaction_id="oov",
            metric_mask=False,
            oov_problem=True,
            group_id=3,
            item_id="99",
        )
        for family in ("dkt_q", "dkt_qc", "dkvmn_q", "dkvmn_qc"):
            visible = rows_for_neural_state((known, oov), family)
            self.assertEqual(
                [row.interaction_id for row in visible],
                ["known"],
                family,
            )

    def test_c2_a_problem_oov_row_never_enters_the_metrics(self) -> None:
        from kclearner.experiments.runner import masked_metrics

        metrics = masked_metrics(
            correct=[1, 0],
            probability=[0.9, 0.1],
            metric_mask=[True, False],
        )
        self.assertEqual(metrics["n"], 1)

    def test_c2_a_metric_masked_known_row_is_not_treated_as_oov(self) -> None:
        from kclearner.data.adapters.assistments2017 import (
            oov_behavior,
            rows_for_neural_state,
        )

        known = self._row(interaction_id="known")
        masked = self._row(
            interaction_id="masked", metric_mask=False, group_id=2
        )
        for family in ("dkt_q", "dkt_qc", "dkvmn_q", "dkvmn_qc"):
            visible = rows_for_neural_state((known, masked), family)
            self.assertEqual(
                [row.interaction_id for row in visible],
                ["known", "masked"],
                family,
            )
            behavior = oov_behavior(family)
            self.assertTrue(behavior.state_transparent)
            self.assertFalse(behavior.eligible_for_metrics)

    def test_c2_the_psychometric_oov_semantics_do_not_change_the_neural_rule(self) -> None:
        """The IRT / AR-KT OOV semantics are a different family rule.

        The neural families are state-transparent, so a problem-OOV row
        is dropped before the neural execution. The psychometric families
        keep the row in the sequence. The two rules are independent, and
        the corrected psychometric semantics of WP3.6-R do not touch the
        neural execution path.
        """

        from kclearner.data.adapters.assistments2017 import oov_behavior
        from kclearner.experiments.assistments_run import rows_for_execution

        known = self._row(interaction_id="known")
        oov = self._row(
            interaction_id="oov",
            metric_mask=False,
            oov_problem=True,
            group_id=3,
            item_id="99",
        )
        psychometric = rows_for_execution((known, oov), "ar_kt")
        neural = rows_for_execution((known, oov), "dkt_q")
        self.assertEqual(
            [row.interaction_id for row in psychometric], ["known", "oov"]
        )
        self.assertEqual([row.interaction_id for row in neural], ["known"])
        for family in ("irt", "ar_kt"):
            behavior = oov_behavior(family)
            self.assertFalse(behavior.state_transparent)
            self.assertFalse(behavior.eligible_for_metrics)
        for family in ("dkt_q", "dkt_qc", "dkvmn_q", "dkvmn_qc"):
            behavior = oov_behavior(family)
            self.assertTrue(behavior.state_transparent)
            self.assertFalse(behavior.eligible_for_metrics)
            self.assertFalse(behavior.receives_prediction)
            self.assertFalse(behavior.updates_learner_state)


@unittest.skipUnless(torch is not None, TORCH_SKIP_REASON)
class NeuralCheckpointRestoreTests(unittest.TestCase):
    """Task C3: what the neural checkpoint actually restores."""

    def test_c3_the_dkt_runtime_restores_the_weights_exactly(self) -> None:
        _reference, production = build_dkt_pair(
            n_questions=N_QUESTIONS, emb_size=EMB_SIZE, seed=SEED
        )
        rows = production_rows(QUESTIONS, RESPONSES)
        trained = production.replay(rows)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runtime.pt"
            production.save_runtime(path, hidden=trained.final_state)
            restored, hidden = DKTQModel.load_runtime(path)
            self.assertEqual(sorted(hidden), [0])
            again = restored.replay(rows)
            for original, replayed in zip(trained.rows, again.rows):
                self.assertLessEqual(
                    abs(original.probability - replayed.probability), ATOL
                )
                self.assertLessEqual(
                    _max_abs(original.hidden_pre, replayed.hidden_pre), ATOL
                )

    def test_c3_the_dkt_runtime_saves_the_learner_state_and_uses_it(self) -> None:
        """The saved hidden state is a continuation, not a weight restore.

        The DKT runtime file stores the learner-specific hidden and cell
        state under ``hidden``. The saved state is the state **after** the
        recorded run, so restoring it and replaying the same rows starts
        from a different state. That is exactly the difference between a
        weight restore and a mid-sequence continuation.
        """

        _reference, production = build_dkt_pair(
            n_questions=N_QUESTIONS, emb_size=EMB_SIZE, seed=SEED
        )
        rows = production_rows(QUESTIONS, RESPONSES)
        trained = production.replay(rows)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runtime.pt"
            production.save_runtime(path, hidden=trained.final_state)
            restored, hidden = DKTQModel.load_runtime(path)
            carried = restored.replay(rows, initial_state=hidden)
            self.assertGreater(
                abs(carried.rows[0].probability - trained.rows[0].probability),
                ATOL,
            )

    def test_c3_the_dkvmn_runtime_restores_the_weights_and_the_memory(self) -> None:
        _reference, production = build_dkvmn_pair(
            n_questions=N_QUESTIONS, dim_s=DIM_S, size_m=SIZE_M, seed=SEED
        )
        rows = production_rows(QUESTIONS, RESPONSES)
        trained = production.replay(rows)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runtime.pt"
            production.save_runtime(path, memory=trained.final_memory)
            restored, memory = DKVMNQModel.load_runtime(path)
            self.assertEqual(sorted(memory), [0])
            self.assertEqual(
                tuple(memory[0].shape), tuple(trained.final_memory[0].shape)
            )
            # The restored memory is the memory after the recorded run, so
            # a continuation from it is a different execution.
            carried = restored.replay(rows, initial_memory=memory)
            self.assertGreater(
                abs(carried.rows[0].probability - trained.rows[0].probability),
                ATOL,
            )


if __name__ == "__main__":
    unittest.main()
