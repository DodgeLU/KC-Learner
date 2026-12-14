"""WP3.7-A: matched backend parity against the public pyKT Q-only models.

This module provides an **independent, public** correctness reference for
the two question-only neural families:

* **DKT-Q** is compared against the public ``pykt.models.dkt.DKT``;
* **DKVMN-Q** is compared against the public ``pykt.models.dkvmn.DKVMN``.

Scope and honesty statement
----------------------------

KC-Learner's DKT-Q and DKVMN-Q are **thin wrappers over the very same
public pyKT modules**. This module therefore establishes
*wrapper / backend execution parity*: that the KC-Learner execution path
produces the same per-interaction predictions and the same observable
states as the public pyKT implementation under a matched setup. It is
**not** a proof of the correctness of the DKT or DKVMN algorithm against a
second independent mathematical implementation.

Every expected value is produced by **executing the public pyKT model**.
No expected value is copied from a KC-Learner production output.

No real dataset, no private project, no checkpoint, no TEST split.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

from optional_dependencies import TORCH_SKIP_REASON, module_present

if module_present("torch"):
    import torch
else:  # torch is an optional extra; the parity harness needs it.
    torch = None

# The harness is a test-local helper, not a package module.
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
dkt_reference_hidden = _HARNESS.dkt_reference_hidden
dkt_reference_interaction_input = _HARNESS.dkt_reference_interaction_input
dkt_reference_prediction = _HARNESS.dkt_reference_prediction
dkvmn_reference_attention = _HARNESS.dkvmn_reference_attention
dkvmn_reference_memory = _HARNESS.dkvmn_reference_memory
dkvmn_reference_read = _HARNESS.dkvmn_reference_read
dkvmn_production_steps = _HARNESS.dkvmn_production_steps
environment_facts = _HARNESS.environment_facts
mutant_wrong_memory_timing = _HARNESS.mutant_wrong_memory_timing
mutant_wrong_prediction_alignment = _HARNESS.mutant_wrong_prediction_alignment
mutant_wrong_response_encoding = _HARNESS.mutant_wrong_response_encoding
production_rows = _HARNESS.production_rows
pykt_distribution_requirements = _HARNESS.pykt_distribution_requirements
pykt_distribution_version = _HARNESS.pykt_distribution_version
pykt_import_origin = _HARNESS.pykt_import_origin
pykt_module_origin = _HARNESS.pykt_module_origin
pykt_origin_is_outside_repository = _HARNESS.pykt_origin_is_outside_repository
run_dkt_reference = _HARNESS.run_dkt_reference
run_dkvmn_reference = _HARNESS.run_dkvmn_reference

#: The declared tolerance for CPU float32 comparisons.
ATOL = 1e-6
RTOL = 1e-6

SEED = 20261130
N_QUESTIONS = 5
EMB_SIZE = 8
DIM_S = 6
SIZE_M = 4

#: Several question ids, a repeated item, and both response outcomes.
QUESTIONS = [0, 1, 2, 1, 3]
RESPONSES = [1, 0, 1, 1, 0]


def _max_abs(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(left) - np.asarray(right))))


@unittest.skipUnless(torch is not None, TORCH_SKIP_REASON)
class PublicPyKTAvailabilityTests(unittest.TestCase):
    """Task A: the public pyKT reference is real and is the expected one."""

    def test_a_the_public_pykt_distribution_is_installed(self) -> None:
        version = pykt_distribution_version()
        self.assertTrue(version)
        self.assertRegex(version, r"^\d+\.\d+")

    def test_a_the_reference_is_the_installed_public_distribution(self) -> None:
        origin = Path(pykt_import_origin())
        self.assertEqual(origin.name, "__init__.py")
        self.assertEqual(origin.parent.name, "pykt")
        self.assertTrue(
            pykt_origin_is_outside_repository(),
            "the imported pykt must not be a local copy inside the repository",
        )

    def test_a_the_reference_modules_are_the_public_ones(self) -> None:
        for module, filename in (
            ("pykt.models.dkt", "dkt.py"),
            ("pykt.models.dkvmn", "dkvmn.py"),
        ):
            origin = Path(pykt_module_origin(module))
            self.assertEqual(origin.name, filename)
            self.assertEqual(origin.parent.name, "models")
            self.assertEqual(origin.parent.parent.name, "pykt")

    def test_a_the_declared_dependencies_are_present(self) -> None:
        requirements = pykt_distribution_requirements()
        self.assertTrue(requirements)
        joined = " ".join(requirements).lower()
        self.assertIn("torch", joined)
        self.assertIn("numpy", joined)

    def test_a_the_environment_is_cpu_float32(self) -> None:
        facts = environment_facts()
        self.assertEqual(facts["device"], "cpu")
        self.assertEqual(str(torch.get_default_dtype()), "torch.float32")
        self.assertFalse(torch.cuda.is_available())


@unittest.skipUnless(torch is not None, TORCH_SKIP_REASON)
class DKTQBackendParityTests(unittest.TestCase):
    """Task B: matched DKT-Q parity against the public pyKT DKT."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.reference, cls.production = build_dkt_pair(
            n_questions=N_QUESTIONS, emb_size=EMB_SIZE, seed=SEED
        )
        cls.reference_result = run_dkt_reference(
            cls.reference, QUESTIONS, RESPONSES
        )
        cls.rows = production_rows(QUESTIONS, RESPONSES)
        cls.replay = cls.production.replay(cls.rows)

    def test_b_the_two_sides_share_one_weight_state_dict(self) -> None:
        reference_state = self.reference.state_dict()
        production_state = self.production.backend.state_dict()
        self.assertEqual(sorted(reference_state), sorted(production_state))
        for key, value in reference_state.items():
            self.assertTrue(
                torch.equal(value, production_state[key]), key
            )

    def test_b_the_question_response_encoding_matches(self) -> None:
        """The public pyKT LSTM input must equal the KC-Learner input."""

        for index in range(len(QUESTIONS)):
            public_input = dkt_reference_interaction_input(
                self.reference_result, index
            )
            interaction = (
                int(QUESTIONS[index]) + N_QUESTIONS * int(RESPONSES[index])
            )
            expected = (
                self.production.backend.interaction_emb.weight[interaction]
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            self.assertLessEqual(
                _max_abs(public_input, expected), ATOL, f"step {index}"
            )

    def test_b_the_predictions_match_the_public_reference(self) -> None:
        """Row t is compared with the public prediction of step t - 1."""

        self.assertEqual(len(self.replay.rows), len(QUESTIONS))
        for index in range(1, len(QUESTIONS)):
            expected = dkt_reference_prediction(
                self.reference_result, QUESTIONS, RESPONSES, index
            )
            self.assertLessEqual(
                abs(expected - self.replay.rows[index].probability),
                ATOL,
                f"row {index}",
            )

    def test_b_the_hidden_state_matches_the_public_reference(self) -> None:
        for index in range(1, len(QUESTIONS)):
            expected = dkt_reference_hidden(self.reference_result, index)
            actual = np.asarray(self.replay.rows[index].hidden_pre)
            self.assertEqual(expected.shape, actual.shape)
            self.assertLessEqual(
                _max_abs(expected, actual), ATOL, f"row {index}"
            )

    def test_b_the_first_row_has_no_public_counterpart(self) -> None:
        """The first interaction predicts from an empty history.

        The public pyKT sequence API always consumes the response of the
        same time step, so it has no output for a first question that is
        predicted from an empty history. The mismatch is recorded, not
        hidden.
        """

        with self.assertRaises(IndexError):
            dkt_reference_prediction(
                self.reference_result, QUESTIONS, RESPONSES, 0
            )
        # The production row still exists and is a well-defined number.
        self.assertIsInstance(self.replay.rows[0].probability, float)

    def test_b_the_multi_step_execution_is_matched(self) -> None:
        """Every step of the matched sequence is compared."""

        compared = 0
        for index in range(1, len(QUESTIONS)):
            expected = dkt_reference_prediction(
                self.reference_result, QUESTIONS, RESPONSES, index
            )
            actual = self.replay.rows[index].probability
            self.assertLessEqual(abs(expected - actual), ATOL)
            compared += 1
        self.assertEqual(compared, len(QUESTIONS) - 1)


@unittest.skipUnless(torch is not None, TORCH_SKIP_REASON)
class DKVMNQBackendParityTests(unittest.TestCase):
    """Task C: matched DKVMN-Q parity against the public pyKT DKVMN."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.reference, cls.production = build_dkvmn_pair(
            n_questions=N_QUESTIONS, dim_s=DIM_S, size_m=SIZE_M, seed=SEED
        )
        cls.reference_result = run_dkvmn_reference(
            cls.reference, QUESTIONS, RESPONSES
        )
        cls.rows = production_rows(QUESTIONS, RESPONSES)
        cls.replay = cls.production.replay(cls.rows)

    def test_c_the_two_sides_share_one_weight_state_dict(self) -> None:
        reference_state = self.reference.state_dict()
        production_state = self.production.backend.state_dict()
        self.assertEqual(sorted(reference_state), sorted(production_state))
        for key, value in reference_state.items():
            self.assertTrue(torch.equal(value, production_state[key]), key)

    def test_c_the_prediction_and_memory_match_the_public_reference(self) -> None:
        for index in range(len(QUESTIONS)):
            expected_probability = float(
                self.reference_result["probabilities"][0, index]
            )
            self.assertLessEqual(
                abs(expected_probability - self.replay.rows[index].probability),
                ATOL,
                f"row {index}",
            )
            expected_attention = dkvmn_reference_attention(
                self.reference_result, index
            )
            self.assertLessEqual(
                abs(
                    float(expected_attention.sum())
                    - self.replay.rows[index].attention_checksum
                ),
                ATOL,
                f"row {index}",
            )
            expected_read = dkvmn_reference_read(self.reference_result, index)
            self.assertLessEqual(
                abs(float(expected_read.sum()) - self.replay.rows[index].read_checksum),
                ATOL,
                f"row {index}",
            )
            expected_memory = dkvmn_reference_memory(self.reference_result, index)
            self.assertLessEqual(
                abs(
                    float(expected_memory.sum())
                    - self.replay.rows[index].memory_checksum
                ),
                ATOL,
                f"row {index}",
            )

    def test_c_the_final_memory_matches_the_public_reference(self) -> None:
        expected = (
            self.reference_result["memory_stack"][0, -1].detach().float().cpu().numpy()
        )
        steps = dkvmn_production_steps(
            self.production, QUESTIONS, RESPONSES
        )
        actual = steps[-1]["memory_after"]
        self.assertEqual(tuple(actual.shape), tuple(expected.shape))
        self.assertLessEqual(_max_abs(expected, actual), ATOL)

    def test_c_the_full_attention_read_and_memory_tensors_match(self) -> None:
        """The complete tensors, not only their checksums, are compared."""

        steps = dkvmn_production_steps(self.production, QUESTIONS, RESPONSES)
        for index in range(len(QUESTIONS)):
            expected_attention = dkvmn_reference_attention(
                self.reference_result, index
            )
            self.assertEqual(
                expected_attention.shape, steps[index]["attention"].shape
            )
            self.assertLessEqual(
                _max_abs(expected_attention, steps[index]["attention"]),
                ATOL,
                f"attention row {index}",
            )
            expected_read = dkvmn_reference_read(self.reference_result, index)
            self.assertLessEqual(
                _max_abs(expected_read, steps[index]["read"]),
                ATOL,
                f"read row {index}",
            )
            expected_memory = dkvmn_reference_memory(self.reference_result, index)
            self.assertLessEqual(
                _max_abs(expected_memory, steps[index]["memory_before"]),
                ATOL,
                f"memory row {index}",
            )

    def test_c_the_read_before_write_timing_is_verified(self) -> None:
        """The memory of step t is the memory before the write of step t."""

        for index in range(len(QUESTIONS) - 1):
            before = dkvmn_reference_memory(self.reference_result, index)
            after = dkvmn_reference_memory(self.reference_result, index + 1)
            self.assertFalse(
                np.allclose(before, after),
                "the write of a step must change the value memory",
            )
            wrong = mutant_wrong_memory_timing(self.reference_result, index)
            self.assertFalse(
                np.allclose(wrong, before),
                "a wrong read-after-write candidate must be distinguishable",
            )


@unittest.skipUnless(torch is not None, TORCH_SKIP_REASON)
class SensitivityTests(unittest.TestCase):
    """Task D: the comparisons must detect representative wrong candidates."""

    def test_d_a_wrong_response_encoding_is_detected(self) -> None:
        reference, production = build_dkt_pair(
            n_questions=N_QUESTIONS, emb_size=EMB_SIZE, seed=SEED
        )
        result = run_dkt_reference(reference, QUESTIONS, RESPONSES)
        rows = production_rows(QUESTIONS, RESPONSES)
        replay = production.replay(rows)
        correct = dkt_reference_prediction(result, QUESTIONS, RESPONSES, 1)
        wrong = mutant_wrong_response_encoding(reference, QUESTIONS, RESPONSES)
        self.assertGreater(abs(correct - wrong), ATOL)
        self.assertLessEqual(
            abs(correct - replay.rows[1].probability), ATOL
        )

    def test_d_a_wrong_prediction_alignment_is_detected(self) -> None:
        reference, production = build_dkt_pair(
            n_questions=N_QUESTIONS, emb_size=EMB_SIZE, seed=SEED
        )
        result = run_dkt_reference(reference, QUESTIONS, RESPONSES)
        rows = production_rows(QUESTIONS, RESPONSES)
        replay = production.replay(rows)
        correct = dkt_reference_prediction(result, QUESTIONS, RESPONSES, 1)
        wrong = mutant_wrong_prediction_alignment(result, QUESTIONS, RESPONSES)
        self.assertGreater(abs(correct - wrong), ATOL)
        self.assertLessEqual(
            abs(correct - replay.rows[1].probability), ATOL
        )


if __name__ == "__main__":
    unittest.main()
