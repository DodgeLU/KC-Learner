"""DKT segmentation and, when torch/pyKT exist, causal wrapper checks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import neural_device_support as support

from kclearner.models.dkt import DKTQModel, DKTQCModel, DKTRow
from kclearner.models.neural_runs import learner_solving_runs

try:
    import torch
    from pykt.models.dkt import DKT as _DKT  # noqa: F401

    HAS_BACKEND = True
except Exception:
    HAS_BACKEND = False


def _row(student, problem, correct, solving, tags=(), name=""):
    return DKTRow(student, problem, correct, solving, tags, name)


class NeuralRunTests(unittest.TestCase):
    def test_other_learners_do_not_split_a_run(self) -> None:
        students = [1, 0, 0, 1]
        solving = [5, 1, 1, 5]
        runs = learner_solving_runs(students, solving)
        by_learner = {}
        for run in runs:
            by_learner.setdefault(run.learner_index, []).append(run)
        self.assertEqual(len(by_learner[1]), 1)
        self.assertEqual(by_learner[1][0].row_positions, (0, 3))
        self.assertEqual(by_learner[0][0].row_positions, (1, 2))

    def test_reappearing_solving_id_is_a_new_run(self) -> None:
        runs = learner_solving_runs([0, 0, 0], [1, 2, 1])
        self.assertEqual(len(runs), 3)
        self.assertEqual(runs[0].solving_id, 1)
        self.assertEqual(runs[2].solving_id, 1)
        self.assertEqual(runs[0].row_positions, (0,))
        self.assertEqual(runs[2].row_positions, (2,))


@unittest.skipUnless(HAS_BACKEND, "torch and pykt-toolkit are not importable")
class DKTBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def _sequence(self) -> list[DKTRow]:
        return [
            _row(1, 0, 1, 5, (0, 1, 0), "a"),
            _row(0, 0, 1, 1, (1,), "b"),
            _row(0, 1, 0, 1, (1, 1), "c"),
            _row(1, 1, 0, 5, (), "d"),
            _row(0, 0, 1, 2, (2,), "e"),
            _row(0, 2, 1, 1, (0,), "f"),
        ]

    def test_runs_and_shared_pre_state(self) -> None:
        model = DKTQModel(4, emb_size=8, dropout=0.1)
        result = model.replay(self._sequence())
        learner0 = [row for row in result.rows if row.learner_index == 0]
        self.assertEqual(learner0[0].hidden_pre, learner0[1].hidden_pre)
        self.assertNotEqual(learner0[0].run_id, learner0[2].run_id)
        self.assertEqual(learner0[0].solving_id, learner0[-1].solving_id)
        self.assertNotEqual(learner0[0].run_id, learner0[-1].run_id)
        learner1 = [row for row in result.rows if row.learner_index == 1]
        self.assertEqual(len({row.run_id for row in learner1}), 1)
        self.assertEqual(learner1[0].hidden_pre, learner1[1].hidden_pre)

    def test_q_ignores_kc_and_current_label_does_not_change_its_score(self) -> None:
        base = [
            _row(0, 0, 1, 1, (0,), "p"),
            _row(0, 1, 0, 2, (1, 1), "q"),
        ]
        flipped_tags = [
            _row(0, 0, 1, 1, (3, 3, 1), "p"),
            _row(0, 1, 0, 2, (), "q"),
        ]
        flipped_label = [
            _row(0, 0, 0, 1, (0,), "p"),
            _row(0, 1, 0, 2, (1, 1), "q"),
        ]
        torch.manual_seed(0)
        model = DKTQModel(4, emb_size=8)
        original = model.replay(base)
        tagged = model.replay(flipped_tags)
        relabeled = model.replay(flipped_label)
        self.assertEqual(
            [row.probability for row in original.rows],
            [row.probability for row in tagged.rows],
        )
        self.assertEqual(original.rows[0].probability, relabeled.rows[0].probability)
        self.assertNotEqual(original.rows[1].probability, relabeled.rows[1].probability)

    def test_qc_keeps_duplicate_tokens_and_zero_missing_kc(self) -> None:
        torch.manual_seed(0)
        model = DKTQCModel(4, n_concepts=4, emb_size=8)
        with torch.no_grad():
            weight = model.backend.concept_interaction_emb.weight
            weight.copy_(torch.arange(weight.numel(), dtype=torch.float32).reshape_as(weight))
        duplicated = model.replay([_row(0, 0, 1, 1, (0, 1, 0), "d")])
        unique = model.replay([_row(0, 0, 1, 1, (0, 1), "u")])
        missing = model.replay([_row(0, 0, 1, 1, (), "m")])
        q_only = DKTQModel(4, emb_size=8)
        q_only.backend.load_state_dict(
            {
                key: value
                for key, value in model.backend.state_dict().items()
                if key in q_only.backend.state_dict()
            },
            strict=False,
        )
        q_trace = q_only.replay([_row(0, 0, 1, 1, (), "m")])
        self.assertNotEqual(
            duplicated.rows[0].kc_contribution_checksum,
            unique.rows[0].kc_contribution_checksum,
        )
        self.assertEqual(missing.rows[0].kc_contribution_checksum, 0.0)
        self.assertEqual(missing.rows[0].probability, q_trace.rows[0].probability)
        self.assertEqual(len(duplicated.rows), 1)

    def test_checkpoint_continuation_matches_uninterrupted_replay(self) -> None:
        torch.manual_seed(0)
        model = DKTQCModel(4, n_concepts=3, emb_size=8)
        rows = self._sequence()
        full = model.replay(rows)
        prefix = model.replay(rows[:4])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dkt.pt"
            model.save_runtime(path, prefix.final_state)
            restored, hidden = DKTQCModel.load_runtime(path)
        suffix = restored.replay(rows[4:], initial_state=hidden)
        self.assertEqual(
            [row.probability for row in full.rows[4:]],
            [row.probability for row in suffix.rows],
        )
        self.assertEqual(
            [row.logit for row in full.rows[4:]],
            [row.logit for row in suffix.rows],
        )

    def test_cuda_replay_and_continuation(self) -> None:
        import torch

        device = support.torch_device(self, "DKT CUDA replay")
        sequence = support.rows()
        cut = 5
        for name, factory in support.variants():
            if not name.startswith("dkt"):
                continue
            with self.subTest(variant=name):
                torch.manual_seed(42)
                model = factory()
                model.backend.to(device)
                full = support.replay(model, sequence)
                probabilities = [row.probability for row in full.rows]
                self.assertEqual(len(probabilities), len(sequence))
                self.assertTrue(all(p == p and 0.0 <= p <= 1.0 for p in probabilities))
                self.assertEqual(
                    {parameter.device.type for parameter in model.backend.parameters()},
                    {"cuda"},
                )
                prefix = support.replay(model, sequence[:cut])
                suffix = support.replay(
                    model, sequence[cut:], support.final_state(model, prefix)
                )
                torch.testing.assert_close(
                    torch.tensor([row.probability for row in suffix.rows]),
                    torch.tensor([row.probability for row in full.rows[cut:]]),
                    atol=0.0,
                    rtol=0.0,
                )

    def test_cuda_same_checkpoint_matches_cpu(self) -> None:
        import torch

        device = support.torch_device(self, "DKT cross-device numerics")
        sequence = support.rows()
        for name, factory in support.variants():
            if not name.startswith("dkt"):
                continue
            with self.subTest(variant=name):
                torch.manual_seed(11)
                cuda_model = factory()
                cpu_model = factory()
                cpu_model.backend.load_state_dict(cuda_model.backend.state_dict())
                cpu_out = cpu_model.replay(sequence)
                cuda_model.backend.to(device)
                cuda_out = cuda_model.replay(sequence)
                self.assertEqual(len(cuda_out.rows), len(cpu_out.rows))
                torch.testing.assert_close(
                    torch.tensor([row.probability for row in cuda_out.rows]),
                    torch.tensor([row.probability for row in cpu_out.rows]),
                    atol=support.PREDICTION_ATOL,
                    rtol=support.PREDICTION_RTOL,
                )
                for cuda_tensor, cpu_tensor in zip(
                    support.state_tensors(cuda_model, support.final_state(cuda_model, cuda_out)),
                    support.state_tensors(cpu_model, support.final_state(cpu_model, cpu_out)),
                ):
                    self.assertEqual(cuda_tensor.shape, cpu_tensor.shape)
                    torch.testing.assert_close(
                        cuda_tensor.cpu(),
                        cpu_tensor,
                        atol=support.STATE_ATOL,
                        rtol=support.STATE_RTOL,
                    )

    def test_checkpoint_is_device_portable(self) -> None:
        import torch

        device = support.torch_device(self, "DKT checkpoint portability")
        sequence = support.rows()
        for name, factory in support.variants():
            if not name.startswith("dkt"):
                continue
            with self.subTest(variant=name):
                torch.manual_seed(23)
                model = factory()
                model.backend.to(device)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "runtime.pt"
                    model.save_runtime(path, support.final_state(model, support.replay(model, sequence[:2])))
                    restored, state = type(model).load_runtime(path)
                restored.backend.to(torch.device("cpu"))
                result = support.replay(restored, sequence[2:], state)
                self.assertEqual(len(result.rows), len(sequence[2:]))
                self.assertTrue(all(0.0 <= row.probability <= 1.0 for row in result.rows))
