"""Device selection and provenance of the neural evaluation path."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import neural_device_support as support

from kclearner.experiments.evaluate import _neural_scorer, _resolve_neural_device

try:
    import torch

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


_PROTOCOL = {
    "models": {
        "dkt_q": {
            "family": "dkt",
            "kc_aware": False,
            "deterministic": True,
            "provenance_seed": 42,
            "recipe": {
                "emb_size": 8,
                "hidden_size": 8,
                "dropout": 0.0,
                "learning_rate": 0.001,
            },
        }
    }
}
_SIZES = {"learner_count": 2, "item_count": 4, "kc_count": 3, "vocab": None}


@unittest.skipUnless(HAS_TORCH, "torch/pyKT are not importable")
class NeuralEvaluationDeviceTests(unittest.TestCase):
    def test_default_device_is_the_historical_cpu_path(self) -> None:
        self.assertIsNone(_resolve_neural_device("dkt_q", None))

    def test_psychometric_model_stays_on_cpu(self) -> None:
        self.assertIsNone(_resolve_neural_device("irt", "cuda"))
        self.assertIsNone(_resolve_neural_device("ar_kt", "cuda"))

    def test_unavailable_cuda_request_fails_instead_of_falling_back(self) -> None:
        from kclearner.experiments.neural_training import DeviceError

        original = torch.cuda.is_available
        torch.cuda.is_available = lambda: False
        try:
            with self.assertRaises(DeviceError):
                _resolve_neural_device("dkt_q", "cuda")
        finally:
            torch.cuda.is_available = original

    def _scorer(self, device):
        from kclearner.experiments.neural_training import CHECKPOINT_FORMAT
        from kclearner.models.dkt import DKTQModel

        torch.manual_seed(0)
        model = DKTQModel(4, emb_size=8, dropout=0.0)
        directory = tempfile.TemporaryDirectory()
        path = Path(directory.name) / "checkpoint.pt"
        torch.save(
            {"format_id": CHECKPOINT_FORMAT, "state_dict": model.backend.state_dict()},
            path,
        )
        rows = support.rows()
        scored_rows = rows[6:]
        scorer = _neural_scorer(
            _PROTOCOL, "dkt_q", 42, _SIZES, path, rows[:4], rows[4:6], device=device
        )
        # The scorer closes over the model it built; read it back by name.
        closure = dict(
            zip(scorer.__code__.co_freevars, (cell.cell_contents for cell in scorer.__closure__))
        )
        return directory, closure["built"], scorer, scored_rows

    def test_default_evaluation_runs_on_cpu(self) -> None:
        directory, built, scorer, rows = self._scorer(None)
        with directory:
            metrics = scorer(rows, [True] * len(rows))
        self.assertIsNotNone(metrics)
        self.assertEqual(next(built.backend.parameters()).device.type, "cpu")

    def test_explicit_cuda_moves_the_neural_backend(self) -> None:
        device = support.torch_device(self, "neural evaluation device")
        directory, built, scorer, rows = self._scorer(device)
        with directory:
            metrics = scorer(rows, [True] * len(rows))
        self.assertIsNotNone(metrics)
        self.assertEqual(next(built.backend.parameters()).device, device)


if __name__ == "__main__":
    unittest.main()
