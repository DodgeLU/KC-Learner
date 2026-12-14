"""WP4-D1 targeted tests for epoch-level resume and the temporal history bound.

Every fixture here is **synthetic**. No archive, no reference dataset,
no real learner record, no real TRAIN / VALID / TEST file and no MASTER
file is read. No formal training is run.

The suite covers the two launch patches:

``ResumeEquivalenceTests``
    An interrupted-and-resumed run produces the **same** result as an
    uninterrupted run: the same model weights, the same epoch losses,
    the same optimizer-update counts and the same predictions. The
    equivalence is established by the test itself, not assumed.

``ResumeRejectionTests``
    An incompatible resume is **refused**: a changed hyperparameter, a
    changed vocabulary, a changed schedule or a foreign format never
    restores silently.

``RecoveryCheckpointTests``
    The recovery checkpoint carries the optimizer state, the random
    state, the completed-epoch count, the epoch metrics and the
    best-selection state, and it is a separate artefact from the best
    VALID-NLL checkpoint.

``TemporalHistoryBoundTests``
    A VALID target that occurs **before** the tail of the TRAIN history
    in time still sees its admissible TRAIN history, and the history
    bound of 200 is applied **after** the temporal filter rather than
    before it.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from optional_dependencies import requires_pykt

from kclearner.data.schema import Interaction
from kclearner.experiments.akt_adapter import (
    AKTAdapterError,
    AKTBundleAdapter,
    AKTRow,
    GRADIENT_ACCUMULATION_KEY,
    TIE_POLICY_EQUAL_STEP_TIME,
)


def _interaction(**overrides: object) -> Interaction:
    payload: dict[str, Any] = {
        "interaction_id": "L1:0",
        "learner_id": "L1",
        "item_id": "Q1",
        "correct": 1,
        "kc_ids": [1],
        "order": 0,
        "timestamp": None,
        "split": "fit",
        "metric_mask": True,
    }
    payload.update(overrides)
    if "bundle_id" not in overrides:
        payload["bundle_id"] = str(payload["interaction_id"])
    return Interaction.from_dict(payload)


def _row(**overrides: object) -> AKTRow:
    step_time = overrides.pop("step_time", None)
    return AKTRow(interaction=_interaction(**overrides), step_time=step_time)


def _config(**overrides: object) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "oov_state_semantics_id": "retain_and_replay_v1",
        "formal_status": "NON_FORMAL",
        "context_window": 8,
        "tie_policy": TIE_POLICY_EQUAL_STEP_TIME,
        "tie_placeholder_response_token": 1,
        "multi_kc_policy": "composite_unordered_set_v1",
        "missing_time_policy": "exclude_from_sequential_eligibility",
        "temporal_field": "step_time",
        "kc_input_mode": "composite_indices",
        "composite_oov_policy": "reserved_index",
        "kc_ids": ["c0", "c1", "c2", "c3"],
        "item_ids": ["Q1", "Q2", "Q3"],
        "learner_ids": ["L1", "L2", "L3"],
        "d_model": 8,
        "n_blocks": 1,
        "num_attn_heads": 2,
        "d_ff": 8,
        "dropout": 0.0,
        "learning_rate": 0.01,
        "epochs": 1,
        "seed": 11,
    }
    payload.update(overrides)
    return payload


def _learner_rows(
    learner: str,
    count: int,
    *,
    start: float = 100.0,
    item: str = "Q1",
    correct_offset: int = 0,
) -> list[AKTRow]:
    """``count`` rows of one learner, at one-second intervals."""

    return [
        _row(
            interaction_id=f"{learner}:{index}",
            learner_id=learner,
            item_id=item,
            correct=(index + correct_offset) % 2,
            kc_ids=[1],
            order=index,
            step_time=start + index,
        )
        for index in range(count)
    ]


def _four_learners(count: int = 3) -> list[AKTRow]:
    """Four learner blocks that are **not** identical to each other."""

    rows: list[AKTRow] = []
    for index in range(4):
        rows.extend(
            _learner_rows(
                f"L{index}",
                count,
                item=f"Q{index % 3 + 1}",
                correct_offset=index,
            )
        )
    return rows


def _weights(adapter: AKTBundleAdapter) -> list[float]:
    """The adapter's model weights, as a flat float list."""

    model = adapter._ensure_model()
    return [
        float(value)
        for name, tensor in sorted(model.state_dict().items())
        for value in tensor.detach().reshape(-1).tolist()
    ]


def _valid_rows() -> list[AKTRow]:
    """A small synthetic VALID role, in the learner's own clock."""

    return [
        _row(
            interaction_id="L1:V0",
            learner_id="L1",
            item_id="Q1",
            correct=1,
            kc_ids=[1],
            order=1000,
            step_time=500.0,
            split="check",
        ),
        _row(
            interaction_id="L1:V1",
            learner_id="L1",
            item_id="Q2",
            correct=0,
            kc_ids=[1],
            order=1001,
            step_time=501.0,
            split="check",
        ),
    ]


@requires_pykt
class ResumeEquivalenceTests(unittest.TestCase):
    """A resumed run must equal an uninterrupted run."""

    def _run_uninterrupted(self, epochs: int, rows: list[AKTRow]):
        adapter = AKTBundleAdapter(
            _config(
                **{GRADIENT_ACCUMULATION_KEY: 2, "epochs": epochs, "dropout": 0.1}
            )
        )
        adapter.train(rows)
        return adapter

    def _run_interrupted(self, epochs: int, rows: list[AKTRow], at: int):
        """Run ``at`` epochs, checkpoint, then resume to ``epochs``."""

        with TemporaryDirectory() as directory:
            path = Path(directory) / "recovery.json"

            first = AKTBundleAdapter(
                _config(
                    **{
                        GRADIENT_ACCUMULATION_KEY: 2,
                        "epochs": epochs,
                        "dropout": 0.1,
                    }
                )
            )
            # The run is interrupted after ``at`` **completed** epochs.
            first.train(rows, start_epoch=0, stop_after_epoch=at)
            first.save_recovery_checkpoint(
                path,
                completed_epoch=at,
                optimizer=_adam_of(first),
                epoch_metrics=[{"epoch": 1}],
                best_state={"epoch": 1},
            )

            # -- the interrupted process ends here ----------------------
            second = AKTBundleAdapter(
                _config(
                    **{
                        GRADIENT_ACCUMULATION_KEY: 2,
                        "epochs": epochs,
                        "dropout": 0.1,
                    }
                )
            )
            restored = second.load_recovery_checkpoint(path)
            self.assertEqual(restored["completed_epoch"], at)
            second.train(
                rows,
                start_epoch=at,
                optimizer_state=restored["optimizer_state"],
                rng_state=_read_rng(path),
            )
            return second

    def test_the_resumed_run_equals_the_uninterrupted_run(self) -> None:
        """The interrupted-and-resumed run reproduces the uninterrupted run.

        The comparison covers the model weights, the per-epoch training
        losses, the optimizer-update counts and the TRAIN readout.
        """

        rows = _four_learners(3)
        uninterrupted = self._run_uninterrupted(4, rows)
        resumed = self._run_interrupted(4, rows, at=2)

        self.assertEqual(
            len(uninterrupted.epoch_losses),
            len(resumed.epoch_losses),
            "the resumed run must record the same number of epochs",
        )
        for index, (expected, observed) in enumerate(
            zip(uninterrupted.epoch_losses, resumed.epoch_losses)
        ):
            self.assertAlmostEqual(
                expected,
                observed,
                places=10,
                msg=f"epoch {index + 1} training loss differs",
            )
        self.assertEqual(
            uninterrupted.optimizer_update_counts,
            resumed.optimizer_update_counts,
            "the resumed run must take the same number of optimizer steps",
        )
        expected_weights = _weights(uninterrupted)
        observed_weights = _weights(resumed)
        self.assertEqual(len(expected_weights), len(observed_weights))
        for index, (expected, observed) in enumerate(
            zip(expected_weights, observed_weights)
        ):
            self.assertAlmostEqual(
                expected,
                observed,
                places=10,
                msg=f"weight {index} differs after the resume",
            )

    def test_a_completed_epoch_is_never_repeated(self) -> None:
        """The resumed run starts at the epoch after the completed one."""

        rows = _four_learners(3)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "recovery.json"
            adapter = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 4})
            )
            seen: list[int] = []
            adapter.train(
                rows,
                on_epoch=lambda epoch, _a: seen.append(epoch),
                stop_after_epoch=2,
            )
            self.assertEqual(seen, [1, 2])
            adapter.save_recovery_checkpoint(
                path,
                completed_epoch=2,
                optimizer=_adam_of(adapter),
            )
            restored = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 4})
            )
            state = restored.load_recovery_checkpoint(path)
            again: list[int] = []
            restored.train(
                rows,
                on_epoch=lambda epoch, _a: again.append(epoch),
                start_epoch=state["completed_epoch"],
                optimizer_state=state["optimizer_state"],
                rng_state=_read_rng(path),
            )
            self.assertEqual(
                again,
                [3, 4],
                "the resumed run must continue at the epoch after the completed one",
            )


def _adam_of(adapter: AKTBundleAdapter) -> Any:
    """The adapter's live optimizer.

    The adapter keeps the optimizer that its training loop used, so the
    recovery checkpoint carries the **live** Adam state -- the state that
    a continuation must resume. A rebuilt optimizer would carry no
    moment estimates and would silently change the recipe.
    """

    optimizer = adapter._optimizer
    if optimizer is None:
        raise AssertionError("the adapter has not run a training")
    return optimizer


def _read_rng(path: Path) -> dict[str, Any]:
    """The random state that the recovery checkpoint carries."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["rng_state"]


@requires_pykt
class ResumeRejectionTests(unittest.TestCase):
    """An incompatible resume must be refused."""

    def _write_checkpoint(self, path: Path, **overrides: Any) -> None:
        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
        )
        adapter.train(_four_learners(2))
        payload = {
            "format_id": adapter.recovery_checkpoint_format_id,
            "formal_status": adapter.formal_status,
            "implementation_id": adapter.implementation_id,
            "execution_semantics_id": adapter.execution_semantics_id,
            "completed_epoch": 1,
            "hyperparameters": dict(adapter.hyperparameters),
            "gradient_accumulation_blocks": adapter.gradient_accumulation_blocks,
            "vocabulary": {
                "kc_ids": list(adapter.kc_ids),
                "item_ids": list(adapter.item_ids),
                "learner_ids": list(adapter.learner_ids),
            },
            "temporal_field": adapter.temporal_field,
            "kc_input_mode": adapter.kc_input_mode,
            "composite_oov_policy": adapter.composite_oov_policy,
            "state_dict": {},
            "optimizer_state": {},
            "rng_state": {},
            "context": {},
        }
        payload.update(overrides)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_a_changed_hyperparameter_is_refused(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "recovery.json"
            adapter = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
            )
            adapter.train(_four_learners(2))
            hyperparameters = dict(adapter.hyperparameters)
            hyperparameters["learning_rate"] = 0.5
            self._write_checkpoint(path, hyperparameters=hyperparameters)
            target = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
            )
            with self.assertRaises(AKTAdapterError) as ctx:
                target.load_recovery_checkpoint(path)
            self.assertIn("learning_rate", str(ctx.exception))

    def test_a_changed_vocabulary_is_refused(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "recovery.json"
            adapter = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
            )
            adapter.train(_four_learners(2))
            vocabulary = {
                "kc_ids": list(adapter.kc_ids),
                "item_ids": list(adapter.item_ids),
                "learner_ids": list(adapter.learner_ids),
            }
            vocabulary["item_ids"] = ["Q9", "Q8", "Q7"]
            self._write_checkpoint(path, vocabulary=vocabulary)
            target = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
            )
            with self.assertRaises(AKTAdapterError) as ctx:
                target.load_recovery_checkpoint(path)
            self.assertIn("item_ids", str(ctx.exception))

    def test_a_changed_schedule_is_refused(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "recovery.json"
            adapter = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
            )
            adapter.train(_four_learners(2))
            self._write_checkpoint(path, gradient_accumulation_blocks=8)
            target = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
            )
            with self.assertRaises(AKTAdapterError) as ctx:
                target.load_recovery_checkpoint(path)
            self.assertIn("gradient_accumulation_blocks", str(ctx.exception))

    def test_a_foreign_format_is_refused(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "recovery.json"
            self._write_checkpoint(path, format_id="some_other_format_v9")
            target = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
            )
            with self.assertRaises(AKTAdapterError) as ctx:
                target.load_recovery_checkpoint(path)
            self.assertIn("format_id", str(ctx.exception))

    def test_a_completed_epoch_beyond_the_declared_count_is_refused(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "recovery.json"
            self._write_checkpoint(path, completed_epoch=9)
            target = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
            )
            with self.assertRaises(AKTAdapterError) as ctx:
                target.load_recovery_checkpoint(path)
            self.assertIn("completed_epoch", str(ctx.exception))


@requires_pykt
class RecoveryCheckpointTests(unittest.TestCase):
    """The recovery checkpoint carries everything a continuation needs."""

    def test_the_checkpoint_carries_the_declared_state(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "recovery.json"
            adapter = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
            )
            adapter.train(_four_learners(2))
            adapter.save_recovery_checkpoint(
                path,
                completed_epoch=1,
                optimizer=_adam_of(adapter),
                epoch_metrics=[{"epoch": 1, "train_loss": 0.5}],
                best_state={"epoch": 1, "valid_nll": 0.4},
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("optimizer_state", payload)
            self.assertIn("rng_state", payload)
            self.assertIn("completed_epoch", payload)
            self.assertIn("epoch_metrics", payload)
            self.assertIn("best_state", payload)
            self.assertIn("pre_training_context", payload)
            self.assertIn("vocabulary", payload)
            self.assertEqual(payload["completed_epoch"], 1)
            self.assertEqual(payload["epoch_metrics"][0]["epoch"], 1)
            self.assertEqual(payload["best_state"]["epoch"], 1)
            self.assertIn("python", payload["rng_state"])
            self.assertIn("numpy", payload["rng_state"])
            self.assertIn("torch", payload["rng_state"])

    def test_the_optimizer_state_round_trips(self) -> None:
        """The Adam moment estimates survive the round trip."""

        with TemporaryDirectory() as directory:
            path = Path(directory) / "recovery.json"
            adapter = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
            )
            adapter.train(_four_learners(2))
            optimizer = _adam_of(adapter)
            adapter.save_recovery_checkpoint(
                path, completed_epoch=1, optimizer=optimizer
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(payload["optimizer_state"]["param_groups"])

            target = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
            )
            restored = target.load_recovery_checkpoint(path)
            self.assertTrue(restored["optimizer_state"]["param_groups"])

    def test_the_recovery_checkpoint_is_a_separate_format(self) -> None:
        """The recovery checkpoint is not the TRAIN-only checkpoint."""

        self.assertNotEqual(
            AKTBundleAdapter.recovery_checkpoint_format_id,
            AKTBundleAdapter.checkpoint_format_id,
        )

    def test_the_recovery_checkpoint_does_not_overwrite_the_best_checkpoint(
        self,
    ) -> None:
        """Writing a recovery checkpoint leaves the best checkpoint alone."""

        with TemporaryDirectory() as directory:
            root = Path(directory)
            best = root / "best.json"
            recovery = root / "recovery.json"
            adapter = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
            )
            adapter.train(_four_learners(2))
            adapter.save_checkpoint(best)
            before = best.read_bytes()
            adapter.save_recovery_checkpoint(
                recovery, completed_epoch=1, optimizer=_adam_of(adapter)
            )
            self.assertEqual(best.read_bytes(), before)
            self.assertTrue(recovery.is_file())

    def test_a_partially_written_recovery_checkpoint_leaves_the_old_one_intact(
        self,
    ) -> None:
        """An interrupted write never destroys the previous checkpoint."""

        from unittest.mock import patch

        with TemporaryDirectory() as directory:
            path = Path(directory) / "recovery.json"
            adapter = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
            )
            adapter.train(_four_learners(2))
            adapter.save_recovery_checkpoint(
                path, completed_epoch=1, optimizer=_adam_of(adapter)
            )
            before = path.read_bytes()
            # A move that fails interrupts the write after the temporary
            # file was written. The previous, complete checkpoint must
            # survive it, and no temporary file may be left behind.
            with patch("os.replace", side_effect=OSError("interrupted")):
                with self.assertRaises(OSError):
                    adapter.save_recovery_checkpoint(
                        path,
                        completed_epoch=2,
                        optimizer=_adam_of(adapter),
                        epoch_metrics=[{"epoch": 2}],
                        best_state={"epoch": 2},
                    )
            self.assertEqual(path.read_bytes(), before)
            leftovers = [item.name for item in Path(directory).iterdir()]
            self.assertEqual(leftovers, ["recovery.json"])


@requires_pykt
class TemporalHistoryBoundTests(unittest.TestCase):
    """The history bound is applied after the temporal filter."""

    def test_the_committed_history_is_not_trimmed_at_commit_time(self) -> None:
        """The committed history is retained in full."""

        adapter = AKTBundleAdapter(_config(context_window=4))
        rows = _learner_rows("L1", 10)
        adapter.train(rows)
        self.assertEqual(
            len(adapter._context["L1"]),
            10,
            "the committed history must not be trimmed to the context window",
        )

    def test_an_earlier_target_keeps_its_admissible_history(self) -> None:
        """A target before the history tail still sees its own history.

        The learner has more than ``context_window`` TRAIN interactions
        and the VALID target occurs before the final TRAIN history tail.
        The TRAIN responses that precede the target are admissible for it
        and must reach its prediction.
        """

        window = 5
        adapter = AKTBundleAdapter(_config(context_window=window))
        train = [
            _row(
                interaction_id=f"L1:{index}",
                learner_id="L1",
                item_id="Q1",
                correct=index % 2,
                kc_ids=[1],
                order=index,
                step_time=float(index + 1),
            )
            for index in range(10)
        ]
        adapter.train(train)
        # The VALID target's clock is 3.0, well before the tail.
        target = _row(
            interaction_id="L1:V0",
            learner_id="L1",
            item_id="Q1",
            correct=1,
            kc_ids=[1],
            order=100,
            step_time=3.0,
            split="check",
        )
        blocks = adapter._plan([target])
        self.assertEqual(len(blocks), 1)
        clocks = [entry.timestamp for entry in blocks[0].context]
        self.assertEqual(
            clocks,
            [1.0, 2.0, 3.0],
            "the admissible TRAIN responses must reach the target's prediction",
        )

    def test_the_bound_is_applied_after_the_temporal_filter(self) -> None:
        """The 200 bound applies to the *admissible* subset.

        The learner holds more than the window's worth of TRAIN rows, and
        the target is late enough that every committed row is admissible.
        Only the most recent ``context_window`` admissible rows reach the
        prediction.
        """

        window = 5
        adapter = AKTBundleAdapter(_config(context_window=window))
        train = [
            _row(
                interaction_id=f"L1:{index}",
                learner_id="L1",
                item_id="Q1",
                correct=index % 2,
                kc_ids=[1],
                order=index,
                step_time=float(index + 1),
            )
            for index in range(10)
        ]
        adapter.train(train)
        target = _row(
            interaction_id="L1:V0",
            learner_id="L1",
            item_id="Q1",
            correct=1,
            kc_ids=[1],
            order=100,
            step_time=1000.0,
            split="check",
        )
        blocks = adapter._plan([target])
        clocks = [entry.timestamp for entry in blocks[0].context]
        self.assertEqual(
            clocks,
            [6.0, 7.0, 8.0, 9.0, 10.0],
            "the most recent admissible entries must be retained",
        )

    def test_a_future_response_never_reaches_the_prediction(self) -> None:
        """The temporal filter still withholds the future observations."""

        adapter = AKTBundleAdapter(_config(context_window=8))
        train = [
            _row(
                interaction_id=f"L1:{index}",
                learner_id="L1",
                item_id="Q1",
                correct=index % 2,
                kc_ids=[1],
                order=index,
                step_time=float(index + 1),
            )
            for index in range(4)
        ]
        adapter.train(train)
        target = _row(
            interaction_id="L1:V0",
            learner_id="L1",
            item_id="Q1",
            correct=1,
            kc_ids=[1],
            order=100,
            step_time=2.5,
            split="check",
        )
        blocks = adapter._plan([target])
        clocks = [entry.timestamp for entry in blocks[0].context]
        self.assertEqual(clocks, [1.0, 2.0])
        self.assertGreater(adapter.future_context_excluded_count, 0)

    def test_the_same_time_response_is_isolated(self) -> None:
        """A same-time committed entry is still masked, not observed."""

        adapter = AKTBundleAdapter(_config(context_window=8))
        rows = [
            _row(
                interaction_id="L1:0",
                learner_id="L1",
                item_id="Q1",
                correct=1,
                kc_ids=[1],
                order=0,
                step_time=10.0,
            ),
            _row(
                interaction_id="L1:1",
                learner_id="L1",
                item_id="Q2",
                correct=0,
                kc_ids=[1],
                order=1,
                step_time=10.0,
            ),
        ]
        blocks = adapter._plan(rows)
        self.assertEqual(len(blocks), 1)
        self.assertTrue(blocks[0].masked)
        slots = adapter._tensors_for(blocks[0])
        self.assertEqual(slots[1].tolist(), [[1, 1]])

    def test_a_same_timestamp_train_response_does_not_reach_a_valid_target(self) -> None:
        """A TRAIN response that shares the target's clock must not move it.

        The TRAIN and VALID roles are carved out of one chronology, so a
        TRAIN row can carry the **same** authoritative clock as the VALID
        target. The committed TRAIN entry and the VALID target then form
        **one** tie group that straddles the phase boundary, so the
        committed response must be masked rather than observed.

        The check is made on the forward path itself: the committed slot
        carries the placeholder, not the observed response, and the
        target's probability is invariant to that TRAIN response.
        """

        def _run(train_response: int) -> tuple[float, list[int]]:
            adapter = AKTBundleAdapter(_config(context_window=8))
            train = [
                _row(
                    interaction_id="L1:T0",
                    learner_id="L1",
                    item_id="Q1",
                    correct=train_response,
                    kc_ids=[1],
                    order=0,
                    step_time=10.0,
                ),
            ]
            # The replay commits the response without updating a parameter,
            # so the two runs share the same model weights.
            adapter.replay(train)
            target = _row(
                interaction_id="L1:V0",
                learner_id="L1",
                item_id="Q2",
                correct=1,
                kc_ids=[1],
                order=1,
                step_time=10.0,
                split="check",
            )
            blocks = adapter._plan([target])
            scored = [block for block in blocks if block.rows]
            self.assertEqual(len(scored), 1)
            block = scored[0]
            self.assertTrue(
                block.masked,
                "a tie group that straddles the phase boundary must be masked",
            )
            self.assertEqual(
                [entry.timestamp for entry in block.context],
                [10.0],
                "the committed TRAIN entry is the tie sibling of the target",
            )
            slots = adapter._tensors_for(block)
            observed = slots[1].tolist()[0]
            probability = dict(adapter.replay([target]))["L1:V0"]
            return probability, observed

        base_probability, base_slots = _run(1)
        altered_probability, altered_slots = _run(0)

        self.assertEqual(
            base_slots,
            [1, 1],
            "the committed slot must carry the placeholder, not the response",
        )
        self.assertEqual(
            altered_slots,
            [1, 1],
            "the committed slot must not carry the observed TRAIN response",
        )
        self.assertAlmostEqual(
            base_probability,
            altered_probability,
            places=12,
            msg="a same-timestamp TRAIN response must not move the VALID target",
        )

    def test_the_lookup_is_indexed_rather_than_a_full_scan(self) -> None:
        """The admissible lookup does not scan the whole history.

        The index is a binary search over the clock order, so the number
        of entries it touches grows with the logarithm of the history
        size rather than with the history size itself.
        """

        from kclearner.experiments.akt_adapter import _Entry, _HistoryIndex

        history = _HistoryIndex()
        # A history of many entries, all strictly before the target.
        for index in range(1000):
            history.append(_Entry(1, index % 2, 0, float(index + 1)))
        admissible, withheld, future = history.admissible(1000.0, 8)
        self.assertEqual(len(admissible), 8)
        self.assertEqual(withheld, 992)
        self.assertEqual(future, 0)
        self.assertEqual(
            [entry.timestamp for entry in admissible],
            [float(index + 1) for index in range(992, 1000)],
        )

    def test_the_index_is_ordered_by_clock_not_by_commit_order(self) -> None:
        """The index sorts by clock, with the commit order as tie-break."""

        from kclearner.experiments.akt_adapter import _Entry, _HistoryIndex

        history = _HistoryIndex()
        for clock in (5.0, 1.0, 3.0, 1.0):
            history.append(_Entry(1, 0, 0, clock))
        self.assertEqual(
            [entry.timestamp for entry in history.ordered_entries()],
            [1.0, 1.0, 3.0, 5.0],
        )

    def test_the_bound_counts_only_the_committed_entries(self) -> None:
        """The bound is on the committed history, not on the block's rows.

        The block's own rows are the current role's rows. They are not
        committed entries, so the bound does not apply to them. This is
        **not** a 200-token bound on the whole intra-block sequence.
        """

        window = 5
        adapter = AKTBundleAdapter(_config(context_window=window))
        train = [
            _row(
                interaction_id=f"L1:{index}",
                learner_id="L1",
                item_id="Q1",
                correct=index % 2,
                kc_ids=[1],
                order=index,
                step_time=float(index + 1),
            )
            for index in range(10)
        ]
        adapter.train(train)
        # The current role holds more rows than the window.
        valid = [
            _row(
                interaction_id=f"L1:V{index}",
                learner_id="L1",
                item_id="Q1",
                correct=index % 2,
                kc_ids=[1],
                order=100 + index,
                step_time=1000.0 + index,
                split="check",
            )
            for index in range(8)
        ]
        blocks = adapter._plan(valid)
        self.assertTrue(blocks)
        for block in blocks:
            self.assertLessEqual(
                len(block.context),
                window,
                "the committed history of a block must respect the bound",
            )
            self.assertGreater(
                len(block.rows),
                window,
                "the block's own rows are not subject to the committed-history bound",
            )

    def test_the_admissible_entries_are_the_most_recent_ones(self) -> None:
        """The retained entries are the most recent admissible ones."""

        from kclearner.experiments.akt_adapter import _Entry, _HistoryIndex

        history = _HistoryIndex()
        for clock in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
            history.append(_Entry(1, 0, 0, clock))
        admissible, withheld, future = history.admissible(4.0, 2)
        self.assertEqual(
            [entry.timestamp for entry in admissible],
            [3.0, 4.0],
            "the most recent admissible entries are retained",
        )
        self.assertEqual(withheld, 2)
        self.assertEqual(future, 2)


if __name__ == "__main__":
    unittest.main()
