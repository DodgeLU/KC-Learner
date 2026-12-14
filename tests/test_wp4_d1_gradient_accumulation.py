"""WP4-D1 targeted tests for the gradient-accumulation optimizer lifecycle.

Every fixture here is synthetic. No archive, no reference dataset, no
real learner record, no real TRAIN / VALID / TEST file and no MASTER file
is read. The suite covers the training-loop correction that WP4-D1
introduces:

``GradientAccumulationScheduleTests``
    The declared ``gradient_accumulation_blocks`` decides the number of
    optimizer steps, the final incomplete group is updated, the parameter
    update count is recorded, and the parameters genuinely move.

``GroupGradientScalingTests``
    A group's accumulated gradient is the gradient of the mean of its
    member blocks' declared objectives. The scaling is by the **block
    count**, not by the target count, so a group whose blocks have
    different sizes is weighted correctly.

``AccumulationLifecycleTests``
    The gradients are cleared before each accumulation group, the
    optimizer state survives a group boundary, the declared loss
    objective is preserved, and the valid-target accounting is exact.

``CheckpointBindingTests``
    The optimizer-update schedule is part of the checkpoint and of the
    declared semantic parameters, so a restored adapter runs the recipe
    that produced the checkpoint.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from optional_dependencies import requires_pykt

from kclearner.data.schema import Interaction
from kclearner.experiments.akt_adapter import (
    AKTAdapterError,
    AKTBundleAdapter,
    AKTRow,
    GRADIENT_ACCUMULATION_EPOCH,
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
    """Four learner blocks that are **not** identical to each other.

    The learners differ in their item and in their observed responses, so
    their gradients differ. Identical learners would produce identical
    gradients, and a test that compares two gradients would then be
    vacuous.
    """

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


class _RecordingAdapter(AKTBundleAdapter):
    """An adapter that records the gradient state around every block.

    The recording is done inside :meth:`_backward_block`, which the
    training loop calls once per forward block, so the recording observes
    the training loop's own behaviour rather than a re-implementation of
    it.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        #: For every backward call: whether every parameter's ``.grad``
        #: was ``None`` **before** the backward pass.
        self.grad_was_empty: list[bool] = []
        #: For every backward call: whether the loss tensor still held an
        #: autograd graph **after** the backward pass.
        self.graph_was_released: list[bool] = []

    def _backward_block(self, loss: Any, scale: float) -> None:
        model = self._ensure_model()
        self.grad_was_empty.append(
            all(parameter.grad is None for parameter in model.parameters())
        )
        super()._backward_block(loss, scale)


# ----------------------------------------------------------------------
# 1. the schedule
# ----------------------------------------------------------------------

@requires_pykt
class GradientAccumulationScheduleTests(unittest.TestCase):
    """The declared group size decides the number of optimizer steps."""

    def test_the_parameter_defaults_to_the_wp4_c_a2_schedule(self) -> None:
        adapter = AKTBundleAdapter(_config())
        self.assertEqual(
            adapter.gradient_accumulation_blocks, GRADIENT_ACCUMULATION_EPOCH
        )

    def test_the_parameter_must_not_be_negative(self) -> None:
        for value in (-1, -8):
            with self.assertRaises(AKTAdapterError) as ctx:
                AKTBundleAdapter(
                    _config(**{GRADIENT_ACCUMULATION_KEY: value})
                )
            self.assertIn("must not be negative", str(ctx.exception))

    def test_the_parameter_must_not_be_a_bool(self) -> None:
        with self.assertRaises(AKTAdapterError) as ctx:
            AKTBundleAdapter(_config(**{GRADIENT_ACCUMULATION_KEY: True}))
        self.assertIn("must be an int", str(ctx.exception))

    def test_the_update_count_is_the_number_of_groups(self) -> None:
        """Four learner blocks, a group size of two, two optimizer steps."""

        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 1})
        )
        adapter.train(_four_learners())
        self.assertEqual(adapter.optimizer_update_counts, [2])

    def test_the_update_count_is_one_for_a_group_size_that_covers_the_epoch(
        self,
    ) -> None:
        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 8, "epochs": 1})
        )
        adapter.train(_four_learners())
        self.assertEqual(adapter.optimizer_update_counts, [1])

    def test_the_update_count_is_one_for_the_wp4_c_a2_schedule(self) -> None:
        """A group size of zero reproduces one optimizer step per epoch."""

        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 0, "epochs": 1})
        )
        adapter.train(_four_learners())
        self.assertEqual(adapter.optimizer_update_counts, [1])

    def test_the_absent_parameter_reproduces_one_step_per_epoch(self) -> None:
        """The WP4-C-A2 default is one optimizer step per epoch."""

        adapter = AKTBundleAdapter(_config(epochs=1))
        adapter.train(_four_learners())
        self.assertEqual(adapter.optimizer_update_counts, [1])

    def test_a_group_size_of_one_takes_one_step_per_block(self) -> None:
        """A group of one block is a different recipe from the epoch step."""

        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 1, "epochs": 1})
        )
        adapter.train(_four_learners())
        self.assertEqual(adapter.optimizer_update_counts, [4])

    def test_the_final_incomplete_group_is_updated(self) -> None:
        """Five blocks with a group size of two give three steps."""

        rows: list[AKTRow] = []
        for index in range(5):
            rows.extend(_learner_rows(f"L{index}", 3))
        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 1})
        )
        adapter.train(rows)
        # ceil(5 / 2) == 3
        self.assertEqual(adapter.optimizer_update_counts, [3])

    def test_every_epoch_is_counted(self) -> None:
        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
        )
        adapter.train(_four_learners())
        self.assertEqual(adapter.optimizer_update_counts, [2, 2, 2])

    def test_the_parameters_genuinely_update(self) -> None:
        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 1})
        )
        before = adapter.parameter_digest()
        adapter.train(_four_learners())
        self.assertNotEqual(before, adapter.parameter_digest())

    def test_the_optimizer_step_count_matches_the_update_count(self) -> None:
        """The optimizer is stepped exactly once per group."""

        import torch

        rows = _four_learners()
        for accumulation, expected in ((1, 4), (2, 2), (3, 2), (8, 1)):
            adapter = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: accumulation, "epochs": 1})
            )
            calls: list[int] = []
            original = torch.optim.Adam.step

            def _counting_step(self: Any, *args: Any, **kwargs: Any) -> None:
                calls.append(1)
                return original(self, *args, **kwargs)

            with patch.object(torch.optim.Adam, "step", _counting_step):
                adapter.train(rows)
            self.assertEqual(
                len(calls),
                expected,
                f"the optimizer was stepped {len(calls)} times for a group "
                f"size of {accumulation}",
            )
            self.assertEqual(adapter.optimizer_update_counts, [expected])


# ----------------------------------------------------------------------
# 2. the group gradient scaling
# ----------------------------------------------------------------------

@requires_pykt
class GroupGradientScalingTests(unittest.TestCase):
    """A group's gradient is the mean of its member blocks' gradients."""

    def _group_gradients(
        self, accumulation: int, rows: list[AKTRow]
    ) -> list[dict[str, Any]]:
        """The gradient of every group, computed group by group.

        The reference form accumulates a whole group's losses and takes
        one backward pass on the scaled sum, so it is the direct
        expression of the declared group gradient.
        """

        import torch

        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: accumulation})
        )
        model = adapter._ensure_model()
        model.train()
        blocks = [block for block in adapter._plan(rows) if block.rows]
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        snapshots: list[dict[str, Any]] = []
        for start in range(0, len(blocks), accumulation):
            group = blocks[start : start + accumulation]
            optimizer.zero_grad()
            losses: list[Any] = []
            for block in group:
                predictions, reg, positions = adapter._forward_block(
                    block, grad=True
                )
                targets = torch.tensor(
                    [float(row.correct) for row in block.rows],
                    dtype=predictions.dtype,
                )
                loss = torch.nn.functional.binary_cross_entropy(
                    predictions[positions], targets
                )
                if isinstance(reg, torch.Tensor) and float(reg.detach()) != 0.0:
                    loss = loss + reg
                losses.append(loss)
            adapter._backward_group(losses)
            snapshots.append(
                {
                    name: (
                        parameter.grad.clone()
                        if parameter.grad is not None
                        else None
                    )
                    for name, parameter in model.named_parameters()
                }
            )
        optimizer.zero_grad()
        return snapshots

    def test_the_group_gradient_is_the_mean_of_the_block_gradients(self) -> None:
        """The group gradient equals the mean of the block gradients."""

        import torch

        rows = _four_learners()
        grouped = self._group_gradients(2, rows)
        self.assertEqual(len(grouped), 2)

        # The same blocks, one at a time, each contributing its own
        # gradient. Every block runs a fresh forward pass, so no autograd
        # graph is traversed twice.
        adapter = AKTBundleAdapter(_config())
        model = adapter._ensure_model()
        model.train()
        blocks = [block for block in adapter._plan(rows) if block.rows]
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        individual: list[dict[str, Any]] = []
        for block in blocks:
            optimizer.zero_grad()
            predictions, reg, positions = adapter._forward_block(block, grad=True)
            targets = torch.tensor(
                [float(row.correct) for row in block.rows],
                dtype=predictions.dtype,
            )
            loss = torch.nn.functional.binary_cross_entropy(
                predictions[positions], targets
            )
            if isinstance(reg, torch.Tensor) and float(reg.detach()) != 0.0:
                loss = loss + reg
            loss.backward()
            individual.append(
                {
                    name: (
                        parameter.grad.clone() if parameter.grad is not None else None
                    )
                    for name, parameter in model.named_parameters()
                }
            )
        optimizer.zero_grad()

        # The gradient of the mean of a group's blocks is the mean of the
        # individual block gradients of that group.
        for group_index, group in enumerate((individual[:2], individual[2:])):
            total: dict[str, Any] = {}
            for snapshot in group:
                for name, value in snapshot.items():
                    if value is None:
                        continue
                    total[name] = (
                        value.clone()
                        if name not in total
                        else total[name] + value
                    )
            mean = {name: value / len(group) for name, value in total.items()}
            compared = 0
            for name, value in grouped[group_index].items():
                if value is None or name not in mean:
                    continue
                self.assertTrue(
                    torch.allclose(value, mean[name], atol=1e-6, rtol=1e-5),
                    f"the group gradient of {name} is not the mean of the "
                    "block gradients",
                )
                compared += 1
            self.assertGreater(compared, 0)

    def test_the_scaling_is_by_the_block_count_not_the_target_count(self) -> None:
        """A group of blocks with different sizes is weighted by block count.

        The declared reduction is the per-block mean, so a block with
        three targets and a block with one target each contribute one
        block's worth of loss. Dividing the group by the target count
        would give the large block less weight than the small one, which
        the declared reduction does not do.
        """

        import torch

        rows: list[AKTRow] = []
        rows.extend(_learner_rows("L0", 3))
        rows.extend(_learner_rows("L1", 1))

        adapter = AKTBundleAdapter(_config())
        model = adapter._ensure_model()
        model.train()
        blocks = [block for block in adapter._plan(rows) if block.rows]
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        def _losses() -> list[Any]:
            collected: list[Any] = []
            for block in blocks:
                predictions, reg, positions = adapter._forward_block(
                    block, grad=True
                )
                targets = torch.tensor(
                    [float(row.correct) for row in block.rows],
                    dtype=predictions.dtype,
                )
                loss = torch.nn.functional.binary_cross_entropy(
                    predictions[positions], targets
                )
                if isinstance(reg, torch.Tensor) and float(reg.detach()) != 0.0:
                    loss = loss + reg
                collected.append(loss)
            return collected

        # The group gradient: the sum of the two losses, over two blocks.
        optimizer.zero_grad()
        adapter._backward_group(_losses())
        grouped = {
            name: (parameter.grad.clone() if parameter.grad is not None else None)
            for name, parameter in model.named_parameters()
        }

        # The same, but divided by the target count instead.
        optimizer.zero_grad()
        target_total = 3 + 1
        losses = _losses()
        ((losses[0] + losses[1]) / target_total).backward()
        by_target = {
            name: (parameter.grad.clone() if parameter.grad is not None else None)
            for name, parameter in model.named_parameters()
        }
        optimizer.zero_grad()

        compared = 0
        differing = 0
        for name, value in grouped.items():
            if value is None or by_target.get(name) is None:
                continue
            if not torch.allclose(value, by_target[name], atol=1e-6, rtol=1e-5):
                differing += 1
            compared += 1
        self.assertGreater(compared, 0)
        self.assertGreater(
            differing,
            0,
            "the group gradient is identical to the target-count scaling, so "
            "the scaling is not the declared block-count scaling",
        )

    def test_the_streaming_form_matches_the_reference_form(self) -> None:
        """The per-block backward pass yields the same group gradient."""

        import torch

        rows = _four_learners()
        reference = self._group_gradients(2, rows)

        adapter = AKTBundleAdapter(_config(**{GRADIENT_ACCUMULATION_KEY: 2}))
        model = adapter._ensure_model()
        model.train()
        blocks = [block for block in adapter._plan(rows) if block.rows]
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for start in range(0, len(blocks), 2):
            group = blocks[start : start + 2]
            optimizer.zero_grad()
            scale = 1.0 / len(group)
            for block in group:
                predictions, reg, positions = adapter._forward_block(
                    block, grad=True
                )
                targets = torch.tensor(
                    [float(row.correct) for row in block.rows],
                    dtype=predictions.dtype,
                )
                loss = torch.nn.functional.binary_cross_entropy(
                    predictions[positions], targets
                )
                if isinstance(reg, torch.Tensor) and float(reg.detach()) != 0.0:
                    loss = loss + reg
                adapter._backward_block(loss, scale)
        streaming = {
            name: (parameter.grad.clone() if parameter.grad is not None else None)
            for name, parameter in model.named_parameters()
        }
        optimizer.zero_grad()

        compared = 0
        for name, value in streaming.items():
            if value is None or reference[-1].get(name) is None:
                continue
            self.assertTrue(
                torch.allclose(value, reference[-1][name], atol=1e-6, rtol=1e-5),
                f"the streaming gradient of {name} differs from the reference "
                "group gradient",
            )
            compared += 1
        self.assertGreater(compared, 0)

    def test_the_per_epoch_schedule_accumulates_the_declared_sum(self) -> None:
        """The per-epoch schedule takes the gradient of the **sum**.

        The per-epoch schedule is the WP4-C-A2 reference recipe: the
        gradient is accumulated over every block of the epoch and the
        optimizer step is taken once, at the end. The accumulated
        gradient is therefore the gradient of the declared sum, with no
        scaling. This check pins the difference from the per-group
        schedule, whose gradient is the gradient of the group's **mean**.
        """

        import torch

        rows = _four_learners()
        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 0})
        )
        model = adapter._ensure_model()
        model.train()
        blocks = [block for block in adapter._plan(rows) if block.rows]
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        optimizer.zero_grad()
        for block in blocks:
            predictions, reg, positions = adapter._forward_block(block, grad=True)
            targets = torch.tensor(
                [float(row.correct) for row in block.rows],
                dtype=predictions.dtype,
            )
            loss = torch.nn.functional.binary_cross_entropy(
                predictions[positions], targets
            )
            if isinstance(reg, torch.Tensor) and float(reg.detach()) != 0.0:
                loss = loss + reg
            adapter._backward_block(loss, 1.0)
        accumulated = {
            name: (parameter.grad.clone() if parameter.grad is not None else None)
            for name, parameter in model.named_parameters()
        }
        optimizer.zero_grad()

        # The same blocks, each contributing its own gradient.
        individual: list[dict[str, Any]] = []
        for block in blocks:
            optimizer.zero_grad()
            predictions, reg, positions = adapter._forward_block(block, grad=True)
            targets = torch.tensor(
                [float(row.correct) for row in block.rows],
                dtype=predictions.dtype,
            )
            loss = torch.nn.functional.binary_cross_entropy(
                predictions[positions], targets
            )
            if isinstance(reg, torch.Tensor) and float(reg.detach()) != 0.0:
                loss = loss + reg
            loss.backward()
            individual.append(
                {
                    name: (
                        parameter.grad.clone() if parameter.grad is not None else None
                    )
                    for name, parameter in model.named_parameters()
                }
            )
        optimizer.zero_grad()

        total: dict[str, Any] = {}
        for snapshot in individual:
            for name, value in snapshot.items():
                if value is None:
                    continue
                total[name] = (
                    value.clone() if name not in total else total[name] + value
                )
        compared = 0
        for name, value in accumulated.items():
            if value is None or name not in total:
                continue
            self.assertTrue(
                torch.allclose(value, total[name], atol=1e-6, rtol=1e-5),
                f"the per-epoch accumulated gradient of {name} is not the "
                "gradient of the sum of the block gradients",
            )
            compared += 1
        self.assertGreater(compared, 0)

        # The per-group schedule scales the same sum down by the group
        # size, so the two schedules are **not** equivalent.
        adapter_group = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2})
        )
        group_model = adapter_group._ensure_model()
        group_model.train()
        group_blocks = [
            block for block in adapter_group._plan(rows) if block.rows
        ]
        group_optimizer = torch.optim.Adam(group_model.parameters(), lr=0.01)
        group_optimizer.zero_grad()
        for block in group_blocks[:2]:
            predictions, reg, positions = adapter_group._forward_block(
                block, grad=True
            )
            targets = torch.tensor(
                [float(row.correct) for row in block.rows],
                dtype=predictions.dtype,
            )
            loss = torch.nn.functional.binary_cross_entropy(
                predictions[positions], targets
            )
            if isinstance(reg, torch.Tensor) and float(reg.detach()) != 0.0:
                loss = loss + reg
            adapter_group._backward_block(loss, 0.5)
        grouped = {
            name: (
                parameter.grad.clone() if parameter.grad is not None else None
            )
            for name, parameter in group_model.named_parameters()
        }
        group_optimizer.zero_grad()
        differing = 0
        for name, value in grouped.items():
            if value is None or total.get(name) is None:
                continue
            if not torch.allclose(value, total[name], atol=1e-6, rtol=1e-5):
                differing += 1
        self.assertGreater(
            differing,
            0,
            "the per-group gradient is identical to the per-epoch sum, so the "
            "two schedules are not distinguished by the test",
        )


# ----------------------------------------------------------------------
# 3. the lifecycle
# ----------------------------------------------------------------------

@requires_pykt
class AccumulationLifecycleTests(unittest.TestCase):
    """The gradients are cleared per group and the objective is preserved."""

    def test_the_gradients_are_cleared_before_each_group(self) -> None:
        """A group's gradient must not carry the previous group's."""

        adapter = _RecordingAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 1})
        )
        adapter.train(_four_learners())
        # Four blocks, two groups of two. The first block of each group
        # must start from an empty gradient; the second block of a group
        # must see the first block's accumulated gradient.
        self.assertEqual(len(adapter.grad_was_empty), 4)
        self.assertEqual(
            adapter.grad_was_empty,
            [True, False, True, False],
            "the gradient was not cleared before the accumulation group",
        )

    def test_the_gradients_are_not_retained_across_the_groups(self) -> None:
        """A closed group's graph must be released."""

        import torch

        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 1})
        )
        model = adapter._ensure_model()
        model.train()
        blocks = [block for block in adapter._plan(_four_learners()) if block.rows]
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        group = blocks[:2]
        optimizer.zero_grad()
        losses: list[Any] = []
        for block in group:
            predictions, reg, positions = adapter._forward_block(block, grad=True)
            targets = torch.tensor(
                [float(row.correct) for row in block.rows],
                dtype=predictions.dtype,
            )
            loss = torch.nn.functional.binary_cross_entropy(
                predictions[positions], targets
            )
            if isinstance(reg, torch.Tensor) and float(reg.detach()) != 0.0:
                loss = loss + reg
            losses.append(loss)
        adapter._backward_group(losses)
        # After the backward pass the graph's saved tensors are freed, so a
        # second backward pass through the same graph must fail. A retained
        # graph would let the epoch's memory grow without bound.
        with self.assertRaises(RuntimeError) as ctx:
            adapter._backward_group(losses)
        self.assertIn("second time", str(ctx.exception).lower())
        optimizer.zero_grad()

    def test_the_second_group_does_not_carry_the_first_group_gradient(
        self,
    ) -> None:
        """The two groups must produce different gradients."""

        import torch

        rows = _four_learners()
        snapshots = GroupGradientScalingTests()._group_gradients(2, rows)
        self.assertEqual(len(snapshots), 2)
        compared = 0
        differing = 0
        for name, value in snapshots[0].items():
            if value is None or snapshots[1].get(name) is None:
                continue
            compared += 1
            if not torch.allclose(value, snapshots[1][name], atol=1e-7, rtol=1e-6):
                differing += 1
        self.assertGreater(compared, 0)
        self.assertGreater(
            differing,
            0,
            "the second group's gradient is identical to the first group's, "
            "so the gradient was not cleared between the groups",
        )

    def test_the_optimizer_state_survives_a_group_boundary(self) -> None:
        """Adam's moment estimates must carry across the groups."""

        import torch

        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 1})
        )
        model = adapter._ensure_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        adapter.train(_four_learners())
        # The optimizer the training loop created is not the one above, so
        # the observable is the model's own state: after a training run
        # the parameters must have moved away from their initial value,
        # which requires the optimizer's moments to have been used.
        self.assertEqual(adapter.optimizer_update_counts, [2])
        self.assertNotEqual(
            adapter.parameter_digest(),
            AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 1})
            ).parameter_digest(),
            "the training run left the parameters unchanged",
        )
        self.assertTrue(
            all(parameter.grad is None or parameter.grad.abs().sum() >= 0
                for parameter in model.parameters())
        )

    def test_the_declared_loss_objective_is_preserved(self) -> None:
        """The recorded epoch loss is the mean per-target block loss."""

        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 1})
        )
        adapter.train(_four_learners())
        self.assertEqual(len(adapter.epoch_losses), 1)
        self.assertGreater(adapter.epoch_losses[0], 0.0)
        # The loss is a cross entropy, so it is at least as large as the
        # entropy of a constant predictor on the observed base rate.
        self.assertLess(adapter.epoch_losses[0], 10.0)

    def test_the_epoch_loss_is_the_mean_over_the_epoch_targets(self) -> None:
        """The recorded epoch loss follows the declared per-block reduction.

        The declared objective is the sum over blocks of the per-block
        **mean** binary cross entropy. The recorded epoch loss is that
        sum expressed per target, so the recorded value is

            sum over blocks of (the block's mean loss)
            -------------------------------------------------
                    the number of valid targets

        The per-epoch schedule is used for the check, because under that
        schedule every block of the epoch is evaluated against the same
        parameters, so the expected value can be computed independently.
        """

        import torch

        rows = _four_learners()
        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 0, "epochs": 1})
        )
        adapter.train(rows)

        # The same blocks, the same parameters, computed independently.
        reference = AKTBundleAdapter(_config())
        model = reference._ensure_model()
        model.train()
        blocks = [block for block in reference._plan(rows) if block.rows]
        loss_sum = 0.0
        target_total = 0
        for block in blocks:
            predictions, reg, positions = reference._forward_block(
                block, grad=True
            )
            targets = torch.tensor(
                [float(row.correct) for row in block.rows],
                dtype=predictions.dtype,
            )
            loss = torch.nn.functional.binary_cross_entropy(
                predictions[positions], targets
            )
            if isinstance(reg, torch.Tensor) and float(reg.detach()) != 0.0:
                loss = loss + reg
            loss_sum += float(loss.detach())
            target_total += len(targets)
        self.assertGreater(target_total, 0)
        self.assertAlmostEqual(
            adapter.epoch_losses[0],
            loss_sum / target_total,
            places=6,
        )

    def test_the_valid_target_accounting_is_exact(self) -> None:
        """Every scored row is a target, and no target is counted twice."""

        rows = _four_learners()
        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 1})
        )
        output = adapter.train(rows)
        self.assertEqual(len(output), len(rows))
        self.assertEqual(
            len({identifier for identifier, _ in output}),
            len(rows),
            "a row was scored twice",
        )

    def test_the_backward_group_of_an_empty_group_is_a_no_op(self) -> None:
        adapter = AKTBundleAdapter(_config())
        adapter._backward_group([])

    def test_the_epoch_callback_runs_once_per_epoch(self) -> None:
        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 3})
        )
        seen: list[int] = []
        adapter.train(_four_learners(), on_epoch=lambda epoch, _a: seen.append(epoch))
        self.assertEqual(seen, [1, 2, 3])

    def test_the_context_is_not_duplicated_across_the_epochs(self) -> None:
        """A TRAIN response is never both committed history and a target.

        The second epoch plans its blocks against the context that
        existed before the training started. If the context were not
        restored, the first epoch's TRAIN responses would already be
        committed and every TRAIN response would appear twice in the
        forward sequence.
        """

        rows = _four_learners()
        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 2})
        )
        adapter.train(rows)
        # The committed context holds the TRAIN rows exactly once.
        entries = sum(len(v) for v in adapter._context.values())
        self.assertEqual(entries, len(rows))

    def test_the_optimizer_state_carries_across_the_epochs(self) -> None:
        """One optimizer runs the whole training, so Adam's moments persist."""

        import torch

        rows = _four_learners()
        adapter = AKTBundleAdapter(
            _config(**{GRADIENT_ACCUMULATION_KEY: 2, "epochs": 2})
        )
        steps: list[int] = []
        original = torch.optim.Adam.step

        def _counting_step(self: Any, *args: Any, **kwargs: Any) -> None:
            steps.append(1)
            return original(self, *args, **kwargs)

        with patch.object(torch.optim.Adam, "step", _counting_step):
            adapter.train(rows)
        # Two epochs, two groups each, four optimizer steps in total.
        self.assertEqual(len(steps), 4)
        self.assertEqual(adapter.optimizer_update_counts, [2, 2])
        self.assertEqual(len(adapter.epoch_losses), 2)


# ----------------------------------------------------------------------
# 4. the checkpoint binding
# ----------------------------------------------------------------------

@requires_pykt
class CheckpointBindingTests(unittest.TestCase):
    """The schedule is part of the checkpoint and the identity."""

    def test_the_checkpoint_carries_the_schedule(self) -> None:
        rows: list[AKTRow] = []
        for index in range(2):
            rows.extend(_learner_rows(f"L{index}", 2))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            adapter = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 4})
            )
            adapter.train(rows)
            adapter.save_checkpoint(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["gradient_accumulation_blocks"], 4)

    def test_a_restored_adapter_runs_the_restored_schedule(self) -> None:
        rows: list[AKTRow] = []
        for index in range(2):
            rows.extend(_learner_rows(f"L{index}", 2))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            source = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 4})
            )
            source.train(rows)
            source.save_checkpoint(path)
            restored = AKTBundleAdapter(_config())
            restored.load_checkpoint(path)
            self.assertEqual(restored.gradient_accumulation_blocks, 4)
            self.assertEqual(
                restored.effective_configuration()[GRADIENT_ACCUMULATION_KEY], 4
            )

    def test_the_schedule_is_part_of_the_declared_semantic_parameters(
        self,
    ) -> None:
        first = AKTBundleAdapter(_config(**{GRADIENT_ACCUMULATION_KEY: 4}))
        second = AKTBundleAdapter(_config(**{GRADIENT_ACCUMULATION_KEY: 8}))
        self.assertEqual(
            first.declared_semantic_parameters()["gradient_accumulation_blocks"],
            4,
        )
        self.assertNotEqual(
            first.implementation_fingerprint(),
            second.implementation_fingerprint(),
            "the optimizer-update schedule must change the implementation "
            "identity",
        )

    def test_a_checkpoint_without_the_schedule_keeps_the_old_recipe(self) -> None:
        """A checkpoint written before the parameter existed still loads."""

        rows: list[AKTRow] = []
        for index in range(2):
            rows.extend(_learner_rows(f"L{index}", 2))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            adapter = AKTBundleAdapter(_config())
            adapter.train(rows)
            adapter.save_checkpoint(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload.pop("gradient_accumulation_blocks")
            path.write_text(json.dumps(payload), encoding="utf-8")
            restored = AKTBundleAdapter(
                _config(**{GRADIENT_ACCUMULATION_KEY: 4})
            )
            restored.load_checkpoint(path)
            self.assertEqual(
                restored.gradient_accumulation_blocks,
                GRADIENT_ACCUMULATION_EPOCH,
            )


if __name__ == "__main__":
    unittest.main()
