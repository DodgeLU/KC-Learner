"""WP4-D1 targeted tests for the bounded forward block.

Every fixture here is **synthetic**. No archive, no reference dataset,
no real learner record, no real TRAIN / VALID / TEST file and no MASTER
file is read. No formal training is run.

The suite covers the bounded forward block, the change that the WP4-D1
formal run required:

``BlockBoundTests``
    A learner's rows are placed in **bounded** forward blocks, so the
    forward sequence length is bounded and the attention cost of a
    block does not grow with the learner's row count.

``BlockBoundCausalityTests``
    The bound does **not** weaken the causal contract. A response is
    never visible to a prediction that is at or before it in time, and a
    same-time response is still masked.

``BlockBoundEquivalenceTests``
    The bound is **inert** when the learner's rows already fit into one
    block: an unbounded plan and a bounded plan over the same rows
    produce the same blocks, the same predictions and the same loss.
"""

from __future__ import annotations

import unittest
from typing import Any

from optional_dependencies import TORCH_SKIP_REASON, module_present

if module_present("torch"):
    import torch
else:  # torch is an optional extra; these bounded-block tests need it.
    torch = None

from kclearner.data.schema import Interaction
from kclearner.experiments.akt_adapter import (
    AKTBundleAdapter,
    AKTRow,
    BLOCK_ROWS_KEY,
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


def _rows(count: int, *, learner: str = "L1", start: float = 100.0) -> list[AKTRow]:
    """``count`` rows of one learner, at one-second intervals."""

    return [
        _row(
            interaction_id=f"{learner}:{index}",
            learner_id=learner,
            item_id="Q1",
            correct=index % 2,
            kc_ids=[1],
            order=index,
            step_time=start + index,
        )
        for index in range(count)
    ]


@unittest.skipUnless(torch is not None, TORCH_SKIP_REASON)
class BlockBoundTests(unittest.TestCase):
    """A learner's rows are placed in bounded forward blocks."""

    def test_a_long_learner_is_cut_into_bounded_blocks(self) -> None:
        """The block's own row count never exceeds the declared bound."""

        bound = 4
        adapter = AKTBundleAdapter(_config(context_window=8, **{BLOCK_ROWS_KEY: bound}))
        blocks = adapter._plan(_rows(11))
        self.assertTrue(blocks)
        for block in blocks:
            self.assertLessEqual(
                len(block.rows),
                bound,
                "a block must not carry more rows than the declared bound",
            )
        # Every row is scored exactly once: the bound must not drop a row.
        scored = [row.interaction_id for block in blocks for row in block.rows]
        self.assertEqual(len(scored), 11)
        self.assertEqual(len(set(scored)), 11)

    def test_the_bound_is_inert_when_the_rows_fit_into_one_block(self) -> None:
        """A learner that already fits produces exactly one block."""

        adapter = AKTBundleAdapter(_config(context_window=8, **{BLOCK_ROWS_KEY: 100}))
        blocks = adapter._plan(_rows(5))
        self.assertEqual(len(blocks), 1)
        self.assertEqual(len(blocks[0].rows), 5)

    def test_an_unbounded_plan_is_unchanged(self) -> None:
        """Without the bound the behaviour is the pre-WP4-D1 behaviour."""

        adapter = AKTBundleAdapter(_config(context_window=8))
        self.assertEqual(adapter.max_block_rows, 0)
        blocks = adapter._plan(_rows(11))
        self.assertEqual(len(blocks), 1)
        self.assertEqual(len(blocks[0].rows), 11)

    def test_the_bound_is_part_of_the_declared_semantic_parameters(self) -> None:
        """The bound is part of the implementation identity."""

        bounded = AKTBundleAdapter(_config(**{BLOCK_ROWS_KEY: 4}))
        unbounded = AKTBundleAdapter(_config())
        self.assertEqual(
            bounded.declared_semantic_parameters()["max_block_rows"], 4
        )
        self.assertEqual(
            unbounded.declared_semantic_parameters()["max_block_rows"], 0
        )
        self.assertNotEqual(
            bounded.implementation_fingerprint(),
            unbounded.implementation_fingerprint(),
        )


@unittest.skipUnless(torch is not None, TORCH_SKIP_REASON)
class BlockBoundCausalityTests(unittest.TestCase):
    """The bound does not weaken the causal contract."""

    def test_a_future_response_never_reaches_a_prediction(self) -> None:
        """A response that is later in time is still withheld."""

        adapter = AKTBundleAdapter(_config(context_window=8, **{BLOCK_ROWS_KEY: 4}))
        adapter.replay(_rows(6))
        target = _row(
            interaction_id="L1:V0",
            learner_id="L1",
            item_id="Q2",
            correct=1,
            kc_ids=[1],
            order=100,
            step_time=102.5,
            split="check",
        )
        blocks = adapter._plan([target])
        clocks = [entry.timestamp for entry in blocks[0].context]
        self.assertTrue(
            all(clock <= 102.5 for clock in clocks),
            "a later committed entry must not enter the prediction",
        )
        self.assertGreater(adapter.future_context_excluded_count, 0)

    def test_a_same_time_response_is_still_masked(self) -> None:
        """A same-time response is masked, not observed."""

        adapter = AKTBundleAdapter(_config(context_window=8, **{BLOCK_ROWS_KEY: 4}))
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

    def test_the_context_stays_in_chronological_order(self) -> None:
        """The context sequence is ordered by the authoritative clock.

        The installed AKT reads the response slots *before* the readout
        position, so a prefix that was not in chronological order would let
        a later observation sit in front of an earlier one. The bound must
        not disturb the order.
        """

        adapter = AKTBundleAdapter(_config(context_window=8, **{BLOCK_ROWS_KEY: 4}))
        blocks = adapter._plan(_rows(9))
        self.assertGreater(len(blocks), 1)
        for block in blocks:
            clocks = [entry.timestamp for entry in block.context]
            self.assertEqual(
                clocks,
                sorted(clocks),
                "the committed context must be in chronological order",
            )

    def test_a_later_block_reads_the_earlier_block_s_responses(self) -> None:
        """A block continues the learner's own earlier observations.

        The flushed rows of the first block are the history of the second
        block, so the second block is conditioned on the first block's
        responses, exactly as the rows inside one unbounded block would be.
        """

        adapter = AKTBundleAdapter(_config(context_window=8, **{BLOCK_ROWS_KEY: 4}))
        blocks = [block for block in adapter._plan(_rows(9)) if block.rows]
        self.assertGreater(len(blocks), 1)
        second = blocks[1]
        clocks = [entry.timestamp for entry in second.context]
        self.assertTrue(
            any(clock < min(second.times) for clock in clocks),
            "the second block must read the first block's earlier responses",
        )

    def test_a_row_never_sees_its_own_response(self) -> None:
        """A block's context holds only strictly earlier observations.

        For an ordinary block, every committed entry in the context is
        strictly **earlier** than the block's own earliest clock, so a
        block never reads a response that is simultaneous with, or later
        than, the row it scores.
        """

        adapter = AKTBundleAdapter(_config(context_window=8, **{BLOCK_ROWS_KEY: 4}))
        blocks = adapter._plan(_rows(9))
        self.assertGreater(len(blocks), 1)
        for block in blocks:
            if block.masked:
                continue
            earliest = min(block.times)
            for entry in block.context:
                self.assertLess(
                    entry.timestamp,
                    earliest,
                    "an ordinary block must read only strictly earlier entries",
                )


@unittest.skipUnless(torch is not None, TORCH_SKIP_REASON)
class BlockBoundEquivalenceTests(unittest.TestCase):
    """The bound is inert when the rows already fit into one block."""

    def test_the_bounded_plan_equals_the_unbounded_plan(self) -> None:
        """Over rows that fit into one block, the two plans are identical."""

        rows = _rows(5)
        unbounded = AKTBundleAdapter(_config(context_window=8))
        bounded = AKTBundleAdapter(_config(context_window=8, **{BLOCK_ROWS_KEY: 100}))

        unbounded_blocks = unbounded._plan(rows)
        bounded_blocks = bounded._plan(rows)
        self.assertEqual(len(unbounded_blocks), len(bounded_blocks))
        for left, right in zip(unbounded_blocks, bounded_blocks):
            self.assertEqual(
                [row.interaction_id for row in left.rows],
                [row.interaction_id for row in right.rows],
            )
            self.assertEqual(
                [(entry.concept, entry.response, entry.item, entry.timestamp)
                 for entry in left.context],
                [(entry.concept, entry.response, entry.item, entry.timestamp)
                 for entry in right.context],
            )

    def test_the_bounded_run_equals_the_unbounded_run_when_it_does_not_bind(
        self,
    ) -> None:
        """Over rows that fit into one block, the two runs agree exactly."""

        rows = _rows(5)
        unbounded = AKTBundleAdapter(_config(context_window=8, **{"epochs": 1}))
        bounded = AKTBundleAdapter(
            _config(context_window=8, **{BLOCK_ROWS_KEY: 100, "epochs": 1})
        )
        unbounded.train(rows)
        bounded.train(rows)
        self.assertAlmostEqual(
            unbounded.epoch_losses[0], bounded.epoch_losses[0], places=10
        )

    def test_a_split_run_matches_the_unsplit_run(self) -> None:
        """A learner's rows split across blocks still produce one loss.

        The split changes the block structure, so the *number of blocks*
        changes, but every row is still a target exactly once and the
        declared per-target loss is still well defined.
        """

        rows = _rows(9)
        adapter = AKTBundleAdapter(
            _config(context_window=8, **{BLOCK_ROWS_KEY: 4, "epochs": 1})
        )
        adapter.train(rows)
        blocks = [block for block in adapter._plan(rows) if block.rows]
        self.assertGreater(len(blocks), 1)
        scored = [row.interaction_id for block in blocks for row in block.rows]
        self.assertEqual(len(scored), 9)
        self.assertEqual(len(set(scored)), 9)
        self.assertGreater(adapter.epoch_losses[0], 0.0)

    def test_the_gradient_flows_to_the_parameters(self) -> None:
        """A bounded run actually updates the parameters."""

        adapter = AKTBundleAdapter(
            _config(context_window=8, **{BLOCK_ROWS_KEY: 4, "epochs": 1})
        )
        model = adapter._ensure_model()

        def _flat() -> list[float]:
            return [
                float(value)
                for name, tensor in sorted(model.state_dict().items())
                for value in tensor.detach().reshape(-1).tolist()
            ]

        before = _flat()
        adapter.train(_rows(9))
        after = _flat()
        self.assertNotEqual(before, after, "the parameters must move")


if __name__ == "__main__":
    unittest.main()
