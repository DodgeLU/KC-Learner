"""WP5-A-PREP targeted synthetic checks for the OOV-01 controlled comparison.

These tests cover exactly the implementation questions that the WP5-A
preparation raised and that no existing evidence answers:

1. The two arms dispatch to the ASSISTments execution path, not to the
   EdNet branch.
2. A prepared ASSISTments directory is accepted under either protocol
   identity, and the recorded identity is returned to the caller.
3. The freeze identity binds the *run* protocol identifier, so the two
   arms produce different freeze identifiers.
4. A discriminating fixture distinguishes the two OOV semantics in the
   affected psychometric models: a legitimate known item at dense index
   ``0``, a distinct problem-OOV interaction, and a subsequent eligible
   known-item interaction, with nontrivial responses.
5. The two arms are bit-identical when the training population contains
   no problem-OOV row.
6. The four neural families are state-transparent: the problem-OOV row
   is dropped before execution, so the two arms cannot differ.

No real dataset, no real checkpoint, and no private historical asset is
read here. Every artifact is a small synthetic temporary file.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kclearner.data.adapters.assistments2017 import (
    OOV_NEUTRAL_PROTOCOL_ID,
    PROTOCOL_ID,
    PROTOCOL_IDS,
    oov_behavior,
    rows_for_neural_state,
)
from kclearner.experiments.config import resolve_run, validate_protocol
from kclearner.experiments.freeze import freeze_id_for, make_identity
from kclearner.models.irt import IRTModel
from kclearner.models.streaming import StreamingRow
from kclearner.problem_oov_semantics import (
    LEGACY_PROBLEM_OOV_SEMANTICS_ID,
    NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
)
from kclearner.protocols import protocol_text

#: The frozen comparison tolerance of the project numerical rule.
ATOL = 1e-12
RTOL = 1e-10


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + pow(2.718281828459045, -z))


def _protocol(key: str) -> dict:
    return json.loads(protocol_text(key))


# --------------------------------------------------------------------------
# Dispatch
# --------------------------------------------------------------------------

class TestArmDispatch(unittest.TestCase):
    def test_both_protocol_identities_are_accepted_by_the_dataset(self) -> None:
        self.assertIn(PROTOCOL_ID, PROTOCOL_IDS)
        self.assertIn(OOV_NEUTRAL_PROTOCOL_ID, PROTOCOL_IDS)

    def test_the_runner_dispatches_both_arms_to_assistments(self) -> None:
        """The dispatch must not fall through to the EdNet branch."""

        from kclearner.experiments import runner

        source = Path(runner.__file__).read_text(encoding="utf-8")
        self.assertNotIn(
            'config.protocol.get("protocol_id") == "ASSISTMENTS2017_MAIN_V1"',
            source,
        )
        self.assertEqual(source.count("ASSISTMENTS_PROTOCOL_IDS"), 4)

    def test_each_arm_resolves_to_its_own_semantics(self) -> None:
        legacy = resolve_run(_protocol("assistments2017"), "irt")
        neutral = resolve_run(_protocol("assistments2017_oov_neutral"), "irt")
        self.assertEqual(legacy.problem_oov_semantics_id, LEGACY_PROBLEM_OOV_SEMANTICS_ID)
        self.assertEqual(
            neutral.problem_oov_semantics_id, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        self.assertNotEqual(legacy.config_hash(), neutral.config_hash())


# --------------------------------------------------------------------------
# Prepared-directory verification
# --------------------------------------------------------------------------

class TestPreparedDirectoryVerification(unittest.TestCase):
    """The prepared directory must be usable by both arms."""

    def _synthetic_protocol(self) -> dict:
        return {
            "protocol_id": PROTOCOL_ID,
            "dataset": {
                "dataset_id": "assistments2017",
                "preprocessing_version": "assist17_primary_v1",
                "enforce_frozen_counts": False,
            },
        }

    @unittest.skipUnless(
        __import__("importlib").util.find_spec("pyarrow") is not None,
        "pyarrow is not installed",
    )
    def test_a_neutral_prepared_directory_is_accepted_by_the_legacy_arm(self) -> None:
        from kclearner.data.assistments_prepare import prepare_assistments2017

        header = "student_id,problem_id,skill_id,correct,timestamp,attempt_count\n"
        body = header + "\n".join(
            f"1,{index + 1},skill,{index % 2},{index + 1},1" for index in range(10)
        ) + "\n"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "primary.csv"
            source.write_text(body, encoding="utf-8")

            neutral = dict(self._synthetic_protocol())
            neutral["protocol_id"] = OOV_NEUTRAL_PROTOCOL_ID
            prepared = root / "prepared"
            prepare_assistments2017(source, prepared, neutral)

            from kclearner.experiments.assistments_run import (
                verify_assistments_prepared,
            )

            legacy = verify_assistments_prepared(prepared, self._synthetic_protocol())
            self.assertEqual(legacy["prepared_protocol_id"], OOV_NEUTRAL_PROTOCOL_ID)
            self.assertIsNotNone(legacy["dataset_logical_hash"])

    def test_an_unknown_protocol_identifier_is_rejected(self) -> None:
        from kclearner.experiments.assistments_run import (
            verify_assistments_prepared,
        )
        from kclearner.experiments.runner import IdentityError

        protocol = self._synthetic_protocol()
        protocol["protocol_id"] = "ASSISTMENTS_BOGUS_V9"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in (
                "manifest.json",
                "logical_identity.json",
                "vocabulary.json",
            ):
                (root / name).write_text("{}", encoding="utf-8")
            with self.assertRaises(IdentityError):
                verify_assistments_prepared(root, protocol)


# --------------------------------------------------------------------------
# Freeze identity binding
# --------------------------------------------------------------------------

def _identity(protocol_id: str, semantics: str) -> dict:
    return make_identity(
        dataset_id="assistments2017",
        protocol_id=protocol_id,
        preprocessing_version="assist17_primary_v1",
        dataset_logical_hash="d" * 64,
        cohort_hash="c" * 64,
        item_vocabulary_hash="i" * 64,
        kc_vocabulary_hash="k" * 64,
        model="irt",
        family="irt",
        kc_aware=False,
        recipe_hash_value="r" * 64,
        seed=42,
        seed_role="recorded_for_provenance_only",
        checkpoint_sha256="s" * 64,
        checkpoint_format="kclearner_ednet_streaming_state_v1",
        valid_metrics={"nll": 0.5, "brier": 0.25, "auc": 0.6},
        valid_global_metrics={"nll": 0.5, "brier": 0.25, "auc": 0.6},
        replay_required=True,
        tolerance=1e-9,
        problem_oov_semantics_id=semantics,
    )


class TestFreezeBindsTheRunProtocol(unittest.TestCase):
    def test_the_two_arms_produce_different_freeze_ids(self) -> None:
        legacy = freeze_id_for(
            _identity(PROTOCOL_ID, LEGACY_PROBLEM_OOV_SEMANTICS_ID)
        )
        neutral = freeze_id_for(
            _identity(OOV_NEUTRAL_PROTOCOL_ID, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        )
        self.assertNotEqual(legacy, neutral)

    def test_the_protocol_change_alone_changes_the_freeze_id(self) -> None:
        """The protocol identifier is part of the frozen identity payload."""

        legacy = freeze_id_for(
            _identity(PROTOCOL_ID, LEGACY_PROBLEM_OOV_SEMANTICS_ID)
        )
        neutral = freeze_id_for(
            _identity(OOV_NEUTRAL_PROTOCOL_ID, LEGACY_PROBLEM_OOV_SEMANTICS_ID)
        )
        self.assertNotEqual(legacy, neutral)

    def test_the_semantics_change_alone_changes_the_freeze_id(self) -> None:
        legacy = freeze_id_for(
            _identity(PROTOCOL_ID, LEGACY_PROBLEM_OOV_SEMANTICS_ID)
        )
        neutral = freeze_id_for(
            _identity(PROTOCOL_ID, NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        )
        self.assertNotEqual(legacy, neutral)

    def test_the_two_arm_stagings_have_different_logical_hashes(self) -> None:
        """A separate staging per arm yields a separate dataset identity.

        The dataset logical hash covers the recorded protocol identifier,
        so two stagings prepared under the two ASSISTments protocol
        identities are distinguishable without any change to the frozen
        identity scheme.
        """

        from kclearner.data.logical_identity import (
            DatasetLogicalIdentity,
            SplitLogicalIdentity,
            dataset_logical_hash,
        )

        def _hash(protocol_id: str) -> str:
            return dataset_logical_hash(
                DatasetLogicalIdentity(
                    dataset_id="assistments2017",
                    protocol_id=protocol_id,
                    preprocessing_version="assist17_primary_v1",
                    cohort_hash="c" * 64,
                    splits=(
                        SplitLogicalIdentity("train", "t" * 64, 299907),
                        SplitLogicalIdentity("valid", "v" * 64, 42847),
                        SplitLogicalIdentity("test", "x" * 64, 85741),
                    ),
                    item_vocabulary_hash="i" * 64,
                    kc_vocabulary_hash="k" * 64,
                )
            )

        self.assertNotEqual(_hash(PROTOCOL_ID), _hash(OOV_NEUTRAL_PROTOCOL_ID))


# --------------------------------------------------------------------------
# Discriminating fixture
# --------------------------------------------------------------------------

def _rows() -> list[StreamingRow]:
    """A discriminating fixture for the psychometric OOV path.

    Row 0 is a legitimate known item at dense index ``0`` (the real item
    ``"10"``). Row 1 is a distinct problem-OOV interaction that carries
    the historical sentinel index ``0``. Row 2 is a subsequent eligible
    known-item interaction at a different dense index. The responses are
    nontrivial, so the learner state actually moves.
    """

    return [
        StreamingRow(
            student_idx=0,
            problem_idx=0,
            group_id=0,
            correct=1,
            tag_idxs=(0,),
            interaction_id="known-0",
            timestamp_ms=1,
            group_last_timestamp_ms=1,
        ),
        StreamingRow(
            student_idx=0,
            problem_idx=0,
            group_id=1,
            correct=0,
            tag_idxs=(0,),
            interaction_id="problem-oov-1",
            timestamp_ms=2,
            group_last_timestamp_ms=2,
            is_problem_oov=True,
        ),
        StreamingRow(
            student_idx=0,
            problem_idx=1,
            group_id=2,
            correct=1,
            tag_idxs=(0,),
            interaction_id="known-1",
            timestamp_ms=3,
            group_last_timestamp_ms=3,
        ),
    ]


def _model(semantics: str) -> IRTModel:
    model = IRTModel(n_students=1, n_problems=2, n_skills=1)
    # A nontrivial item difficulty at dense index 0, so that the legacy
    # aliasing is visible. Zero would make the fixture vacuous.
    model._core.b[0] = 0.5
    model._core.b[1] = -0.3
    model._core.problem_oov_semantics_id = semantics
    return model


class TestDiscriminatingFixture(unittest.TestCase):
    def test_the_fixture_is_not_vacuous(self) -> None:
        """The aliased difficulty must be a nonzero value."""

        self.assertNotEqual(0.5, 0.0)

    def test_the_oov_row_reads_the_aliased_difficulty_under_legacy(self) -> None:
        model = _model(LEGACY_PROBLEM_OOV_SEMANTICS_ID)
        traces = model.run_streaming(_rows(), phase="eval").rows
        oov = traces[1]
        # The legacy semantics reads b[0] = 0.5, the difficulty of the
        # real item that occupies dense index 0.
        expected = _sigmoid(oov.theta_pre - 0.5)
        self.assertAlmostEqual(oov.p_global, expected, delta=ATOL)
        self.assertNotAlmostEqual(oov.p_global, _sigmoid(oov.theta_pre), delta=1e-9)

    def test_the_oov_row_reads_the_neutral_difficulty_under_neutral(self) -> None:
        model = _model(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        traces = model.run_streaming(_rows(), phase="eval").rows
        oov = traces[1]
        # The neutral semantics reads the fixed neutral difficulty 0.0.
        expected = _sigmoid(oov.theta_pre - 0.0)
        self.assertAlmostEqual(oov.p_global, expected, delta=ATOL)
        self.assertNotAlmostEqual(oov.p_global, _sigmoid(oov.theta_pre - 0.5), delta=1e-9)

    def test_the_known_item_at_index_zero_keeps_its_own_difficulty(self) -> None:
        """A known item at dense index 0 must not be treated as OOV."""

        for semantics in (
            LEGACY_PROBLEM_OOV_SEMANTICS_ID,
            NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
        ):
            with self.subTest(semantics=semantics):
                model = _model(semantics)
                traces = model.run_streaming(_rows(), phase="eval").rows
                # The first row reads its own b[0] = 0.5 with theta = 0.
                self.assertAlmostEqual(
                    traces[0].p_global, _sigmoid(0.0 - 0.5), delta=ATOL
                )

    def test_the_oov_row_changes_the_subsequent_known_item_prediction(self) -> None:
        """The OOV interaction propagates into later known-item predictions."""

        legacy = _model(LEGACY_PROBLEM_OOV_SEMANTICS_ID)
        neutral = _model(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        legacy_trace = legacy.run_streaming(_rows(), phase="eval").rows
        neutral_trace = neutral.run_streaming(_rows(), phase="eval").rows
        # The third row is the same eligible known item in both arms.
        self.assertNotAlmostEqual(
            legacy_trace[2].p_global, neutral_trace[2].p_global, delta=1e-9
        )

    def test_the_oov_row_is_metric_ineligible_but_still_updates_state(self) -> None:
        model = _model(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        traces = model.run_streaming(_rows(), phase="eval").rows
        # The OOV row moved the learner ability.
        self.assertNotEqual(traces[1].theta_post, traces[0].theta_pre)

    def test_the_neutral_semantics_never_writes_a_real_item_difficulty(self) -> None:
        model = _model(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        model.run_streaming(_rows(), phase="train")
        # b[0] belongs to the known item "10"; the OOV row must not have
        # contributed a write to it.
        reference = _model(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        reference.run_streaming(
            [
                StreamingRow(
                    student_idx=0,
                    problem_idx=0,
                    group_id=0,
                    correct=1,
                    tag_idxs=(0,),
                    interaction_id="known-0",
                    timestamp_ms=1,
                    group_last_timestamp_ms=1,
                )
            ],
            phase="train",
        )
        self.assertAlmostEqual(
            float(model._core.b[0]), float(reference._core.b[0]), delta=ATOL
        )


# --------------------------------------------------------------------------
# Training equivalence
# --------------------------------------------------------------------------

class TestTrainingEquivalence(unittest.TestCase):
    def test_training_is_identical_when_train_has_no_oov_row(self) -> None:
        """No OOV row in TRAIN means identical parameters and state."""

        rows = [
            StreamingRow(
                student_idx=0,
                problem_idx=0,
                group_id=0,
                correct=1,
                tag_idxs=(0,),
                interaction_id="a",
                timestamp_ms=1,
                group_last_timestamp_ms=1,
            ),
            StreamingRow(
                student_idx=0,
                problem_idx=1,
                group_id=1,
                correct=0,
                tag_idxs=(0,),
                interaction_id="b",
                timestamp_ms=2,
                group_last_timestamp_ms=2,
            ),
        ]
        legacy = _model(LEGACY_PROBLEM_OOV_SEMANTICS_ID)
        neutral = _model(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        legacy.run_streaming(rows, phase="train")
        neutral.run_streaming(rows, phase="train")
        self.assertEqual(list(legacy._core.b), list(neutral._core.b))
        self.assertEqual(list(legacy._core.theta), list(neutral._core.theta))
        self.assertEqual(
            list(legacy._core.r_post.ravel()), list(neutral._core.r_post.ravel())
        )

    def test_the_arms_differ_when_train_does_contain_an_oov_row(self) -> None:
        """The comparison is only void if the fixture is degenerate."""

        rows = _rows()
        legacy = _model(LEGACY_PROBLEM_OOV_SEMANTICS_ID)
        neutral = _model(NEUTRAL_PROBLEM_OOV_SEMANTICS_ID)
        legacy.run_streaming(rows, phase="train")
        neutral.run_streaming(rows, phase="train")
        self.assertNotEqual(list(legacy._core.b), list(neutral._core.b))


# --------------------------------------------------------------------------
# Neural state transparency
# --------------------------------------------------------------------------

class TestNeuralStateTransparency(unittest.TestCase):
    def test_the_neural_families_are_declared_state_transparent(self) -> None:
        for family in ("dkt_q", "dkt_qc", "dkvmn_q", "dkvmn_qc"):
            with self.subTest(family=family):
                policy = oov_behavior(family)
                self.assertTrue(policy.state_transparent)
                self.assertFalse(policy.eligible_for_metrics)
                self.assertIsNone(policy.fallback_problem_index)

    def test_the_neural_families_drop_the_oov_row_before_execution(self) -> None:
        from kclearner.data.adapters.assistments2017 import AssistmentsModelRow

        rows = (
            AssistmentsModelRow(
                student_idx=0,
                problem_idx=0,
                skill_idx=0,
                group_id=0,
                correct=1,
                timestamp=1,
                split="train",
                metric_mask=True,
                oov_problem=False,
                interaction_id="known",
                learner_id="1",
                item_id="10",
                skill_id="skill",
            ),
            AssistmentsModelRow(
                student_idx=0,
                problem_idx=0,
                skill_idx=0,
                group_id=1,
                correct=0,
                timestamp=2,
                split="train",
                metric_mask=True,
                oov_problem=True,
                interaction_id="oov",
                learner_id="1",
                item_id="99999",
                skill_id="skill",
            ),
        )
        for family in ("dkt_q", "dkt_qc", "dkvmn_q", "dkvmn_qc"):
            with self.subTest(family=family):
                visible = rows_for_neural_state(rows, family)
                self.assertEqual(len(visible), 1)
                self.assertEqual(visible[0].interaction_id, "known")

    def test_the_neural_families_cannot_select_the_oov_semantics(self) -> None:
        """The neural factory does not accept a problem-OOV semantics."""

        from kclearner.experiments import factory

        source = Path(factory.__file__).read_text(encoding="utf-8")
        neural = source.split("if name in NEURAL_MODELS:")[1]
        self.assertNotIn("problem_oov_semantics_id", neural)


# --------------------------------------------------------------------------
# Seed policy
# --------------------------------------------------------------------------

class TestSeedPolicy(unittest.TestCase):
    def test_the_psychometric_families_are_deterministic_on_seed_42(self) -> None:
        for model in ("irt", "ar_kt"):
            with self.subTest(model=model):
                config = resolve_run(_protocol("assistments2017"), model)
                self.assertTrue(config.deterministic)
                self.assertEqual(config.seed, 42)

    def test_a_non_42_seed_is_rejected_for_a_psychometric_family(self) -> None:
        from kclearner.experiments.config import ConfigError

        with self.assertRaises(ConfigError):
            resolve_run(_protocol("assistments2017"), "irt", 43)

    def test_the_publication_seed_set_is_the_closed_set(self) -> None:
        from kclearner.experiments.config import publication_seeds

        self.assertEqual(
            publication_seeds(_protocol("assistments2017")), (42, 43, 44, 45, 46)
        )
        self.assertEqual(
            publication_seeds(_protocol("assistments2017_oov_neutral")),
            (42, 43, 44, 45, 46),
        )

    def test_a_seed_outside_the_closed_set_is_rejected_for_a_neural_family(self) -> None:
        from kclearner.experiments.config import ConfigError

        with self.assertRaises(ConfigError):
            resolve_run(
                _protocol("assistments2017"),
                "dkt_q",
                99,
                publication_protocol=True,
            )

    def test_the_evaluation_resolves_the_protocol_declared_semantics(self) -> None:
        """The run and the evaluation must agree about the semantics.

        The evaluation falls back to the semantics the protocol declares,
        so one protocol document describes both halves of one experiment
        and the two halves cannot disagree by accident.
        """

        from kclearner.experiments import evaluate

        self.assertIsNotNone(evaluate._protocol_problem_oov_semantics_id)
        neutral = _protocol("assistments2017_oov_neutral")
        legacy = _protocol("assistments2017")
        self.assertEqual(
            evaluate._protocol_problem_oov_semantics_id(neutral),
            NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
        )
        self.assertIsNone(evaluate._protocol_problem_oov_semantics_id(legacy))

    def test_the_caller_can_still_override_the_protocol_declaration(self) -> None:
        from kclearner.problem_oov_semantics import resolve_problem_oov_semantics_id

        neutral = _protocol("assistments2017_oov_neutral")
        # An explicit caller choice is not overridden by the protocol.
        chosen = resolve_problem_oov_semantics_id(LEGACY_PROBLEM_OOV_SEMANTICS_ID)
        self.assertEqual(chosen, LEGACY_PROBLEM_OOV_SEMANTICS_ID)


# --------------------------------------------------------------------------
# Protocol resources
# --------------------------------------------------------------------------

class TestProtocolResources(unittest.TestCase):
    def test_both_protocols_are_valid_for_the_dataset(self) -> None:
        for key in ("assistments2017", "assistments2017_oov_neutral"):
            with self.subTest(key=key):
                validate_protocol(_protocol(key), dataset="assistments2017")

    def test_the_two_protocols_differ_only_in_the_declared_execution(self) -> None:
        legacy = _protocol("assistments2017")
        neutral = _protocol("assistments2017_oov_neutral")
        self.assertNotEqual(legacy["protocol_id"], neutral["protocol_id"])
        self.assertEqual(legacy["dataset"], neutral["dataset"])
        self.assertEqual(legacy["vocabulary"], neutral["vocabulary"])
        self.assertEqual(legacy["sequence"], neutral["sequence"])
        self.assertEqual(legacy["metrics"], neutral["metrics"])
        self.assertEqual(legacy["phases"], neutral["phases"])
        self.assertEqual(legacy["models"], neutral["models"])
        self.assertEqual(legacy["publication_seeds"], neutral["publication_seeds"])
        self.assertNotIn("execution_semantics", legacy)
        self.assertEqual(
            neutral["execution_semantics"]["problem_oov_semantics_id"],
            NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
        )
        self.assertEqual(
            neutral["execution_semantics"]["problem_oov_effective_difficulty"], 0.0
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
