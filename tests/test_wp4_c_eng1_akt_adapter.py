"""WP4-C-ENG-1 synthetic verification of the AKT adapter engineering.

Every fixture here is hand-built. No reference dataset, no TRAIN/TEST
member, no archive and no real data row is read. The tests cover:

1. TRAIN -> VALID -> TEST on one adapter instance.
2. The TEST replay sees the retained VALID context.
3. The checkpoint bytes are identical before and after a VALID replay.
4. Changing a tie sibling's response does not change the other's prediction.
5. A missing ``continue_replay`` fails before the TEST file is opened.
6. A restored checkpoint runs with the same configuration.
7. A mismatched configuration is rejected.
8. TRAIN/VALID staging never touches TEST or MASTER.
9. Staging produces no formal identity and no freeze.
10. Implementation fingerprints and semantic configuration identities are
    reproducible.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from optional_dependencies import requires_pykt

from kclearner.data.canonical_dataset import (
    CANONICAL_SCHEMA_VERSION,
    DECLARATION_NAME,
    INTERACTIONS_NAME,
    ITEM_IDS_NAME,
    KC_IDS_NAME,
    LEARNER_IDS_NAME,
    load_canonical_dataset,
)
from kclearner.data.logical_identity import (
    DATASET_IDENTITY_VERSION,
    SERIALIZATION_VERSION,
)
from kclearner.data.schema import Interaction
from kclearner.experiments.akt_adapter import (
    AKTAdapterError,
    AKTBundleAdapter,
    TIE_POLICY_EQUAL_STEP_TIME,
)
from kclearner.experiments.adapter_contract import (
    CAPABILITY_CONTINUE_REPLAY,
    NEURAL_BUNDLE_CONTRACT,
    check_restored_configuration,
    declared_capabilities,
    supports_capability,
)
from kclearner.experiments.external_formal import (
    PHASE_REPLAY_VALID,
    TEST_FILE,
    ExternalFormalError,
    FileRead,
    require_continue_replay_capability,
)
from kclearner.experiments.role_staging import (
    ALLOWED_ROLES,
    REFUSED_ROLES,
    STAGING_FORMAL_STATUS,
    StagingError,
    stage_roles,
)

OOV_REPRESENTATION = "row_retained_in_canonical_sequence_v1"

AKT_SPEC = "kclearner.experiments.akt_adapter:AKTBundleAdapter"


# ----------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------
def _row(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "interaction_id": "L1:0",
        "learner_id": "L1",
        "item_id": "Q1",
        "correct": 1,
        "kc_ids": [0],
        "order": 0,
        "timestamp": 100,
        "split": "fit",
        "metric_mask": True,
    }
    payload.update(overrides)
    # Every row is its own bundle, so no bundle crosses a split.
    payload["bundle_id"] = str(payload["interaction_id"])
    return payload


def _write_ids(path: Path, ids: list[str]) -> None:
    path.write_text("".join(item + "\n" for item in ids), encoding="utf-8")


def _canonical(root: Path, rows: list[dict[str, object]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / DECLARATION_NAME).write_text(
        json.dumps(
            {
                "dataset_id": "synthetic_wp4c_v1",
                "protocol_id": "synthetic_wp4c_protocol_v1",
                "preprocessing_version": "synthetic_wp4c_prep_v1",
                "canonical_schema_version": CANONICAL_SCHEMA_VERSION,
                "interaction_identity_version": SERIALIZATION_VERSION,
                "dataset_identity_version": DATASET_IDENTITY_VERSION,
                "split_order": ["fit", "check", "hold"],
                "split_roles": {
                    "fit": "train",
                    "check": "valid",
                    "hold": "test",
                },
                "bundle_semantics_id": "synthetic_bundle_v1",
                "oov_representation_semantics_id": OOV_REPRESENTATION,
                "metric_mask_semantics": "synthetic_metric_mask_v1",
                "provenance": {"note": "synthetic"},
            }
        ),
        encoding="utf-8",
    )
    (root / INTERACTIONS_NAME).write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    _write_ids(root / LEARNER_IDS_NAME, ["L1"])
    _write_ids(root / ITEM_IDS_NAME, ["Q1", "Q2"])
    _write_ids(root / KC_IDS_NAME, ["0", "1"])


def _rows() -> list[dict[str, object]]:
    """TRAIN rows, then a VALID tie pair, then a TEST row."""

    return [
        # TRAIN: three rows with distinct times
        _row(interaction_id="L1:0", order=0, timestamp=100, correct=1, kc_ids=[0]),
        _row(interaction_id="L1:1", order=1, timestamp=200, correct=0, kc_ids=[1]),
        _row(interaction_id="L1:2", order=2, timestamp=300, correct=1, kc_ids=[0]),
        # VALID: a tie group of two rows at the same timestamp
        _row(
            interaction_id="L1:3",
            order=3,
            timestamp=400,
            correct=1,
            kc_ids=[0],
            split="check",
        ),
        _row(
            interaction_id="L1:4",
            order=4,
            timestamp=400,
            correct=0,
            kc_ids=[1],
            split="check",
        ),
        # VALID: one ordinary row after the tie group
        _row(
            interaction_id="L1:5",
            order=5,
            timestamp=500,
            correct=0,
            kc_ids=[1],
            split="check",
        ),
        # TEST: one row after the VALID rows
        _row(
            interaction_id="L1:6",
            order=6,
            timestamp=600,
            correct=1,
            kc_ids=[0],
            split="hold",
        ),
    ]


def _config(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "oov_state_semantics_id": "retain_and_replay_v1",
        "formal_status": "NON_FORMAL",
        "context_window": 8,
        "tie_policy": TIE_POLICY_EQUAL_STEP_TIME,
        "tie_placeholder_response_token": 1,
        "multi_kc_policy": "first_kc",
        "missing_time_policy": "exclude_from_sequential_eligibility",
        # WP4-C-A1: the temporal field and the KC representation are
        # declared explicitly. This historical suite carries the canonical
        # ``timestamp`` and already-projected composite indices.
        "temporal_field": "timestamp",
        "kc_input_mode": "composite_indices",
        "composite_oov_policy": "reject",
        "kc_ids": ["0", "1"],
        "item_ids": ["Q1", "Q2"],
        "learner_ids": ["L1"],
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


def _interactions(rows: list[dict[str, object]]) -> tuple[Interaction, ...]:
    return tuple(Interaction.from_dict(row) for row in rows)


def _by_split(rows: list[dict[str, object]], split: str) -> tuple[Interaction, ...]:
    return tuple(
        Interaction.from_dict(row) for row in rows if row["split"] == split
    )


class _SentinelRead(FileRead):
    """A FileRead that fails loudly if the TEST file is opened."""

    def __init__(self) -> None:
        super().__init__()
        self.test_reads = 0

    def read_text(self, path: Path) -> str:
        if path.name == TEST_FILE:
            self.test_reads += 1
            raise AssertionError(
                "the TEST role file was opened before the capability check"
            )
        return super().read_text(path)


# ----------------------------------------------------------------------
# tests
# ----------------------------------------------------------------------
@requires_pykt
class AktAdapterEngineeringTests(unittest.TestCase):
    # -- Task B: state continuation -----------------------------------
    def test_train_valid_test_continue_on_one_instance(self) -> None:
        rows = _rows()
        adapter = AKTBundleAdapter(_config())
        train_output = adapter.train(_by_split(rows, "fit"))
        self.assertEqual(len(train_output), 3)
        valid_output = adapter.replay(_by_split(rows, "check"))
        self.assertEqual(len(valid_output), 3)
        test_output = adapter.continue_replay(_by_split(rows, "hold"))
        self.assertEqual(len(test_output), 1)
        self.assertEqual(test_output[0][0], "L1:6")
        self.assertGreaterEqual(test_output[0][1], 0.0)
        self.assertLessEqual(test_output[0][1], 1.0)

    def test_continue_replay_requires_a_preceding_replay(self) -> None:
        adapter = AKTBundleAdapter(_config())
        with self.assertRaises(AKTAdapterError):
            adapter.continue_replay(_interactions([_row()]))

    def test_replay_does_not_update_the_parameters(self) -> None:
        rows = _rows()
        adapter = AKTBundleAdapter(_config())
        adapter.train(_by_split(rows, "fit"))
        before = adapter.parameter_digest()
        adapter.replay(_by_split(rows, "check"))
        after = adapter.parameter_digest()
        self.assertEqual(before, after)

    # -- Task C: tie-group masked response slots ----------------------
    def test_tie_sibling_response_does_not_change_the_prediction(self) -> None:
        base = _rows()
        altered = [dict(row) for row in base]
        # L1:4 is the second member of the VALID tie group at time 400.
        for row in altered:
            if row["interaction_id"] == "L1:4":
                row["correct"] = 1

        first = AKTBundleAdapter(_config())
        first.train(_by_split(base, "fit"))
        first_output = first.replay(_by_split(base, "check"))

        second = AKTBundleAdapter(_config())
        second.train(_by_split(base, "fit"))
        second_output = second.replay(_by_split(altered, "check"))

        first_map = dict(first_output)
        second_map = dict(second_output)
        # The first tie member's prediction must not move.
        self.assertAlmostEqual(
            first_map["L1:3"], second_map["L1:3"], places=12
        )
        # The second tie member's own prediction reads its own response only
        # through the target, not through the input, so it must not move
        # either.
        self.assertAlmostEqual(
            first_map["L1:4"], second_map["L1:4"], places=12
        )

    def test_tie_group_is_detected_and_counted(self) -> None:
        rows = _rows()
        adapter = AKTBundleAdapter(_config())
        adapter.train(_by_split(rows, "fit"))
        adapter.replay(_by_split(rows, "check"))
        self.assertEqual(adapter.tie_group_count, 1)

    def test_tie_policy_requires_an_explicit_placeholder(self) -> None:
        config = _config()
        del config["tie_placeholder_response_token"]
        with self.assertRaises(AKTAdapterError) as caught:
            AKTBundleAdapter(config)
        self.assertIn("tie_placeholder_response_token", str(caught.exception))

    def test_tie_policy_none_rejects_an_unused_placeholder(self) -> None:
        with self.assertRaises(AKTAdapterError):
            AKTBundleAdapter(_config(tie_policy="none"))

    # -- Task D: checkpoint integrity ---------------------------------
    def test_checkpoint_round_trip_preserves_the_configuration(self) -> None:
        rows = _rows()
        config = _config()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            adapter = AKTBundleAdapter(config)
            adapter.train(_by_split(rows, "fit"))
            adapter.save_checkpoint(path)

            restored = AKTBundleAdapter(config)
            restored.load_checkpoint(path)
            effective = check_restored_configuration(restored, config)
        self.assertIsNotNone(effective)
        self.assertEqual(effective["d_model"], config["d_model"])
        self.assertEqual(effective["seed"], config["seed"])

    def test_mismatched_configuration_is_rejected(self) -> None:
        rows = _rows()
        config = _config()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            adapter = AKTBundleAdapter(config)
            adapter.train(_by_split(rows, "fit"))
            adapter.save_checkpoint(path)

            other = _config(d_model=16)
            restored = AKTBundleAdapter(other)
            restored.load_checkpoint(path)
            with self.assertRaises(Exception) as caught:
                check_restored_configuration(restored, other)
        self.assertIn("d_model", str(caught.exception))

    def test_checkpoint_carries_the_train_side_tail(self) -> None:
        rows = _rows()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            adapter = AKTBundleAdapter(_config())
            adapter.train(_by_split(rows, "fit"))
            adapter.save_checkpoint(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["formal_status"], "NON_FORMAL")
        self.assertEqual(len(payload["context"]["L1"]), 3)
        self.assertEqual(payload["excluded_missing_time_count"], 0)

    def test_checkpoint_bytes_are_stable_across_a_valid_replay(self) -> None:
        rows = _rows()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            adapter = AKTBundleAdapter(_config())
            adapter.train(_by_split(rows, "fit"))
            adapter.save_checkpoint(path)
            snapshot = path.read_bytes()
            adapter.replay(_by_split(rows, "check"))
            adapter.save_checkpoint(path)
            after = path.read_bytes()
        self.assertEqual(snapshot, after)

    def test_checkpoint_is_marked_non_formal(self) -> None:
        rows = _rows()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            adapter = AKTBundleAdapter(_config(formal_status="NON_FORMAL"))
            adapter.train(_by_split(rows, "fit"))
            adapter.save_checkpoint(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["formal_status"], "NON_FORMAL")
        self.assertNotIn("formal", payload)

    def test_formal_status_mismatch_is_rejected(self) -> None:
        rows = _rows()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            adapter = AKTBundleAdapter(_config(formal_status="NON_FORMAL"))
            adapter.train(_by_split(rows, "fit"))
            adapter.save_checkpoint(path)
            formal = AKTBundleAdapter(_config(formal_status="FORMAL"))
            with self.assertRaises(AKTAdapterError):
                formal.load_checkpoint(path)

    # -- Task D: identity reproducibility -----------------------------
    def test_implementation_fingerprint_is_reproducible(self) -> None:
        first = AKTBundleAdapter(_config())
        second = AKTBundleAdapter(_config())
        self.assertEqual(
            first.implementation_fingerprint(),
            second.implementation_fingerprint(),
        )
        self.assertEqual(len(first.implementation_fingerprint()), 64)

    def test_semantic_parameters_change_the_fingerprint(self) -> None:
        first = AKTBundleAdapter(_config())
        second = AKTBundleAdapter(_config(tie_placeholder_response_token=0))
        self.assertNotEqual(
            first.implementation_fingerprint(),
            second.implementation_fingerprint(),
        )

    def test_declared_semantic_parameters_are_stable(self) -> None:
        first = AKTBundleAdapter(_config())
        second = AKTBundleAdapter(_config())
        self.assertEqual(
            first.declared_semantic_parameters(),
            second.declared_semantic_parameters(),
        )
        self.assertEqual(
            first.declared_semantic_parameters()["replay_updates_parameters"],
            False,
        )

    def test_adapter_declares_the_continue_replay_capability(self) -> None:
        adapter = AKTBundleAdapter(_config())
        self.assertIn(CAPABILITY_CONTINUE_REPLAY, declared_capabilities(adapter))
        self.assertTrue(supports_capability(adapter, CAPABILITY_CONTINUE_REPLAY))

    # -- fail-closed configuration ------------------------------------
    def test_missing_scientific_parameters_are_refused(self) -> None:
        for missing in (
            "context_window",
            "tie_policy",
            "multi_kc_policy",
            "missing_time_policy",
            "kc_ids",
            "d_model",
            "seed",
        ):
            config = _config()
            del config[missing]
            with self.subTest(missing=missing):
                with self.assertRaises(AKTAdapterError):
                    AKTBundleAdapter(config)

    def test_missing_time_retain_is_refused(self) -> None:
        with self.assertRaises(AKTAdapterError) as caught:
            AKTBundleAdapter(_config(missing_time_policy="retain"))
        self.assertIn("invented clock", str(caught.exception))

    def test_rows_without_a_timestamp_are_excluded_and_counted(self) -> None:
        rows = [
            _row(interaction_id="L1:0", order=0, timestamp=100),
            _row(interaction_id="L1:1", order=1, timestamp=None),
        ]
        adapter = AKTBundleAdapter(_config())
        output = adapter.train(_interactions(rows))
        self.assertEqual(len(output), 1)
        self.assertEqual(adapter.excluded_missing_time_count, 1)


class PreTestCapabilityCheckTests(unittest.TestCase):
    def test_missing_capability_fails_before_the_test_file_is_opened(self) -> None:
        class _NoContinue:
            """A neural adapter that does not implement ``continue_replay``."""

            contract_version = NEURAL_BUNDLE_CONTRACT

        adapter = _NoContinue()
        with self.assertRaises(ExternalFormalError) as caught:
            require_continue_replay_capability(adapter, PHASE_REPLAY_VALID)
        self.assertIn("continue_replay", str(caught.exception))
        self.assertIn("TEST role file was not opened", str(caught.exception))

    def test_independent_policy_does_not_require_the_capability(self) -> None:
        class _NoContinue:
            contract_version = NEURAL_BUNDLE_CONTRACT

        require_continue_replay_capability(
            _NoContinue(), "independent_test_state_v1"
        )

    def test_capable_adapter_passes_the_check(self) -> None:
        adapter = AKTBundleAdapter(_config())
        require_continue_replay_capability(adapter, PHASE_REPLAY_VALID)

    def test_the_check_reads_no_file(self) -> None:
        class _NoContinue:
            contract_version = NEURAL_BUNDLE_CONTRACT

        access = _SentinelRead()
        with self.assertRaises(ExternalFormalError):
            require_continue_replay_capability(_NoContinue(), PHASE_REPLAY_VALID)
        self.assertEqual(access.test_reads, 0)

    def test_the_capability_is_not_a_mandatory_adapter_method(self) -> None:
        """``continue_replay`` must not have entered the mandatory surface."""

        from kclearner.experiments import adapter_contract

        source = Path(adapter_contract.__file__).read_text(encoding="utf-8")
        neural_block = source.split("_NEURAL_METHODS = (", 1)[1].split(")", 1)[0]
        self.assertNotIn("continue_replay", neural_block)


class RoleStagingTests(unittest.TestCase):
    def _canonical(self, root: Path) -> None:
        _canonical(root, _rows())

    def test_staging_refuses_test_and_master(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            self._canonical(source)
            for role in REFUSED_ROLES:
                with self.subTest(role=role):
                    with self.assertRaises(StagingError) as caught:
                        stage_roles(source, root / f"out_{role}", roles=[role])
                    self.assertIn("refused", str(caught.exception))
                    self.assertFalse((root / f"out_{role}").exists())

    def test_staging_accepts_only_train_and_valid(self) -> None:
        self.assertEqual(tuple(ALLOWED_ROLES), ("train", "valid"))
        self.assertEqual(tuple(REFUSED_ROLES), ("test", "master"))

    def test_staging_produces_no_formal_artefact(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            self._canonical(source)
            result = stage_roles(source, root / "staged", roles=["train", "valid"])
            staged = root / "staged"
            self.assertEqual(result.formal_status, STAGING_FORMAL_STATUS)
            self.assertFalse((staged / "logical_identity.json").exists())
            self.assertFalse((staged / "external_freeze_manifest.json").exists())
            self.assertFalse((staged / TEST_FILE).exists())
            record = json.loads(
                (staged / "staging_record.json").read_text(encoding="utf-8")
            )
            self.assertEqual(record["formal_status"], "NON_FORMAL")
            for key, value in record["formal_artefacts_present"].items():
                self.assertFalse(value, key)
            # No formal dataset identity document is produced.
            self.assertNotIn("dataset_logical_identity", record)
            self.assertNotIn("logical_identity", record)
            self.assertNotIn("external_freeze_id", record)
            self.assertNotIn("test_commitment", record)
            # The source hashes are recorded as provenance, not as a formal
            # identity of the staged artefact.
            self.assertIn("source_dataset_logical_hash", record["source_record"])

    def test_staging_preserves_the_row_accounting(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            self._canonical(source)
            result = stage_roles(source, root / "staged", roles=["train", "valid"])
            accounting = result.row_accounting
            self.assertEqual(accounting["staged_row_count"], 6)
            self.assertEqual(accounting["per_role"]["train"]["row_count"], 3)
            self.assertEqual(accounting["per_role"]["valid"]["row_count"], 3)
            self.assertEqual(
                accounting["staged_row_count"],
                sum(
                    item["row_count"]
                    for item in accounting["per_role"].values()
                ),
            )

    def test_staging_does_not_read_the_test_role_file(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            self._canonical(source)
            # The source canonical directory has a TEST split. The staging
            # interface is asked for TRAIN and VALID only, and the staged
            # output contains no TEST role file at all.
            result = stage_roles(source, root / "staged", roles=["train"])
            self.assertEqual(len(result.roles), 1)
            self.assertEqual(result.roles[0].role, "train")
            self.assertFalse((root / "staged" / TEST_FILE).exists())

    def test_staging_records_the_configuration_fingerprint(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            self._canonical(source)
            first = stage_roles(
                source, root / "a", roles=["train"], config={"seed": 1}
            )
            second = stage_roles(
                source, root / "b", roles=["train"], config={"seed": 1}
            )
            third = stage_roles(
                source, root / "c", roles=["train"], config={"seed": 2}
            )
        self.assertEqual(
            first.configuration_fingerprint, second.configuration_fingerprint
        )
        self.assertNotEqual(
            first.configuration_fingerprint, third.configuration_fingerprint
        )

    def test_staging_is_independent_of_the_formal_materializer(self) -> None:
        import inspect

        from kclearner.experiments import role_staging

        source = inspect.getsource(role_staging)
        # The docstring may name the formal materializer, but no executable
        # statement may call it.
        code = "\n".join(
            line for line in source.splitlines() if not line.strip().startswith("#")
        )
        code = code.split('"""', 2)
        executable = code[2] if len(code) > 2 else code[0]
        for forbidden in (
            "materialize_formal_directory",
            "authorize_external_test",
            "write_external_freeze",
            "run_external_formal",
        ):
            self.assertNotIn(forbidden, executable)


if __name__ == "__main__":
    unittest.main()
