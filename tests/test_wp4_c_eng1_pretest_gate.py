"""WP4-C-ENG-1 end-to-end check of the pre-TEST capability gate.

This test exercises the **real** formal path
(:func:`kclearner.experiments.external_formal.authorize_external_test`)
with a synthetic canonical directory, and proves that a neural adapter
without the ``continue_replay`` capability fails **before** the TEST role
file is opened.

No reference dataset and no real TEST row is read. Every row here is
hand-built, and the TEST role file is a synthetic fixture written by this
test.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from kclearner.data.canonical_dataset import (
    CANONICAL_SCHEMA_VERSION,
    DECLARATION_NAME,
    INTERACTIONS_NAME,
    ITEM_IDS_NAME,
    KC_IDS_NAME,
    LEARNER_IDS_NAME,
)
from kclearner.data.logical_identity import (
    DATASET_IDENTITY_VERSION,
    SERIALIZATION_VERSION,
)
from kclearner.experiments.external_formal import (
    PHASE_REPLAY_VALID,
    TEST_FILE,
    ExternalFormalError,
    FileRead,
    authorize_external_test,
    materialize_formal_directory,
    run_external_formal,
    write_external_freeze,
)

OOV_REPRESENTATION = "row_retained_in_canonical_sequence_v1"

#: A neural adapter that declares the phase-2 policy but does not
#: implement ``continue_replay``. This is exactly the contract gap that
#: WP4-A-R2-Final-R1 §2.6 describes.
_NO_CONTINUE_ADAPTER = '''
import json
from pathlib import Path

from kclearner.experiments.adapter_contract import (
    FINGERPRINT_SCOPE_SINGLE_MODULE,
    NEURAL_BUNDLE_CONTRACT,
)


class NoContinueReplayAdapter:
    """A neural adapter that never learned to continue a replay."""

    contract_version = NEURAL_BUNDLE_CONTRACT
    implementation_id = "no_continue_replay_v1"
    checkpoint_format_id = "no_continue_replay_state_v1"
    traversal_id = "recorded_split_order"
    execution_semantics_id = "no_continue_replay_v1"
    fingerprint_coverage = FINGERPRINT_SCOPE_SINGLE_MODULE
    supported_oov_representations = ("row_retained_in_canonical_sequence_v1",)
    supported_phase_state_semantics = (
        "independent_test_state_v1",
        "replay_valid_before_test_v1",
    )

    def __init__(self, config):
        oov = config.get("oov_state_semantics_id")
        if oov != "retain_and_replay_v1":
            raise ValueError(oov)
        self.oov_state_semantics_id = oov
        self._trained = {}

    def validate_dataset_contract(self, dataset):
        if dataset.oov_representation_semantics_id not in self.supported_oov_representations:
            raise ValueError(dataset.oov_representation_semantics_id)

    def train(self, rows):
        self._trained = {rows[0].learner_id: len(rows)} if rows else {}
        return tuple((row.interaction_id, 0.5) for row in rows)

    def replay(self, rows):
        return tuple((row.interaction_id, 0.25) for row in rows)

    def save_checkpoint(self, path):
        Path(path).write_text(
            json.dumps({"format_id": self.checkpoint_format_id, "trained": self._trained}),
            encoding="utf-8",
        )

    def load_checkpoint(self, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_id") != self.checkpoint_format_id:
            raise ValueError("checkpoint format_id does not match")
        self._trained = payload.get("trained", {})
'''


def _row(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "interaction_id": "L1:0",
        "learner_id": "L1",
        "item_id": "Q1",
        "correct": 1,
        "kc_ids": [3],
        "order": 0,
        "timestamp": 100,
        "split": "fit",
        "metric_mask": True,
    }
    payload.update(overrides)
    payload["bundle_id"] = str(payload["interaction_id"])
    return payload


def _write_ids(path: Path, ids: list[str]) -> None:
    path.write_text("".join(item + "\n" for item in ids), encoding="utf-8")


def _recomputed_freeze_id(freeze: dict) -> str:
    """Recompute the freeze id with the framework's own canonicalization."""

    from kclearner.experiments.external_formal import _canonical_identity_json

    identity = {
        key: value
        for key, value in freeze.items()
        if key not in ("external_freeze_id", "descriptive_provenance")
    }
    return hashlib.sha256(
        _canonical_identity_json(identity).encode("utf-8")
    ).hexdigest()


def _canonical(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / DECLARATION_NAME).write_text(
        json.dumps(
            {
                "dataset_id": "synthetic_wp4c_gate_v1",
                "protocol_id": "synthetic_wp4c_gate_protocol_v1",
                "preprocessing_version": "synthetic_wp4c_gate_prep_v1",
                "canonical_schema_version": CANONICAL_SCHEMA_VERSION,
                "interaction_identity_version": SERIALIZATION_VERSION,
                "dataset_identity_version": DATASET_IDENTITY_VERSION,
                "split_order": ["fit", "check", "hold"],
                "split_roles": {"fit": "train", "check": "valid", "hold": "test"},
                "bundle_semantics_id": "synthetic_bundle_v1",
                "oov_representation_semantics_id": OOV_REPRESENTATION,
                "metric_mask_semantics": "synthetic_metric_mask_v1",
                "provenance": {"note": "synthetic"},
            }
        ),
        encoding="utf-8",
    )
    rows = [
        _row(interaction_id="L1:0", order=0, timestamp=100, split="fit"),
        _row(interaction_id="L1:1", order=1, timestamp=200, split="fit"),
        _row(interaction_id="L1:2", order=2, timestamp=300, split="check"),
        _row(interaction_id="L1:3", order=3, timestamp=400, split="hold"),
    ]
    (root / INTERACTIONS_NAME).write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    _write_ids(root / LEARNER_IDS_NAME, ["L1"])
    _write_ids(root / ITEM_IDS_NAME, ["Q1"])
    _write_ids(root / KC_IDS_NAME, ["3"])


class _CountingRead(FileRead):
    """Counts how often the TEST role file is opened."""

    def __init__(self) -> None:
        super().__init__()
        self.test_reads = 0

    def read_text(self, path: Path) -> str:
        if path.name == TEST_FILE:
            self.test_reads += 1
        return super().read_text(path)


class PreTestGateEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        module_path = self.root / "no_continue_replay_adapter.py"
        module_path.write_text(_NO_CONTINUE_ADAPTER, encoding="utf-8")
        sys.path.insert(0, str(self.root))
        self.module_path = module_path
        combined = self.root / "combined"
        _canonical(combined)
        self.formal = self.root / "formal"
        materialize_formal_directory(combined, self.formal)
        self.spec = "no_continue_replay_adapter:NoContinueReplayAdapter"
        self.config = {"oov_state_semantics_id": "retain_and_replay_v1", "seed": 5}

    def tearDown(self) -> None:
        sys.modules.pop("no_continue_replay_adapter", None)
        if sys.path and sys.path[0] == str(self.root):
            sys.path.pop(0)
        self.tmp.cleanup()

    def test_formal_run_fails_fast_before_train(self) -> None:
        """The capability check runs before TRAIN, not at seal-open time."""

        access = _CountingRead()
        with self.assertRaises(ExternalFormalError) as caught:
            run_external_formal(
                self.formal,
                self.spec,
                self.config,
                phase_state_semantics_id=PHASE_REPLAY_VALID,
                runs_dir=self.root / "runs",
                access=access,
            )
        self.assertIn("continue_replay", str(caught.exception))
        self.assertEqual(access.test_reads, 0)
        self.assertFalse((self.root / "runs").exists())

    def test_the_test_file_is_never_opened_for_a_capability_less_adapter(self) -> None:
        """No TEST row is read on any path for a capability-less adapter.

        The capability gate is checked at the earliest point of the chain
        (``run_external_formal``), so the phase-2 policy can never reach
        the authorization stage. The authorization-stage gate is a
        defence-in-depth repetition of the same check.
        """

        access = _CountingRead()
        with self.assertRaises(ExternalFormalError) as caught:
            run_external_formal(
                self.formal,
                self.spec,
                self.config,
                phase_state_semantics_id=PHASE_REPLAY_VALID,
                runs_dir=self.root / "runs2",
                access=access,
            )
        self.assertIn("continue_replay", str(caught.exception))
        self.assertEqual(access.test_reads, 0)

        # The independent policy needs no capability, so the chain runs
        # through to the freeze without ever opening the TEST role file.
        access = _CountingRead()
        run = run_external_formal(
            self.formal,
            self.spec,
            self.config,
            phase_state_semantics_id="independent_test_state_v1",
            runs_dir=self.root / "runs",
            access=access,
        )
        write_external_freeze(run, self.formal, access=access)
        self.assertEqual(access.test_reads, 0)

    def test_the_authorization_stage_gate_is_reached_and_refuses(self) -> None:
        """The authorization-stage gate refuses before the TEST read.

        The freeze manifest is rebuilt for the phase-2 policy so that the
        refusal comes from the capability gate rather than from an
        earlier identity check.
        """

        access = _CountingRead()
        run = run_external_formal(
            self.formal,
            self.spec,
            self.config,
            phase_state_semantics_id="independent_test_state_v1",
            runs_dir=self.root / "runs",
            access=access,
        )
        write_external_freeze(run, self.formal, access=access)

        freeze = json.loads(
            (run.run_dir / "external_freeze_manifest.json").read_text(encoding="utf-8")
        )
        freeze["phase_state_semantics_id"] = PHASE_REPLAY_VALID
        # The freeze id must recompute, so that the refusal comes from the
        # capability gate and not from the freeze identity check.
        freeze.pop("external_freeze_id", None)
        freeze.pop("descriptive_provenance", None)
        freeze["external_freeze_id"] = _recomputed_freeze_id(freeze)
        tampered = run.run_dir / "phase2_freeze.json"
        tampered.write_text(json.dumps(freeze), encoding="utf-8")

        access = _CountingRead()
        with self.assertRaises(Exception) as caught:
            authorize_external_test(
                tampered,
                self.formal,
                self.spec,
                self.config,
                enable_test=True,
                access=access,
            )
        self.assertEqual(access.test_reads, 0)
        self.assertNotIsInstance(caught.exception, AssertionError)
        self.assertIn("continue_replay", str(caught.exception))
        self.assertIn("TEST role file was not opened", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
