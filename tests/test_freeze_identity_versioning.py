"""Native freeze identity versioning.

The native freeze identity is version stamped by its payload:

* ``experiment_freeze_identity_v1`` is the original public v0.2.0 payload
  definition with 26 fields. It does not bind the problem-OOV execution
  semantics. A historical manifest is verified against that original
  definition, and it never authorizes a new execution.
* ``experiment_freeze_identity_v2`` is the current payload definition with
  27 fields. It binds the problem-OOV execution semantics explicitly.

The interim development format of WP3.6-R (a v1 identity that carries the
new field) is rejected explicitly. It is never silently upgraded.

No real dataset, no private project, no checkpoint, and no TEST.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from kclearner.experiments.evaluate import EvaluateError, run_evaluation  # noqa: E402
from kclearner.experiments.freeze import (  # noqa: E402
    AUTHORIZATION_IDENTITY_VERSION,
    FreezeError,
    IDENTITY_VERSION,
    IDENTITY_VERSION_V1,
    IDENTITY_VERSION_V2,
    canonical_freeze_json,
    freeze_id_for,
    identity_keys_for,
    load_freeze_manifest,
    make_identity,
    require_authorization_identity,
    write_freeze_manifest,
)
from kclearner.problem_oov_semantics import (  # noqa: E402
    LEGACY_PROBLEM_OOV_SEMANTICS_ID,
    NEUTRAL_PROBLEM_OOV_SEMANTICS_ID,
)

#: Recorded outputs of the public v0.2.0 freeze helper for one fixed
#: synthetic v1 identity: its key order, its canonical serialization and
#: its freeze id. The historical source itself is not part of this
#: repository, so the reference is a plain-text fixture.
V1_REFERENCE_PATH = TESTS_DIR / "fixtures" / "freeze_identity" / "v0_2_0_v1_reference.json"


def _v1_reference() -> dict:
    """Load the public v0.2.0 reference outputs."""

    return json.loads(V1_REFERENCE_PATH.read_text(encoding="utf-8"))


def _identity(**overrides):
    base = make_identity(
        dataset_id="assistments2017",
        protocol_id="ASSISTMENTS2017_MAIN_V1",
        preprocessing_version="assist17_main_v1",
        dataset_logical_hash="d" * 64,
        cohort_hash="c" * 64,
        item_vocabulary_hash="i" * 64,
        kc_vocabulary_hash="k" * 64,
        model="irt",
        family="irt",
        kc_aware=False,
        recipe_hash_value="r" * 64,
        seed=42,
        seed_role="single",
        checkpoint_sha256="s" * 64,
        checkpoint_format="native_state_v1",
        valid_metrics={"nll": 0.5, "brier": 0.25, "auc": 0.6},
        valid_global_metrics={"nll": 0.5, "brier": 0.25, "auc": 0.6},
        replay_required=True,
        tolerance=1e-9,
    )
    base.update(overrides)
    return base


class NativeIdentityVersionTests(unittest.TestCase):
    """A1: the version string describes the payload definition."""

    def test_the_current_version_is_v2(self) -> None:
        self.assertEqual(IDENTITY_VERSION, IDENTITY_VERSION_V2)
        self.assertEqual(IDENTITY_VERSION, "experiment_freeze_identity_v2")
        self.assertEqual(IDENTITY_VERSION_V1, "experiment_freeze_identity_v1")

    def test_the_two_payload_definitions_have_the_documented_sizes(self) -> None:
        self.assertEqual(len(identity_keys_for({"identity_version": IDENTITY_VERSION_V1})), 26)
        self.assertEqual(len(identity_keys_for({"identity_version": IDENTITY_VERSION_V2})), 27)

    def test_only_v2_binds_the_problem_oov_semantics(self) -> None:
        self.assertNotIn(
            "problem_oov_semantics_id",
            identity_keys_for({"identity_version": IDENTITY_VERSION_V1}),
        )
        self.assertIn(
            "problem_oov_semantics_id",
            identity_keys_for({"identity_version": IDENTITY_VERSION_V2}),
        )

    def test_a_new_identity_is_a_v2_identity(self) -> None:
        self.assertEqual(
            _identity()["identity_version"], IDENTITY_VERSION_V2
        )

    def test_the_historical_and_the_corrected_v2_identities_are_distinct(self) -> None:
        historical = _identity(
            problem_oov_semantics_id=LEGACY_PROBLEM_OOV_SEMANTICS_ID
        )
        corrected = _identity(
            problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        self.assertEqual(historical["identity_version"], IDENTITY_VERSION_V2)
        self.assertEqual(corrected["identity_version"], IDENTITY_VERSION_V2)
        self.assertNotEqual(freeze_id_for(historical), freeze_id_for(corrected))

    def test_a_v2_semantics_mismatch_changes_the_freeze_id(self) -> None:
        identity = _identity(
            problem_oov_semantics_id=NEUTRAL_PROBLEM_OOV_SEMANTICS_ID
        )
        before = freeze_id_for(identity)
        identity["problem_oov_semantics_id"] = LEGACY_PROBLEM_OOV_SEMANTICS_ID
        self.assertNotEqual(before, freeze_id_for(identity))

    def test_an_unknown_identity_version_is_rejected(self) -> None:
        identity = _identity()
        identity["identity_version"] = "experiment_freeze_identity_v99"
        with self.assertRaises(FreezeError) as ctx:
            freeze_id_for(identity)
        self.assertIn("unknown native freeze identity version", str(ctx.exception))

    def test_a_v1_identity_is_never_written(self) -> None:
        identity = _identity()
        identity["identity_version"] = IDENTITY_VERSION_V1
        identity.pop("problem_oov_semantics_id")
        with TemporaryDirectory() as folder:
            with self.assertRaises(FreezeError) as ctx:
                write_freeze_manifest(Path(folder), identity, {})
            self.assertIn("must use identity version", str(ctx.exception))


class OriginalV1VerificationTests(unittest.TestCase):
    """A2: an original v1 manifest is verifiable against its own definition."""

    def test_an_original_v1_manifest_is_verified(self) -> None:
        reference = _v1_reference()
        identity = reference["identity"]
        original_freeze_id = reference["freeze_id"]
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            path = folder / "freeze_manifest.json"
            path.write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "identity": identity,
                        "freeze_id": original_freeze_id,
                        "provenance": {},
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            # The CURRENT code reproduces the v0.2.0 key order, canonical
            # body and freeze id, byte for byte.
            self.assertEqual(list(identity), reference["identity_key_order"])
            self.assertEqual(
                canonical_freeze_json(identity),
                reference["canonical_freeze_json"],
            )
            self.assertEqual(freeze_id_for(identity), original_freeze_id)
            loaded = load_freeze_manifest(path)
            self.assertEqual(loaded["freeze_id"], original_freeze_id)

    def test_a_tampered_v1_identity_is_rejected(self) -> None:
        reference = _v1_reference()
        identity = reference["identity"]
        original_freeze_id = reference["freeze_id"]
        tampered = dict(identity)
        tampered["dataset_logical_hash"] = "9" * 64
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            path = folder / "freeze_manifest.json"
            path.write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "identity": tampered,
                        "freeze_id": original_freeze_id,
                        "provenance": {},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(FreezeError) as ctx:
                load_freeze_manifest(path)
            self.assertIn("freeze_id does not match", str(ctx.exception))


class InterimDevelopmentFormatTests(unittest.TestCase):
    """A3: the unreleased interim format is refused, not upgraded."""

    def test_a_v1_identity_with_the_new_field_is_rejected(self) -> None:
        identity = _identity()
        identity["identity_version"] = IDENTITY_VERSION_V1
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "freeze_manifest.json"
            path.write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "identity": identity,
                        "freeze_id": "0" * 64,
                        "provenance": {},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(FreezeError) as ctx:
                load_freeze_manifest(path)
            message = str(ctx.exception)
            self.assertIn("interim development format", message)
            self.assertIn("not upgraded automatically", message)


class AuthorizationGateTests(unittest.TestCase):
    """A2: a historical v1 manifest never authorizes a new execution."""

    def test_the_authorization_version_is_v2(self) -> None:
        self.assertEqual(
            AUTHORIZATION_IDENTITY_VERSION, IDENTITY_VERSION_V2
        )

    def test_a_v1_identity_does_not_authorize(self) -> None:
        identity = _identity()
        identity["identity_version"] = IDENTITY_VERSION_V1
        identity.pop("problem_oov_semantics_id")
        with self.assertRaises(FreezeError) as ctx:
            require_authorization_identity(identity)
        self.assertIn("read-only historical verification record", str(ctx.exception))

    def test_a_v2_identity_authorizes(self) -> None:
        require_authorization_identity(_identity())

    def test_an_old_v1_manifest_does_not_open_test(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            identity = _identity()
            identity["identity_version"] = IDENTITY_VERSION_V1
            identity.pop("problem_oov_semantics_id")
            path = folder / "freeze_manifest.json"
            path.write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "identity": identity,
                        "freeze_id": freeze_id_for(identity),
                        "provenance": {},
                    }
                ),
                encoding="utf-8",
            )
            opened = []

            def test_rows():
                opened.append("test")
                return [], []

            def replay(_rows, _masks):
                class _Score:
                    headline = {"nll": 0.5, "brier": 0.25, "auc": 0.6}
                    global_metrics = {"nll": 0.5, "brier": 0.25, "auc": 0.6}

                    def __call__(self, _r, _m):
                        return {"nll": 0.5, "brier": 0.25, "auc": 0.6, "n": 0}

                return _Score()

            with self.assertRaises(EvaluateError) as ctx:
                run_evaluation(
                    path,
                    enable_test=True,
                    dataset_logical_hash=identity["dataset_logical_hash"],
                    checkpoint_path=folder / "missing.npz",
                    recipe_hash_value=identity["recipe_hash"],
                    seed=42,
                    output_dir=folder / "out",
                    valid_rows=lambda: ([], []),
                    test_rows=test_rows,
                    replay=replay,
                    neural_context=lambda: None,
                )
            self.assertIn("read-only historical verification record", str(ctx.exception))
            self.assertEqual(opened, [])
            self.assertEqual(list((folder / "out").rglob("test_result.json")), [])


class ExternalFormalIdentityIsolationTests(unittest.TestCase):
    """A4: the external formal identity family is untouched."""

    def test_the_external_formal_identity_version_is_unchanged(self) -> None:
        from kclearner.experiments.external_formal import (
            EXTERNAL_EXPERIMENT_IDENTITY_VERSION,
        )

        self.assertEqual(
            EXTERNAL_EXPERIMENT_IDENTITY_VERSION,
            "external_experiment_identity_v1",
        )

    def test_the_external_formal_identity_does_not_bind_the_native_field(
        self,
    ) -> None:
        import kclearner.experiments.external_formal as external_formal

        source = Path(external_formal.__file__).read_text(encoding="utf-8")
        self.assertNotIn("problem_oov_semantics_id", source)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
