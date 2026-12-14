"""WP3.1-R-B: same-version implementation content binding.

These tests exercise the real production identity resolution, fingerprint
selection, formal eligibility, implementation hashing, freeze hashing and
authorization guards in
:mod:`kclearner.experiments.adapter_contract` and
:mod:`kclearner.experiments.external_formal`.

Only two things are simulated:

* the discovery of the distribution metadata, through a stub that returns
  exactly the one synthetic candidate under test, so two candidates are
  never simultaneously visible and never become ambiguous;
* the dataset, which is the existing minimal synthetic formal tree.

No real data is read. No environment is changed. No wheel is built.

The cases are:

* two legal same-version distributions with different adapter bytes
  obtain different formal implementation identities;
* a non-editable distribution whose adapter supplies no content
  fingerprint is not formally freeze eligible, and no new formal freeze
  can be created for it, not even through the low level freeze API;
* a content-bound freeze authorizes a TEST execution of the same
  implementation and refuses a different implementation;
* a historical version-only manifest still passes the read-only identity
  validation, but it cannot authorize a new TEST execution, and the
  refusal happens before any TEST role row is read;
* a manifest whose ``implementation_fingerprint_value`` key is absent
  entirely is refused as well, so a missing key can never be read as a
  valid content fingerprint (WP3.8-A gap G1).
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from kclearner.experiments import adapter_contract as contract
from kclearner.experiments import external_formal
from kclearner.experiments.external_formal import (
    ExternalFormalError,
    authorize_external_test,
    run_external_formal,
    write_external_freeze,
)
from test_external_formal import RecordingRead, _formal_tree
from wp3_1_r_b_synthetic_install import (
    CLASS_NAME,
    MODULE_NAME,
    SyntheticInstalledDistribution,
)

ADAPTER_SPEC = f"{MODULE_NAME}:{CLASS_NAME}"
CONFIG = {"oov_state_semantics_id": "retain_and_score_v1"}


def _patched_discovery(distribution):
    """Replace only the distribution metadata discovery."""

    def _distributions(**_kwargs):
        return [distribution]

    return mock.patch.object(
        contract.importlib_metadata, "distributions", _distributions
    )


class SyntheticInstalledLifecycleTests(unittest.TestCase):
    """The formal lifecycle against a synthetic installed distribution."""

    def _build(self, root: Path, marker: str, supply: bool = True):
        return SyntheticInstalledDistribution(
            root, marker=marker, supply_fingerprint=supply
        )

    # -- the same-version counterexample ------------------------------

    def test_two_same_version_builds_obtain_different_formal_identities(self) -> None:
        """The F1-d collision is removed for a non-editable installation."""

        observed = []
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for marker in ("BUILD_A", "BUILD_B"):
                distribution = self._build(root / marker, marker)
                self.assertTrue(distribution.record_digest_matches())
                with distribution.imported():
                    with _patched_discovery(distribution.distribution()):
                        adapter = distribution.load_adapter(CONFIG)
                        provenance = contract.adapter_provenance(adapter, CONFIG)
                observed.append(
                    {
                        "marker": marker,
                        "content_sha256": distribution.content_sha256,
                        "source_mode": provenance.source_mode,
                        "kind": provenance.identity[
                            "implementation_fingerprint_kind"
                        ],
                        "scope": provenance.identity[
                            "implementation_fingerprint_scope"
                        ],
                        "value": provenance.identity[
                            "implementation_fingerprint_value"
                        ],
                        "eligible": provenance.formal_freeze_eligible,
                        "implementation_hash": external_formal._implementation_hash(
                            provenance
                        ),
                    }
                )

        first, second = observed
        self.assertEqual(first["source_mode"], "versioned_non_editable")
        self.assertEqual(second["source_mode"], "versioned_non_editable")
        self.assertEqual(first["kind"], "adapter_supplied")
        self.assertEqual(second["kind"], "adapter_supplied")
        self.assertEqual(first["scope"], "complete_implementation")
        self.assertEqual(second["scope"], "complete_implementation")
        self.assertNotEqual(first["content_sha256"], second["content_sha256"])
        self.assertNotEqual(first["value"], second["value"])
        self.assertTrue(first["eligible"])
        self.assertTrue(second["eligible"])
        self.assertNotEqual(
            first["implementation_hash"], second["implementation_hash"]
        )

    def test_the_identity_of_one_build_is_stable_across_resolutions(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            distribution = self._build(root, "STABLE")
            hashes = []
            for _ in range(2):
                with distribution.imported():
                    with _patched_discovery(distribution.distribution()):
                        adapter = distribution.load_adapter(CONFIG)
                        provenance = contract.adapter_provenance(adapter, CONFIG)
                hashes.append(external_formal._implementation_hash(provenance))
            self.assertEqual(hashes[0], hashes[1])

    # -- fail closed without a content fingerprint --------------------

    def test_a_non_editable_source_without_a_content_fingerprint_is_ineligible(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            distribution = self._build(root, "NO_FINGERPRINT", supply=False)
            self.assertTrue(distribution.record_digest_matches())
            with distribution.imported():
                with _patched_discovery(distribution.distribution()):
                    adapter = distribution.load_adapter(CONFIG)
                    provenance = contract.adapter_provenance(adapter, CONFIG)
        self.assertEqual(provenance.source_mode, "versioned_non_editable")
        self.assertEqual(
            provenance.identity["implementation_fingerprint_kind"],
            contract.FINGERPRINT_KIND_DISTRIBUTION,
        )
        self.assertEqual(
            provenance.identity["implementation_fingerprint_scope"],
            contract.FINGERPRINT_SCOPE_DISTRIBUTION,
        )
        self.assertIsNone(provenance.identity["implementation_fingerprint_value"])
        self.assertFalse(provenance.formal_freeze_eligible)

    def test_no_formal_run_is_created_without_a_content_fingerprint(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            formal = _formal_tree(root)
            distribution = self._build(root, "NO_FINGERPRINT", supply=False)
            with distribution.imported():
                with _patched_discovery(distribution.distribution()):
                    with self.assertRaises(ExternalFormalError) as ctx:
                        run_external_formal(
                            formal,
                            ADAPTER_SPEC,
                            CONFIG,
                            phase_state_semantics_id="independent_test_state_v1",
                            runs_dir=root / "runs",
                        )
            self.assertIn("formal freeze", str(ctx.exception))
            self.assertEqual(
                list((root / "runs").glob("**/external_formal_run.json")), []
            )

    def test_the_low_level_freeze_api_cannot_bypass_the_eligibility(self) -> None:
        """A direct ``write_external_freeze`` call is refused as well."""

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            formal = _formal_tree(root)
            bound = self._build(root / "bound", "BOUND")
            unbound = self._build(root / "unbound", "UNBOUND", supply=False)

            with bound.imported():
                with _patched_discovery(bound.distribution()):
                    run = run_external_formal(
                        formal,
                        ADAPTER_SPEC,
                        CONFIG,
                        phase_state_semantics_id="independent_test_state_v1",
                        runs_dir=root / "runs",
                    )

            # The run was produced by the content-bound build. The freeze
            # is now attempted while the unbound build is the current
            # implementation.
            with unbound.imported():
                with _patched_discovery(unbound.distribution()):
                    with self.assertRaises(ExternalFormalError) as ctx:
                        write_external_freeze(run, formal)
            self.assertIn("formal freeze", str(ctx.exception))
            self.assertFalse(
                (run.run_dir / "external_freeze_manifest.json").exists()
            )

    # -- the content-bound lifecycle -----------------------------------

    def test_a_content_bound_freeze_authorizes_the_same_implementation(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            formal = _formal_tree(root)
            distribution = self._build(root, "CONTENT_BOUND")
            access = RecordingRead()
            with distribution.imported():
                with _patched_discovery(distribution.distribution()):
                    run = run_external_formal(
                        formal,
                        ADAPTER_SPEC,
                        CONFIG,
                        phase_state_semantics_id="independent_test_state_v1",
                        runs_dir=root / "runs",
                        access=access,
                    )
                    manifest = write_external_freeze(run, formal, access=access)
                    self.assertEqual(access.test_reads, 0)
                    artifact = authorize_external_test(
                        run.run_dir / "external_freeze_manifest.json",
                        formal,
                        ADAPTER_SPEC,
                        CONFIG,
                        enable_test=True,
                        access=access,
                    )
            self.assertEqual(
                manifest["implementation_identity"][
                    "implementation_fingerprint_kind"
                ],
                contract.FINGERPRINT_KIND_SUPPLIED,
            )
            self.assertEqual(
                manifest["implementation_identity"][
                    "implementation_fingerprint_scope"
                ],
                contract.FINGERPRINT_SCOPE_COMPLETE,
            )
            self.assertTrue(artifact["formal_test"])
            self.assertEqual(access.test_reads, 1)

    def test_a_different_implementation_cannot_use_the_old_manifest(self) -> None:
        """Same distribution version, different content, refused."""

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            formal = _formal_tree(root)
            first = self._build(root / "first", "BUILD_A")
            second = self._build(root / "second", "BUILD_B")

            with first.imported():
                with _patched_discovery(first.distribution()):
                    run = run_external_formal(
                        formal,
                        ADAPTER_SPEC,
                        CONFIG,
                        phase_state_semantics_id="independent_test_state_v1",
                        runs_dir=root / "runs",
                    )
                    manifest = write_external_freeze(run, formal)

            # The second build has the same distribution name and
            # version, but different adapter bytes.
            access = RecordingRead()
            with second.imported():
                with _patched_discovery(second.distribution()):
                    with self.assertRaises(ExternalFormalError) as ctx:
                        authorize_external_test(
                            run.run_dir / "external_freeze_manifest.json",
                            formal,
                            ADAPTER_SPEC,
                            CONFIG,
                            enable_test=True,
                            access=access,
                        )
            self.assertIn("implementation", str(ctx.exception).lower())
            self.assertEqual(access.test_reads, 0)
            self.assertFalse(
                (run.run_dir / "external_test_result.json").exists()
            )
            self.assertNotEqual(
                manifest["implementation_hash"],
                self._implementation_hash_of(second),
            )

    def _implementation_hash_of(self, distribution) -> str:
        with distribution.imported():
            with _patched_discovery(distribution.distribution()):
                adapter = distribution.load_adapter(CONFIG)
                provenance = contract.adapter_provenance(adapter, CONFIG)
        return external_formal._implementation_hash(provenance)

    # -- the historical version-only manifest --------------------------

    def test_a_version_only_manifest_validates_read_only_but_cannot_authorize(self) -> None:
        """The historical version-only manifest keeps its read-only check.

        The refusal happens before the TEST role file is opened, so no
        TEST row is read.
        """

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            formal = _formal_tree(root)
            distribution = self._build(root, "HISTORICAL")
            with distribution.imported():
                with _patched_discovery(distribution.distribution()):
                    run = run_external_formal(
                        formal,
                        ADAPTER_SPEC,
                        CONFIG,
                        phase_state_semantics_id="independent_test_state_v1",
                        runs_dir=root / "runs",
                    )
                    manifest = write_external_freeze(run, formal)

            version_only = self._as_version_only(manifest)
            freeze_path = root / "version_only_manifest.json"
            freeze_path.write_text(
                json.dumps(version_only, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

            # A. the read-only validation still passes.
            external_formal._require_freeze_identity(version_only)

            # B. and C. the new TEST authorization is refused, and no
            # TEST role row is read.
            access = RecordingRead()
            with self.assertRaises(ExternalFormalError) as ctx:
                authorize_external_test(
                    freeze_path,
                    formal,
                    ADAPTER_SPEC,
                    CONFIG,
                    enable_test=True,
                    access=access,
                )
            message = str(ctx.exception).lower()
            self.assertIn("version-only", message)
            self.assertEqual(access.test_reads, 0)
            self.assertFalse((root / "external_test_result.json").exists())

    def _as_version_only(self, manifest: dict) -> dict:
        """Rewrite a manifest into the historical version-only shape.

        The recorded identity is recomputed with the production hashing,
        so the result is a self-consistent historical manifest, not a
        tampered one.
        """

        document = json.loads(json.dumps(manifest))
        identity = document["implementation_identity"]
        identity["implementation_fingerprint_kind"] = (
            contract.FINGERPRINT_KIND_DISTRIBUTION
        )
        identity["implementation_fingerprint_scope"] = (
            contract.FINGERPRINT_SCOPE_DISTRIBUTION
        )
        identity["implementation_fingerprint_value"] = None

        body = {
            key: identity[key]
            for key in external_formal._IMPLEMENTATION_KEYS
            if key in identity
        }
        body["adapter_family"] = external_formal._family(
            identity["adapter_contract_version"]
        )
        document["implementation_identity"] = body
        document["implementation_hash"] = external_formal._implementation_hash(
            contract.AdapterProvenance(
                identity=body,
                module_path=None,
                source_mode="versioned_non_editable",
                observed_module_sha256=None,
                provenance_hash="",
                formal_freeze_eligible=False,
            )
        )
        document.pop("external_freeze_id", None)
        document["external_freeze_id"] = external_formal._recomputed_freeze_id(
            document
        )
        return document

    # -- WP3.8-A G1: the absent fingerprint value key -------------------

    def test_a_manifest_without_the_fingerprint_value_key_cannot_authorize_a_test(self) -> None:
        """The absent key is distinct from an explicit ``None``.

        WP3.8-A gap G1: the content-binding guard was exercised with the
        fingerprint value present and ``None``, but the distinct case in
        which the ``implementation_fingerprint_value`` key is absent from
        the manifest entirely had no independent test.

        An absent value must not be treated as a valid content
        fingerprint, and a version-only external identity must not pass
        the new TEST authorization guard because of it. The manifest must
        fail closed, and it must fail before any TEST role row is read.
        """

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            formal = _formal_tree(root)
            distribution = self._build(root, "MISSING_KEY")
            with distribution.imported():
                with _patched_discovery(distribution.distribution()):
                    run = run_external_formal(
                        formal,
                        ADAPTER_SPEC,
                        CONFIG,
                        phase_state_semantics_id="independent_test_state_v1",
                        runs_dir=root / "runs",
                    )
                    manifest = write_external_freeze(run, formal)

            # A. The authorization guard itself refuses the version-only
            # shape when the value key is absent. The absent key is
            # read as "no content fingerprint", exactly like the
            # explicit ``None`` of the historical shape.
            version_only_without_key = {
                "implementation_identity": {
                    "implementation_fingerprint_kind": (
                        contract.FINGERPRINT_KIND_DISTRIBUTION
                    ),
                    "implementation_fingerprint_scope": (
                        contract.FINGERPRINT_SCOPE_DISTRIBUTION
                    ),
                }
            }
            self.assertNotIn(
                "implementation_fingerprint_value",
                version_only_without_key["implementation_identity"],
            )
            with self.assertRaises(ExternalFormalError) as ctx:
                external_formal._require_content_bound_freeze(
                    version_only_without_key
                )
            self.assertIn("version-only", str(ctx.exception))

            # B. A version-only manifest whose value key is absent cannot
            # authorize a new TEST execution, and no TEST row is read.
            without_key = self._as_version_only_without_key(manifest)
            self.assertNotIn(
                "implementation_fingerprint_value",
                without_key["implementation_identity"],
            )
            freeze_path = root / "missing_key_manifest.json"
            freeze_path.write_text(
                json.dumps(without_key, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            access = RecordingRead()
            with self.assertRaises(ExternalFormalError) as ctx:
                authorize_external_test(
                    freeze_path,
                    formal,
                    ADAPTER_SPEC,
                    CONFIG,
                    enable_test=True,
                    access=access,
                )
            self.assertIn("freeze manifest", str(ctx.exception))
            self.assertEqual(access.test_reads, 0)
            self.assertFalse((root / "external_test_result.json").exists())

            # C. A content-bound manifest whose value key is removed also
            # fails closed. The recorded freeze identity cannot be
            # recomputed without the key, so the manifest is refused
            # before any TEST role row is read.
            bound_without_key = json.loads(json.dumps(manifest))
            bound_without_key["implementation_identity"].pop(
                "implementation_fingerprint_value", None
            )
            bound_path = root / "bound_missing_key_manifest.json"
            bound_path.write_text(
                json.dumps(bound_without_key, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            access = RecordingRead()
            with self.assertRaises(ExternalFormalError) as ctx:
                authorize_external_test(
                    bound_path,
                    formal,
                    ADAPTER_SPEC,
                    CONFIG,
                    enable_test=True,
                    access=access,
                )
            self.assertIn("freeze manifest", str(ctx.exception))
            self.assertEqual(access.test_reads, 0)
            self.assertFalse((root / "external_test_result.json").exists())

    def _as_version_only_without_key(self, manifest: dict) -> dict:
        """Rewrite a manifest into the version-only shape without the key.

        The fingerprint value key is removed entirely rather than set to
        ``None``. The manifest is deliberately not made self-consistent:
        a manifest that omits a hash-bearing identity field cannot
        recompute its own recorded freeze id, and it must therefore be
        refused.
        """

        document = json.loads(json.dumps(manifest))
        identity = document["implementation_identity"]
        identity["implementation_fingerprint_kind"] = (
            contract.FINGERPRINT_KIND_DISTRIBUTION
        )
        identity["implementation_fingerprint_scope"] = (
            contract.FINGERPRINT_SCOPE_DISTRIBUTION
        )
        identity.pop("implementation_fingerprint_value", None)

        body = {
            key: identity[key]
            for key in external_formal._IMPLEMENTATION_KEYS
            if key in identity
        }
        body["adapter_family"] = external_formal._family(
            identity["adapter_contract_version"]
        )
        document["implementation_identity"] = body
        return document


class HistoricalManifestShapeTests(unittest.TestCase):
    """The classification of a recorded implementation identity."""

    def test_the_version_only_manifest_shape_is_recognised(self) -> None:
        version_only = {
            "implementation_identity": {
                "implementation_fingerprint_kind": (
                    contract.FINGERPRINT_KIND_DISTRIBUTION
                ),
                "implementation_fingerprint_scope": (
                    contract.FINGERPRINT_SCOPE_DISTRIBUTION
                ),
                "implementation_fingerprint_value": None,
            }
        }
        with self.assertRaises(ExternalFormalError) as ctx:
            external_formal._require_content_bound_freeze(version_only)
        self.assertIn("version-only", str(ctx.exception))

    def test_a_manifest_without_the_fingerprint_value_key_is_the_version_only_shape(self) -> None:
        """WP3.8-A gap G1: the absent key is not a content fingerprint.

        The guard reads the recorded fingerprint fields. A key that is
        absent is read exactly like a key whose value is ``None``: the
        manifest does not bind the implementation content and cannot
        authorize a new TEST execution.
        """

        absent = {
            "implementation_identity": {
                "implementation_fingerprint_kind": (
                    contract.FINGERPRINT_KIND_DISTRIBUTION
                ),
                "implementation_fingerprint_scope": (
                    contract.FINGERPRINT_SCOPE_DISTRIBUTION
                ),
            }
        }
        self.assertNotIn(
            "implementation_fingerprint_value",
            absent["implementation_identity"],
        )
        with self.assertRaises(ExternalFormalError) as ctx:
            external_formal._require_content_bound_freeze(absent)
        self.assertIn("version-only", str(ctx.exception))

    def test_a_content_bound_manifest_shape_is_not_refused(self) -> None:
        content_bound = {
            "implementation_identity": {
                "implementation_fingerprint_kind": (
                    contract.FINGERPRINT_KIND_SUPPLIED
                ),
                "implementation_fingerprint_scope": (
                    contract.FINGERPRINT_SCOPE_COMPLETE
                ),
                "implementation_fingerprint_value": "a" * 64,
            }
        }
        external_formal._require_content_bound_freeze(content_bound)

    def test_a_single_module_manifest_is_not_the_version_only_shape(self) -> None:
        single = {
            "implementation_identity": {
                "implementation_fingerprint_kind": (
                    contract.FINGERPRINT_KIND_MODULE
                ),
                "implementation_fingerprint_scope": (
                    contract.FINGERPRINT_SCOPE_SINGLE_MODULE
                ),
                "implementation_fingerprint_value": "b" * 64,
            }
        }
        external_formal._require_content_bound_freeze(single)


if __name__ == "__main__":
    unittest.main()
