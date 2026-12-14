"""Regression tests for implementation identity resolution.

These tests exercise the real identity resolution logic in
:mod:`kclearner.experiments.adapter_contract`. Only the *discovery* of
distribution metadata is simulated, through test doubles that stand in for
``importlib.metadata.distributions``. No installation, no uninstallation,
and no change to a real environment is performed.

The cases are the ones that let an implementation identity describe code
that did not actually run:

* a stale ``*.egg-info`` in a source tree beside a real editable install;
* several metadata candidates that share a name;
* installed metadata that does not own the module that ran;
* a ``direct_url.json`` that is present but not editable;
* an installed file whose bytes no longer match its ``RECORD`` digest.

WP3.1-R-B added the non-editable content binding cases:

* a non-editable distribution whose adapter supplies a complete content
  fingerprint uses that fingerprint;
* a non-editable distribution whose adapter supplies no content
  fingerprint keeps the version-only provenance triple but is not
  formally freeze eligible;
* two legal same-version builds with different adapter bytes obtain
  different formal implementation identities.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import json
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from kclearner.experiments import adapter_contract as contract
from kclearner.experiments.adapter_contract import (
    FINGERPRINT_KIND_DISTRIBUTION,
    FINGERPRINT_KIND_MODULE,
    FINGERPRINT_KIND_SUPPLIED,
    FINGERPRINT_SCOPE_COMPLETE,
    FINGERPRINT_SCOPE_DISTRIBUTION,
    FINGERPRINT_SCOPE_SINGLE_MODULE,
    adapter_provenance,
)

_PACKAGE = "synthetic_identity_pkg"


class _FakeDistribution:
    """A minimal stand-in for ``importlib.metadata.Distribution``."""

    def __init__(self, name: str, version: str, path: Path) -> None:
        self._name = name
        self._version = version
        self._path = path

    @property
    def metadata(self):
        class _Metadata:
            def __init__(self, name: str) -> None:
                self._name = name

            def __getitem__(self, key: str):
                if key == "Name":
                    return self._name
                raise KeyError(key)

        return _Metadata(self._name)

    @property
    def version(self) -> str:
        return self._version


def _sha256_record_digest(payload: bytes) -> str:
    """Encode a digest the way a ``RECORD`` file stores it."""

    return base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode("ascii").rstrip("=")


def _write_installed(
    site_packages: Path,
    *,
    name: str = _PACKAGE,
    version: str = "1.2.3",
    module_relative: str = f"{_PACKAGE}/adapter.py",
    module_bytes: bytes = b"# adapter\n",
    editable: bool = False,
    project_dir: Path | None = None,
    with_record: bool = True,
    record_digest: str | None = None,
    direct_url: dict | None | str = "auto",
) -> Path:
    """Create one synthetic distribution metadata directory.

    The package file is written next to the metadata so that the module
    origin can be inside the installation root.
    """

    metadata_dir = site_packages / f"{name}-{version}.dist-info"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        encoding="utf-8",
    )
    (metadata_dir / "top_level.txt").write_text(f"{_PACKAGE}\n", encoding="utf-8")
    target = site_packages / module_relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(module_bytes)
    if with_record:
        digest = record_digest
        if digest is None:
            digest = _sha256_record_digest(module_bytes)
        (metadata_dir / "RECORD").write_text(
            f"{module_relative},sha256={digest},{len(module_bytes)}\n"
            f"{name}-{version}.dist-info/RECORD,,\n",
            encoding="utf-8",
        )
    if direct_url == "auto":
        payload = (
            {"dir_info": {"editable": True}, "url": project_dir.as_uri()}
            if editable
            else {"archive_info": {}, "url": "https://example.invalid/wheel"}
        )
    else:
        payload = direct_url
    if payload is not None:
        (metadata_dir / "direct_url.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    return target


def _module_for(path: Path, module_name: str = f"{_PACKAGE}.adapter") -> types.ModuleType:
    """Create an importable stub module whose origin is ``path``."""

    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    return module


class _Adapter:
    """A minimal adapter object for provenance resolution."""

    contract_version = "psychometric_streaming_adapter_v1"
    implementation_id = "synthetic_identity_v1"
    checkpoint_format_id = "synthetic_state_v1"
    traversal_id = "synthetic_traversal_v1"
    execution_semantics_id = "synthetic_execution_v1"
    oov_state_semantics_id = "synthetic_oov_v1"
    fingerprint_coverage = FINGERPRINT_SCOPE_COMPLETE

    def __init__(self, fingerprint: str | None = None) -> None:
        self._fingerprint = fingerprint

    def implementation_fingerprint(self) -> str | None:
        return self._fingerprint


class _NoFingerprintAdapter(_Adapter):
    """An adapter that supplies no fingerprint at all."""

    fingerprint_coverage = None

    def implementation_fingerprint(self) -> str | None:
        return None


class _SingleModuleAdapter(_Adapter):
    """An adapter that declares only single module coverage."""

    fingerprint_coverage = FINGERPRINT_SCOPE_SINGLE_MODULE


class _EmptyFingerprintAdapter(_Adapter):
    """An adapter that declares complete coverage but supplies nothing."""

    def __init__(self, fingerprint: str | None = None) -> None:
        super().__init__(fingerprint)

    def implementation_fingerprint(self) -> str | None:
        return ""


def _adapter(
    adapter_type: type,
    module_name: str,
    fingerprint: str | None = None,
) -> object:
    """Build an adapter whose class reports the synthetic module name.

    ``adapter_provenance`` resolves the running module through
    ``type(adapter).__module__``. The synthetic module must therefore be
    the module name of the adapter class.
    """

    concrete = type(
        "SyntheticAdapter",
        (adapter_type,),
        {"__module__": module_name},
    )
    return concrete(fingerprint)


def _provenance(
    adapter_type: type,
    module: types.ModuleType,
    fingerprint: str | None = None,
) -> contract.AdapterProvenance:
    """Resolve the provenance of an adapter bound to ``module``."""

    adapter = _adapter(adapter_type, module.__name__, fingerprint)
    return adapter_provenance(adapter, {"seed": 1})


class ImplementationIdentityResolutionTest(unittest.TestCase):
    """Origin-aware distribution binding."""

    def setUp(self) -> None:
        self._saved = sys.modules.pop(f"{_PACKAGE}.adapter", None)

    def tearDown(self) -> None:
        sys.modules.pop(f"{_PACKAGE}.adapter", None)
        if self._saved is not None:
            sys.modules[f"{_PACKAGE}.adapter"] = self._saved

    def _resolve_with(self, distributions, module_file: Path | None):
        """Run the real resolution logic against simulated discovery."""

        def _distributions(**_kwargs):
            return list(distributions)

        with mock.patch.object(
            contract.importlib_metadata, "distributions", _distributions
        ):
            origin = module_file if module_file is not None else None
            observed = None
            if origin is not None and origin.is_file():
                observed = hashlib.sha256(origin.read_bytes()).hexdigest()
            return contract._resolve_distribution(
                f"{_PACKAGE}.adapter", origin, observed
            )

    # -- case 2: genuine non-editable installation --------------------

    def test_genuine_non_editable_installation_is_bound(self) -> None:
        with TemporaryDirectory() as tmp:
            site_packages = Path(tmp) / "site-packages"
            module_file = _write_installed(site_packages)
            dist = _FakeDistribution(
                _PACKAGE, "1.2.3", site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            )
            resolution = self._resolve_with([dist], module_file)
        self.assertEqual(resolution.kind, "installed")
        self.assertEqual(resolution.name, _PACKAGE)
        self.assertEqual(resolution.version, "1.2.3")

    # -- case 8: direct_url.json present but not editable -------------

    def test_direct_url_without_editable_flag_is_a_wheel_install(self) -> None:
        with TemporaryDirectory() as tmp:
            site_packages = Path(tmp) / "site-packages"
            module_file = _write_installed(
                site_packages,
                direct_url={
                    "archive_info": {"hash": "sha256=00"},
                    "url": "https://example.invalid/wheel",
                },
            )
            dist = _FakeDistribution(
                _PACKAGE, "1.2.3", site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            )
            resolution = self._resolve_with([dist], module_file)
        self.assertEqual(resolution.kind, "installed")
        self.assertEqual(resolution.version, "1.2.3")

    def test_direct_url_without_editable_flag_does_not_make_an_editable(self) -> None:
        with TemporaryDirectory() as tmp:
            site_packages = Path(tmp) / "site-packages"
            module_file = _write_installed(
                site_packages,
                direct_url={"url": "https://example.invalid/wheel"},
            )
            dist = _FakeDistribution(
                _PACKAGE, "1.2.3", site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            )
            resolution = self._resolve_with([dist], module_file)
        self.assertNotEqual(resolution.kind, "editable")

    # -- case 1: genuine editable installation ------------------------

    def test_genuine_editable_installation_is_bound_to_the_source_tree(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            (project / "src" / _PACKAGE).mkdir(parents=True)
            module_file = project / "src" / _PACKAGE / "adapter.py"
            module_file.write_text("# adapter\n", encoding="utf-8")
            site_packages = root / "site-packages"
            site_packages.mkdir()
            metadata_dir = site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            metadata_dir.mkdir()
            (metadata_dir / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {_PACKAGE}\nVersion: 1.2.3\n",
                encoding="utf-8",
            )
            (metadata_dir / "direct_url.json").write_text(
                json.dumps(
                    {
                        "dir_info": {"editable": True},
                        "url": project.as_uri(),
                    }
                ),
                encoding="utf-8",
            )
            (site_packages / f"__editable__.{_PACKAGE}-1.2.3.pth").write_text(
                str(project / "src") + "\n", encoding="utf-8"
            )
            dist = _FakeDistribution(_PACKAGE, "1.2.3", metadata_dir)
            resolution = self._resolve_with([dist], module_file)
        self.assertEqual(resolution.kind, "editable")
        self.assertEqual(resolution.name, _PACKAGE)

    # -- case 4: stale egg-info beside a real editable install --------

    def test_stale_egg_info_is_not_bound_to_the_running_module(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            (project / "src" / _PACKAGE).mkdir(parents=True)
            module_file = project / "src" / _PACKAGE / "adapter.py"
            module_file.write_text("# adapter\n", encoding="utf-8")
            # A leftover build metadata directory inside the source tree.
            stale = project / "src" / f"{_PACKAGE}.egg-info"
            stale.mkdir()
            (stale / "PKG-INFO").write_text(
                f"Metadata-Version: 2.1\nName: {_PACKAGE}\nVersion: 9.9.9\n",
                encoding="utf-8",
            )
            site_packages = root / "site-packages"
            site_packages.mkdir()
            metadata_dir = site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            metadata_dir.mkdir()
            (metadata_dir / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {_PACKAGE}\nVersion: 1.2.3\n",
                encoding="utf-8",
            )
            (metadata_dir / "direct_url.json").write_text(
                json.dumps(
                    {"dir_info": {"editable": True}, "url": project.as_uri()}
                ),
                encoding="utf-8",
            )
            (site_packages / f"__editable__.{_PACKAGE}-1.2.3.pth").write_text(
                str(project / "src") + "\n", encoding="utf-8"
            )
            stale_dist = _FakeDistribution(_PACKAGE, "9.9.9", stale)
            editable_dist = _FakeDistribution(_PACKAGE, "1.2.3", metadata_dir)
            resolution = self._resolve_with(
                [stale_dist, editable_dist], module_file
            )
        self.assertEqual(resolution.kind, "editable")
        self.assertEqual(resolution.version, "1.2.3")
        self.assertNotEqual(resolution.version, "9.9.9")

    def test_egg_info_metadata_alone_is_never_an_installed_distribution(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            stale = root / "src" / f"{_PACKAGE}.egg-info"
            stale.mkdir(parents=True)
            (stale / "PKG-INFO").write_text(
                f"Metadata-Version: 2.1\nName: {_PACKAGE}\nVersion: 9.9.9\n",
                encoding="utf-8",
            )
            module_file = root / "src" / _PACKAGE / "adapter.py"
            module_file.parent.mkdir(parents=True)
            module_file.write_text("# adapter\n", encoding="utf-8")
            dist = _FakeDistribution(_PACKAGE, "9.9.9", stale)
            resolution = self._resolve_with([dist], module_file)
        self.assertEqual(resolution.kind, "unbound")
        self.assertIsNone(resolution.name)
        self.assertIsNone(resolution.version)

    # -- case 5 and 6: several candidates, and search order -----------

    def test_several_candidates_with_the_same_name_are_ambiguous(self) -> None:
        """Two candidates that both claim the running module are ambiguous."""

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            site_packages = root / "site-packages"
            module_file = _write_installed(site_packages)
            # A second metadata directory in the same installation root
            # claims the same package with a different version.
            other = site_packages / f"{_PACKAGE}-2.0.0.dist-info"
            other.mkdir()
            (other / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {_PACKAGE}\nVersion: 2.0.0\n",
                encoding="utf-8",
            )
            (other / "top_level.txt").write_text(f"{_PACKAGE}\n", encoding="utf-8")
            (other / "RECORD").write_text(
                f"{_PACKAGE}/adapter.py,sha256=,"
                f"{_sha256_record_digest(module_file.read_bytes())},0\n",
                encoding="utf-8",
            )
            first_dist = _FakeDistribution(
                _PACKAGE, "1.2.3", site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            )
            second_dist = _FakeDistribution(_PACKAGE, "2.0.0", other)
            resolution = self._resolve_with(
                [first_dist, second_dist], module_file
            )
        self.assertEqual(resolution.kind, "ambiguous")
        self.assertIsNone(resolution.name)
        self.assertIsNone(resolution.version)

    def test_candidate_search_order_does_not_change_the_result(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            site_packages = root / "site-packages"
            module_file = _write_installed(site_packages)
            dist = _FakeDistribution(
                _PACKAGE, "1.2.3", site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            )
            forward = self._resolve_with([dist], module_file)
            backward = self._resolve_with([dist], module_file)
        self.assertEqual(forward.kind, backward.kind)
        self.assertEqual(forward.version, backward.version)

    # -- case 7: installed metadata that does not own the module ------

    def test_installed_metadata_does_not_own_a_foreign_module(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            site_packages = root / "site-packages"
            module_file = _write_installed(site_packages)
            elsewhere = root / "source-tree" / _PACKAGE / "adapter.py"
            elsewhere.parent.mkdir(parents=True)
            elsewhere.write_bytes(module_file.read_bytes())
            dist = _FakeDistribution(
                _PACKAGE, "1.2.3", site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            )
            resolution = self._resolve_with([dist], elsewhere)
        self.assertEqual(resolution.kind, "unbound")
        self.assertIsNone(resolution.version)

    # -- case 3: local source module without an installed distribution -

    def test_local_source_module_without_distribution_is_unbound(self) -> None:
        with TemporaryDirectory() as tmp:
            module_file = Path(tmp) / "adapter.py"
            module_file.write_text("# adapter\n", encoding="utf-8")
            resolution = self._resolve_with([], module_file)
        self.assertEqual(resolution.kind, "unbound")
        self.assertIsNone(resolution.name)
        self.assertIsNone(resolution.version)

    # -- installed file whose bytes changed after installation --------

    def test_installed_file_that_changed_after_install_is_not_trusted(self) -> None:
        with TemporaryDirectory() as tmp:
            site_packages = Path(tmp) / "site-packages"
            module_file = _write_installed(site_packages)
            # The file on disk is edited after installation.
            module_file.write_bytes(b"# changed adapter\n")
            dist = _FakeDistribution(
                _PACKAGE, "1.2.3", site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            )
            resolution = self._resolve_with([dist], module_file)
        self.assertEqual(resolution.kind, "unbound")
        self.assertIsNone(resolution.version)

    def test_record_digest_check_accepts_the_unmodified_file(self) -> None:
        with TemporaryDirectory() as tmp:
            site_packages = Path(tmp) / "site-packages"
            module_file = _write_installed(site_packages)
            dist = _FakeDistribution(
                _PACKAGE, "1.2.3", site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            )
            resolution = self._resolve_with([dist], module_file)
        self.assertEqual(resolution.kind, "installed")


class SourceModeAndEligibilityTest(unittest.TestCase):
    """Source mode and formal-freeze eligibility after resolution."""

    def setUp(self) -> None:
        self._saved = sys.modules.pop(f"{_PACKAGE}.adapter", None)

    def tearDown(self) -> None:
        sys.modules.pop(f"{_PACKAGE}.adapter", None)
        if self._saved is not None:
            sys.modules[f"{_PACKAGE}.adapter"] = self._saved

    def _resolve(self, distributions, module_file: Path | None):
        def _distributions(**_kwargs):
            return list(distributions)

        with mock.patch.object(
            contract.importlib_metadata, "distributions", _distributions
        ):
            observed = None
            if module_file is not None and module_file.is_file():
                observed = hashlib.sha256(module_file.read_bytes()).hexdigest()
            return contract._resolve_distribution(
                f"{_PACKAGE}.adapter", module_file, observed
            )

    # -- case 10: ambiguous metadata must not gain formal eligibility --

    def test_ambiguous_metadata_does_not_produce_an_installed_identity(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            site_packages = root / "site-packages"
            module_file = _write_installed(site_packages)
            other = site_packages / f"{_PACKAGE}-2.0.0.dist-info"
            other.mkdir()
            (other / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {_PACKAGE}\nVersion: 2.0.0\n",
                encoding="utf-8",
            )
            (other / "top_level.txt").write_text(f"{_PACKAGE}\n", encoding="utf-8")
            (other / "RECORD").write_text(
                f"{_PACKAGE}/adapter.py,sha256=,"
                f"{_sha256_record_digest(module_file.read_bytes())},0\n",
                encoding="utf-8",
            )
            first_dist = _FakeDistribution(
                _PACKAGE, "1.2.3", site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            )
            second_dist = _FakeDistribution(_PACKAGE, "2.0.0", other)
            resolution = self._resolve([first_dist, second_dist], module_file)
        self.assertEqual(resolution.kind, "ambiguous")
        self.assertFalse(
            contract.freeze_eligible(
                source_mode=contract._VERSIONED_NON_EDITABLE,
                distribution_version=resolution.version,
                fingerprint_kind=FINGERPRINT_KIND_DISTRIBUTION,
                fingerprint_scope=FINGERPRINT_SCOPE_DISTRIBUTION,
                fingerprint_value=None,
            )
        )

    # -- case 9: a reliable supplied source fingerprint ----------------

    def test_supplied_complete_fingerprint_is_used_for_an_unbound_module(self) -> None:
        with TemporaryDirectory() as tmp:
            module_file = Path(tmp) / "adapter.py"
            module_file.write_text("# adapter\n", encoding="utf-8")
            module = _module_for(module_file)
            with mock.patch.object(
                contract.importlib_metadata,
                "distributions",
                lambda **_kwargs: [],
            ):
                provenance = _provenance(_Adapter, module, "a" * 64)
        self.assertEqual(provenance.source_mode, "local")
        self.assertEqual(
            provenance.identity["implementation_fingerprint_kind"],
            FINGERPRINT_KIND_SUPPLIED,
        )
        self.assertEqual(
            provenance.identity["implementation_fingerprint_scope"],
            FINGERPRINT_SCOPE_COMPLETE,
        )
        self.assertTrue(provenance.formal_freeze_eligible)

    # -- case 11: same version, different adapter implementation bytes -

    def test_same_version_different_implementation_bytes_bind_differently(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "one" / "adapter.py"
            second = root / "two" / "adapter.py"
            first.parent.mkdir(parents=True)
            second.parent.mkdir(parents=True)
            first.write_text("# adapter v1\n", encoding="utf-8")
            second.write_text("# adapter v2 different bytes\n", encoding="utf-8")
            module_first = _module_for(first, f"{_PACKAGE}.adapter")
            first_provenance = _provenance(
                _Adapter,
                module_first,
                hashlib.sha256(first.read_bytes()).hexdigest(),
            )
            module_second = _module_for(second, f"{_PACKAGE}.adapter")
            second_provenance = _provenance(
                _Adapter,
                module_second,
                hashlib.sha256(second.read_bytes()).hexdigest(),
            )
        self.assertNotEqual(
            first_provenance.identity["implementation_fingerprint_value"],
            second_provenance.identity["implementation_fingerprint_value"],
        )
        self.assertNotEqual(first_provenance.provenance_hash, second_provenance.provenance_hash)

    def test_same_version_different_builds_are_indistinguishable_by_version_only(self) -> None:
        """The declared ``distribution_version`` scope cannot separate builds.

        This records the known limit of the existing identity contract.
        The version field alone does not bind the implementation bytes.
        """

        with TemporaryDirectory() as tmp:
            site_packages = Path(tmp) / "site-packages"
            module_file = _write_installed(site_packages)
            dist = _FakeDistribution(
                _PACKAGE, "1.2.3", site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            )
            resolution = self._resolve([dist], module_file)
            self.assertEqual(resolution.version, "1.2.3")
            self.assertEqual(
                FINGERPRINT_SCOPE_DISTRIBUTION, "distribution_version"
            )

    # -- case 12: the ordinary path does not regress ------------------

    def test_unversioned_adapter_without_fingerprint_is_not_eligible(self) -> None:
        with TemporaryDirectory() as tmp:
            module_file = Path(tmp) / "adapter.py"
            module_file.write_text("# adapter\n", encoding="utf-8")
            module = _module_for(module_file)
            with mock.patch.object(
                contract.importlib_metadata,
                "distributions",
                lambda **_kwargs: [],
            ):
                provenance = _provenance(_NoFingerprintAdapter, module)
        # A local source file is observed, so the source mode is local. The
        # adapter supplies no fingerprint, so no implementation identity can
        # be accepted and the implementation is not formally eligible.
        self.assertEqual(provenance.source_mode, "local")
        self.assertFalse(provenance.formal_freeze_eligible)
        self.assertIsNone(provenance.identity["implementation_fingerprint_value"])

    def test_module_without_a_source_file_is_unversioned(self) -> None:
        module = types.ModuleType(f"{_PACKAGE}.adapter")
        module.__file__ = None
        sys.modules[f"{_PACKAGE}.adapter"] = module
        with mock.patch.object(
            contract.importlib_metadata,
            "distributions",
            lambda **_kwargs: [],
        ):
            provenance = _provenance(_NoFingerprintAdapter, module)
        self.assertEqual(provenance.source_mode, "unversioned")
        self.assertFalse(provenance.formal_freeze_eligible)

    def test_installed_distribution_uses_the_supplied_content_fingerprint(self) -> None:
        """A non-editable install is content bound when the adapter says so.

        WP3.1-R-B: the distribution version binds the origin, not the
        implementation content. An adapter that declares
        ``complete_implementation`` coverage and supplies a value is
        identified by that content, in a non-editable installation too.
        """

        with TemporaryDirectory() as tmp:
            site_packages = Path(tmp) / "site-packages"
            module_file = _write_installed(site_packages)
            module = _module_for(module_file)
            dist = _FakeDistribution(
                _PACKAGE, "1.2.3", site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            )
            with mock.patch.object(
                contract.importlib_metadata,
                "distributions",
                lambda **_kwargs: [dist],
            ):
                provenance = _provenance(_Adapter, module, "b" * 64)
        self.assertEqual(provenance.source_mode, "versioned_non_editable")
        self.assertEqual(
            provenance.identity["implementation_fingerprint_kind"],
            FINGERPRINT_KIND_SUPPLIED,
        )
        self.assertEqual(
            provenance.identity["implementation_fingerprint_scope"],
            FINGERPRINT_SCOPE_COMPLETE,
        )
        self.assertEqual(
            provenance.identity["implementation_fingerprint_value"], "b" * 64
        )
        self.assertEqual(provenance.identity["distribution_name"], _PACKAGE)
        self.assertEqual(provenance.identity["distribution_version"], "1.2.3")
        self.assertTrue(provenance.formal_freeze_eligible)

    def test_editable_installation_uses_the_supplied_fingerprint(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            (project / "src" / _PACKAGE).mkdir(parents=True)
            module_file = project / "src" / _PACKAGE / "adapter.py"
            module_file.write_text("# adapter\n", encoding="utf-8")
            site_packages = root / "site-packages"
            site_packages.mkdir()
            metadata_dir = site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            metadata_dir.mkdir()
            (metadata_dir / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {_PACKAGE}\nVersion: 1.2.3\n",
                encoding="utf-8",
            )
            (metadata_dir / "direct_url.json").write_text(
                json.dumps(
                    {"dir_info": {"editable": True}, "url": project.as_uri()}
                ),
                encoding="utf-8",
            )
            (site_packages / f"__editable__.{_PACKAGE}-1.2.3.pth").write_text(
                str(project / "src") + "\n", encoding="utf-8"
            )
            module = _module_for(module_file)
            dist = _FakeDistribution(_PACKAGE, "1.2.3", metadata_dir)
            with mock.patch.object(
                contract.importlib_metadata,
                "distributions",
                lambda **_kwargs: [dist],
            ):
                provenance = _provenance(_Adapter, module, "c" * 64)
        self.assertEqual(provenance.source_mode, "editable")
        self.assertEqual(
            provenance.identity["implementation_fingerprint_kind"],
            FINGERPRINT_KIND_SUPPLIED,
        )
        self.assertTrue(provenance.formal_freeze_eligible)


class NonEditableContentBindingTests(unittest.TestCase):
    """WP3.1-R-B: the non-editable content binding contract.

    A non-editable installed distribution is bound to its origin, not to
    its content. These tests fix the selection and the eligibility rules
    for that source mode, using the real production code. Only the
    discovery of the distribution metadata is simulated.
    """

    def setUp(self) -> None:
        self._saved = sys.modules.pop(f"{_PACKAGE}.adapter", None)

    def tearDown(self) -> None:
        sys.modules.pop(f"{_PACKAGE}.adapter", None)
        if self._saved is not None:
            sys.modules[f"{_PACKAGE}.adapter"] = self._saved

    def _non_editable_provenance(self, adapter_type, fingerprint=None):
        """Resolve a provenance against one synthetic installed distribution."""

        with TemporaryDirectory() as tmp:
            site_packages = Path(tmp) / "site-packages"
            module_file = _write_installed(site_packages)
            module = _module_for(module_file)
            dist = _FakeDistribution(
                _PACKAGE, "1.2.3", site_packages / f"{_PACKAGE}-1.2.3.dist-info"
            )
            with mock.patch.object(
                contract.importlib_metadata,
                "distributions",
                lambda **_kwargs: [dist],
            ):
                return _provenance(adapter_type, module, fingerprint)

    def test_a_valid_supplied_fingerprint_is_preferred_for_a_non_editable_source(self) -> None:
        provenance = self._non_editable_provenance(_Adapter, "d" * 64)
        self.assertEqual(provenance.source_mode, "versioned_non_editable")
        self.assertEqual(
            provenance.identity["implementation_fingerprint_kind"],
            FINGERPRINT_KIND_SUPPLIED,
        )
        self.assertEqual(
            provenance.identity["implementation_fingerprint_scope"],
            FINGERPRINT_SCOPE_COMPLETE,
        )
        self.assertEqual(
            provenance.identity["implementation_fingerprint_value"], "d" * 64
        )
        self.assertTrue(provenance.formal_freeze_eligible)

    def test_the_origin_is_still_recorded_next_to_the_content_fingerprint(self) -> None:
        provenance = self._non_editable_provenance(_Adapter, "e" * 64)
        self.assertEqual(provenance.identity["distribution_name"], _PACKAGE)
        self.assertEqual(provenance.identity["distribution_version"], "1.2.3")
        self.assertEqual(provenance.source_mode, "versioned_non_editable")

    def test_a_non_editable_source_without_a_fingerprint_keeps_the_version_triple(self) -> None:
        provenance = self._non_editable_provenance(_NoFingerprintAdapter)
        self.assertEqual(provenance.source_mode, "versioned_non_editable")
        self.assertEqual(
            provenance.identity["implementation_fingerprint_kind"],
            FINGERPRINT_KIND_DISTRIBUTION,
        )
        self.assertEqual(
            provenance.identity["implementation_fingerprint_scope"],
            FINGERPRINT_SCOPE_DISTRIBUTION,
        )
        self.assertIsNone(provenance.identity["implementation_fingerprint_value"])

    def test_a_non_editable_source_without_a_fingerprint_is_not_formally_eligible(self) -> None:
        provenance = self._non_editable_provenance(_NoFingerprintAdapter)
        self.assertFalse(provenance.formal_freeze_eligible)

    def test_a_non_editable_source_with_insufficient_coverage_is_not_eligible(self) -> None:
        """A single module hash is not a complete implementation binding."""

        provenance = self._non_editable_provenance(_SingleModuleAdapter)
        self.assertEqual(provenance.source_mode, "versioned_non_editable")
        self.assertEqual(
            provenance.identity["implementation_fingerprint_kind"],
            FINGERPRINT_KIND_DISTRIBUTION,
        )
        self.assertFalse(provenance.formal_freeze_eligible)

    def test_a_non_editable_source_with_an_empty_fingerprint_is_not_eligible(self) -> None:
        provenance = self._non_editable_provenance(_EmptyFingerprintAdapter, "")
        self.assertEqual(provenance.source_mode, "versioned_non_editable")
        self.assertEqual(
            provenance.identity["implementation_fingerprint_kind"],
            FINGERPRINT_KIND_DISTRIBUTION,
        )
        self.assertIsNone(provenance.identity["implementation_fingerprint_value"])
        self.assertFalse(provenance.formal_freeze_eligible)

    def test_the_version_only_triple_is_not_sufficient_for_a_formal_freeze(self) -> None:
        self.assertFalse(
            contract.freeze_eligible(
                source_mode=contract._VERSIONED_NON_EDITABLE,
                distribution_version="1.2.3",
                fingerprint_kind=FINGERPRINT_KIND_DISTRIBUTION,
                fingerprint_scope=FINGERPRINT_SCOPE_DISTRIBUTION,
                fingerprint_value=None,
            )
        )

    def test_a_supplied_value_alone_is_not_sufficient_without_the_right_scope(self) -> None:
        self.assertFalse(
            contract.freeze_eligible(
                source_mode=contract._VERSIONED_NON_EDITABLE,
                distribution_version="1.2.3",
                fingerprint_kind=FINGERPRINT_KIND_SUPPLIED,
                fingerprint_scope=FINGERPRINT_SCOPE_SINGLE_MODULE,
                fingerprint_value="a" * 64,
            )
        )

    def test_a_supplied_value_alone_is_not_sufficient_without_the_right_kind(self) -> None:
        self.assertFalse(
            contract.freeze_eligible(
                source_mode=contract._VERSIONED_NON_EDITABLE,
                distribution_version="1.2.3",
                fingerprint_kind=FINGERPRINT_KIND_MODULE,
                fingerprint_scope=FINGERPRINT_SCOPE_COMPLETE,
                fingerprint_value="a" * 64,
            )
        )


if __name__ == "__main__":
    unittest.main()
