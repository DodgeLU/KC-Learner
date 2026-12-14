"""Packaging, package-resource, and path-resolution engineering tests.

These tests cover the WP1 engineering surface. They do not touch any real
dataset and they do not change any scientific assertion.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from kclearner.experiments import paths as paths_module
from kclearner.experiments.cli import main, matrix_ids
from kclearner.experiments.config import load_protocol, validate_protocol
from kclearner.experiments.paths import (
    DatasetDirectoryError,
    ProtocolResolutionError,
    default_dataset_dir,
    default_runs_dir,
    require_dataset_dir,
    resolve_dataset_dir,
    resolve_protocol,
    resolve_protocol_path,
)
from kclearner.protocols import (
    ALL_PROTOCOL_RESOURCE_PATHS,
    PROTOCOL_RESOURCE_PATHS,
    protocol_bytes,
    protocol_text,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = REPO_ROOT / "configs"
PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "kclearner"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _config_path(dataset: str) -> Path:
    return CONFIG_ROOT / ALL_PROTOCOL_RESOURCE_PATHS[dataset]


class PackageResourceDriftTests(unittest.TestCase):
    """The packaged protocol resources must equal the repository configs."""

    def test_every_packaged_protocol_has_a_config_counterpart(self) -> None:
        self.assertEqual(
            set(PROTOCOL_RESOURCE_PATHS),
            {"ednet_kt1", "assistments2017"},
        )
        for dataset, relative in ALL_PROTOCOL_RESOURCE_PATHS.items():
            with self.subTest(dataset=dataset):
                self.assertTrue((CONFIG_ROOT / relative).is_file())
                self.assertTrue((PACKAGE_ROOT / "protocols" / relative).is_file())

    def test_packaged_protocol_bytes_match_the_configs(self) -> None:
        for dataset, relative in ALL_PROTOCOL_RESOURCE_PATHS.items():
            with self.subTest(dataset=dataset):
                config_bytes = (CONFIG_ROOT / relative).read_bytes()
                package_bytes = protocol_bytes(dataset)
                self.assertEqual(
                    _sha256(config_bytes),
                    _sha256(package_bytes),
                    f"packaged protocol for {dataset} drifted from configs/{relative}",
                )
                self.assertEqual(config_bytes, package_bytes)

    def test_packaged_protocol_content_is_unchanged(self) -> None:
        """The frozen scientific content of the protocols is unchanged.

        These digests are the digests of the two frozen protocol files as
        shipped in v0.2.0, plus the corrected ASSISTments OOV-neutral
        protocol added in WP3.6-R. A change here is a scientific change,
        not an engineering one.
        """

        expected = {
            "ednet_kt1": "bfb9458f59daacf57beffb141d9bda7f66e17b8caa866edda459459e2c760878",
            "assistments2017": "111d1a948a8ace5899cb47d327b534f1a4c48ef7f737342272e2ba7ec9410aea",
            "assistments2017_oov_neutral": (
                "532cf69cd3712c5e5ac8b659dfd5ac2028a920d1f831983007673c3ef666eac3"
            ),
        }
        for dataset, digest in expected.items():
            with self.subTest(dataset=dataset):
                self.assertEqual(_sha256(protocol_bytes(dataset)), digest)

    def test_packaged_protocol_keeps_the_frozen_identity_fields(self) -> None:
        ednet = json.loads(protocol_text("ednet_kt1"))
        self.assertEqual(ednet["protocol_id"], "ednet_corrected_publication_v1")
        self.assertEqual(
            ednet["dataset"]["cohort_sha256"],
            "d9bb296cef94ba4ca0fa80ac8da98b7179b537dbce14bcb7555d021423bcaf9b",
        )
        self.assertEqual(ednet["vocabulary"]["item_count"], 12259)
        self.assertEqual(ednet["vocabulary"]["kc_count"], 188)
        assistments = json.loads(protocol_text("assistments2017"))
        self.assertEqual(assistments["protocol_id"], "ASSISTMENTS2017_MAIN_V1")

    def test_unknown_dataset_is_rejected(self) -> None:
        with self.assertRaises(KeyError):
            protocol_bytes("not_a_dataset")


class DefaultProtocolResolutionTests(unittest.TestCase):
    def test_default_protocol_loads_from_the_package(self) -> None:
        resolved = resolve_protocol(None, "ednet_kt1")
        self.assertEqual(resolved.origin, "package")
        self.assertTrue(resolved.is_packaged)
        self.assertEqual(
            resolved.payload["protocol_id"], "ednet_corrected_publication_v1"
        )
        assist = resolve_protocol(None, "assistments2017")
        self.assertEqual(assist.payload["protocol_id"], "ASSISTMENTS2017_MAIN_V1")

    def test_default_protocol_does_not_depend_on_the_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                resolved = resolve_protocol(None, "ednet_kt1")
            finally:
                os.chdir(previous)
        self.assertEqual(resolved.payload["protocol_id"], "ednet_corrected_publication_v1")

    def test_default_protocol_is_not_overridden_by_a_local_configs_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shadow = root / "configs" / "ednet_corrected"
            shadow.mkdir(parents=True)
            (shadow / "protocol.json").write_text("{}", encoding="utf-8")
            previous = os.getcwd()
            try:
                os.chdir(root)
                resolved = resolve_protocol(None, "ednet_kt1")
            finally:
                os.chdir(previous)
        self.assertEqual(resolved.origin, "package")
        self.assertEqual(
            resolved.payload["protocol_id"], "ednet_corrected_publication_v1"
        )

    def test_explicit_protocol_wins_over_the_packaged_default(self) -> None:
        payload = json.loads(protocol_text("ednet_kt1"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "protocol.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            resolved = resolve_protocol(path, "ednet_kt1")
        self.assertEqual(resolved.origin, "explicit")

    def test_explicit_relative_protocol_resolves_against_the_working_directory(self) -> None:
        payload = json.loads(protocol_text("ednet_kt1"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "protocol.json").write_text(json.dumps(payload), encoding="utf-8")
            previous = os.getcwd()
            try:
                os.chdir(root)
                resolved = resolve_protocol("protocol.json", "ednet_kt1")
            finally:
                os.chdir(previous)
        self.assertEqual(resolved.origin, "explicit")

    def test_missing_explicit_protocol_names_the_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "absent.json"
            with self.assertRaises(ProtocolResolutionError) as caught:
                resolve_protocol(missing, "ednet_kt1")
        self.assertIn("absent.json", str(caught.exception))

    def test_missing_explicit_protocol_through_the_resolver_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "absent.json"
            with self.assertRaises(ProtocolResolutionError) as caught:
                resolve_protocol_path(missing, "ednet_kt1")
        self.assertIn("absent.json", str(caught.exception))

    def test_unknown_dataset_without_a_packaged_default_is_rejected(self) -> None:
        with self.assertRaises(ProtocolResolutionError):
            resolve_protocol(None, "not_a_dataset")

    def test_invalid_json_protocol_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ProtocolResolutionError) as caught:
                resolve_protocol(path, "ednet_kt1")
        self.assertIn("not valid JSON", str(caught.exception))

    def test_validate_protocol_still_rejects_a_dataset_mismatch(self) -> None:
        payload = json.loads(protocol_text("ednet_kt1"))
        with self.assertRaises(Exception):
            validate_protocol(payload, dataset="assistments2017")

    def test_validate_protocol_accepts_the_matching_dataset(self) -> None:
        payload = json.loads(protocol_text("assistments2017"))
        self.assertEqual(
            validate_protocol(payload, dataset="assistments2017")["protocol_id"],
            "ASSISTMENTS2017_MAIN_V1",
        )


class DatasetDirectoryResolutionTests(unittest.TestCase):
    def test_default_dataset_directory_is_under_the_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                resolved = default_dataset_dir("ednet_kt1")
            finally:
                os.chdir(previous)
        self.assertEqual(resolved, Path(directory) / "generated" / "ednet_kt1_corrected_v1")

    def test_default_runs_directory_is_under_the_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                resolved = default_runs_dir()
            finally:
                os.chdir(previous)
        self.assertEqual(resolved, Path(directory) / "runs")

    def test_default_dataset_directory_is_not_the_installation_directory(self) -> None:
        resolved = default_dataset_dir("ednet_kt1")
        self.assertNotIn("site-packages", str(resolved).replace("\\", "/"))

    def test_explicit_dataset_directory_wins(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            resolved = resolve_dataset_dir("ednet_kt1", directory)
        self.assertEqual(resolved, Path(directory))

    def test_missing_default_dataset_directory_is_explained(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                with self.assertRaises(DatasetDirectoryError) as caught:
                    require_dataset_dir("ednet_kt1", None)
            finally:
                os.chdir(previous)
        message = str(caught.exception)
        self.assertIn("prepared dataset directory not found", message)
        self.assertIn("--dataset-dir", message)
        self.assertIn("prepare", message)

    def test_missing_explicit_dataset_directory_is_explained(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "absent"
            with self.assertRaises(DatasetDirectoryError) as caught:
                require_dataset_dir("ednet_kt1", missing)
        self.assertIn("absent", str(caught.exception))
        self.assertIn("--dataset-dir", str(caught.exception))

    def test_existing_dataset_directory_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            resolved = require_dataset_dir("ednet_kt1", directory)
            self.assertTrue(resolved.is_dir())
            self.assertEqual(resolved, Path(directory))


class CliPathResolutionTests(unittest.TestCase):
    def test_run_with_a_missing_dataset_directory_exits_with_code_two(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                code = main([
                    "run", "--dataset", "ednet_kt1", "--model", "irt", "--dry-run",
                ])
            finally:
                os.chdir(previous)
        self.assertEqual(code, 2)

    def test_run_with_a_missing_protocol_exits_with_code_two(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "absent_protocol.json"
            code = main([
                "run",
                "--dataset",
                "ednet_kt1",
                "--model",
                "irt",
                "--dry-run",
                "--protocol",
                str(missing),
                "--dataset-dir",
                str(root),
            ])
        self.assertEqual(code, 2)

    def test_matrix_ids_uses_the_packaged_protocol(self) -> None:
        ids = matrix_ids()
        self.assertEqual(len(ids), 14)
        self.assertEqual(ids[0], "ednet_corrected_irt")

    def test_matrix_ids_accepts_an_explicit_protocol(self) -> None:
        path = CONFIG_ROOT / "ednet_corrected" / "protocol.json"
        self.assertEqual(matrix_ids(path), matrix_ids())

    def test_repo_root_is_none_outside_a_source_checkout(self) -> None:
        from kclearner.experiments.cli import _repo_root

        # The function is a source-checkout locator. It must never return an
        # unverified parent directory.
        root = _repo_root()
        if root is not None:
            self.assertTrue((root / "configs" / "ednet_corrected" / "protocol.json").is_file())


class DistributionMetadataTests(unittest.TestCase):
    def test_source_version_and_metadata_version_are_consistent_or_reportable(self) -> None:
        import importlib.metadata as metadata

        import kclearner

        try:
            distribution_version = metadata.version("kclearner")
        except metadata.PackageNotFoundError:
            self.skipTest("kclearner is not installed as a distribution")
        # In a source checkout the distribution metadata may be stale; the
        # WP1 report records this. The test asserts only that the two are
        # reported, never that they are silently equalised.
        self.assertTrue(kclearner.__version__)
        self.assertTrue(distribution_version)


class PackagedArchiveContentTests(unittest.TestCase):
    """The built archives must carry the runtime resources.

    The wheel is built on demand from this source tree into a temporary
    directory, so the test does not depend on a previously built artifact
    and does not pollute the repository. The broader archive check is
    ``tools/validate_archives.py``, which the CI workflow runs against
    the wheel, the sdist, and a wheel rebuilt from the sdist.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls._tempdir = tempfile.TemporaryDirectory()
        cls.workdir = Path(cls._tempdir.name)
        try:
            from build import ProjectBuilder
        except ImportError:
            cls._tempdir.cleanup()
            raise unittest.SkipTest("the 'build' package is not installed")
        cls._built = False
        cls.wheel_path: Path | None = None
        cls.build_error = ""
        try:
            cls.wheel_path = cls._build_wheel(ProjectBuilder)
            cls._built = True
        except Exception as exc:  # pragma: no cover - build failure path
            cls.build_error = f"{type(exc).__name__}: {exc}"

    @classmethod
    def _build_wheel(cls, ProjectBuilder) -> Path:
        outdir = cls.workdir / "dist"
        outdir.mkdir(parents=True, exist_ok=True)
        # The wheel is built from a COPY of the source tree. Building in
        # place makes setuptools write ``src/kclearner.egg-info`` into the
        # tree under test. That directory is a distribution-metadata
        # source, and it takes precedence over a real installed
        # distribution when the tree is on ``sys.path`` ahead of
        # site-packages. The run would then be classified as
        # ``versioned_non_editable`` instead of ``editable`` and the
        # implementation fingerprint would silently change kind. The
        # copy keeps the tested tree free of build artifacts.
        source = cls.workdir / "source"
        shutil.copytree(
            REPO_ROOT,
            source,
            ignore=shutil.ignore_patterns(
                "*.egg-info",
                "__pycache__",
                ".git",
                "build",
                "dist",
                "generated",
                "runs",
            ),
        )
        builder = ProjectBuilder(str(source))
        name = builder.build("wheel", str(outdir))
        return outdir / name

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tempdir.cleanup()

    def _wheel(self) -> Path:
        if not self._built:
            self.skipTest(f"wheel build unavailable: {getattr(self, 'build_error', '')}")
        assert self.wheel_path is not None
        return self.wheel_path

    def test_wheel_contains_all_protocol_resources(self) -> None:
        import zipfile

        with zipfile.ZipFile(self._wheel()) as archive:
            names = archive.namelist()
        for relative in ALL_PROTOCOL_RESOURCE_PATHS.values():
            expected = f"kclearner/protocols/{relative}"
            self.assertTrue(
                any(name == expected for name in names),
                f"{expected} missing from the wheel",
            )

    def test_wheel_protocol_bytes_match_the_configs(self) -> None:
        import zipfile

        with zipfile.ZipFile(self._wheel()) as archive:
            for relative in ALL_PROTOCOL_RESOURCE_PATHS.values():
                with self.subTest(relative=relative):
                    data = archive.read(f"kclearner/protocols/{relative}")
                    expected = (CONFIG_ROOT / relative).read_bytes()
                    self.assertEqual(data, expected)

    def test_wheel_contains_no_private_material(self) -> None:
        import zipfile

        with zipfile.ZipFile(self._wheel()) as archive:
            names = archive.namelist()
        for name in names:
            normalized = name.replace("\\", "/")
            for forbidden in ("generated/", "runs/", "project_c/", ".parquet", ".npz"):
                self.assertNotIn(forbidden, normalized)


class PublicOnlyIsolationTests(unittest.TestCase):
    def test_the_source_tree_has_no_private_directories_in_the_package(self) -> None:
        for forbidden in ("generated", "runs", "project_c"):
            with self.subTest(forbidden=forbidden):
                self.assertFalse(
                    (PACKAGE_ROOT / forbidden).exists(),
                    f"{forbidden} must not live inside the installed package",
                )

    def test_the_package_contains_no_learner_identifier_lists(self) -> None:
        offenders = [
            path.name
            for path in PACKAGE_ROOT.rglob("*")
            if path.is_file() and path.suffix in {".txt", ".csv"}
        ]
        self.assertEqual(offenders, [])


class ForbiddenTopLevelDirectoryPredicateTests(unittest.TestCase):
    """The archive validators must reject a top-level integration member.

    The predicate under test is the one the production validators actually
    use. It is imported from the validator module rather than reimplemented
    here, so a change to the validator cannot leave this test passing
    against a stale copy of the rule.
    """

    @classmethod
    def setUpClass(cls) -> None:
        tools_dir = REPO_ROOT / "tools"
        if str(tools_dir) not in sys.path:
            sys.path.insert(0, str(tools_dir))
        try:
            import validate_archives
        except ImportError as exc:  # pragma: no cover - import failure path
            raise unittest.SkipTest(f"the archive validator is not importable: {exc}")
        cls.validator = validate_archives

    def _sdist_offenders(self, members: list[str]) -> list[str]:
        roots = self.validator.sdist_distribution_roots(members)
        return self.validator.forbidden_top_level_members(members, roots=roots)

    def test_a_top_level_integration_member_in_an_sdist_is_rejected(self) -> None:
        offenders = self._sdist_offenders(
            ["kclearner-0.2.0/integration/probe.py"]
        )
        self.assertEqual(
            offenders,
            ["kclearner-0.2.0/integration/probe.py"],
            "a top-level integration member must be detected as forbidden",
        )

    def test_a_top_level_integration_directory_entry_is_rejected(self) -> None:
        offenders = self._sdist_offenders(["kclearner-0.2.0/integration/"])
        self.assertEqual(offenders, ["kclearner-0.2.0/integration/"])

    def test_a_nested_integration_member_under_the_distribution_root_is_rejected(self) -> None:
        offenders = self._sdist_offenders(
            ["kclearner-0.2.0/integration/nested/deeper/probe.py"]
        )
        self.assertEqual(
            offenders,
            ["kclearner-0.2.0/integration/nested/deeper/probe.py"],
        )

    def test_a_normal_package_path_is_not_rejected(self) -> None:
        offenders = self._sdist_offenders(
            ["kclearner-0.2.0/src/kclearner/models/example.py"]
        )
        self.assertEqual(offenders, [])

    def test_a_normal_public_test_path_is_not_rejected(self) -> None:
        offenders = self._sdist_offenders(
            ["kclearner-0.2.0/tests/test_public.py"]
        )
        self.assertEqual(offenders, [])

    def test_a_nested_package_path_containing_the_word_integration_is_not_rejected(self) -> None:
        for member in (
            "kclearner-0.2.0/src/kclearner/integration/example.py",
            "kclearner-0.2.0/tests/integration/helper.py",
            "kclearner-0.2.0/docs/integration_notes.md",
        ):
            with self.subTest(member=member):
                offenders = self._sdist_offenders([member])
                self.assertEqual(
                    offenders,
                    [],
                    f"{member} must not be falsely rejected",
                )

    def test_a_public_distribution_without_integration_members_passes(self) -> None:
        members = [
            "kclearner-0.2.0/PKG-INFO",
            "kclearner-0.2.0/src/kclearner/__init__.py",
            "kclearner-0.2.0/src/kclearner/protocols/ednet_corrected/protocol.json",
            "kclearner-0.2.0/tests/fixtures/regression/manifest.json",
            "kclearner-0.2.0/configs/ednet_corrected/protocol.json",
        ]
        self.assertEqual(self._sdist_offenders(members), [])

    def test_the_wheel_predicate_rejects_a_root_level_integration_member(self) -> None:
        offenders = self.validator.forbidden_top_level_members(
            ["integration/probe.py"], roots=frozenset()
        )
        self.assertEqual(offenders, ["integration/probe.py"])

    def test_the_wheel_predicate_does_not_reject_a_nested_integration_path(self) -> None:
        offenders = self.validator.forbidden_top_level_members(
            ["kclearner/integration/example.py"], roots=frozenset()
        )
        self.assertEqual(offenders, [])

    def test_both_validators_enforce_the_top_level_integration_exclusion(self) -> None:
        """The WP2 validator must use the same rule, not a copy of it."""
        tools_dir = REPO_ROOT / "tools"
        if str(tools_dir) not in sys.path:
            sys.path.insert(0, str(tools_dir))
        import validate_wp2_archives

        self.assertIs(
            validate_wp2_archives.forbidden_top_level_members,
            self.validator.forbidden_top_level_members,
        )
        self.assertIs(
            validate_wp2_archives.check_no_forbidden_top_level_directory,
            self.validator.check_no_forbidden_top_level_directory,
        )
        self.assertEqual(
            validate_wp2_archives.FORBIDDEN_TOP_LEVEL_DIRECTORIES,
            self.validator.FORBIDDEN_TOP_LEVEL_DIRECTORIES,
        )


if __name__ == "__main__":
    unittest.main()
