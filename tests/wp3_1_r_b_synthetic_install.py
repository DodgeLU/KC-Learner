"""WP3.1-R-B synthetic fixture for a non-editable installed distribution.

This module builds a synthetic, disposable, non-editable distribution in a
temporary directory. The distribution contains one adapter module whose
bytes can be varied, and it carries its own ``RECORD`` whose digest
matches the installed bytes.

The adapter is a working psychometric streaming adapter. It reuses the
bundled toy adapter semantics, so it runs the ordinary external formal
lifecycle. It additionally declares ``complete_implementation`` fingerprint
coverage and supplies a content fingerprint computed from its own source
bytes, so the content binding can be observed through the real production
identity path.

Nothing here touches a real environment. No wheel is built, no pip
command runs, and no real distribution is copied or modified. The only
mock in the callers is the discovery of the distribution metadata.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib
import json
import sys
from pathlib import Path

DIST_NAME = "synthetic-installed-adapter"
VERSION = "4.5.6"
PACKAGE = "synthetic_installed_adapter"
MODULE_NAME = f"{PACKAGE}.adapter"
CLASS_NAME = "SyntheticInstalledAdapter"

_ADAPTER_TEMPLATE = '''\
"""A synthetic installed adapter. Its bytes vary between the builds."""

import hashlib
import json
from pathlib import Path

from kclearner.experiments.adapter_contract import (
    FINGERPRINT_SCOPE_COMPLETE,
    PSYCHOMETRIC_STREAMING_CONTRACT,
)

SUPPORTED_OOV_STATE = "retain_and_score_v1"
SUPPORTED_OOV_REPRESENTATION = "row_retained_in_canonical_sequence_v1"

#: The byte level difference between the two builds.
BUILD_MARKER = "{marker}"

#: Whether this build supplies a content fingerprint.
SUPPLY_FINGERPRINT = {supply}


def _content_fingerprint():
    """Hash this module's own source bytes."""

    source = Path(__file__).read_bytes()
    payload = json.dumps(
        {{"marker": BUILD_MARKER,
          "sha256": hashlib.sha256(source).hexdigest()}},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class {cls}:
    """A learner-local count adapter with a content fingerprint."""

    contract_version = PSYCHOMETRIC_STREAMING_CONTRACT
    implementation_id = "synthetic_installed_count_v1"
    checkpoint_format_id = "synthetic_installed_count_state_v1"
    traversal_id = "recorded_split_order"
    execution_semantics_id = "synthetic_installed_count_v1"
    fingerprint_coverage = FINGERPRINT_SCOPE_COMPLETE
    supported_oov_representations = (SUPPORTED_OOV_REPRESENTATION,)
    supported_phase_state_semantics = (
        "independent_test_state_v1",
        "replay_valid_before_test_v1",
    )

    def __init__(self, config):
        oov = config.get("oov_state_semantics_id")
        if oov != SUPPORTED_OOV_STATE:
            raise ValueError(oov)
        self.oov_state_semantics_id = str(oov)
        self._revealed = {{}}

    def implementation_fingerprint(self):
        """The complete implementation fingerprint of this build."""

        if not SUPPLY_FINGERPRINT:
            return None
        return _content_fingerprint()

    def validate_dataset_contract(self, dataset):
        representation = getattr(dataset, "oov_representation_semantics_id", None)
        if representation not in self.supported_oov_representations:
            raise ValueError(representation)

    def execute_phase(self, rows, *, phase):
        if phase not in ("train", "valid"):
            raise ValueError(phase)
        output = []
        for group in _contiguous_bundles(rows):
            learner = group[0].learner_id
            pre = self._revealed.get(learner, 0)
            probability = 1.0 / (1.0 + pre)
            for row in group:
                output.append((row.interaction_id, probability))
            self._revealed[learner] = pre + len(group)
        return tuple(output)

    def save_state(self, path):
        Path(path).write_text(
            json.dumps(
                {{"format_id": self.checkpoint_format_id, "revealed": self._revealed}},
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    def load_state(self, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_id") != self.checkpoint_format_id:
            raise ValueError("checkpoint format_id does not match this adapter")
        self._revealed = {{
            str(key): int(value) for key, value in payload["revealed"].items()
        }}


def _contiguous_bundles(rows):
    groups = []
    for row in rows:
        if (
            groups
            and groups[-1][0].learner_id == row.learner_id
            and groups[-1][0].bundle_id == row.bundle_id
        ):
            groups[-1].append(row)
        else:
            groups.append([row])
    return tuple(tuple(group) for group in groups)
'''


def record_digest(payload: bytes) -> str:
    """The ``RECORD`` encoding of a SHA-256 digest."""

    return (
        base64.urlsafe_b64encode(hashlib.sha256(payload).digest())
        .decode("ascii")
        .rstrip("=")
    )


class SyntheticInstalledDistribution:
    """One synthetic non-editable installed distribution."""

    def __init__(
        self,
        root: Path,
        *,
        marker: str = "BUILD_A",
        supply_fingerprint: bool = True,
    ) -> None:
        self.root = Path(root)
        self.marker = marker
        self.supply_fingerprint = supply_fingerprint
        self.site_packages = self.root / "site-packages"
        self.metadata_dir = self.site_packages / f"{DIST_NAME}-{VERSION}.dist-info"
        self.package_dir = self.site_packages / PACKAGE
        self.module_file = self.package_dir / "adapter.py"
        self._write()

    # -- construction -------------------------------------------------

    def _write(self) -> None:
        self.package_dir.mkdir(parents=True, exist_ok=True)
        (self.package_dir / "__init__.py").write_text(
            '"""A synthetic installed package."""\n', encoding="utf-8"
        )
        source = _ADAPTER_TEMPLATE.format(
            marker=self.marker,
            cls=CLASS_NAME,
            supply="True" if self.supply_fingerprint else "False",
        )
        self.module_bytes = source.encode("utf-8")
        self.module_file.write_bytes(self.module_bytes)

        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        (self.metadata_dir / "METADATA").write_text(
            "Metadata-Version: 2.1\n"
            f"Name: {DIST_NAME}\n"
            f"Version: {VERSION}\n",
            encoding="utf-8",
        )
        (self.metadata_dir / "top_level.txt").write_text(
            f"{PACKAGE}\n", encoding="utf-8"
        )
        relative = f"{PACKAGE}/adapter.py"
        (self.metadata_dir / "RECORD").write_text(
            f"{relative},sha256={record_digest(self.module_bytes)},"
            f"{len(self.module_bytes)}\n"
            f"{PACKAGE}/__init__.py,,\n"
            f"{DIST_NAME}-{VERSION}.dist-info/RECORD,,\n",
            encoding="utf-8",
        )
        # A non-editable PEP 610 record: a wheel archive, no editable
        # ``dir_info`` block.
        (self.metadata_dir / "direct_url.json").write_text(
            json.dumps(
                {
                    "archive_info": {"hash": "sha256=" + "0" * 64},
                    "url": (
                        f"file:///synthetic/{DIST_NAME}-{VERSION}-py3-none-any.whl"
                    ),
                }
            ),
            encoding="utf-8",
        )

    # -- observation --------------------------------------------------

    @property
    def content_sha256(self) -> str:
        return hashlib.sha256(self.module_bytes).hexdigest()

    def record_digest_matches(self) -> bool:
        """Whether the ``RECORD`` digest matches the installed bytes."""

        from kclearner.experiments import adapter_contract as contract

        candidate = contract._MetadataCandidate(
            name=DIST_NAME,
            version=VERSION,
            metadata_path=self.metadata_dir,
            install_root=self.site_packages,
            metadata_kind=contract._DIST_INFO,
            direct_url=None,
        )
        entries = contract._record_entries(candidate)
        recorded = entries.get(f"{PACKAGE}/adapter.py", "")
        return recorded == record_digest(self.module_bytes)

    def distribution(self):
        """A stand-in for ``importlib.metadata.Distribution``."""

        metadata_dir = self.metadata_dir

        class _FakeDistribution:
            def __init__(self) -> None:
                self._path = metadata_dir

            @property
            def metadata(self):
                class _Metadata:
                    def __getitem__(self, key: str):
                        if key == "Name":
                            return DIST_NAME
                        raise KeyError(key)

                return _Metadata()

            @property
            def version(self) -> str:
                return VERSION

        return _FakeDistribution()

    # -- the isolated import context ----------------------------------

    @contextlib.contextmanager
    def imported(self):
        """Import the adapter of this build and keep it in ``sys.modules``.

        The build root is placed first on ``sys.path`` for the duration
        of the import, so the module origin really is the file of this
        build. The module stays registered while the context is open,
        because the production identity resolution looks the module up
        through ``sys.modules``. On exit the previous ``sys.path`` and
        ``sys.modules`` entries are restored, so two builds never share
        one module.
        """

        saved_path = list(sys.path)
        saved_modules = {
            name: module
            for name, module in sys.modules.items()
            if name == PACKAGE or name.startswith(f"{PACKAGE}.")
        }
        for name in saved_modules:
            sys.modules.pop(name, None)
        sys.path.insert(0, str(self.site_packages))
        try:
            module = importlib.import_module(MODULE_NAME)
            yield getattr(module, CLASS_NAME)
        finally:
            sys.path[:] = saved_path
            for name in [
                n for n in sys.modules if n == PACKAGE or n.startswith(f"{PACKAGE}.")
            ]:
                sys.modules.pop(name, None)
            sys.modules.update(saved_modules)

    def load_adapter(self, config: dict):
        """Import and construct the adapter of this build.

        The caller must hold the :meth:`imported` context, so the module
        stays registered while the identity is resolved.
        """

        module = sys.modules.get(MODULE_NAME)
        if module is None:
            raise RuntimeError(
                "the build module is not registered; use the imported() "
                "context manager"
            )
        return getattr(module, CLASS_NAME)(config)
