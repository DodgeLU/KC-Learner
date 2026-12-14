"""Derive the expected ``source_mode`` from the actual installation facts.

``kclearner.experiments.adapter_contract`` classifies how the running code
was obtained (``editable``, ``versioned_non_editable``, ``local`` or
``unversioned``). End-to-end tests that run the real workflow cannot choose
that mode: it is a property of the environment they run in. They must not
accept an arbitrary value, so this helper independently reconstructs the
expectation from concrete filesystem and metadata facts:

* an editable installation is a distribution whose ``direct_url.json``
  declares ``dir_info.editable = true`` and whose registered source root
  contains the running module;
* a versioned non-editable installation is a named, versioned
  ``*.dist-info`` next to a module imported from an installation directory;
* otherwise the module is a local source file (``local``), or has no
  distribution and no source file (``unversioned``).

The per-mode contract itself is covered deterministically with fixtures in
``tests/test_implementation_identity.py``; this helper only tells an
end-to-end test which of those modes the current environment is.
"""

from __future__ import annotations

import importlib.metadata
import json
import sys
from pathlib import Path

VALID_SOURCE_MODES = frozenset(
    {"editable", "versioned_non_editable", "local", "unversioned"}
)


def _installation_directories() -> set[Path]:
    directories = set()
    import sysconfig

    for key in ("purelib", "platlib"):
        try:
            directories.add(Path(sysconfig.get_path(key)).resolve())
        except (KeyError, OSError):
            pass
    try:
        import site

        for value in site.getsitepackages():
            directories.add(Path(value).resolve())
        directories.add(Path(site.getusersitepackages()).resolve())
    except Exception:
        pass
    return directories


def _is_installation_path(path: Path, directories: set[Path]) -> bool:
    resolved = path.resolve()
    if any(resolved == directory or directory in resolved.parents for directory in directories):
        return True
    return any(part in ("site-packages", "dist-packages") for part in resolved.parts)


def expected_source_mode_for_installed_distribution(
    distribution_name: str = "kclearner",
) -> str:
    """Classify the mode an isolated subprocess must report.

    A subprocess that runs without the source tree on ``sys.path`` imports
    the installed distribution, so its mode follows the distribution
    metadata: ``editable`` for a PEP 610 editable install,
    ``versioned_non_editable`` for a named, versioned install, and
    ``local`` when no distribution is installed at all.
    """

    try:
        distribution = importlib.metadata.distribution(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return "local"
    direct_url_path = Path(distribution._path) / "direct_url.json"
    if direct_url_path.is_file():
        try:
            direct_url = json.loads(direct_url_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            direct_url = None
        if (
            isinstance(direct_url, dict)
            and isinstance(direct_url.get("dir_info"), dict)
            and direct_url["dir_info"].get("editable") is True
        ):
            return "editable"
    if distribution.version:
        return "versioned_non_editable"
    return "local"


def expected_source_mode(module_name: str, adapter: object | None = None) -> str:
    """Return the mode the current environment must produce for a module.

    When ``adapter`` is given, the classification also requires that the
    adapter actually supplies the fingerprint its mode needs, because an
    unbound module without a fingerprint is ``unversioned`` rather than
    ``local``.
    """

    supplied_fingerprint = True
    if adapter is not None:
        getter = getattr(adapter, "implementation_fingerprint", None)
        value = getter() if callable(getter) else None
        supplied_fingerprint = isinstance(value, str) and len(value) == 64

    module = sys.modules.get(module_name)
    origin = getattr(module, "__file__", None) if module is not None else None
    if not isinstance(origin, str) or origin == "":
        return "unversioned"
    origin_path = Path(origin).resolve()
    top = module_name.split(".", 1)[0]
    directories = _installation_directories()

    try:
        distribution = importlib.metadata.distribution(top)
    except importlib.metadata.PackageNotFoundError:
        distribution = None
    if distribution is not None:
        version = distribution.version
        direct_url_path = Path(distribution._path) / "direct_url.json"
        direct_url = None
        if direct_url_path.is_file():
            try:
                direct_url = json.loads(direct_url_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                direct_url = None
        editable = bool(
            isinstance(direct_url, dict)
            and isinstance(direct_url.get("dir_info"), dict)
            and direct_url["dir_info"].get("editable") is True
        )
        if editable:
            url = direct_url.get("url") if isinstance(direct_url, dict) else None
            if isinstance(url, str):
                from urllib.parse import unquote, urlparse

                parsed = urlparse(url)
                root = Path(unquote(parsed.path))
                for candidate in (root, root / "src"):
                    if candidate.resolve() in origin_path.parents:
                        return "editable"
            # Metadata says editable but the running file is not under the
            # registered root: the module is a plain source file.
            return "local"
        if version and _is_installation_path(origin_path, directories):
            return "versioned_non_editable"
        return "local"
    return "local" if supplied_fingerprint else "unversioned"
