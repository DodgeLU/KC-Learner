"""Two execution-family contracts for adapters outside the six references.

The bundled IRT, AR-KT, DKT, and DKVMN classes are not migrated here.
Their mathematics and reference runners stay on the existing paths.
Seeded learner shuffle, TBPTT chunks, and pyKT layer names belong to
that bundled neural recipe, not to this contract.

A concrete implementation owns parameters and low-level transitions.
An adapter owns how that implementation is traversed, how a bundle is
predicted before it updates state, and which probabilities KC-Learner
scores. The generic runner owns split roles, metric masks, and the
TRAIN-then-VALID order. An adapter does not select splits or open TEST.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib
import importlib.metadata as importlib_metadata
import json
import os
import site
import sys
import sysconfig
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

PROVENANCE_IDENTITY_VERSION = "external_adapter_provenance_v1"
PSYCHOMETRIC_STREAMING_CONTRACT = "psychometric_streaming_adapter_v1"
NEURAL_BUNDLE_CONTRACT = "neural_bundle_adapter_v1"

_COMMON_STRINGS = (
    "implementation_id",
    "checkpoint_format_id",
    "traversal_id",
    "oov_state_semantics_id",
    "execution_semantics_id",
)
_PSYCHOMETRIC_METHODS = (
    "execute_phase",
    "save_state",
    "load_state",
    "validate_dataset_contract",
)
_NEURAL_METHODS = (
    "train",
    "replay",
    "save_checkpoint",
    "load_checkpoint",
    "validate_dataset_contract",
)

#: Declared optional capabilities. These are NOT part of the mandatory
#: adapter surface: an adapter that does not need a capability simply does
#: not declare it, and it is not rejected for that. A capability is checked
#: at the point of use, exactly like ``supported_phase_state_semantics``.
#:
#: ``continue_replay`` is one of them. It must not be added to
#: :data:`_NEURAL_METHODS`, because that tuple is the mandatory surface for
#: every neural adapter, and adding a method to it would invalidate every
#: neural adapter that does not need the phase-2 continuation.
CAPABILITY_CONTINUE_REPLAY = "continue_replay"

_DECLARED_CAPABILITIES = (
    CAPABILITY_CONTINUE_REPLAY,
)

# Ordinary installed distributions. An editable checkout is not in this set.
_VERSIONED_NON_EDITABLE = "versioned_non_editable"
_EDITABLE = "editable"
_LOCAL = "local"
_UNVERSIONED = "unversioned"
FINGERPRINT_KIND_DISTRIBUTION = "installed_distribution"
FINGERPRINT_SCOPE_DISTRIBUTION = "distribution_version"
FINGERPRINT_KIND_MODULE = "module_source_sha256"
FINGERPRINT_SCOPE_SINGLE_MODULE = "single_module"
FINGERPRINT_KIND_SUPPLIED = "adapter_supplied"
FINGERPRINT_SCOPE_COMPLETE = "complete_implementation"
_SUFFICIENT_MUTABLE_FINGERPRINTS = (
    (FINGERPRINT_KIND_MODULE, FINGERPRINT_SCOPE_SINGLE_MODULE),
    (FINGERPRINT_KIND_SUPPLIED, FINGERPRINT_SCOPE_COMPLETE),
)

#: Opt-in marker for adapters whose checkpoint can restore configuration
#: values that overwrite the configured ones.
RESTORED_CONFIGURATION_EFFECTIVE = "effective_hyperparameters"

#: Opt-in marker for adapters whose config carries an ordered vocabulary
#: mapping. An adapter without this marker is not required to name any
#: vocabulary field in its config.
ORDERED_VOCABULARY_BINDING = "ordered_vocabulary"

#: Metadata directory kinds that ``importlib.metadata`` can discover.
_DIST_INFO = "dist_info"
_EGG_INFO = "egg_info"
_EGG_LINK = "egg_link"
_OTHER_METADATA = "other"


@dataclass(frozen=True)
class _MetadataCandidate:
    """One distribution metadata object found on ``sys.path``."""

    name: str
    version: str | None
    metadata_path: Path
    install_root: Path
    metadata_kind: str
    direct_url: dict[str, Any] | None

    @property
    def is_editable(self) -> bool:
        """Whether the metadata declares an editable installation."""

        if not isinstance(self.direct_url, Mapping):
            return False
        dir_info = self.direct_url.get("dir_info")
        if not isinstance(dir_info, Mapping):
            return False
        return dir_info.get("editable") is True


@dataclass(frozen=True)
class _DistributionResolution:
    """The outcome of binding a running module to a distribution."""

    name: str | None
    version: str | None
    kind: str


class AdapterContractError(ValueError):
    """An object does not satisfy an execution-family contract."""


@dataclass(frozen=True)
class AdapterProvenance:
    """Identity-bearing adapter record plus descriptive fields.

    ``formal_freeze_eligible`` is a gate derived from the identity
    fields. It is not itself an input to ``provenance_hash``. Absolute
    module paths stay in ``module_path`` and are not hashed.
    """

    identity: dict[str, Any]
    module_path: str | None
    source_mode: str
    observed_module_sha256: str | None
    provenance_hash: str
    formal_freeze_eligible: bool

    def identity_json(self) -> str:
        return canonical_provenance_json(self.identity)


def restored_configuration(adapter: Any) -> Mapping[str, Any] | None:
    """Return the configuration the adapter actually runs with.

    A checkpoint may carry hyperparameters that overwrite the configured
    ones when it is restored. The config hash then describes a model that
    is not the one that runs.

    An adapter that is affected by this declares
    ``restored_configuration = "effective_hyperparameters"`` and returns
    the values that are actually in effect. An adapter without that
    declaration has no restorable configuration, and the framework does
    not invent one for it.

    The returned mapping must contain only JSON scalar values. It is
    compared against the config, it is never hashed on its own, and it
    never becomes part of the implementation identity.
    """

    if getattr(adapter, "restored_configuration", None) != RESTORED_CONFIGURATION_EFFECTIVE:
        return None
    getter = getattr(adapter, "effective_configuration", None)
    if not callable(getter):
        raise AdapterContractError(
            "adapter declares restored_configuration but does not implement "
            "effective_configuration()"
        )
    values = getter()
    if values is None:
        return None
    if not isinstance(values, Mapping):
        raise AdapterContractError(
            "effective_configuration() must return a mapping or None"
        )
    for key, value in values.items():
        if type(value) not in (bool, int, float, str):
            raise AdapterContractError(
                f"effective_configuration() value {key!r} must be a JSON scalar"
            )
    return dict(values)


def check_restored_configuration(
    adapter: Any,
    config: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    """Check that the restored adapter runs with the configured values.

    The check compares the values the adapter actually runs with against
    the config. A value that the config names must be equal. A value that
    the config does not name is compared against the adapter's own
    declared default, so a config that omits a hyperparameter is not
    rejected for omitting it.

    The check runs after the restore, so a mismatch is detected before
    any phase executes on the restored state.
    """

    effective = restored_configuration(adapter)
    if effective is None:
        return None
    defaults = getattr(adapter, "default_configuration", None)
    if defaults is None:
        defaults = {}
    if not isinstance(defaults, Mapping):
        raise AdapterContractError("default_configuration must be a mapping")
    for key, observed in effective.items():
        if key in config:
            expected = config[key]
        elif key in defaults:
            expected = defaults[key]
        else:
            raise AdapterContractError(
                f"restored configuration names {key!r}, but neither the config "
                "nor the adapter declares a default for it"
            )
        if observed != expected:
            raise AdapterContractError(
                f"restored {key!r} is {observed!r} but the effective "
                f"configuration is {expected!r}; the checkpoint would run a "
                "different model than the config hash describes"
            )
    return effective


def load_adapter(spec: str, config: Mapping[str, Any]):
    """Construct ``module:Class`` with ``config``.

    The class is not looked up in ``ALL_MODELS`` or ``create_model``.
    ``config`` must declare ``oov_state_semantics_id``. This loader does
    not choose one.
    """

    module_name, class_name = _split_spec(spec)
    module = importlib.import_module(module_name)
    try:
        cls = getattr(module, class_name)
    except AttributeError as exc:
        raise AdapterContractError(f"{spec} does not name a class") from exc
    if not isinstance(config, Mapping):
        raise AdapterContractError("adapter config must be a mapping")
    if "oov_state_semantics_id" not in config:
        raise AdapterContractError(
            "adapter config must declare oov_state_semantics_id; "
            "the loader does not select a state-update policy"
        )
    adapter = cls(dict(config))
    if getattr(adapter, "contract_version", None) == PSYCHOMETRIC_STREAMING_CONTRACT:
        require_psychometric_streaming_adapter(adapter)
    elif getattr(adapter, "contract_version", None) == NEURAL_BUNDLE_CONTRACT:
        require_neural_bundle_adapter(adapter)
    else:
        raise AdapterContractError(
            f"{spec} contract_version {getattr(adapter, 'contract_version', None)!r} "
            "is not a KC-Learner execution-family contract"
        )
    if adapter.oov_state_semantics_id != config["oov_state_semantics_id"]:
        raise AdapterContractError(
            "adapter oov_state_semantics_id does not match the declared config"
        )
    return adapter


def require_psychometric_streaming_adapter(adapter: Any) -> None:
    """Check the operations IRT/AR-KT already expose, in canonical form.

    Required behavior is construction from config, ``execute_phase`` for
    ``train`` and ``valid``, bundle predict-before-update inside that
    call, probability rows aligned to ``interaction_id``, and
    ``save_state`` / ``load_state``. Shared and learner-local arrays stay
    inside the adapter. pyKT backend fields are not required.
    """

    _require_common(adapter, PSYCHOMETRIC_STREAMING_CONTRACT)
    _require_methods(adapter, _PSYCHOMETRIC_METHODS)


def require_neural_bundle_adapter(adapter: Any) -> None:
    """Check bundle replay operations without a pyKT backend.

    ``train`` and ``replay`` belong to the adapter. Seeded shuffle and
    TBPTT remain inside the bundled neural recipe, not this interface.
    """

    _require_common(adapter, NEURAL_BUNDLE_CONTRACT)
    _require_methods(adapter, _NEURAL_METHODS)


def declared_capabilities(adapter: Any) -> tuple[str, ...]:
    """Return the optional capabilities the adapter declares.

    A capability is an opt-in name. The framework checks it at the point
    of use. An adapter that declares a capability it does not implement
    is refused, because a declaration that cannot be honoured is worse
    than no declaration.
    """

    declared = getattr(adapter, "declared_capabilities", ())
    if declared is None:
        return ()
    if isinstance(declared, str) or not isinstance(declared, Sequence):
        raise AdapterContractError(
            "declared_capabilities must be a sequence of capability names"
        )
    names = tuple(str(name) for name in declared)
    unknown = [name for name in names if name not in _DECLARED_CAPABILITIES]
    if unknown:
        raise AdapterContractError(
            f"adapter declares unknown capabilities {unknown}; known "
            f"capabilities are {list(_DECLARED_CAPABILITIES)}"
        )
    for name in names:
        if not callable(getattr(adapter, name, None)):
            raise AdapterContractError(
                f"adapter declares capability {name!r} but does not implement "
                f"a callable {name}"
            )
    return names


def supports_capability(adapter: Any, capability: str) -> bool:
    """Whether the adapter can be relied on for one optional capability.

    This is a point-of-use check, not a contract requirement. An adapter
    that does not provide the capability is simply not able to serve it.

    A declaration is a strengthening, not a weakening: an adapter that
    declares the capability must implement it, and an adapter that does
    not declare it may still serve it when the method exists. The
    declaration is validated separately by :func:`declared_capabilities`.
    """

    if capability not in _DECLARED_CAPABILITIES:
        raise AdapterContractError(f"unknown capability {capability!r}")
    return callable(getattr(adapter, capability, None))


def adapter_provenance(adapter: Any, config: Mapping[str, Any]) -> AdapterProvenance:
    """Build provenance for one constructed adapter.

    A non-editable installed distribution version can identify the
    implementation. An editable or local source also needs a source
    fingerprint, because the version string can stay still while the
    files change. ``source_mode`` is descriptive and is not hashed.
    This function does not write a freeze manifest.
    """

    module_name, class_name = _type_name(adapter)
    module = sys.modules.get(module_name)
    origin_file = _module_origin_file(module)
    observed_module_sha256 = _source_fingerprint(module)
    resolution = _resolve_distribution(
        module_name,
        origin_file,
        observed_module_sha256,
    )
    distribution_name = resolution.name
    distribution_version = resolution.version
    source_mode = _source_mode(resolution, observed_module_sha256)
    fingerprint_kind, fingerprint_scope, fingerprint_value = _accepted_fingerprint(
        adapter,
        source_mode=source_mode,
        distribution_version=distribution_version,
        observed_module_sha256=observed_module_sha256,
    )
    identity = {
        "provenance_identity_version": PROVENANCE_IDENTITY_VERSION,
        "adapter_contract_version": adapter.contract_version,
        "module_name": module_name,
        "class_name": class_name,
        "distribution_name": distribution_name,
        "distribution_version": distribution_version,
        "implementation_id": adapter.implementation_id,
        "implementation_fingerprint_kind": fingerprint_kind,
        "implementation_fingerprint_scope": fingerprint_scope,
        "implementation_fingerprint_value": fingerprint_value,
        "config_hash": config_hash(config),
        "checkpoint_format_id": adapter.checkpoint_format_id,
        "oov_state_semantics_id": adapter.oov_state_semantics_id,
        "traversal_id": adapter.traversal_id,
        "execution_semantics_id": adapter.execution_semantics_id,
    }
    path = None
    if origin_file is not None:
        path = str(origin_file)
    return AdapterProvenance(
        identity=identity,
        module_path=path,
        source_mode=source_mode,
        observed_module_sha256=observed_module_sha256,
        provenance_hash=provenance_hash(identity),
        formal_freeze_eligible=freeze_eligible(
            source_mode=source_mode,
            distribution_version=distribution_version,
            fingerprint_kind=fingerprint_kind,
            fingerprint_scope=fingerprint_scope,
            fingerprint_value=fingerprint_value,
        ),
    )


def freeze_eligible(
    *,
    source_mode: str,
    distribution_version: str | None,
    fingerprint_kind: str | None,
    fingerprint_scope: str | None,
    fingerprint_value: str | None,
) -> bool:
    """Return whether a future formal freeze may bind this implementation.

    A non-editable installed distribution is identified by its origin and
    its version. The version alone does not bind the implementation
    bytes, so a non-editable source may be formally frozen only when the
    adapter supplies a content fingerprint whose kind and scope are
    explicitly sufficient. The version-only triple stays available as
    the descriptive provenance representation, but it does not obtain a
    formal freeze eligibility.

    Editable, local, and unversioned code need a fingerprint whose kind
    and scope are explicitly sufficient. A single module hash is enough
    only when the adapter declares ``single_module`` coverage. It is not
    treated as the fingerprint of a multi-module implementation.
    """

    if source_mode == _VERSIONED_NON_EDITABLE:
        return (
            distribution_version is not None
            and fingerprint_kind == FINGERPRINT_KIND_SUPPLIED
            and fingerprint_scope == FINGERPRINT_SCOPE_COMPLETE
            and bool(fingerprint_value)
        )
    if source_mode not in (_EDITABLE, _LOCAL, _UNVERSIONED):
        return False
    if not fingerprint_value or not fingerprint_kind or not fingerprint_scope:
        return False
    return (fingerprint_kind, fingerprint_scope) in _SUFFICIENT_MUTABLE_FINGERPRINTS


def source_mode_from_direct_url(
    direct_url: Mapping[str, Any] | None,
    *,
    has_distribution: bool,
    has_version: bool,
) -> str:
    """Classify PEP 610 ``direct_url.json`` without inventing a version."""

    if not has_distribution or not has_version:
        return _UNVERSIONED
    if not isinstance(direct_url, Mapping):
        return _VERSIONED_NON_EDITABLE
    dir_info = direct_url.get("dir_info")
    if isinstance(dir_info, Mapping) and dir_info.get("editable") is True:
        return _EDITABLE
    return _VERSIONED_NON_EDITABLE


def config_hash(config: Mapping[str, Any]) -> str:
    """SHA-256 of the supplied config. Key order is sorted for stability."""

    payload = json.dumps(dict(config), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_provenance_json(identity: Mapping[str, Any]) -> str:
    """Compact provenance identity. Paths are not accepted."""

    keys = (
        "provenance_identity_version",
        "adapter_contract_version",
        "module_name",
        "class_name",
        "distribution_name",
        "distribution_version",
        "implementation_id",
        "implementation_fingerprint_kind",
        "implementation_fingerprint_scope",
        "implementation_fingerprint_value",
        "config_hash",
        "checkpoint_format_id",
        "oov_state_semantics_id",
        "traversal_id",
        "execution_semantics_id",
    )
    missing = [key for key in keys if key not in identity]
    if missing:
        raise AdapterContractError(f"provenance identity is missing {missing}")
    extra = [key for key in identity if key not in keys]
    if extra:
        raise AdapterContractError(f"provenance identity has non-identity fields {extra}")
    return "{" + ",".join(
        f"{_json_string(key)}:{_json_value(identity[key])}" for key in keys
    ) + "}"


def provenance_hash(identity: Mapping[str, Any]) -> str:
    """SHA-256 of :func:`canonical_provenance_json`."""

    return hashlib.sha256(canonical_provenance_json(identity).encode("utf-8")).hexdigest()


def _require_common(adapter: Any, contract_version: str) -> None:
    if getattr(adapter, "contract_version", None) != contract_version:
        raise AdapterContractError(
            f"contract_version {getattr(adapter, 'contract_version', None)!r} "
            f"!= {contract_version}"
        )
    for name in _COMMON_STRINGS:
        value = getattr(adapter, name, None)
        if not isinstance(value, str) or value == "":
            raise AdapterContractError(f"{name} must be a non-empty string")


def _require_methods(adapter: Any, names: Sequence[str]) -> None:
    for name in names:
        if not callable(getattr(adapter, name, None)):
            raise AdapterContractError(f"adapter is missing callable {name}")


def _split_spec(spec: str) -> tuple[str, str]:
    if spec.count(":") != 1:
        raise AdapterContractError(
            "adapter spec must be module:Class, "
            f"got {spec!r}"
        )
    module_name, class_name = spec.split(":")
    if module_name == "" or class_name == "":
        raise AdapterContractError(f"adapter spec {spec!r} is incomplete")
    return module_name, class_name


def _type_name(adapter: Any) -> tuple[str, str]:
    module_name = type(adapter).__module__
    class_name = type(adapter).__qualname__
    if not module_name or not class_name:
        raise AdapterContractError("adapter class has no module or class name")
    return module_name, class_name


def _metadata_candidates() -> list["_MetadataCandidate"]:
    """Return every distribution metadata object visible on ``sys.path``.

    ``importlib.metadata`` discovers ``*.dist-info`` and ``*.egg-info``
    directories. A ``*.egg-info`` directory inside a source tree is
    leftover build metadata, not an installed release. It is reported
    with its own kind and is never treated as authoritative.
    """

    candidates: dict[str, "_MetadataCandidate"] = {}
    try:
        distributions = list(importlib_metadata.distributions())
    except Exception:
        return []
    for dist in distributions:
        raw_path = getattr(dist, "_path", None)
        if raw_path is None:
            continue
        path = Path(str(raw_path))
        try:
            metadata = dist.metadata
        except Exception:
            metadata = None
        name = metadata["Name"] if metadata is not None else None
        if not isinstance(name, str) or name == "":
            continue
        version = dist.version
        if not isinstance(version, str) or version == "":
            version = None
        suffix = path.name
        if suffix.endswith(".dist-info"):
            kind = _DIST_INFO
        elif suffix.endswith(".egg-info"):
            kind = _EGG_INFO
        elif suffix.endswith(".egg-link"):
            kind = _EGG_LINK
        else:
            kind = _OTHER_METADATA
        candidate = _MetadataCandidate(
            name=name,
            version=version,
            metadata_path=path,
            install_root=path.parent,
            metadata_kind=kind,
            direct_url=_read_direct_url(path),
        )
        candidates[str(path).lower()] = candidate
    return sorted(candidates.values(), key=lambda c: str(c.metadata_path).lower())


def _read_direct_url(metadata_path: Path) -> dict[str, Any] | None:
    """Read a PEP 610 ``direct_url.json`` from a metadata directory."""

    target = metadata_path / "direct_url.json"
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _record_entries(candidate: "_MetadataCandidate") -> dict[str, str]:
    """Return the ``RECORD`` entries of a candidate as ``path -> sha256``."""

    record = candidate.metadata_path / "RECORD"
    try:
        text = record.read_text(encoding="utf-8")
    except OSError:
        return {}
    entries: dict[str, str] = {}
    for row in csv.reader(text.splitlines()):
        if not row:
            continue
        name = row[0]
        digest = ""
        if len(row) > 1 and row[1].startswith("sha256="):
            digest = row[1][len("sha256="):]
        entries[name.replace("\\", "/")] = digest
    return entries


def _distribution_claims_package(candidate: "_MetadataCandidate", top: str) -> bool:
    """Whether the distribution itself claims the top-level package.

    ``RECORD`` is authoritative when it is present. ``top_level.txt`` is
    the fallback. A distribution that claims no file of the package does
    not own that package, even when the package happens to sit in the
    same directory.
    """

    entries = _record_entries(candidate)
    if entries:
        prefix = top + "/"
        if any(name.startswith(prefix) for name in entries):
            return True
        return top + ".py" in entries
    top_level = candidate.metadata_path / "top_level.txt"
    try:
        names = top_level.read_text(encoding="utf-8").split()
    except OSError:
        return False
    return top in names


def _record_content_matches(
    candidate: "_MetadataCandidate",
    relative: str,
    observed_sha256: str | None,
) -> bool:
    """Whether the installed file still matches its ``RECORD`` digest.

    ``RECORD`` stores a URL-safe base64 digest without padding. The
    observed digest is a hex digest of the bytes that actually ran. A
    mismatch means the installed file was changed after installation, so
    the distribution metadata no longer describes the running code.

    This check applies to the one module file that ran. It is not a
    verification of the whole distribution.
    """

    entries = _record_entries(candidate)
    if not entries:
        return True
    digest = entries.get(relative.replace("\\", "/"))
    if not digest or observed_sha256 is None:
        return True
    return digest == _urlsafe_base64_sha256(observed_sha256)


def _urlsafe_base64_sha256(hex_digest: str) -> str:
    """Convert a hex SHA-256 digest into the ``RECORD`` encoding."""

    try:
        raw = bytes.fromhex(hex_digest)
    except ValueError:
        return ""
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _site_directories() -> set[Path]:
    """Return the directories that hold installed distributions."""

    directories: set[Path] = set()

    def _add(value: Any) -> None:
        if not value:
            return
        try:
            directories.add(Path(str(value)).resolve())
        except OSError:
            return

    for key in ("purelib", "platlib"):
        try:
            _add(sysconfig.get_path(key))
        except Exception:
            continue
    getter = getattr(site, "getsitepackages", None)
    if callable(getter):
        try:
            for value in getter():
                _add(value)
        except Exception:
            pass
    user_site = getattr(site, "getusersitepackages", None)
    if callable(user_site):
        try:
            _add(user_site())
        except Exception:
            pass
    return directories


def _is_installation_root(path: Path) -> bool:
    """Whether a directory is an installation root rather than a source tree."""

    try:
        resolved = path.resolve()
    except OSError:
        return False
    if resolved in _site_directories():
        return True
    return resolved.name in ("site-packages", "dist-packages")


def _file_url_to_path(url: str) -> Path | None:
    """Convert a ``file:`` URL to a local path, or return ``None``."""

    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return None
    if parsed.scheme != "file":
        return None
    raw = urllib.parse.unquote(parsed.path)
    if not raw:
        return None
    if len(raw) > 2 and raw[0] == "/" and raw[2] == ":":
        raw = raw[1:]
    return Path(raw)


def _editable_package_roots(candidate: "_MetadataCandidate", top: str) -> list[Path]:
    """Return the source directories an editable install redirects to.

    A PEP 610 ``direct_url.json`` names the project directory. A ``.pth``
    file and a legacy ``.egg-link`` file in an installation directory
    name the directory placed on ``sys.path``. Both layouts are
    supported: the project root may hold the package directly, or under
    a ``src`` directory.
    """

    roots: list[Path] = []
    direct = candidate.direct_url or {}
    url = direct.get("url")
    if isinstance(url, str):
        project = _file_url_to_path(url)
        if project is not None:
            roots.append(project)
    for pointer in _editable_pointer_files(candidate):
        try:
            text = pointer.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            entry = line.strip()
            if not entry or entry.startswith("#") or entry.startswith("import "):
                continue
            roots.append(Path(entry))
    package_roots: list[Path] = []
    for root in roots:
        for candidate_root in (root, root / "src"):
            try:
                if (candidate_root / top).is_dir():
                    package_roots.append(candidate_root)
            except OSError:
                continue
    return package_roots


def _editable_pointer_files(candidate: "_MetadataCandidate") -> list[Path]:
    """Return the ``.pth`` and ``.egg-link`` files of one distribution.

    Only files whose name mentions the distribution are considered, and
    only inside installation directories. A ``.pth`` file of an
    unrelated distribution, or a pointer file inside a source tree, must
    not be able to bind this distribution's package to a foreign tree.
    """

    normalized = candidate.name.lower().replace("-", "_")
    pointers: list[Path] = []
    directories = set(_site_directories())
    directories.add(candidate.install_root)
    for directory in sorted(directories):
        try:
            entries = sorted(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            suffix = entry.suffix
            if suffix not in (".pth", ".egg-link"):
                continue
            stem = entry.name.lower().replace("-", "_")
            if normalized and normalized not in stem:
                continue
            pointers.append(entry)
    return pointers


def _candidate_relation(
    candidate: "_MetadataCandidate",
    top: str,
    origin_file: Path | None,
    observed_sha256: str | None,
) -> str | None:
    """Classify one candidate against the module that actually ran.

    Returns ``"installed"``, ``"editable"``, or ``None`` when the
    candidate cannot be bound to the running module.
    """

    if origin_file is None:
        return None
    if candidate.is_editable:
        for root in _editable_package_roots(candidate, top):
            try:
                relative = origin_file.resolve().relative_to(root.resolve())
            except (ValueError, OSError):
                continue
            if relative.parts and relative.parts[0] == top:
                return "editable"
        return None
    if candidate.metadata_kind != _DIST_INFO:
        return None
    if candidate.version is None:
        # Without a version the release cannot be named, so the metadata
        # cannot identify the implementation.
        return None
    if not _is_installation_root(candidate.install_root):
        return None
    try:
        relative = origin_file.resolve().relative_to(candidate.install_root.resolve())
    except (ValueError, OSError):
        return None
    if not relative.parts or relative.parts[0] != top:
        return None
    if not _distribution_claims_package(candidate, top):
        return None
    if not _record_content_matches(candidate, str(relative), observed_sha256):
        return None
    return "installed"


def _resolve_distribution(
    module_name: str,
    origin_file: Path | None,
    observed_sha256: str | None,
) -> "_DistributionResolution":
    """Bind the running module to at most one installed distribution.

    The binding is established by the actual module origin, never by the
    distribution name alone. When no candidate can be bound, the result
    carries no distribution identity. When two candidates disagree, the
    result is ambiguous and carries no distribution identity either.
    """

    top = module_name.split(".", 1)[0]
    bound: list[tuple["_MetadataCandidate", str]] = []
    for candidate in _metadata_candidates():
        relation = _candidate_relation(candidate, top, origin_file, observed_sha256)
        if relation is not None:
            bound.append((candidate, relation))
    if not bound:
        return _DistributionResolution(None, None, "unbound")
    first_name = bound[0][0].name
    first_version = bound[0][0].version
    first_relation = bound[0][1]
    for candidate, relation in bound[1:]:
        if (
            candidate.name != first_name
            or candidate.version != first_version
            or relation != first_relation
        ):
            return _DistributionResolution(None, None, "ambiguous")
    return _DistributionResolution(
        first_name,
        first_version,
        first_relation,
    )


def _source_mode(
    resolution: "_DistributionResolution",
    fingerprint: str | None,
) -> str:
    """Classify how the running code was obtained."""

    if resolution.kind == "installed":
        return _VERSIONED_NON_EDITABLE
    if resolution.kind == "editable":
        return _EDITABLE
    return _LOCAL if fingerprint is not None else _UNVERSIONED


def _accepted_fingerprint(
    adapter: Any,
    *,
    source_mode: str,
    distribution_version: str | None,
    observed_module_sha256: str | None,
) -> tuple[str | None, str | None, str | None]:
    """Return kind, scope, and value that may enter implementation identity.

    A module hash is accepted only when the adapter declares
    ``fingerprint_coverage = "single_module"``. Otherwise a local
    wrapper file is not described as the whole implementation.

    A non-editable installed distribution is bound to its origin, not to
    its content. Two legal builds may declare the same distribution name
    and version while carrying different implementation bytes. When such
    an adapter declares ``complete_implementation`` coverage and supplies
    a valid content fingerprint, that fingerprint describes the content
    and is preferred over the version-only triple. The version-only
    triple remains the fallback for an adapter that supplies no content
    fingerprint, so the historical provenance representation is preserved.
    """

    coverage = getattr(adapter, "fingerprint_coverage", None)
    if coverage == FINGERPRINT_SCOPE_COMPLETE:
        supplied = getattr(adapter, "implementation_fingerprint", None)
        value = supplied() if callable(supplied) else supplied
        if isinstance(value, str) and value != "":
            return FINGERPRINT_KIND_SUPPLIED, FINGERPRINT_SCOPE_COMPLETE, value
    if (
        source_mode == _VERSIONED_NON_EDITABLE
        and distribution_version is not None
    ):
        return (
            FINGERPRINT_KIND_DISTRIBUTION,
            FINGERPRINT_SCOPE_DISTRIBUTION,
            None,
        )
    if coverage == FINGERPRINT_SCOPE_SINGLE_MODULE and observed_module_sha256:
        return (
            FINGERPRINT_KIND_MODULE,
            FINGERPRINT_SCOPE_SINGLE_MODULE,
            observed_module_sha256,
        )
    return None, None, None


def _module_origin_file(module: Any) -> Path | None:
    """Return the file the running module was loaded from, if any."""

    if module is None:
        return None
    file_name = getattr(module, "__file__", None)
    if not isinstance(file_name, str) or file_name == "":
        return None
    return Path(file_name)


def _source_fingerprint(module: Any) -> str | None:
    if module is None:
        return None
    file_name = getattr(module, "__file__", None)
    if not isinstance(file_name, str) or file_name == "":
        return None
    path = Path(file_name)
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _json_value(value: Any) -> str:
    if value is None:
        return "null"
    if not isinstance(value, str):
        raise AdapterContractError(
            f"provenance identity values must be str or null, got {type(value).__name__}"
        )
    return _json_string(value)
