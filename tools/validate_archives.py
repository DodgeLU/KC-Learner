"""Verify the contents of the built wheel and sdist.

The checks are about *runtime completeness* and about *not shipping
private material*. They are deliberately independent of any real dataset:
the archives are inspected as file lists and as byte content.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import zipfile
from pathlib import Path

REQUIRED_RUNTIME_MODULES = (
    "kclearner/__init__.py",
    "kclearner/experiments/cli.py",
    "kclearner/experiments/config.py",
    "kclearner/experiments/paths.py",
    "kclearner/experiments/runner.py",
    "kclearner/experiments/environment.py",
    "kclearner/experiments/factory.py",
    "kclearner/experiments/evaluate.py",
    "kclearner/experiments/freeze.py",
    "kclearner/experiments/adapter_contract.py",
    "kclearner/experiments/canonical_run.py",
    "kclearner/experiments/external_execution.py",
    "kclearner/experiments/external_formal.py",
    "kclearner/experiments/assistments_run.py",
    "kclearner/experiments/neural_training.py",
    "kclearner/experiments/evaluation_semantics.py",
    "kclearner/data/__init__.py",
    "kclearner/data/ednet_corrected.py",
    "kclearner/data/ednet_prepare.py",
    "kclearner/data/assistments_prepare.py",
    "kclearner/data/logical_identity.py",
    "kclearner/data/adapters/__init__.py",
    "kclearner/data/adapters/assistments2017.py",
    "kclearner/models/__init__.py",
    "kclearner/models/streaming.py",
    "kclearner/models/dkt.py",
    "kclearner/models/dkvmn.py",
    "kclearner/protocols/__init__.py",
)

REQUIRED_PROTOCOL_RESOURCES = (
    "kclearner/protocols/ednet_corrected/protocol.json",
    "kclearner/protocols/assistments2017/protocol.json",
    "kclearner/protocols/assistments2017_oov_neutral/protocol.json",
)

FORBIDDEN_PATTERNS = (
    "generated/",
    "runs/",
    "project_c/",
    "__pycache__/",
    ".npz",
    ".parquet",
    ".env",
    "learner_id",
    "dev5000_users",
    "cohort_users",
    # The local development cohort file records real EdNet learner
    # identifiers. It is excluded from the public sdist by ``MANIFEST.in``
    # and must not appear in any distributed archive.
    "ednet_dev5000_cohort.json",
)

# The top-level ``integration`` directory is the private historical test
# suite. It requires the private project tree and private checkpoints, and
# some of its modules embed real EdNet learner identifiers in assertion
# literals. ``MANIFEST.in`` excludes the whole directory from the public
# sdist; the checks below enforce that the exclusion really happened.
#
# The rule is a *top-level path component* rule. It must not reject a
# nested package path such as ``src/kclearner/integration`` or
# ``tests/integration``.
FORBIDDEN_TOP_LEVEL_DIRECTORIES = ("integration",)


def normalize_archive_member(name: str) -> str:
    """Return an archive member path with forward slashes and no ``./``."""
    normalized = name.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def sdist_distribution_roots(names: list[str]) -> set[str]:
    """Return the distribution root directories of an sdist listing.

    A well-formed sdist has exactly one root, for example
    ``kclearner-0.2.0/``. When the listing is ambiguous, every directory
    prefix candidate is returned, so the check cannot be evaded by adding
    a stray root-level member.
    """
    normalized_names = [normalize_archive_member(name) for name in names]
    firsts = {name.split("/", 1)[0] for name in normalized_names}
    if len(firsts) == 1:
        return firsts
    return {
        first
        for first in firsts
        if any(name.startswith(first + "/") for name in normalized_names)
    }


def forbidden_top_level_members(
    names: list[str],
    roots: frozenset[str] | set[str] = frozenset(),
    forbidden: tuple[str, ...] = FORBIDDEN_TOP_LEVEL_DIRECTORIES,
) -> list[str]:
    """Return the members that live under a forbidden top-level directory.

    ``roots`` names the distribution roots that are stripped before the
    first path component is examined. For an sdist the root is
    ``kclearner-0.2.0/``, so ``kclearner-0.2.0/integration/test_x.py`` is
    rejected, while ``kclearner-0.2.0/src/kclearner/integration/x.py`` and
    ``kclearner-0.2.0/tests/integration/x.py`` are not. An empty
    ``roots`` is used for wheels, whose archive root is not a distribution
    root.
    """
    offenders: list[str] = []
    for original in names:
        normalized = normalize_archive_member(original)
        head = normalized.split("/", 1)[0]
        if head in forbidden:
            offenders.append(original)
            continue
        relative = normalized
        if head in roots:
            relative = normalized[len(head) :].lstrip("/")
        if relative.split("/", 1)[0] in forbidden:
            offenders.append(original)
    return offenders


def check_no_forbidden_top_level_directory(
    names: list[str],
    roots: frozenset[str] | set[str] = frozenset(),
    label: str = "archive",
) -> list[str]:
    """Report whether an archive contains a forbidden top-level directory."""
    offenders = forbidden_top_level_members(names, roots=roots)
    if offenders:
        print(
            "FAIL "
            + label
            + ": forbidden top-level directory members "
            + str(sorted(offenders))
        )
    else:
        print("PASS " + label + ": no forbidden top-level directory members")
    return offenders


def _wheel_names(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        return archive.namelist()


def sdist_member_names(path: Path) -> list[str]:
    """Every TAR member name, including directory entries."""
    with tarfile.open(path) as archive:
        return archive.getnames()


def _sdist_names(path: Path) -> list[str]:
    return sdist_member_names(path)


def _check(names: list[str], required: tuple[str, ...], label: str) -> list[str]:
    missing = []
    for name in required:
        if not any(entry == name or entry.endswith("/" + name) for entry in names):
            missing.append(name)
    if missing:
        print(f"FAIL {label}: missing {missing}")
    else:
        print(f"PASS {label}: all {len(required)} required entries present")
    return missing


def _check_forbidden(names: list[str], label: str) -> list[str]:
    hits = []
    for entry in names:
        normalized = entry.replace("\\", "/")
        for pattern in FORBIDDEN_PATTERNS:
            if pattern in normalized:
                hits.append((entry, pattern))
    if hits:
        print(f"FAIL {label}: forbidden entries {hits}")
    else:
        print(f"PASS {label}: no forbidden entries")
    return [entry for entry, _ in hits]


def _wheel_protocol_hashes(path: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    with zipfile.ZipFile(path) as archive:
        for name in REQUIRED_PROTOCOL_RESOURCES:
            data = archive.read(name)
            digests[name] = hashlib.sha256(data).hexdigest()
    return digests


def _sdist_protocol_hashes(path: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    with tarfile.open(path) as archive:
        for name in archive.getnames():
            for required in REQUIRED_PROTOCOL_RESOURCES:
                if name.endswith(required):
                    member = archive.extractfile(name)
                    assert member is not None
                    digests[required] = hashlib.sha256(member.read()).hexdigest()
    return digests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate built archives.")
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--sdist", required=True, type=Path)
    parser.add_argument("--sdist-wheel", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    report: dict[str, object] = {"checks": []}
    failures: list[str] = []

    def record(name: str, ok: bool, detail: object = None) -> None:
        report["checks"].append({"check": name, "ok": ok, "detail": detail})
        if not ok:
            failures.append(name)

    wheel_names = _wheel_names(args.wheel)
    record(
        "wheel_required_runtime_modules",
        not _check(wheel_names, REQUIRED_RUNTIME_MODULES, "wheel runtime modules"),
    )
    record(
        "wheel_required_protocol_resources",
        not _check(wheel_names, REQUIRED_PROTOCOL_RESOURCES, "wheel protocol resources"),
    )
    record(
        "wheel_no_forbidden_entries",
        not _check_forbidden(wheel_names, "wheel forbidden entries"),
    )
    metadata_names = [n for n in wheel_names if n.endswith("METADATA") or n.endswith("LICENSE")]
    record(
        "wheel_distribution_metadata",
        bool(metadata_names),
        metadata_names,
    )

    sdist_names = _sdist_names(args.sdist)
    record(
        "sdist_required_protocol_resources",
        not _check(sdist_names, REQUIRED_PROTOCOL_RESOURCES, "sdist protocol resources"),
    )
    record(
        "sdist_no_forbidden_entries",
        not _check_forbidden(sdist_names, "sdist forbidden entries"),
    )
    sdist_roots = sdist_distribution_roots(sdist_names)
    record(
        "sdist_no_forbidden_top_level_directory",
        not check_no_forbidden_top_level_directory(
            sdist_names,
            roots=sdist_roots,
            label="sdist forbidden top-level directory",
        ),
        sorted(sdist_roots),
    )

    wheel_hashes = _wheel_protocol_hashes(args.wheel)
    sdist_hashes = _sdist_protocol_hashes(args.sdist)
    record("protocol_bytes_wheel_vs_sdist", wheel_hashes == sdist_hashes, wheel_hashes)
    report["protocol_sha256"] = wheel_hashes

    if args.sdist_wheel is not None:
        sdist_wheel_names = _wheel_names(args.sdist_wheel)
        record(
            "sdist_wheel_required_protocol_resources",
            not _check(sdist_wheel_names, REQUIRED_PROTOCOL_RESOURCES, "sdist-built wheel protocol resources"),
        )
        record(
            "sdist_wheel_no_forbidden_entries",
            not _check_forbidden(sdist_wheel_names, "sdist-built wheel forbidden entries"),
        )
        sdist_wheel_hashes = _wheel_protocol_hashes(args.sdist_wheel)
        record(
            "protocol_bytes_wheel_vs_sdist_wheel",
            wheel_hashes == sdist_wheel_hashes,
            sdist_wheel_hashes,
        )
        record(
            "sdist_wheel_no_forbidden_top_level_directory",
            not check_no_forbidden_top_level_directory(
                sdist_wheel_names,
                roots=frozenset(),
                label="sdist-built wheel forbidden top-level directory",
            ),
        )

    report["ok"] = not failures
    report["failures"] = failures
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("ARCHIVE_VALIDATION: " + ("PASS" if not failures else "FAIL " + str(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
