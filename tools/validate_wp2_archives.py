"""WP2.6A distribution content validation for the synthetic IRT demo.

The WP1 validator checks the runtime modules and the protocol resources.
This script adds the WP2 checks:

* the three new example modules must be present in the wheel and in the
  sdist-built wheel;
* their bytes must match the current working tree source exactly;
* the protocol resource bytes must match the authoritative
  ``configs/<dataset>/protocol.json``;
* the two wheels must agree on the runtime module and resource content;
* no run artifact, checkpoint, or demo output may be present.

Scope
-----

This script was written for WP2.6A, but the CI workflow still runs it
against the current release archives, so it is *both* a historical WP2
validator and a live release validator. Its WP2-specific checks (the
example modules and the demo runtime modules) are preserved unchanged.
The protocol resource list was extended to the three resources that the
current release actually ships, because the byte-equality check against
``configs/`` must cover every shipped protocol resource; the WP2
validation semantics themselves were not changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import zipfile
from pathlib import Path

# The top-level-directory predicate is shared with the other archive
# validator so that both enforce the identical rule and there is only one
# implementation to test. The import is path-based because both scripts are
# repository maintenance tools that live next to each other in ``tools/``.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from validate_archives import (  # noqa: E402
    FORBIDDEN_TOP_LEVEL_DIRECTORIES,
    check_no_forbidden_top_level_directory,
    forbidden_top_level_members,
    normalize_archive_member,
    sdist_distribution_roots,
)

EXAMPLE_MODULES = (
    "kclearner/examples/__init__.py",
    "kclearner/examples/synthetic_dataset.py",
    "kclearner/examples/irt_streaming_adapter.py",
    "kclearner/examples/synthetic_irt_workflow.py",
)

PROTOCOL_RESOURCES = (
    "kclearner/protocols/ednet_corrected/protocol.json",
    "kclearner/protocols/assistments2017/protocol.json",
    "kclearner/protocols/assistments2017_oov_neutral/protocol.json",
)

# Modules the synthetic demo actually imports at runtime. They must be in
# the wheel for the demo to run from an installed package.
DEMO_RUNTIME_MODULES = (
    "kclearner/__init__.py",
    "kclearner/data/__init__.py",
    "kclearner/data/canonical_dataset.py",
    "kclearner/data/logical_identity.py",
    "kclearner/data/schema.py",
    "kclearner/models/__init__.py",
    "kclearner/models/irt.py",
    "kclearner/models/state.py",
    "kclearner/models/streaming.py",
    "kclearner/experiments/__init__.py",
    "kclearner/experiments/adapter_contract.py",
    "kclearner/experiments/environment.py",
    "kclearner/experiments/external_evidence.py",
    "kclearner/experiments/external_execution.py",
    "kclearner/experiments/external_formal.py",
    "kclearner/experiments/freeze.py",
)

FORBIDDEN_PATTERNS = (
    "generated/",
    "runs/",
    "project_c/",
    "synthetic_demo",
    "__pycache__/",
    ".npz",
    ".parquet",
    ".env",
    "dev5000_users",
    "cohort_users",
    # The local development cohort file records real EdNet learner
    # identifiers. It is excluded from the public sdist by ``MANIFEST.in``
    # and must not appear in any distributed archive.
    "ednet_dev5000_cohort.json",
    "checkpoints/",
    "checkpoint_train_only",
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wheel_entries(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _sdist_entries(path: Path) -> dict[str, bytes]:
    entries: dict[str, bytes] = {}
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            entries[member.name] = handle.read()
    return entries


def _sdist_member_names(path: Path) -> list[str]:
    """Every TAR member name, including directory entries.

    A TAR archive may omit explicit directory entries while still
    containing files beneath the directory, so the absence check must be
    made against the full member listing.
    """
    with tarfile.open(path) as archive:
        return archive.getnames()


def _find(entries: dict[str, bytes], suffix: str) -> bytes | None:
    for name, data in entries.items():
        normalized = name.replace("\\", "/")
        if normalized.endswith(suffix):
            return data
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WP2.6A distribution validation.")
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--sdist", required=True, type=Path)
    parser.add_argument("--sdist-wheel", required=True, type=Path)
    parser.add_argument("--source-tree", required=True, type=Path)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    report: dict[str, object] = {"checks": []}
    failures: list[str] = []

    def record(name: str, ok: bool, detail: object = None) -> None:
        report["checks"].append({"check": name, "ok": ok, "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + ("" if detail is None else f"  {detail}"))
        if not ok:
            failures.append(name)

    wheel = _wheel_entries(args.wheel)
    sdist = _sdist_entries(args.sdist)
    sdist_wheel = _wheel_entries(args.sdist_wheel)

    # 1. The example modules must be present.
    missing = []
    for module in EXAMPLE_MODULES:
        if _find(wheel, module) is None:
            missing.append(f"wheel:{module}")
        if _find(sdist_wheel, module) is None:
            missing.append(f"sdist-wheel:{module}")
        if _find(sdist, module) is None:
            missing.append(f"sdist:{module}")
    record("example_modules_present_in_all_archives", not missing, missing or None)

    # 2. Their bytes must match the working tree source.
    mismatches = []
    source_hashes: dict[str, str] = {}
    for module in EXAMPLE_MODULES:
        relative = module.replace("kclearner/", "")
        source_path = args.source_tree / "src" / "kclearner" / relative
        if not source_path.is_file():
            mismatches.append(f"{module}: source missing")
            continue
        source_bytes = source_path.read_bytes()
        source_hashes[module] = _sha256(source_bytes)
        for label, entries in (("wheel", wheel), ("sdist-wheel", sdist_wheel)):
            archived = _find(entries, module)
            if archived is None:
                mismatches.append(f"{module}: absent from {label}")
            elif archived != source_bytes:
                mismatches.append(
                    f"{module}: {label} sha {_sha256(archived)} != source sha {_sha256(source_bytes)}"
                )
    record("example_source_bytes_match", not mismatches, mismatches or None)
    report["example_source_sha256"] = source_hashes

    # 3. The protocol resources must match the authoritative configs.
    protocol_detail = {}
    protocol_ok = True
    for resource in PROTOCOL_RESOURCES:
        # kclearner/protocols/<dataset>/protocol.json -> <dataset>
        dataset = resource.split("/")[2]
        authoritative = args.source_tree / "configs" / dataset / "protocol.json"
        if not authoritative.is_file():
            protocol_ok = False
            protocol_detail[resource] = "authoritative config missing"
            continue
        expected = _sha256(authoritative.read_bytes())
        actuals = {}
        for label, entries in (("wheel", wheel), ("sdist", sdist), ("sdist-wheel", sdist_wheel)):
            data = _find(entries, resource)
            actuals[label] = _sha256(data) if data is not None else None
        protocol_detail[resource] = {"authoritative": expected, "archives": actuals}
        if any(value != expected for value in actuals.values()):
            protocol_ok = False
    record("protocol_resource_hashes_match_authoritative", protocol_ok, protocol_detail)

    # 4. The two wheels must agree on the demo runtime content.
    runtime_mismatch = []
    for module in EXAMPLE_MODULES + DEMO_RUNTIME_MODULES:
        left = _find(wheel, module)
        right = _find(sdist_wheel, module)
        if left is None or right is None:
            runtime_mismatch.append(f"{module}: missing from a wheel")
        elif left != right:
            runtime_mismatch.append(f"{module}: wheel bytes differ")
    record("wheel_vs_sdist_wheel_runtime_bytes_match", not runtime_mismatch, runtime_mismatch or None)

    # 5. The demo runtime modules must be present.
    demo_missing = [
        module
        for module in DEMO_RUNTIME_MODULES
        if _find(wheel, module) is None
    ]
    record("demo_runtime_modules_present", not demo_missing, demo_missing or None)

    # 6. No forbidden content.
    forbidden_hits = []
    for label, entries in (
        ("wheel", wheel),
        ("sdist", sdist),
        ("sdist-wheel", sdist_wheel),
    ):
        for name in entries:
            normalized = name.replace("\\", "/")
            for pattern in FORBIDDEN_PATTERNS:
                if pattern in normalized:
                    forbidden_hits.append(f"{label}:{name}:{pattern}")
    record("no_forbidden_entries", not forbidden_hits, forbidden_hits or None)

    # 6b. The top-level ``integration`` directory must be absent from the
    # public sdist. The rule is enforced on the full TAR member listing,
    # so a file beneath the directory is detected even when the archive
    # carries no explicit directory entry. The wheel archives are checked
    # with the same predicate, using their own archive root.
    sdist_member_names = _sdist_member_names(args.sdist)
    sdist_roots = sdist_distribution_roots(sdist_member_names)
    record(
        "sdist_no_forbidden_top_level_directory",
        not check_no_forbidden_top_level_directory(
            sdist_member_names,
            roots=sdist_roots,
            label="sdist forbidden top-level directory",
        ),
        sorted(sdist_roots),
    )
    for label, entries in (
        ("wheel", wheel),
        ("sdist-wheel", sdist_wheel),
    ):
        record(
            label + "_no_forbidden_top_level_directory",
            not check_no_forbidden_top_level_directory(
                list(entries),
                roots=frozenset(),
                label=label + " forbidden top-level directory",
            ),
        )

    # 7. Distribution metadata.
    metadata_names = sorted(
        name for name in wheel if name.endswith(".dist-info/METADATA")
    )
    record("wheel_distribution_metadata_present", bool(metadata_names), metadata_names)
    if metadata_names:
        metadata = wheel[metadata_names[0]].decode("utf-8", "replace")
        record("metadata_version_is_0_3_0", "Version: 0.3.0" in metadata)
        record("metadata_declares_numpy_dependency", "numpy" in metadata)
        license_entries = [name for name in wheel if "licenses/" in name.lower()]
        record("license_file_present", bool(license_entries), license_entries)

    report["ok"] = not failures
    report["failures"] = failures
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print("WP2_ARCHIVE_VALIDATION: " + ("PASS" if not failures else "FAIL " + str(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
