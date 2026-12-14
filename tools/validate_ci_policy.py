"""Local equivalent validation of the CI skip policy.

This script applies the same acceptance rules that the CI workflow
applies, to a captured ``unittest -v`` log. It is the local equivalent of
the CI gate logic, so that the policy can be validated without a remote
CI run.

Usage:
    python tools/validate_ci_policy.py --log <unittest -v log> --mode core|full|integration
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

BASELINE_CORE = 200
BASELINE_INTEGRATION = 14

FORBIDDEN_SKIP_TOKENS_CORE = ("numpy",)
FORBIDDEN_SKIP_TOKENS_FULL = (
    "not installed",
    "cannot import",
    "no module named",
    "torch",
    "pykt",
    "pyarrow",
)


def _read_log(path: Path) -> str:
    """Read a captured log, tolerating UTF-8 and UTF-16 encodings.

    PowerShell's ``Tee-Object`` writes UTF-16LE by default, while a
    shell redirect writes UTF-8. Both encodings occur in real captures.
    """

    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16", "utf-8", "cp1252"):
        try:
            text = raw.decode(encoding)
        except (UnicodeDecodeError, UnicodeError):
            continue
        if "Ran " in text:
            return text
    return raw.decode("utf-8", errors="replace")


def analyse(text: str) -> dict[str, object]:
    match = re.search(r"^Ran (\d+) tests", text, re.M)
    total = int(match.group(1)) if match else -1
    failed = len(re.findall(r"^(FAIL|ERROR):", text, re.M))
    skip_reasons = re.findall(r"skipped '([^']*)'", text)
    return {
        "total": total,
        "failed": failed,
        "skipped": len(skip_reasons),
        "skip_reasons": skip_reasons,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("core", "full", "integration"))
    args = parser.parse_args(argv)

    text = _read_log(args.log)
    stats = analyse(text)
    failures: list[str] = []

    print(f"mode={args.mode}")
    print(f"discovered={stats['total']}")
    print(f"failed_or_error={stats['failed']}")
    print(f"skipped={stats['skipped']}")
    for reason in stats["skip_reasons"]:
        print(f"  skip reason: {reason}")

    if stats["total"] < 0:
        failures.append("unparseable summary")
    if stats["failed"]:
        failures.append(f"{stats['failed']} failure(s)")
    if args.mode == "integration":
        if stats["total"] < BASELINE_INTEGRATION:
            failures.append(
                f"fewer than {BASELINE_INTEGRATION} integration tests discovered"
            )
        # Private-asset skips are EXPECTED here. The gate is zero failures.
        # The skip count is NOT pinned: a later work package is expected
        # to reduce it.
    else:
        if stats["total"] < BASELINE_CORE:
            failures.append(f"fewer than {BASELINE_CORE} tests discovered")
        tokens = (
            FORBIDDEN_SKIP_TOKENS_CORE
            if args.mode == "core"
            else FORBIDDEN_SKIP_TOKENS_FULL
        )
        for reason in stats["skip_reasons"]:
            lowered = reason.lower()
            if any(token.lower() in lowered for token in tokens):
                failures.append(
                    f"skip caused by a missing dependency: {reason}"
                )

    if failures:
        print("CI_POLICY: FAIL " + "; ".join(failures))
        return 1
    print("CI_POLICY: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
