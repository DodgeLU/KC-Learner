"""Summarise the WP1 working-tree changes.

Writes a Markdown table of every modified and added path, with file
counts and byte sizes. Used to produce the changed-file summary in the
WP1 evidence directory.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False
    ).stdout


def main() -> int:
    root = pathlib.Path(sys.argv[1]).resolve()
    out_path = pathlib.Path(sys.argv[2])

    rows: list[tuple[str, str, int, int]] = []
    for line in git("status", "--porcelain").splitlines():
        if not line.strip():
            continue
        code = line[:2].strip()
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ")[-1]
        target = root / path
        if target.is_dir():
            files = [
                x
                for x in sorted(target.rglob("*"))
                if x.is_file()
                and ".git" not in x.parts
                and "__pycache__" not in x.parts
            ]
            size = sum(x.stat().st_size for x in files)
            rows.append((code, path + "/", len(files), size))
        else:
            size = target.stat().st_size if target.exists() else 0
            rows.append((code, path, 1, size))

    lines = [
        "# WP1 changed-file summary",
        "",
        f"Base commit: {git('log', '--oneline', '-1').strip()}",
        "",
        "| status | path | files | bytes |",
        "|---|---|---|---|",
    ]
    for code, path, count, size in rows:
        lines.append(f"| {code} | `{path}` | {count} | {size} |")

    lines += ["", "## Tracked modifications"]
    for code, path, _, _ in rows:
        if code == "M":
            lines.append(f"- `{path}`")

    lines += ["", "## New (untracked) additions"]
    for code, path, _, _ in rows:
        if code == "??":
            lines.append(f"- `{path}`")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
