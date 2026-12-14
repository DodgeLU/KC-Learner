"""Regenerate the public regression fixtures.

This utility is **not** imported by any test. It is invoked explicitly:

    python tools/regenerate_regression_fixtures.py --output-dir <new-dir>

It never writes into the committed fixture directory. It writes only into
the directory that the caller names, and it refuses to overwrite an
existing file unless ``--force`` is given.

Two reference sources are supported.

``--source public_release``
    Executes the fixture specs against a public KC-Learner release tree.
    The release source must already be available on disk. The utility
    runs it in a **separate Python process** whose ``sys.path`` starts
    with that release's ``src`` directory, and it verifies the import
    origin of every loaded ``kclearner`` module before it trusts the
    result. The current working tree is never used as the reference.

``--source oracle``
    Executes the fixture specs against the WP3.4 / WP3.5 independent
    mathematical oracles. The oracle modules import no production
    KC-Learner module, so this source is genuinely independent.

``--source current``
    Executes the fixture specs against the current working tree. The
    resulting fixtures are labelled ``current_implementation_snapshot``
    and are explicitly NOT an independent reference.

The utility never reads a real dataset, a real checkpoint, a private
project, or the network. It never installs a dependency.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "regression"

PROVENANCE_BY_SOURCE = {
    "public_release": "public_release_reference",
    "oracle": "independent_mathematical_oracle",
    "current": "current_implementation_snapshot",
}


# ---------------------------------------------------------------------------
# Child process: execute one fixture against a given source root
# ---------------------------------------------------------------------------

_CHILD_TEMPLATE = r'''
import json
import sys
from pathlib import Path

source_root = sys.argv[1]
fixture_path = Path(sys.argv[2])

if source_root:
    # The reference source root must win over any installed or editable
    # copy of the package.
    sys.path.insert(0, source_root)

import importlib.util
import importlib

spec = importlib.util.spec_from_file_location(
    "regression_fixture_runtime", fixture_path
)

# The runtime module must be loaded AFTER sys.path is set, so that the
# production import resolves inside the reference tree.
runtime_path = Path(sys.argv[3])
spec = importlib.util.spec_from_file_location(
    "regression_fixture_runtime", runtime_path
)
runtime = importlib.util.module_from_spec(spec)
sys.modules["regression_fixture_runtime"] = runtime
spec.loader.exec_module(runtime)

spec_json = json.loads(fixture_path.read_text(encoding="utf-8"))
mode = sys.argv[4]

if mode == "oracle":
    observed = runtime.execute_fixture_with_oracle(spec_json)
else:
    observed = runtime.execute_fixture(spec_json)

# Report the import origin of every kclearner module that was used.
origins = {}
for name, module in list(sys.modules.items()):
    if name == "kclearner" or name.startswith("kclearner."):
        origin = getattr(module, "__file__", None)
        if origin:
            origins[name] = origin

print("@@RESULT@@" + json.dumps({
    "observed": observed,
    "import_origins": origins,
}))
'''


def _run_child(source_root: str | None, fixture_path: Path, mode: str) -> dict:
    """Run one fixture in an isolated child Python process."""

    runtime_path = REPO_ROOT / "tests" / "regression_fixture_runtime.py"
    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / "child.py"
        script.write_text(_CHILD_TEMPLATE, encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = "0"
        env.pop("PYTHONPATH", None)
        completed = subprocess.run(
            [
                sys.executable,
                str(script),
                source_root or "",
                str(fixture_path),
                str(runtime_path),
                mode,
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"child process failed for {fixture_path.name}:\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    for line in completed.stdout.splitlines():
        if line.startswith("@@RESULT@@"):
            return json.loads(line[len("@@RESULT@@"):])
    raise RuntimeError(
        f"child process produced no result for {fixture_path.name}:\n"
        f"{completed.stdout}\n{completed.stderr}"
    )


def _verify_reference_origins(origins: dict, source_root: str) -> dict:
    """Every loaded kclearner module must come from the reference tree."""

    normalised = str(Path(source_root).resolve()).lower()
    outside = {}
    for name, origin in sorted(origins.items()):
        if not str(Path(origin).resolve()).lower().startswith(normalised):
            outside[name] = origin
    if outside:
        raise RuntimeError(
            "the reference process loaded modules outside the reference "
            f"tree: {outside}"
        )
    return dict(sorted(origins.items()))


# ---------------------------------------------------------------------------
# Fixture execution
# ---------------------------------------------------------------------------


def _load_spec(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _oracle_capable(spec: dict) -> bool:
    return bool(spec["execution"].get("oracle"))


def regenerate(
    source: str,
    output_dir: Path,
    reference_root: str | None,
    force: bool,
) -> dict:
    """Regenerate every fixture and write the results into ``output_dir``."""

    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(FIXTURE_DIR.glob("*.json")):
        if path.name == "manifest.json":
            # The manifest is an index over the fixtures, not a fixture.
            continue
        spec = _load_spec(path)
        declared = spec["provenance"]["class"]
        if source == "oracle":
            if not _oracle_capable(spec):
                records.append(
                    {
                        "fixture_id": spec["fixture_id"],
                        "status": "SKIPPED",
                        "reason": "no independent mathematical oracle covers this fixture",
                    }
                )
                continue
            result = _run_child(None, path, "oracle")
            origins = {
                name: origin
                for name, origin in result["import_origins"].items()
            }
            # The oracle must not have loaded any production module.
            production = {
                name: origin
                for name, origin in origins.items()
                if name.startswith("kclearner")
            }
            if production:
                raise RuntimeError(
                    "the independent oracle run loaded production modules: "
                    f"{production}"
                )
            new_class = "independent_mathematical_oracle"
        elif source == "public_release":
            if not reference_root:
                raise RuntimeError(
                    "--reference-root is required for --source public_release"
                )
            result = _run_child(str(reference_root), path, "production")
            origins = _verify_reference_origins(
                result["import_origins"], str(reference_root)
            )
            new_class = "public_release_reference"
        else:
            result = _run_child(None, path, "production")
            origins = dict(sorted(result["import_origins"].items()))
            new_class = "current_implementation_snapshot"

        observed = result["observed"]
        expected = spec.get("expected") or {}

        # The oracle produces a smaller observable than the production path.
        # Keep only the fields the oracle actually derived, so that the
        # comparison compares like with like.
        if source == "oracle":
            observed = _narrow_to_expected(expected, observed)

        out = dict(spec)
        out["expected"] = observed
        out["provenance"] = dict(spec["provenance"])
        out["provenance"]["class"] = new_class
        out["provenance"]["generated_by"] = (
            "tools/regenerate_regression_fixtures.py --source " + source
        )
        if source == "public_release":
            out["provenance"]["reference_source_origin"] = origins
        out["provenance"]["declared_class_before_regeneration"] = declared

        target = output_dir / path.name
        if target.exists() and not force:
            raise RuntimeError(
                f"{target} already exists; use --force to overwrite it"
            )
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(out, handle, indent=2, ensure_ascii=False, sort_keys=False)
            handle.write("\n")
        records.append(
            {
                "fixture_id": spec["fixture_id"],
                "status": "WRITTEN",
                "file": str(target),
                "provenance_class": new_class,
                "import_origins": origins,
            }
        )
    return {"source": source, "output_dir": str(output_dir), "records": records}


def _narrow_to_expected(expected: dict, observed: dict) -> dict:
    """Keep only the observable fields the expected block already names."""

    if not expected:
        return observed
    return _narrow(expected, observed)


def _narrow(expected, observed):
    if isinstance(expected, dict):
        if not isinstance(observed, dict):
            return observed
        out = {}
        for key, value in expected.items():
            if key in observed:
                out[key] = _narrow(value, observed[key])
        return out
    if isinstance(expected, list):
        if not isinstance(observed, list) or len(observed) != len(expected):
            return observed
        return [_narrow(e, o) for e, o in zip(expected, observed)]
    return observed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate the public regression fixtures."
    )
    parser.add_argument(
        "--source",
        choices=sorted(PROVENANCE_BY_SOURCE),
        required=True,
        help="which reference source produces the expected values",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="the NEW directory that receives the regenerated fixtures",
    )
    parser.add_argument(
        "--reference-root",
        default=None,
        help="the root of an extracted public release tree, for --source public_release",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="allow overwriting files in the output directory",
    )
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir).resolve()
    if output_dir == FIXTURE_DIR.resolve():
        raise SystemExit(
            "refusing to write into the committed fixture directory; "
            "choose a new directory"
        )

    report = regenerate(
        args.source, output_dir, args.reference_root, args.force
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
