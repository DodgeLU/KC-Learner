"""Local check of the synthetic IRT demo, as CI runs it.

This script is the CI-facing counterpart of the WP2.6C1/2 demo tests. It
runs the installed-package synthetic demo from a working directory that
is NOT the source tree, and verifies:

* the default path (no ``--enable-test``) succeeds and never touches the
  synthetic TEST role file;
* the authorized path (``--enable-test``) succeeds and produces TEST
  metrics;
* the summary agrees with the underlying formal artifacts;
* the TRAIN-only checkpoint is byte-identical before and after the TEST
  evaluation.

No real dataset is read. No real data is produced. The demo generates its
own synthetic dataset in a temporary directory.

Usage:
    python tools/check_synthetic_demo.py [--json-out report.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEMO_MODULE = "kclearner.examples.synthetic_irt_workflow"

# The values the demo documents and the tests assert. They are the
# scientific contract of the demonstration, not a performance benchmark.
EXPECTED_ROWS = {"total": 132, "train": 54, "valid": 42, "test": 36}
EXPECTED_CONFIG_HASH = (
    "866e5b779966aad8177af5029b5e40911867ed89de60e9836f5b1d948188d74f"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "ecebe0e81c7a13b716d0da089a36658abf1076c21c852d2ce6c8757653bd5081"
)
EXPECTED_VALID_METRICS = {
    "nll": 0.6908417437684878,
    "brier": 0.2488500313397218,
    "auc": 0.5401234567901234,
    "n": 36,
}
EXPECTED_TEST_METRICS = {
    "nll": 0.6992838023790033,
    "brier": 0.25306005277802646,
    "auc": 0.4090909090909091,
    "n": 30,
}


def _run(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    # The demo must work from an installed package, not from the source
    # tree. Removing PYTHONPATH proves that.
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    failures: list[str] = []
    report: dict[str, object] = {"checks": []}

    def record(name: str, ok: bool, detail: object = None) -> None:
        report["checks"].append({"check": name, "ok": ok, "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + ("" if detail is None else f"  {detail}"))
        if not ok:
            failures.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Run from an empty directory that is not the source tree.
        work = root / "work"
        work.mkdir()

        # ---------------------------------------------------------- default
        default_dir = work / "default_demo"
        result = _run(
            ["-m", DEMO_MODULE, "--output-dir", str(default_dir)], work
        )
        record(
            "default_demo_succeeds",
            result.returncode == 0,
            result.stderr[-600:] if result.returncode else None,
        )
        if result.returncode == 0:
            summary = _load(default_dir / "synthetic_demo_summary.json")
            record("default_demo_writes_summary", True)
            record(
                "default_demo_does_not_execute_test",
                summary.get("test_execution_status") == "not_authorized",
                summary.get("test_execution_status"),
            )
            record(
                "default_demo_reports_test_rows_from_sealed_identity",
                summary.get("rows", {}).get("test") == EXPECTED_ROWS["test"],
                summary.get("rows"),
            )
            record(
                "default_demo_writes_no_test_result",
                not list(default_dir.rglob("external_test_result.json")),
            )
            record(
                "default_demo_terminal_says_test_not_executed",
                "not executed" in result.stdout.lower(),
            )

        # ------------------------------------------------------- authorized
        full_dir = work / "full_demo"
        result = _run(
            ["-m", DEMO_MODULE, "--output-dir", str(full_dir), "--enable-test"],
            work,
        )
        record(
            "authorized_demo_succeeds",
            result.returncode == 0,
            result.stderr[-600:] if result.returncode else None,
        )
        if result.returncode == 0:
            summary = _load(full_dir / "synthetic_demo_summary.json")
            record(
                "authorized_demo_executes_test",
                summary.get("test_execution_status") == "executed",
                summary.get("test_execution_status"),
            )
            record(
                "authorized_demo_rows_match",
                summary.get("rows") == EXPECTED_ROWS,
                summary.get("rows"),
            )
            record(
                "authorized_demo_config_hash_matches",
                summary.get("config_hash") == EXPECTED_CONFIG_HASH,
                summary.get("config_hash"),
            )
            record(
                "authorized_demo_checkpoint_hash_matches",
                summary.get("checkpoint_sha256") == EXPECTED_CHECKPOINT_SHA256,
                summary.get("checkpoint_sha256"),
            )
            record(
                "authorized_demo_valid_metrics_match",
                summary.get("valid_metrics") == EXPECTED_VALID_METRICS,
                summary.get("valid_metrics"),
            )
            record(
                "authorized_demo_test_metrics_match",
                summary.get("test_metrics") == EXPECTED_TEST_METRICS,
                summary.get("test_metrics"),
            )
            record(
                "authorized_demo_uses_explicit_hyperparameters",
                set(summary.get("effective_hyperparameters", {}))
                == {
                    "theta_lr",
                    "b_lr",
                    "learn_b",
                    "theta_l2",
                    "b_l2",
                    "freeze_global_in_eval",
                },
                summary.get("effective_hyperparameters"),
            )
            record(
                "authorized_demo_is_marked_synthetic",
                summary.get("synthetic") is True
                and summary.get("demonstration_only") is True
                and summary.get("publication") is False,
            )

            # The summary must agree with the formal artifacts.
            run_dir = next((full_dir / "runs").iterdir())
            formal = _load(run_dir / "external_formal_run.json")
            test_result = _load(run_dir / "external_test_result.json")
            record(
                "summary_agrees_with_formal_config_hash",
                summary.get("config_hash") == formal.get("config_hash"),
            )
            record(
                "summary_agrees_with_formal_checkpoint_hash",
                summary.get("checkpoint_sha256") == formal.get("checkpoint_sha256"),
            )
            record(
                "summary_agrees_with_test_result_metrics",
                summary.get("test_metrics") == test_result.get("metrics"),
                test_result.get("metrics"),
            )
            valid_evidence = json.loads(formal["valid_metric_evidence"])
            record(
                "summary_agrees_with_valid_evidence",
                summary.get("valid_metrics")
                == {k: valid_evidence[k] for k in ("nll", "brier", "auc", "n")},
            )
            checkpoint = run_dir / "checkpoint_train_only.json"
            record(
                "checkpoint_file_hash_matches_summary",
                _sha256(checkpoint) == summary.get("checkpoint_sha256"),
            )
            record(
                "checkpoint_is_unchanged_by_the_test",
                summary.get("checkpoint_bytes_unchanged_after_test") is True,
            )

            # The default run and the authorized run must share the same
            # TRAIN-only checkpoint, because the TEST evaluation must not
            # influence the fitted model.
            default_run_dir = next((default_dir / "runs").iterdir())
            default_checkpoint = next(default_run_dir.glob("checkpoint_train_only.json"))
            record(
                "default_and_authorized_checkpoints_are_identical",
                _sha256(default_checkpoint) == _sha256(checkpoint),
            )

            # The demo must not write outside its output directory.
            record(
                "demo_writes_only_inside_its_output_directory",
                not (work / "runs").exists() and not (work / "canonical").exists(),
            )

    report["ok"] = not failures
    report["failures"] = failures
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print("SYNTHETIC_DEMO_CHECK: " + ("PASS" if not failures else "FAIL " + str(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
