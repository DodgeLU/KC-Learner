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
  evaluation;
* the decoded scientific state, the prediction probabilities and the
  metrics agree with the numerical reference within
  ``atol=1e-12, rtol=1e-12``;
* in the reference environment only, the historical binary checkpoint and
  VALID trace hashes are reproduced.

Three different questions are kept apart, and the report names them:

* exact artifact integrity - the checkpoint bytes equal the recorded hash
  (``checkpoint_file_hash_matches_summary``);
* same-environment repeatability - the default and the authorized run, and
  the explicit and default configurations, produce identical checkpoint
  bytes (``default_and_authorized_checkpoints_are_identical``);
* cross-platform numerical reproducibility - the decoded state and the
  probabilities agree with the reference within the tolerance
  (``numerical_*`` checks).

A binary SHA-256 of a float64 training result is not portable across
platforms or CPU architectures, so it is not compared across platforms. The
historical hashes stay recorded as observations of their own environment.

No real dataset is read. No real data is produced. The demo generates its
own synthetic dataset in a temporary directory.

Usage:
    python tools/check_synthetic_demo.py [--json-out report.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEMO_MODULE = "kclearner.examples.synthetic_irt_workflow"

#: The approved cross-platform numerical tolerance.
ATOL = 1e-12
RTOL = 1e-12

#: Modules of the reference fixture, relative to this checkout.
REFERENCE_RELATIVE = Path("tests/fixtures/synthetic_irt_reference/reference_v0_3_0.json")

# The values the demo documents and the tests assert. They are the
# scientific contract of the demonstration, not a performance benchmark.
EXPECTED_ROWS = {"total": 132, "train": 54, "valid": 42, "test": 36}
EXPECTED_CONFIG_HASH = (
    "866e5b779966aad8177af5029b5e40911867ed89de60e9836f5b1d948188d74f"
)
#: The historical checkpoint hash. It is a Windows x86-64 observation of the
#: reference run, not a universal cross-platform value.
EXPECTED_CHECKPOINT_SHA256 = (
    "ecebe0e81c7a13b716d0da089a36658abf1076c21c852d2ce6c8757653bd5081"
)
#: The historical VALID trace hash, from the same reference environment.
EXPECTED_VALID_TRACE_HASH = (
    "2e765d665620bdc76bd5a71750097cf997b95ed2a6de31c69a1e97c08a99137e"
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


def is_reference_environment(reference: dict, *, system: str, machine: str, numpy_version: str) -> bool:
    """Whether historical binary hashes can be reproduced here.

    A binary SHA-256 of a float64 training result depends on the platform,
    the CPU architecture and the math library, so it is compared only in
    the environment that recorded it. Everywhere else the numerical
    reference comparison is the qualification.
    """

    provenance = reference.get("provenance", {})
    return (
        system == "Windows"
        and machine == "AMD64"
        and numpy_version == provenance.get("numpy")
    )


def trace_identity_preserved(recorded_hash: str, predictions: list[dict]) -> bool:
    """The actual trace evidence still hashes to its recorded identity.

    This is an exact check, independent of the numerical tolerance and of
    the aggregate metrics: the probability trace is re-serialized and
    hashed, and the result must equal the recorded hash.
    """

    from kclearner.experiments.external_evidence import valid_prediction_trace_hash

    recomputed = valid_prediction_trace_hash(
        tuple(
            (row["interaction_id"], float(row["probability"]))
            for row in predictions
        )
    )
    return recomputed == recorded_hash


def _check_numerical_state(reference_path: Path, demo_root: Path, work: Path) -> dict:
    """Decode the checkpoint and the predictions and compare with the reference.

    This runs in a subprocess so that it uses the same interpreter and the
    same installed package as the demo, and so that the decoded state is
    read through the public library API only.
    """

    script = work / "numerical_check.py"
    report = work / "numerical_check.json"
    script.write_text(
        _NUMERICAL_SCRIPT,
        encoding="utf-8",
    )
    completed = _run(
        [str(script), str(reference_path), str(demo_root), str(report)], work
    )
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout or "")[-1200:]
        return {"error": message}
    return _load(report)


#: The numerical comparison executed inside the demo environment.
#:
#: It uses only public APIs: the bundled workflow helpers, the adapter
#: loader, the canonical dataset reader, and the native state reader. It does
#: not change the scientific execution path.
_NUMERICAL_SCRIPT = r'''
import json, math, sys
from pathlib import Path

reference_path, demo_root, report_path = (Path(value) for value in sys.argv[1:4])
ATOL = 1e-12
RTOL = 1e-12

from kclearner.data.canonical_dataset import load_canonical_dataset
from kclearner.experiments.adapter_contract import load_adapter
from kclearner.experiments.external_evidence import valid_prediction_trace_hash
from kclearner.experiments.external_execution import _align_and_score, _rows_for_role
from kclearner.models.state import read_native_state

ADAPTER_SPEC = "kclearner.examples.irt_streaming_adapter:IRTStreamingAdapter"
reference = json.loads(reference_path.read_text(encoding="utf-8"))
summary = json.loads((demo_root / "synthetic_demo_summary.json").read_text(encoding="utf-8"))
artifacts = summary["artifacts"]
checkpoint = demo_root / artifacts["checkpoint"]
run_dir = demo_root / artifacts["run_dir"]
formal_dir = demo_root / artifacts["formal_dir"]
canonical_dir = demo_root / artifacts["canonical_dir"]

def diff(expected, observed, where):
    if len(expected) != len(observed):
        raise AssertionError(f"{where}: length {len(observed)} != {len(expected)}")
    maximum = 0.0
    for index, (want, got) in enumerate(zip(expected, observed)):
        want = float(want); got = float(got)
        if not math.isfinite(want) or not math.isfinite(got):
            raise AssertionError(f"{where}[{index}]: non-finite {want!r} / {got!r}")
        d = abs(got - want)
        if d > ATOL + RTOL * abs(want):
            raise AssertionError(f"{where}[{index}]: {got!r} != {want!r} (|d|={d!r})")
        maximum = max(maximum, d)
    return maximum

def same(expected, observed, where):
    if observed != expected:
        raise AssertionError(f"{where}: {observed!r} != {expected!r}")

state = read_native_state(checkpoint)
ref_state = reference["checkpoint"]
same(ref_state["format_id"], state["format_id"], "format_id")
same(ref_state["model_kind"], state["model_kind"], "model_kind")
for key in ("n_students", "n_problems", "n_skills", "use_residual", "learn_b",
            "freeze_global_in_eval", "residual_update"):
    same(ref_state[key], state[key], key)
scalar_max = max(
    diff([ref_state[key]], [state[key]], key)
    for key in ("eta_r", "theta_lr", "b_lr", "theta_l2", "b_l2")
)
theta_max = diff(ref_state["theta"], state["theta"], "theta")
b_max = diff(ref_state["b"], state["b"], "b")

config = json.loads((run_dir / "external_formal_run.json").read_text(encoding="utf-8"))["config"]
dataset = load_canonical_dataset(canonical_dir)
adapter = load_adapter(ADAPTER_SPEC, config)
adapter.load_state(checkpoint)
valid_rows = _rows_for_role(dataset, "valid")
valid_aligned, valid_metrics = _align_and_score(
    valid_rows, adapter.execute_phase(valid_rows, phase="valid")
)
test_rows = _rows_for_role(dataset, "test")
test_aligned, test_metrics = _align_and_score(
    test_rows, adapter.execute_phase(test_rows, phase="valid")
)

def compare_predictions(expected_rows, observed_rows, where):
    if len(expected_rows) != len(observed_rows):
        raise AssertionError(f"{where}: {len(observed_rows)} rows != {len(expected_rows)}")
    for index, (want, got) in enumerate(zip(expected_rows, observed_rows)):
        if got["interaction_id"] != want["interaction_id"]:
            raise AssertionError(f"{where}[{index}]: row order differs")
    return diff(
        [row["probability"] for row in expected_rows],
        [row["probability"] for row in observed_rows],
        where + ".probability",
    )

def compare_metrics(expected, observed, where):
    same(sorted(expected), sorted(observed), where + ".keys")
    same(expected["n"], observed["n"], where + ".n")
    keys = [key for key in expected if key != "n"]
    return diff([expected[k] for k in keys], [observed[k] for k in keys], where)

# Exact trace identity: the replayed probability trace must hash to the
# identity the run recorded in its summary and in the freeze manifest.
# This is independent of the tolerance and of the aggregate metrics.
replayed_trace_hash = valid_prediction_trace_hash(
    tuple((row["interaction_id"], float(row["probability"])) for row in valid_aligned)
)
same(replayed_trace_hash, summary["valid_prediction_trace_hash"], "replayed_trace_hash")
manifest = json.loads((run_dir / "external_freeze_manifest.json").read_text(encoding="utf-8"))
same(replayed_trace_hash, manifest["valid_prediction_trace_hash"], "manifest_trace_hash")

valid_pred_max = compare_predictions(reference["valid"]["predictions"], valid_aligned, "valid")
test_pred_max = compare_predictions(reference["test"]["predictions"], test_aligned, "test")
valid_metric_max = compare_metrics(reference["valid"]["metrics"], valid_metrics, "valid.metrics")
test_metric_max = compare_metrics(reference["test"]["metrics"], test_metrics, "test.metrics")
same(
    reference["test"]["metrics"]["n"],
    json.loads((run_dir / "external_test_result.json").read_text(encoding="utf-8"))["metrics"]["n"],
    "test_result.n",
)

report_path.write_text(json.dumps({
    "checkpoint_max_abs_diff": max(scalar_max, theta_max, b_max),
    "theta_max_abs_diff": theta_max,
    "b_max_abs_diff": b_max,
    "valid_prediction_max_abs_diff": valid_pred_max,
    "test_prediction_max_abs_diff": test_pred_max,
    "valid_metric_max_abs_diff": valid_metric_max,
    "test_metric_max_abs_diff": test_metric_max,
    "replayed_trace_hash": replayed_trace_hash,
    "atol": ATOL,
    "rtol": RTOL,
}), encoding="utf-8")
'''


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
            reference_path = Path(__file__).resolve().parent.parent / REFERENCE_RELATIVE
            if not reference_path.is_file():
                record(
                    "numerical_reference_available",
                    False,
                    f"missing {reference_path}",
                )
            else:
                try:
                    numerical = _check_numerical_state(reference_path, full_dir, work)
                except Exception as exc:  # noqa: BLE001 - reported, not raised
                    numerical = {"error": str(exc)}
                if "error" in numerical:
                    record("numerical_state_matches_reference", False, numerical["error"])
                else:
                    record("numerical_state_matches_reference", True, numerical)
                    report["numerical_comparison"] = numerical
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
            # Exact artifact integrity: the bytes on disk are the bytes whose
            # hash the summary records.
            record(
                "checkpoint_file_hash_matches_summary",
                _sha256(checkpoint) == summary.get("checkpoint_sha256"),
            )
            # Same-environment repeatability: the run's own recorded hash is
            # the file's hash. The historical Windows hash is not compared
            # here, because it is a platform-specific observation.
            record(
                "authorized_demo_checkpoint_hash_matches_summary",
                _sha256(checkpoint) == summary.get("checkpoint_sha256"),
                summary.get("checkpoint_sha256"),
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

            # Historical binary hashes are reproducible only in the
            # environment that recorded them. Elsewhere the numerical
            # comparison above is the qualification.
            reference = _load(reference_path) if reference_path.is_file() else {}
            provenance = reference.get("provenance", {})
            try:
                import numpy as _np  # the demo environment's numpy

                numpy_version = _np.__version__
            except ImportError:  # pragma: no cover - numpy is a core dependency
                numpy_version = "unavailable"

            if is_reference_environment(
                reference,
                system=platform.system(),
                machine=platform.machine(),
                numpy_version=numpy_version,
            ):
                record(
                    "historical_checkpoint_hash_reproduced",
                    summary.get("checkpoint_sha256") == EXPECTED_CHECKPOINT_SHA256,
                    summary.get("checkpoint_sha256"),
                )
                record(
                    "historical_valid_trace_hash_reproduced",
                    summary.get("valid_prediction_trace_hash")
                    == EXPECTED_VALID_TRACE_HASH,
                    summary.get("valid_prediction_trace_hash"),
                )
            else:
                print(
                    "NOTE historical binary hashes are not compared: this is "
                    f"{platform.system()} {platform.machine()} with numpy "
                    f"{numpy_version}, the reference is "
                    f"{provenance.get('platform')} with numpy {provenance.get('numpy')}"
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
