"""WP6-A matched infrastructure overhead benchmark for streaming IRT.

Two arms execute the same scientific workload on the same prepared dataset:

* ``L`` (lightweight): the existing config resolution, parquet row loader,
  model factory, streaming IRT core and masked metrics. It saves an ordinary
  TRAIN-only checkpoint and the VALID metrics. It omits the dataset identity
  verification, the formal checkpoint binding, the freeze manifest and the
  extended provenance.
* ``F`` (audited): the genuine formal entry point
  (``kclearner.experiments.cli run --authorize-formal`` in a child process,
  ``kclearner.experiments.runner.run_authorized`` for the in-process
  qualification). It keeps every existing verification, checkpoint, freeze
  and provenance operation.

No model mathematics is copied or reimplemented here. The lightweight arm
calls the same ``kclearner`` functions the formal arm calls; it only omits
the audit steps around them.

Access boundary
---------------
``qualify`` and ``timed`` operate on real prepared data and are fail-closed:
they refuse to run without ``--authorize-train-valid-read`` and
``--authorize-test-byte-hash``. The second flag discloses that the formal
identity verification may read and SHA-256 the TEST parquet *bytes* when the
manifest byte hashes differ from the protocol. TEST rows are never parsed,
predicted or scored: this tool never imports ``kclearner.experiments.evaluate``
and never authorizes TEST.

``synthetic-selftest`` uses a fully synthetic canonical dataset in a
temporary directory and never touches real data.

Measurement
-----------
Wall time is measured by the parent around the child process, so both arms
share one process-launch-to-completion boundary. Peak memory is the Windows
process-lifetime ``PeakWorkingSetSize`` of the main Python process, read with
``ctypes`` and ``GetProcessMemoryInfo`` (no new dependency). Child processes
(git) are excluded from memory; wall time includes them.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

TOOL_PATH = Path(__file__).resolve()
REPO_ROOT = TOOL_PATH.parents[1]
MODEL = "irt"
CHILD_MARKER = "WP6A_CHILD_RESULT "
TIMED_ORDER = ("L1", "F1", "F2", "L2", "L3", "F3")

#: Existing WP5-E corrected-EdNet VALID reference.
WP5E_VALID_ANCHOR = {
    "auc": 0.7092310854884188,
    "nll": 0.5698934937499427,
    "brier": 0.19305961804958133,
    "n": 117184,
}
WP5E_VALID_TOLERANCE = 1e-12


# ---------------------------------------------------------------------------
# Windows process memory (ctypes, no new dependency)
# ---------------------------------------------------------------------------

class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def process_memory() -> dict[str, Any]:
    """Return this process's working-set and pagefile counters.

    ``PeakWorkingSetSize`` is the kernel-maintained lifetime high-water mark,
    not a sample. Scope: the main Python process only; child processes are not
    included.
    """

    if os.name != "nt":
        return {
            "supported": False,
            "note": "GetProcessMemoryInfo is Windows-only",
        }
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ProcessMemoryCounters),
        ctypes.c_uint32,
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
    ok = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    if not ok:
        raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
    peak = int(counters.PeakWorkingSetSize)
    return {
        "supported": True,
        "api": "GetProcessMemoryInfo(PROCESS_MEMORY_COUNTERS)",
        "process_scope": "main_python_process",
        "peak_working_set_bytes": peak,
        "peak_working_set_mib": peak / (1024.0 * 1024.0),
        "peak_pagefile_bytes": int(counters.PeakPagefileUsage),
        "working_set_bytes": int(counters.WorkingSetSize),
    }


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _total_ram_bytes() -> int | None:
    if os.name != "nt":
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullTotalPhys)


# ---------------------------------------------------------------------------
# Environment provenance
# ---------------------------------------------------------------------------

def _git_facts() -> dict[str, Any]:
    def _run(args: Sequence[str]) -> str | None:
        try:
            done = subprocess.run(
                list(args), cwd=str(REPO_ROOT), capture_output=True, text=True
            )
        except OSError:
            return None
        if done.returncode != 0:
            return None
        return done.stdout.strip()

    head = _run(["git", "rev-parse", "HEAD"])
    status = _run(["git", "status", "--porcelain"])
    return {
        "git_head": head,
        "git_dirty": None if status is None else bool(status),
    }


def environment_provenance() -> dict[str, Any]:
    import importlib.metadata as metadata

    from kclearner import __version__ as source_version
    import kclearner

    try:
        installed_version = metadata.version("kclearner")
    except metadata.PackageNotFoundError:
        installed_version = None
    torch_version = None
    cuda_available = None
    cuda_version = None
    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        cuda_version = getattr(torch.version, "cuda", None)
    except Exception:  # pragma: no cover - torch is installed here
        pass
    return {
        "source_version": source_version,
        "installed_distribution_version": installed_version,
        "module_origin": str(Path(kclearner.__file__).resolve()),
        **_git_facts(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": metadata.version("numpy") if _has("numpy") else None,
        "pandas": metadata.version("pandas") if _has("pandas") else None,
        "pyarrow": metadata.version("pyarrow") if _has("pyarrow") else None,
        "torch": torch_version,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER"),
        "logical_cpus": os.cpu_count(),
        "total_ram_bytes": _total_ram_bytes(),
        "note_version_mismatch": (
            "source version and installed distribution metadata may differ; "
            "this is recorded, not fixed (WP7 issue)"
        ),
    }


def _has(package: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(package) is not None


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _plain_metrics(metrics: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Convert numpy scalars to plain Python numbers for JSON."""

    if metrics is None:
        return None
    return {
        key: int(value) if key == "n" else float(value)
        for key, value in metrics.items()
    }


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _floats_digest(values: Sequence[float]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(repr(float(value)).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _row_digest(rows: Sequence[Any]) -> dict[str, Any]:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(
            repr(
                (
                    int(row.student_idx),
                    int(row.problem_idx),
                    int(row.group_id),
                    int(row.correct),
                    tuple(int(tag) for tag in row.tag_idxs),
                    str(row.interaction_id),
                    int(row.timestamp_ms),
                    int(row.group_last_timestamp_ms),
                    bool(row.is_problem_oov),
                )
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return {
        "count": len(rows),
        "sha256": digest.hexdigest(),
        "first_interaction_id": str(rows[0].interaction_id) if rows else None,
        "last_interaction_id": str(rows[-1].interaction_id) if rows else None,
    }


def _load_npz(path: Path) -> dict[str, Any]:
    import numpy as np

    with np.load(str(path), allow_pickle=False) as saved:
        return {key: np.array(saved[key], copy=True) for key in saved.files}


def _checkpoint_equal(left: Mapping[str, Any], right: Mapping[str, Any]) -> tuple[bool, list[str]]:
    import numpy as np

    if set(left) != set(right):
        return False, [f"key sets differ: {sorted(set(left) ^ set(right))}"]
    mismatched = [
        key for key in left if not np.array_equal(np.asarray(left[key]), np.asarray(right[key]))
    ]
    return not mismatched, [f"array {key} differs" for key in mismatched]


def _anchor_check(metrics: Mapping[str, Any]) -> dict[str, Any]:
    deltas = {
        key: abs(float(metrics[key]) - float(WP5E_VALID_ANCHOR[key]))
        for key in ("auc", "nll", "brier")
    }
    deltas["n"] = abs(int(metrics["n"]) - int(WP5E_VALID_ANCHOR["n"]))
    passed = all(
        float(delta) <= WP5E_VALID_TOLERANCE
        for key, delta in deltas.items()
        if key != "n"
    ) and deltas["n"] == 0
    return {
        "anchor": dict(WP5E_VALID_ANCHOR),
        "tolerance": WP5E_VALID_TOLERANCE,
        "abs_delta": deltas,
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# Observation recorder (qualification only, never in timed runs)
# ---------------------------------------------------------------------------

class ObservationRecorder:
    """Records the shared execution path with minimal wrappers.

    It wraps, and restores, three existing symbols: ``runner._streaming_rows``,
    ``IRTModel.run_streaming`` and ``runner.file_sha256``. It changes no
    computation and returns every original value unchanged.
    """

    def __init__(self) -> None:
        self.reset()
        self._installed = False

    def reset(self) -> None:
        self.row_summaries: dict[str, Any] = {}
        self.trace_calls: list[dict[str, Any]] = []
        self.eval_probabilities: tuple[float, ...] = ()
        self.eval_p_global: tuple[float, ...] = ()
        self.final_state: dict[str, Any] | None = None
        self.hashed_files: list[str] = []

    def install(self) -> None:
        import kclearner.experiments.runner as runner
        from kclearner.models.irt import IRTModel

        self._runner = runner
        self._IRT = IRTModel
        self._orig_rows = runner._streaming_rows
        self._orig_run = IRTModel.run_streaming
        self._orig_sha = runner.file_sha256
        recorder = self

        def rows_wrapper(path, vocab, config):
            rows = recorder._orig_rows(path, vocab, config)
            recorder.row_summaries[Path(path).stem] = _row_digest(rows)
            return rows

        def run_wrapper(model, rows, phase="train"):
            result = recorder._orig_run(model, rows, phase)
            probabilities = tuple(float(row.probability) for row in result.rows)
            recorder.trace_calls.append(
                {
                    "phase": phase,
                    "count": len(result.rows),
                    "probability_sha256": _floats_digest(probabilities),
                }
            )
            if phase == "eval":
                recorder.eval_probabilities = probabilities
                recorder.eval_p_global = tuple(
                    float(row.p_global) for row in result.rows
                )
                recorder.final_state = {
                    "theta": model.theta.copy(),
                    "b": model.b.copy(),
                }
            return result

        def sha_wrapper(path):
            recorder.hashed_files.append(Path(path).name)
            return recorder._orig_sha(path)

        runner._streaming_rows = rows_wrapper
        IRTModel.run_streaming = run_wrapper
        runner.file_sha256 = sha_wrapper
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        self._runner._streaming_rows = self._orig_rows
        self._IRT.run_streaming = self._orig_run
        self._runner.file_sha256 = self._orig_sha
        self._installed = False


# ---------------------------------------------------------------------------
# Arm implementations
# ---------------------------------------------------------------------------

def _resolved_config(protocol_path: Path):
    from kclearner.experiments.config import resolve_run, validate_protocol

    protocol = validate_protocol(_read_json(protocol_path), dataset="ednet_kt1")
    return protocol, resolve_run(protocol, MODEL)


def _light_vocab(dataset: Path, learners_name: str = "dev5000_users.txt"):
    from kclearner.experiments.runner import PublicationVocab

    payload = _read_json(dataset / "publication_vocab.json")
    learners = tuple(
        (dataset / learners_name).read_text(encoding="utf-8").splitlines()
    )
    return PublicationVocab(
        tuple(str(item) for item in payload["item_ids"]),
        tuple(int(kc) for kc in payload["kc_ids"]),
        learners,
    )


def run_lightweight(
    config,
    dataset_dir: Path,
    out_dir: Path,
    *,
    learners_name: str = "dev5000_users.txt",
) -> dict[str, Any]:
    """TRAIN, save the TRAIN-only state, score VALID, persist metrics.

    It reuses ``_streaming_rows``, ``create_model``, ``IRTModel.run_streaming``
    and ``masked_metrics``. It performs no dataset identity verification, no
    formal checkpoint binding, no freeze and no extended provenance.

    ``learners_name`` selects which ordered learner-id file in the prepared
    directory defines the dense learner index. The default preserves the
    WP6-A dev5000 behaviour exactly; WP6-C passes its benchmark-specific
    cohort file. The scientific operations are unchanged either way.
    """

    from kclearner.experiments.factory import create_model
    from kclearner.experiments.runner import _streaming_rows, masked_metrics

    dataset = Path(dataset_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    vocab = _light_vocab(dataset, learners_name)
    sizes = {
        "learner_count": len(vocab.learner_ids),
        "item_count": len(vocab.item_ids),
        "kc_count": len(vocab.kc_ids),
    }
    model = create_model(MODEL, config, sizes)
    train_rows = _streaming_rows(dataset / "train.parquet", vocab, config)
    valid_rows = _streaming_rows(dataset / "valid.parquet", vocab, config)
    model.run_streaming(train_rows, phase="train")
    checkpoint = out / "state_train_only.npz"
    model.save_state(checkpoint)
    traced = model.run_streaming(valid_rows, phase="eval")
    metrics = _plain_metrics(
        masked_metrics(
            [row.correct for row in traced.rows],
            [row.probability for row in traced.rows],
            [True] * len(traced.rows),
        )
    )
    document = {
        **(metrics or {}),
        "publication_protocol": False,
        "publication": False,
        "run_id": f"wp6a_lightweight_{MODEL}",
        "checkpoint": str(checkpoint),
    }
    _write_json(out / "metrics.json", document)
    _write_json(
        out / "config.json",
        {
            "config_hash": config.config_hash(),
            "config": config.to_dict(),
        },
    )
    return {
        "metrics": metrics,
        "checkpoint_path": str(checkpoint),
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
    }


def run_audited(
    config,
    dataset_dir: Path,
    runs_dir: Path,
    *,
    requested_device: str = "cpu",
) -> dict[str, Any]:
    """The genuine formal runner, in-process (qualification only).

    ``requested_device`` is forwarded unchanged to
    ``runner.run_authorized``. The formal CLI passes the protocol's
    ``device`` value (``auto`` for this protocol), so qualification passes
    the same value to keep the recorded provenance identical.
    """

    from kclearner.experiments.runner import run_authorized

    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=False)
    report = run_authorized(
        config,
        dataset_dir=dataset_dir,
        runs_dir=runs_dir,
        requested_device=requested_device,
    )
    run_dir = runs_dir / config.run_id
    metrics = _read_json(run_dir / "metrics.json")
    return {
        "metrics": {key: metrics[key] for key in ("nll", "brier", "auc", "n")},
        "checkpoint_path": str(run_dir / "state_train_only.npz"),
        "run_id": config.run_id,
        "run_dir": str(run_dir),
        "freeze_id": report.get("freeze_id"),
    }


def run_audited_cli(dataset_dir: Path, protocol_path: Path, runs_dir: Path) -> dict[str, Any]:
    """The actual CLI entry point, in-process (timed child)."""

    from kclearner.experiments import cli

    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=False)
    argv = [
        "run",
        "--dataset",
        "ednet_kt1",
        "--model",
        MODEL,
        "--authorize-formal",
        "--dataset-dir",
        str(dataset_dir),
        "--protocol",
        str(protocol_path),
        "--runs-dir",
        str(runs_dir),
    ]
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = cli.main(argv)
    text = buffer.getvalue()
    sys.stdout.write(text)
    if code != 0:
        raise RuntimeError(f"formal CLI returned exit code {code}")
    payload = json.loads(text.strip().splitlines()[-1])
    run_id = payload["run_id"]
    run_dir = runs_dir / run_id
    metrics = _read_json(run_dir / "metrics.json")
    return {
        "metrics": {key: metrics[key] for key in ("nll", "brier", "auc", "n")},
        "checkpoint_path": str(run_dir / "state_train_only.npz"),
        "run_id": run_id,
        "run_dir": str(run_dir),
        "freeze_id": _read_json(run_dir / "metadata.json").get("freeze_id"),
    }


# ---------------------------------------------------------------------------
# Qualification
# ---------------------------------------------------------------------------

def _arm_observation(recorder: ObservationRecorder, result: Mapping[str, Any]) -> dict[str, Any]:
    checkpoint = _load_npz(Path(result["checkpoint_path"]))
    return {
        "metrics": {key: result["metrics"][key] for key in ("nll", "brier", "auc", "n")},
        "checkpoint": checkpoint,
        "valid_probabilities": list(recorder.eval_probabilities),
        "valid_p_global": list(recorder.eval_p_global),
        "row_summaries": dict(recorder.row_summaries),
        "trace_calls": list(recorder.trace_calls),
        "hashed_files": list(recorder.hashed_files),
        "final_state": {
            key: value.tolist()
            for key, value in (recorder.final_state or {}).items()
        },
        "hyperparameters": {
            "theta_lr": float(checkpoint["theta_lr"]),
            "b_lr": float(checkpoint["b_lr"]),
            "theta_l2": float(checkpoint["theta_l2"]),
            "b_l2": float(checkpoint["b_l2"]),
            "learn_b": bool(checkpoint["learn_b"]),
            "freeze_global_in_eval": bool(checkpoint["freeze_global_in_eval"]),
            "use_residual": bool(checkpoint["use_residual"]),
            "eta_r": float(checkpoint["eta_r"]),
            "model_kind": str(checkpoint["model_kind"]),
        },
    }


def _compare_observations(
    light: Mapping[str, Any],
    formal: Mapping[str, Any],
    *,
    check_anchor: bool,
) -> dict[str, Any]:
    checkpoint_equal, checkpoint_notes = _checkpoint_equal(
        light["checkpoint"], formal["checkpoint"]
    )
    reference = formal["metrics"]
    checks: dict[str, Any] = {
        "row_populations_identical": {
            "passed": light["row_summaries"] == formal["row_summaries"],
            "light": light["row_summaries"],
            "formal": formal["row_summaries"],
        },
        "recipe_hyperparameters_identical": {
            "passed": light["hyperparameters"] == formal["hyperparameters"],
            "light": light["hyperparameters"],
            "formal": formal["hyperparameters"],
        },
        "train_only_checkpoint_exact_equal": {
            "passed": bool(checkpoint_equal),
            "notes": checkpoint_notes,
        },
        "valid_predictions_exact_equal": {
            "passed": list(light["valid_probabilities"])
            == list(formal["valid_probabilities"]),
            "n": len(formal["valid_probabilities"]),
            "light_sha256": _floats_digest(light["valid_probabilities"]),
            "formal_sha256": _floats_digest(formal["valid_probabilities"]),
        },
        "valid_p_global_exact_equal": {
            "passed": list(light["valid_p_global"]) == list(formal["valid_p_global"])
        },
        "final_learner_state_exact_equal": {
            "passed": light["final_state"] == formal["final_state"],
            "note": (
                "theta and b after the VALID pass; the shared update "
                "implementation is kclearner.models.streaming.LegacyEdNetStreamer. "
                "This does not independently establish every intermediate "
                "transition."
            ),
        },
        "valid_metrics_exact_equal": {
            "passed": all(
                light["metrics"][key] == reference[key]
                for key in ("nll", "brier", "auc", "n")
            ),
            "light": light["metrics"],
            "formal": reference,
        },
    }
    if check_anchor:
        checks["wp5e_valid_anchor"] = _anchor_check(reference)
    return {
        "passed": all(bool(check.get("passed")) for check in checks.values()),
        "checks": checks,
    }


def run_qualification(
    dataset_dir: Path,
    protocol_path: Path,
    work_root: Path,
    *,
    check_anchor: bool,
    synthetic: bool,
) -> dict[str, Any]:
    protocol, config = _resolved_config(protocol_path)
    work_root = Path(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    recorder = ObservationRecorder()
    observations: dict[str, Any] = {}
    try:
        recorder.install()
        try:
            light_result = run_lightweight(
                config, dataset_dir, work_root / "lightweight"
            )
            observations["lightweight"] = _arm_observation(recorder, light_result)
        finally:
            recorder.uninstall()
        recorder.reset()
        recorder.install()
        try:
            formal_result = run_audited(
                config,
                dataset_dir,
                work_root / "audited",
                requested_device=str(protocol.get("device", "cpu")),
            )
            observations["audited"] = _arm_observation(recorder, formal_result)
        finally:
            recorder.uninstall()
    finally:
        if recorder._installed:  # pragma: no cover - defensive
            recorder.uninstall()

    comparison = _compare_observations(
        observations["lightweight"],
        observations["audited"],
        check_anchor=check_anchor,
    )
    report = {
        "mode": "synthetic" if synthetic else "real",
        "dataset_dir": str(dataset_dir),
        "protocol_path": str(protocol_path),
        "protocol_id": protocol.get("protocol_id"),
        "config_hash": config.config_hash(),
        "problem_oov_semantics_id": config.problem_oov_semantics_id,
        "comparison": comparison,
        "access": {
            "lightweight_hashed_files": observations["lightweight"]["hashed_files"],
            "audited_hashed_files": observations["audited"]["hashed_files"],
            "note": (
                "hashed_files lists parquet paths passed to file_sha256. The "
                "audited arm may hash TEST parquet bytes during identity "
                "verification; it never parses TEST rows."
            ),
        },
        "logical_identity_handling": (
            "The formal identity verification consumes the recorded "
            "dataset_logical_identity metadata (cohort, item/KC vocabulary and "
            "per-split row counts) and compares it with the protocol. It does "
            "not independently recompute the complete logical hash. When the "
            "manifest file hashes differ from the protocol, it additionally "
            "reads each parquet file's bytes and verifies them against the "
            "hashes recorded in the manifest; that establishes byte-level "
            "agreement with the manifest, not a recomputed logical identity."
        ),
        "provenance": environment_provenance(),
    }
    _write_json(work_root / "qualification.json", report)
    return report


# ---------------------------------------------------------------------------
# Child execution (one arm, one fresh process)
# ---------------------------------------------------------------------------

def child_main(args: argparse.Namespace) -> int:
    if not args.synthetic and not args.authorized:
        print(
            "error: refusing real-data execution without --authorized "
            "(the parent passes it only after the two authorization flags)",
            file=sys.stderr,
        )
        return 2
    started = time.perf_counter()
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        print(f"error: output directory already exists: {out_dir}", file=sys.stderr)
        return 3
    out_dir.mkdir(parents=True)
    exit_code = 0
    payload: dict[str, Any] = {}
    try:
        if args.arm == "L":
            _protocol, config = _resolved_config(Path(args.protocol))
            payload = run_lightweight(
                config,
                Path(args.dataset_dir),
                out_dir / "run",
                learners_name=args.learners_file,
            )
        else:
            payload = run_audited_cli(
                Path(args.dataset_dir), Path(args.protocol), out_dir / "runs"
            )
    except Exception as exc:  # noqa: BLE001 - reported, never retried
        traceback.print_exc()
        exit_code = 1
        payload = {"error": f"{type(exc).__name__}: {exc}"}
    elapsed = time.perf_counter() - started
    result = {
        "arm": args.arm,
        "exit_code": exit_code,
        "elapsed_seconds_child": elapsed,
        "out_dir": str(out_dir),
        **payload,
        **process_memory(),
    }
    _write_json(out_dir / "child_result.json", result)
    print(CHILD_MARKER + json.dumps(result, sort_keys=True))
    return exit_code


# ---------------------------------------------------------------------------
# Timed runs
# ---------------------------------------------------------------------------

def _child_command(
    arm: str,
    dataset_dir: Path,
    protocol_path: Path,
    out_dir: Path,
    *,
    synthetic: bool,
    authorized: bool,
    learners_name: str = "dev5000_users.txt",
) -> list[str]:
    command = [
        sys.executable,
        str(TOOL_PATH),
        "_child",
        "--arm",
        arm,
        "--learners-file",
        learners_name,
        "--dataset-dir",
        str(dataset_dir),
        "--protocol",
        str(protocol_path),
        "--out-dir",
        str(out_dir),
    ]
    if synthetic:
        command.append("--synthetic")
    if authorized:
        command.append("--authorized")
    return command


def _run_child(command: Sequence[str], out_dir: Path) -> dict[str, Any]:
    # The child refuses an existing output directory, so only its parent is
    # created here.
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    done = subprocess.run(
        list(command),
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    wall = time.perf_counter() - started
    (out_dir / "stdout.txt").write_text(done.stdout, encoding="utf-8")
    (out_dir / "stderr.txt").write_text(done.stderr, encoding="utf-8")
    marker = [
        line[len(CHILD_MARKER):]
        for line in done.stdout.splitlines()
        if line.startswith(CHILD_MARKER)
    ]
    child = json.loads(marker[-1]) if marker else None
    return {
        "wall_seconds": wall,
        "native_exit_code": done.returncode,
        "child": child,
        "stdout_path": str(out_dir / "stdout.txt"),
        "stderr_path": str(out_dir / "stderr.txt"),
    }


def run_timed(
    dataset_dir: Path,
    protocol_path: Path,
    out_root: Path,
    *,
    synthetic: bool,
    authorized: bool,
    learners_name: str = "dev5000_users.txt",
) -> dict[str, Any]:
    out_root = Path(out_root)
    if out_root.exists():
        raise FileExistsError(f"benchmark output root already exists: {out_root}")
    out_root.mkdir(parents=True)
    executions: list[dict[str, Any]] = []
    for slot in TIMED_ORDER:
        arm = slot[0]
        out_dir = out_root / "timed" / slot
        command = _child_command(
            arm,
            dataset_dir,
            protocol_path,
            out_dir,
            synthetic=synthetic,
            authorized=authorized,
            learners_name=learners_name,
        )
        record = {
            "slot": slot,
            "arm": arm,
            "command": command,
            **_run_child(command, out_dir),
        }
        executions.append(record)
        if record["native_exit_code"] != 0 or record["child"] is None:
            _write_json(
                out_root / "timed_failure.json",
                {
                    "failed_slot": slot,
                    "executions": executions,
                    "note": "stopped; no retry and no retrain",
                },
            )
            return {
                "status": "FAILED",
                "failed_slot": slot,
                "executions": executions,
            }
    aggregate = _aggregate(executions, out_root, synthetic=synthetic)
    _write_json(out_root / "aggregate.json", aggregate)
    return aggregate


def _aggregate(
    executions: Sequence[Mapping[str, Any]],
    out_root: Path,
    *,
    synthetic: bool,
) -> dict[str, Any]:
    rows: dict[str, list[dict[str, Any]]] = {"L": [], "F": []}
    for execution in executions:
        child = execution["child"]
        rows[execution["arm"]].append(
            {
                "slot": execution["slot"],
                "wall_seconds": execution["wall_seconds"],
                "peak_working_set_bytes": child.get("peak_working_set_bytes"),
                "peak_working_set_mib": child.get("peak_working_set_mib"),
                "train_rows": child.get("train_rows"),
                "valid_rows": child.get("valid_rows"),
                "metrics": child.get("metrics"),
                "checkpoint_path": child.get("checkpoint_path"),
                "run_id": child.get("run_id"),
                "freeze_id": child.get("freeze_id"),
            }
        )

    def _summary(arm: str) -> dict[str, Any]:
        walls = [row["wall_seconds"] for row in rows[arm]]
        peaks = [row["peak_working_set_bytes"] for row in rows[arm] if row["peak_working_set_bytes"]]
        return {
            "wall_seconds_observations": walls,
            "wall_seconds_median": statistics.median(walls),
            "wall_seconds_min": min(walls),
            "wall_seconds_max": max(walls),
            "peak_working_set_bytes_observations": peaks,
            "peak_working_set_mib_observations": [
                row["peak_working_set_mib"] for row in rows[arm] if row["peak_working_set_mib"]
            ],
            "peak_working_set_mib_median": statistics.median(
                [value / (1024.0 * 1024.0) for value in peaks]
            )
            if peaks
            else None,
            "peak_working_set_mib_min": min(peaks) / (1024.0 * 1024.0) if peaks else None,
            "peak_working_set_mib_max": max(peaks) / (1024.0 * 1024.0) if peaks else None,
        }

    light = _summary("L")
    formal = _summary("F")
    relative_wall = (
        (formal["wall_seconds_median"] - light["wall_seconds_median"])
        / light["wall_seconds_median"]
    )
    relative_memory = (
        (formal["peak_working_set_mib_median"] - light["peak_working_set_mib_median"])
        / light["peak_working_set_mib_median"]
        if light["peak_working_set_mib_median"]
        else None
    )

    checkpoints = {
        row["slot"]: hashlib.sha256(Path(row["checkpoint_path"]).read_bytes()).hexdigest()
        for row in rows["L"] + rows["F"]
        if row["checkpoint_path"]
    }
    metrics = {
        row["slot"]: row["metrics"] for row in rows["L"] + rows["F"] if row["metrics"]
    }
    metrics_equal = len({json.dumps(value, sort_keys=True) for value in metrics.values()}) == 1
    checkpoints_equal = len(set(checkpoints.values())) == 1
    reference = metrics.get("F1") or metrics.get("L1")
    anchor = _anchor_check(reference) if (reference and not synthetic) else None

    return {
        "status": "COMPLETED",
        "mode": "synthetic" if synthetic else "real",
        "order": list(TIMED_ORDER),
        "lightweight": light,
        "audited": formal,
        "relative_overhead": {
            "wall_time": relative_wall,
            "peak_working_set": relative_memory,
            "definition": "(audited median - lightweight median) / lightweight median",
        },
        "throughput": {
            "denominator": "executed TRAIN + VALID rows (after the metric-mask filter)",
            "rows_per_second": {
                arm: (
                    (statistics.median([r["train_rows"] + r["valid_rows"] for r in rows[arm]]))
                    / _summary(arm)["wall_seconds_median"]
                )
                for arm in ("L", "F")
                if all(r["train_rows"] is not None for r in rows[arm])
            },
        },
        "post_measurement_equivalence": {
            "checkpoint_sha256_by_slot": checkpoints,
            "checkpoints_identical": checkpoints_equal,
            "scientific_metrics_by_slot": metrics,
            "scientific_metrics_identical": metrics_equal,
            "wp5e_valid_anchor": anchor,
        },
        "measurement_boundaries": {
            "wall_time": (
                "parent time.perf_counter() around subprocess.run: interpreter "
                "startup, imports, execution and exit, identical for both arms"
            ),
            "memory": (
                "GetProcessMemoryInfo PeakWorkingSetSize of the main Python "
                "process, lifetime high-water mark; child processes excluded"
            ),
            "excluded_from_overhead_claim": [
                "deterministic prediction-trace hashing",
                "formal VALID replay",
                "TEST authorization and scoring",
            ],
            "gpu_memory": "not measured (no CUDA device)",
        },
        "executions": list(executions),
    }


# ---------------------------------------------------------------------------
# Authorization
# ---------------------------------------------------------------------------

def _require_real_authorization(args: argparse.Namespace) -> None:
    if args.synthetic:
        return
    missing = []
    if not args.authorize_train_valid_read:
        missing.append("--authorize-train-valid-read")
    if not args.authorize_test_byte_hash:
        missing.append("--authorize-test-byte-hash")
    if missing:
        print(
            "error: real-data execution is fail-closed; missing "
            + ", ".join(missing)
            + "\nThe audited arm may read TRAIN/VALID rows and may SHA-256 the "
            "TEST parquet bytes during identity verification. It never parses "
            "TEST rows or labels.",
            file=sys.stderr,
        )
        raise SystemExit(2)


# ---------------------------------------------------------------------------
# Synthetic validation
# ---------------------------------------------------------------------------

def _synthetic_fixture(root: Path, *, mode: str) -> tuple[Path, Path]:
    """Build a synthetic prepared-style EdNet directory and protocol.

    ``mode="byte"`` records matching parquet byte hashes in the protocol, so
    identity verification returns after the manifest checks. ``mode="logical"``
    records deliberately different protocol hashes, so the existing fallback
    consumes the logical identity metadata and hashes every parquet byte.
    """

    import pyarrow as pa
    import pyarrow.parquet as pq

    from kclearner.data.ednet_corrected import cohort_id_hash
    from kclearner.examples.synthetic_dataset import generate_synthetic_canonical_dataset
    from kclearner.data.canonical_dataset import load_canonical_dataset

    root = Path(root)
    canonical_dir = root / "canonical"
    generate_synthetic_canonical_dataset(canonical_dir)
    dataset = load_canonical_dataset(canonical_dir)
    prepared = root / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    (prepared / "dev5000_users.txt").write_text(
        "\n".join(dataset.learner_ids) + "\n", encoding="utf-8"
    )
    _write_json(
        prepared / "publication_vocab.json",
        {
            "item_ids": list(dataset.item_ids),
            "kc_ids": [int(value) for value in dataset.kc_ids],
        },
    )

    role_of = {split_id: role for split_id, role in dataset.split_roles}
    bundle_ids: dict[str, int] = {}
    hashes: dict[str, str] = {}
    counts: dict[str, int] = {}
    for role in ("train", "valid", "test"):
        split_id = next(s for s, r in role_of.items() if r == role)
        chosen = [row for row in dataset.interactions if row.split == split_id]
        counts[role] = len(chosen)
        columns: dict[str, list[Any]] = {
            "interaction_id": [],
            "learner_id": [],
            "item_id": [],
            "correct": [],
            "kc_ids": [],
            "order": [],
            "timestamp": [],
            "bundle_id": [],
            "split": [],
            "metric_mask": [],
            "source_row": [],
            "solving_id": [],
        }
        for index, row in enumerate(chosen):
            bundle_ids.setdefault(row.bundle_id, len(bundle_ids))
            columns["interaction_id"].append(row.interaction_id)
            columns["learner_id"].append(row.learner_id)
            columns["item_id"].append(row.item_id)
            columns["correct"].append(int(row.correct))
            columns["kc_ids"].append(list(row.kc_ids))
            columns["order"].append(int(row.order))
            columns["timestamp"].append(int(row.timestamp or 0))
            columns["bundle_id"].append(row.bundle_id)
            columns["split"].append(row.split)
            columns["metric_mask"].append(bool(row.metric_mask))
            columns["source_row"].append(index)
            columns["solving_id"].append(bundle_ids[row.bundle_id])
        schema = pa.schema(
            [
                ("interaction_id", pa.string()),
                ("learner_id", pa.string()),
                ("item_id", pa.string()),
                ("correct", pa.int64()),
                ("kc_ids", pa.list_(pa.int64())),
                ("order", pa.int64()),
                ("timestamp", pa.int64()),
                ("bundle_id", pa.string()),
                ("split", pa.string()),
                ("metric_mask", pa.bool_()),
                ("source_row", pa.int64()),
                ("solving_id", pa.int64()),
            ]
        )
        path = prepared / f"{role}.parquet"
        pq.write_table(pa.table(columns, schema=schema), str(path))
        hashes[role] = hashlib.sha256(path.read_bytes()).hexdigest()

    learners = dataset.learner_ids
    cohort_hash = cohort_id_hash(learners)
    item_hash = cohort_id_hash(dataset.item_ids)
    kc_hash = cohort_id_hash(tuple(str(value) for value in dataset.kc_ids))
    eligible = counts["train"] + counts["valid"] + counts["test"]
    splits = [
        {"split_id": role, "row_count": counts[role], "logical_hash": "0" * 64}
        for role in ("train", "valid", "test")
    ]
    logical_identity = {
        "dataset_id": "ednet_kt1_corrected_v1",
        "protocol_id": "ednet_corrected_publication_v1",
        "preprocessing_version": "ednet_kt1_corrected_v1",
        "identity_version": "dataset_logical_identity_v1",
        "serialization_version": "canonical_interaction_hash_v1",
        "cohort_hash": cohort_hash,
        "item_vocabulary_hash": item_hash,
        "kc_vocabulary_hash": kc_hash,
        "splits": splits,
    }
    logical_hash = hashlib.sha256(
        json.dumps(logical_identity, sort_keys=True).encode("utf-8")
    ).hexdigest()
    _write_json(
        prepared / "manifest.json",
        {
            "preprocessing_version": "ednet_kt1_corrected_v1",
            "schema_version": "kclearner_interaction_v1",
            "cohort_id": "ednet_kt1_dev5000",
            "split_id": "ednet_split_v1_solving_id_70_10_20",
            "ordered_learner_ids_sha256": cohort_hash,
            "row_counts": {**counts, "eligible": eligible},
            "files_sha256": hashes,
            "dataset_logical_identity": logical_identity,
            "dataset_logical_hash": logical_hash,
        },
    )
    _write_json(
        prepared / "logical_identity.json",
        {
            "dataset_logical_hash": logical_hash,
            "dataset_logical_identity": logical_identity,
        },
    )

    protocol = _read_json(
        REPO_ROOT / "configs" / "ednet_corrected" / "protocol.json"
    )
    protocol["dataset"]["cohort_sha256"] = cohort_hash
    protocol["dataset"]["row_counts"] = {**counts, "eligible": eligible}
    protocol["dataset"]["files_sha256"] = (
        hashes
        if mode == "byte"
        else {role: "0" * 64 for role in ("train", "valid", "test")}
    )
    protocol["vocabulary"].update(
        {
            "item_count": len(dataset.item_ids),
            "kc_count": len(dataset.kc_ids),
            "learner_count": len(learners),
            "item_ids_sha256": item_hash,
            "kc_ids_sha256": kc_hash,
            "learner_ids_sha256": cohort_hash,
        }
    )
    protocol_path = root / f"protocol_{mode}.json"
    _write_json(protocol_path, protocol)
    return prepared, protocol_path


def _deep_copy(value: Any) -> Any:
    """Copy nested containers; numpy arrays are copied explicitly."""

    import numpy as np

    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _deep_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_deep_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_deep_copy(item) for item in value)
    return value


def _mutate_observations(report: Mapping[str, Any]) -> dict[str, Any]:
    """Re-run the comparison on deliberately corrupted copies."""

    dataset_dir = Path(report["dataset_dir"])
    protocol_path = Path(report["protocol_path"])
    _protocol, config = _resolved_config(protocol_path)
    root = Path(report["_work_root"])
    recorder = ObservationRecorder()
    recorder.install()
    try:
        light_result = run_lightweight(config, dataset_dir, root / "mutate_light")
        light = _arm_observation(recorder, light_result)
    finally:
        recorder.uninstall()
    recorder.reset()
    recorder.install()
    try:
        formal_result = run_audited(
            config,
            dataset_dir,
            root / "mutate_formal",
            requested_device=str(_protocol.get("device", "cpu")),
        )
        formal = _arm_observation(recorder, formal_result)
    finally:
        recorder.uninstall()

    base = _compare_observations(light, formal, check_anchor=False)
    results: dict[str, Any] = {"unmodified_passes": bool(base["passed"])}
    mutations = {
        "prediction": ("valid_probabilities", 0, 1e-6),
        "metric": ("metrics", "nll", 1e-6),
        "final_theta": ("final_state", "theta", 0),
    }
    for label, (field, key, delta) in mutations.items():
        corrupted = _deep_copy(formal)
        if field == "valid_probabilities":
            corrupted[field][key] = corrupted[field][key] + delta
        elif field == "metrics":
            corrupted[field][key] = corrupted[field][key] + delta
        else:
            corrupted[field][key][0] = corrupted[field][key][0] + 1e-9
        comparison = _compare_observations(light, corrupted, check_anchor=False)
        results[label] = {
            "detected": not comparison["passed"],
            "failed_checks": [
                name
                for name, check in comparison["checks"].items()
                if not check.get("passed")
            ],
        }
    return results


def synthetic_selftest(work_root: Path) -> int:
    work_root = Path(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "synthetic": True,
        "work_root": str(work_root),
        "checks": {},
    }
    failures: list[str] = []

    prepared, protocol_path = _synthetic_fixture(work_root / "byte", mode="byte")
    qualification = run_qualification(
        prepared,
        protocol_path,
        work_root / "byte" / "qualification",
        check_anchor=False,
        synthetic=True,
    )
    report["checks"]["matched_synthetic_workload"] = {
        "passed": bool(qualification["comparison"]["passed"]),
        "checks": qualification["comparison"]["checks"],
    }
    if not qualification["comparison"]["passed"]:
        failures.append("matched synthetic workload was not equivalent")

    logical_prepared, logical_protocol = _synthetic_fixture(
        work_root / "logical", mode="logical"
    )
    logical = run_qualification(
        logical_prepared,
        logical_protocol,
        work_root / "logical" / "qualification",
        check_anchor=False,
        synthetic=True,
    )
    hashed = logical["access"]["audited_hashed_files"]
    report["checks"]["test_byte_hash_boundary"] = {
        "passed": sorted(hashed) == ["test.parquet", "train.parquet", "valid.parquet"],
        "audited_hashed_files": hashed,
        "note": "byte-level hashing only; no TEST row parsing",
    }
    if sorted(hashed) != ["test.parquet", "train.parquet", "valid.parquet"]:
        failures.append(f"unexpected audited byte-hash set: {hashed}")

    logical["_work_root"] = str(work_root / "mutation")
    mutation = _mutate_observations(logical)
    report["checks"]["mismatch_detection"] = mutation
    if not mutation["unmodified_passes"] or not all(
        mutation[key]["detected"] for key in ("prediction", "metric", "final_theta")
    ):
        failures.append("deliberate mismatch was not detected")

    child_out = work_root / "process" / "L1"
    command = _child_command(
        "L",
        prepared,
        protocol_path,
        child_out,
        synthetic=True,
        authorized=False,
    )
    observed = _run_child(command, child_out)
    peak = (observed["child"] or {}).get("peak_working_set_bytes")
    report["checks"]["fresh_process_measurement"] = {
        "passed": bool(
            observed["native_exit_code"] == 0
            and observed["wall_seconds"] > 0
            and peak
        ),
        "wall_seconds": observed["wall_seconds"],
        "peak_working_set_bytes": peak,
        "peak_working_set_mib": (observed["child"] or {}).get("peak_working_set_mib"),
        "process_scope": (observed["child"] or {}).get("process_scope"),
    }
    if not report["checks"]["fresh_process_measurement"]["passed"]:
        failures.append("fresh-process measurement failed")

    duplicate = _run_child(command, child_out)
    report["checks"]["unique_output_directory"] = {
        "passed": duplicate["native_exit_code"] != 0,
        "second_exit_code": duplicate["native_exit_code"],
    }
    if duplicate["native_exit_code"] == 0:
        failures.append("an existing output directory was accepted")

    boundary = {}
    for name, argv in {
        "no_flags": [],
        "only_train_valid": ["--authorize-train-valid-read"],
    }.items():
        try:
            _require_real_authorization(
                argparse.Namespace(
                    synthetic=False,
                    authorize_train_valid_read="--authorize-train-valid-read" in argv,
                    authorize_test_byte_hash=False,
                )
            )
            boundary[name] = "ACCEPTED (unexpected)"
        except SystemExit as exc:
            boundary[name] = int(exc.code)
    report["checks"]["access_boundary_fail_closed"] = {
        "passed": all(code == 2 for code in boundary.values()),
        "observed": boundary,
    }
    if not all(code == 2 for code in boundary.values()):
        failures.append("the real-data access boundary did not fail closed")

    report["passed"] = not failures
    report["failures"] = failures
    _write_json(work_root / "synthetic_selftest.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if not failures else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_common(parser: argparse.ArgumentParser, *, child: bool = False) -> None:
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    if child:
        parser.add_argument("--out-dir", type=Path, required=True)
        parser.add_argument("--arm", choices=("L", "F"), required=True)
        parser.add_argument("--learners-file", default="dev5000_users.txt")
        parser.add_argument("--synthetic", action="store_true")
        parser.add_argument("--authorized", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python tools/wp6a_matched_overhead.py",
        description="Matched lightweight versus audited streaming IRT overhead.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("qualify", "one untimed equivalence pair (L then F)"),
        ("timed", "six timed runs in the fixed order L1,F1,F2,L2,L3,F3"),
    ):
        command = sub.add_parser(name, help=help_text)
        _add_common(command)
        command.add_argument("--out-root", type=Path, required=True)
        command.add_argument("--label", default=None)
        command.add_argument("--synthetic", action="store_true")
        command.add_argument("--anchor", choices=("wp5e_valid", "none"), default=None)
        command.add_argument("--authorize-train-valid-read", action="store_true")
        command.add_argument("--authorize-test-byte-hash", action="store_true")

    child = sub.add_parser("_child", help=argparse.SUPPRESS)
    _add_common(child, child=True)

    selftest = sub.add_parser("synthetic-selftest")
    selftest.add_argument("--work-root", type=Path, required=True)

    environment = sub.add_parser(
        "environment", help="capture environment provenance to environment.json"
    )
    environment.add_argument("--out-root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "_child":
        return child_main(args)
    if args.command == "synthetic-selftest":
        return synthetic_selftest(args.work_root)
    if args.command == "environment":
        out_root = Path(args.out_root)
        target = out_root / "environment.json"
        if target.exists():
            print(f"error: environment.json already exists: {target}", file=sys.stderr)
            return 2
        out_root.mkdir(parents=True, exist_ok=True)
        provenance = environment_provenance()
        _write_json(target, provenance)
        print(json.dumps(provenance, indent=2, sort_keys=True))
        return 0

    _require_real_authorization(args)
    dataset_dir = Path(args.dataset_dir)
    protocol_path = Path(args.protocol)
    if not dataset_dir.is_dir():
        print(f"error: dataset directory not found: {dataset_dir}", file=sys.stderr)
        return 2
    if not protocol_path.is_file():
        print(f"error: protocol not found: {protocol_path}", file=sys.stderr)
        return 2
    anchor = args.anchor or ("none" if args.synthetic else "wp5e_valid")
    if args.command == "qualify":
        report = run_qualification(
            dataset_dir,
            protocol_path,
            Path(args.out_root),
            check_anchor=anchor == "wp5e_valid",
            synthetic=bool(args.synthetic),
        )
        print(json.dumps(report["comparison"], indent=2, sort_keys=True))
        return 0 if report["comparison"]["passed"] else 1
    aggregate = run_timed(
        dataset_dir,
        protocol_path,
        Path(args.out_root),
        synthetic=bool(args.synthetic),
        authorized=True,
    )
    print(json.dumps(aggregate, indent=2, sort_keys=True))
    return 0 if aggregate.get("status") == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
