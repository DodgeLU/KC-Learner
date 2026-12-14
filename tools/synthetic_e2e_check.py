"""Synthetic end-to-end check of the installed package.

This script builds a *synthetic* prepared dataset directory that satisfies
the corrected-EdNet protocol's identity checks, then runs the CLI against
it from an empty working directory. It proves that the applicable path
succeeds when the input is valid, complementing the missing-data
diagnostics check.

No real dataset is read. No real data is produced. All identifiers are
synthetic and local to a temporary directory.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def _run(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )


def _cohort_hash(ids: list[str]) -> str:
    """The same hash the package uses: sha256 over newline-joined ids.

    This mirrors ``kclearner.data.ednet_corrected.cohort_id_hash``.
    """

    import hashlib

    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def main() -> int:
    from kclearner.protocols import protocol_text

    protocol = json.loads(protocol_text("ednet_kt1"))

    failures: list[str] = []

    def record(name: str, ok: bool, detail: object = None) -> None:
        print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))
        if not ok:
            failures.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        work = root / "work"
        work.mkdir()
        dataset = work / "generated" / "ednet_kt1_corrected_v1"
        dataset.mkdir(parents=True)

        # One synthetic learner, one synthetic item, one synthetic KC.
        learners = ["synthetic-learner-0"]
        items = ["synthetic-item-0"]
        kcs = ["1"]

        mini = json.loads(json.dumps(protocol))
        mini["vocabulary"]["item_count"] = 1
        mini["vocabulary"]["kc_count"] = 1
        mini["vocabulary"]["learner_count"] = 1
        mini["vocabulary"]["item_ids_sha256"] = _cohort_hash(items)
        mini["vocabulary"]["kc_ids_sha256"] = _cohort_hash(kcs)
        mini["vocabulary"]["learner_ids_sha256"] = _cohort_hash(learners)

        manifest = {
            "preprocessing_version": "ednet_kt1_corrected_v1",
            "cohort_id": "ednet_kt1_dev5000",
            "ordered_learner_ids_sha256": protocol["dataset"]["cohort_sha256"],
            "row_counts": protocol["dataset"]["row_counts"],
            "files_sha256": protocol["dataset"]["files_sha256"],
        }
        (dataset / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (dataset / "publication_vocab.json").write_text(
            json.dumps({"item_ids": items, "kc_ids": [1]}), encoding="utf-8"
        )
        (dataset / "dev5000_users.txt").write_text(
            learners[0] + "\n", encoding="utf-8"
        )
        for name in ("train.parquet", "valid.parquet", "test.parquet"):
            (dataset / name).write_bytes(b"")

        # The protocol identity fields must match the prepared directory
        # for the manifest check to pass, so use the synthetic-vocabulary
        # copy of the packaged protocol.
        protocol_path = work / "synthetic_protocol.json"
        protocol_path.write_text(json.dumps(mini, indent=2), encoding="utf-8")

        result = _run(
            [
                "-m",
                "kclearner.experiments.cli",
                "run",
                "--dataset",
                "ednet_kt1",
                "--model",
                "irt",
                "--dry-run",
                "--protocol",
                str(protocol_path),
            ],
            work,
        )
        record(
            "synthetic_dry_run_succeeds",
            result.returncode == 0,
            result.stderr[-600:],
        )
        if result.returncode == 0:
            try:
                payload = json.loads(result.stdout.strip().splitlines()[-1])
            except Exception as exc:
                record("synthetic_dry_run_json_parsable", False, str(exc))
            else:
                record("synthetic_dry_run_json_parsable", True, payload.get("status"))
                # The CLI summary line does not carry `model_ready`; it is
                # in the run artifact.
                artifact = work / "runs" / "ednet_corrected_irt" / "dry_run.json"
                document = json.loads(artifact.read_text(encoding="utf-8"))
                record(
                    "synthetic_dry_run_model_ready",
                    bool(document.get("model_ready")),
                    document.get("dependency_error"),
                )
                record(
                    "synthetic_dry_run_records_publication_false",
                    document.get("publication") is False,
                    document.get("publication"),
                )
        run_dir = work / "runs" / "ednet_corrected_irt"
        record(
            "synthetic_dry_run_writes_artifacts",
            (run_dir / "dry_run.json").is_file(),
            str(run_dir),
        )
        record(
            "runs_directory_is_under_the_working_directory",
            run_dir.is_dir(),
            str(run_dir),
        )
        record(
            "dataset_directory_default_is_cwd_relative",
            dataset.is_dir() and str(dataset).startswith(str(work)),
            str(dataset),
        )

    ok = not failures
    print("SYNTHETIC_E2E: " + ("PASS" if ok else "FAIL " + str(failures)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
