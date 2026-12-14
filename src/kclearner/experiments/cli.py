"""Public dataset preparation and TRAIN/VALID runs.

Examples
--------
python -m kclearner.experiments.cli prepare --dataset ednet_kt1 --raw-dir <KT1> --questions <questions.csv>
python -m kclearner.experiments.cli prepare --dataset assistments2017 --raw-file <primary.csv>
python -m kclearner.experiments.cli run --dataset ednet_kt1 --model irt --dry-run
python -m kclearner.experiments.cli run --dataset assistments2017 --model ar_kt --dry-run
python -m kclearner.experiments.cli run-canonical --dataset-dir <canonical-dir>
python -m kclearner.experiments.cli run-external --dataset-dir <canonical-dir> --adapter module:Class --oov-state-semantics <id>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kclearner.data.assistments_prepare import prepare_assistments2017
from kclearner.data.ednet_prepare import prepare_ednet_kt1
from kclearner.experiments.config import (
    formal_run_matrix,
    load_protocol,
    resolve_run,
    validate_protocol,
)
from kclearner.experiments.paths import (
    DatasetDirectoryError,
    ProtocolResolutionError,
    default_dataset_dir,
    default_runs_dir,
    require_dataset_dir,
    resolve_dataset_dir,
    resolve_protocol,
    resolve_protocol_path,
)
from kclearner.experiments.runner import dry_run, execute_formal, run_authorized, smoke_run
from kclearner.problem_oov_semantics import PROBLEM_OOV_SEMANTICS_IDS


def _repo_root() -> Path | None:
    """Directory that contains ``configs/``.

    This locates the *source checkout*, for example to find a repository
    file that is not packaged. It is not used to locate the default
    protocol any more: the default protocol is a package resource and is
    resolved through :mod:`importlib.resources`.

    An editable checkout keeps that directory four levels above this
    file. An installed wheel does not, so a checkout used as the
    working directory is accepted as well. When neither exists the
    function returns ``None`` instead of an unverified parent directory.
    """

    marker = Path("configs") / "ednet_corrected" / "protocol.json"
    start = Path(__file__).resolve()
    for parent in start.parents:
        if (parent / marker).is_file():
            return parent
    cwd = Path.cwd()
    if (cwd / marker).is_file():
        return cwd
    return None


def _add_prepare(sub: argparse._SubParsersAction) -> None:
    prepare = sub.add_parser("prepare")
    prepare.add_argument(
        "--dataset",
        required=True,
        choices=("ednet_kt1", "assistments2017"),
    )
    prepare.add_argument("--protocol", type=Path, default=None)
    prepare.add_argument("--raw-dir", type=Path, default=None)
    prepare.add_argument("--questions", type=Path, default=None)
    prepare.add_argument("--raw-file", type=Path, default=None)
    prepare.add_argument("--output-dir", type=Path, default=None)
    prepare.add_argument("--rebuild", action="store_true")


def _add_run(sub: argparse._SubParsersAction) -> None:
    run = sub.add_parser("run")
    run.add_argument(
        "--dataset",
        choices=("ednet_kt1", "assistments2017"),
        default="ednet_kt1",
    )
    run.add_argument("--protocol", type=Path, default=None)
    run.add_argument("--model", required=True)
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--dataset-dir", type=Path, default=None)
    run.add_argument("--runs-dir", type=Path, default=None)
    run.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    run.add_argument(
        "--problem-oov-semantics",
        choices=list(PROBLEM_OOV_SEMANTICS_IDS),
        default=None,
        help=(
            "problem-OOV execution semantics. The default is the historical "
            "sentinel aliasing. The corrected identifier selects the fixed "
            "neutral difficulty for a problem-OOV row."
        ),
    )
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--authorize-formal", action="store_true")


def _add_run_canonical(sub: argparse._SubParsersAction) -> None:
    """Non-formal bundle execution for an external canonical directory.

    This parser has no model, protocol, freeze, or TEST arguments.
    ``run``, ``prepare``, and ``evaluate`` keep their reference dataset
    choices.
    """

    command = sub.add_parser("run-canonical")
    command.add_argument("--dataset-dir", type=Path, required=True)
    command.add_argument("--runs-dir", type=Path, default=None)
    mode = command.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--smoke", action="store_true")


def _add_run_external(sub: argparse._SubParsersAction) -> None:
    """Non-formal TRAIN/VALID for one external execution adapter.

    There is no freeze or TEST switch. Reference ``run`` dataset choices
    stay unchanged.
    """

    command = sub.add_parser("run-external")
    command.add_argument("--dataset-dir", type=Path, required=True)
    command.add_argument("--adapter", required=True)
    command.add_argument("--oov-state-semantics", required=True)
    command.add_argument("--runs-dir", type=Path, default=None)


def _add_evaluate(sub: argparse._SubParsersAction) -> None:
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument(
        "--dataset",
        required=True,
        choices=("ednet_kt1", "assistments2017"),
    )
    evaluate.add_argument("--protocol", type=Path, default=None)
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--seed", type=int, default=None)
    evaluate.add_argument("--freeze", type=Path, required=True)
    evaluate.add_argument("--dataset-dir", type=Path, required=True)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--output-dir", type=Path, required=True)
    evaluate.add_argument(
        "--problem-oov-semantics",
        choices=list(PROBLEM_OOV_SEMANTICS_IDS),
        default=None,
        help=(
            "problem-OOV execution semantics the evaluator will execute. "
            "It must match the semantics the freeze recorded."
        ),
    )
    evaluate.add_argument("--enable-test-execution", action="store_true")
    evaluate.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=None,
        help=(
            "execution device for a neural evaluation. Omitted keeps the "
            "historical CPU behaviour; cuda fails when CUDA is unavailable."
        ),
    )
    evaluate.add_argument(
        "--private-trace-dir",
        type=Path,
        default=None,
        help=(
            "explicitly enable the local private OOV-comparison trace export "
            "(one new directory). Nothing is exported when it is omitted, and "
            "nothing row-level is printed."
        ),
    )


def _prepare_main(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.dataset == "ednet_kt1":
        if args.raw_file is not None:
            parser.error("ednet_kt1 prepare does not accept --raw-file")
        if args.raw_dir is None or args.questions is None:
            parser.error("ednet_kt1 prepare requires --raw-dir and --questions")
        protocol = resolve_protocol(args.protocol, args.dataset)
        output_dir = args.output_dir or default_dataset_dir(args.dataset)
        report = prepare_ednet_kt1(
            args.raw_dir,
            args.questions,
            output_dir,
            validate_protocol(protocol.payload, dataset="ednet_kt1"),
            rebuild=args.rebuild,
        )
        payload = {
            "status": "reused" if report.reused else "prepared",
            "dataset": "ednet_kt1",
            "output_dir": str(report.output_dir),
            "dataset_logical_hash": report.dataset_logical_hash,
            "pilot_sha256": report.pilot_sha256,
            "dev5000_sha256": report.dev5000_sha256,
            "item_ids_sha256": report.item_ids_sha256,
            "kc_ids_sha256": report.kc_ids_sha256,
            "row_counts": report.row_counts,
        }
    else:
        if args.raw_dir is not None or args.questions is not None:
            parser.error("assistments2017 prepare does not accept --raw-dir or --questions")
        if args.raw_file is None:
            parser.error("assistments2017 prepare requires --raw-file")
        protocol = resolve_protocol(args.protocol, args.dataset)
        output_dir = args.output_dir or default_dataset_dir(args.dataset)
        report = prepare_assistments2017(
            args.raw_file,
            output_dir,
            validate_protocol(protocol.payload, dataset="assistments2017"),
            rebuild=args.rebuild,
        )
        payload = {
            "status": "reused" if report.reused else "prepared",
            "dataset": "assistments2017",
            "output_dir": str(report.output_dir),
            "dataset_logical_hash": report.dataset_logical_hash,
            "csv_sha256": report.csv_sha256,
            "cohort_hash": report.cohort_hash,
            "item_ids_sha256": report.item_ids_sha256,
            "kc_ids_sha256": report.kc_ids_sha256,
            "row_counts": report.row_counts,
        }
    print(json.dumps(payload, sort_keys=True))
    return 0


def _paths_for_run(args: argparse.Namespace) -> tuple[Path, Path]:
    """Resolve the dataset and runs directories for a run.

    The protocol defaults to the packaged protocol for the dataset. The
    dataset and runs directories default to locations under the working
    directory, never under the package installation.
    """

    dataset_dir = resolve_dataset_dir(args.dataset, args.dataset_dir)
    runs_dir = args.runs_dir or default_runs_dir()
    return dataset_dir, runs_dir


def _requested_device(args: argparse.Namespace, protocol: dict) -> str:
    if args.device is not None:
        return str(args.device)
    if args.authorize_formal:
        return str(protocol.get("device", "auto"))
    return "cpu"


def _run_main(args: argparse.Namespace) -> int:
    dataset_dir, runs_dir = _paths_for_run(args)
    protocol = validate_protocol(
        resolve_protocol(args.protocol, args.dataset).payload,
        dataset=args.dataset,
    )
    require_dataset_dir(args.dataset, args.dataset_dir)
    requested = _requested_device(args, protocol)
    config = resolve_run(
        protocol,
        args.model,
        args.seed,
        publication_protocol=bool(args.authorize_formal),
        problem_oov_semantics_id=getattr(args, "problem_oov_semantics", None),
    )
    if config.model not in ("irt", "ar_kt") and requested == "cuda":
        from kclearner.experiments.neural_training import DeviceError, resolve_device

        try:
            resolve_device("cuda")
        except DeviceError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    if args.authorize_formal:
        report = run_authorized(
            config,
            dataset_dir=dataset_dir,
            runs_dir=runs_dir,
            requested_device=requested,
        )
        print(json.dumps({
            "run_id": config.run_id,
            "status": "formal",
            "publication_protocol": True,
            "publication": True,
            "best_epoch": report["best_epoch"],
        }, sort_keys=True))
        return 0
    if args.smoke:
        report = smoke_run(
            config,
            dataset_dir=dataset_dir,
            runs_dir=runs_dir,
            requested_device=requested,
        )
    elif args.dry_run:
        report = dry_run(
            config,
            dataset_dir=dataset_dir,
            runs_dir=runs_dir,
            requested_device=requested,
        )
    else:
        execute_formal()
    print(json.dumps({
        "run_id": report["run_id"],
        "status": report.get("status", "smoke"),
        "publication_protocol": False,
        "publication": False,
    }, sort_keys=True))
    return 0


def _evaluate_main(args: argparse.Namespace) -> int:
    from kclearner.experiments.evaluate import evaluate_prepared

    protocol = validate_protocol(
        resolve_protocol(args.protocol, args.dataset).payload,
        dataset=args.dataset,
    )
    report = evaluate_prepared(
        args.freeze,
        args.dataset_dir,
        args.checkpoint,
        args.output_dir,
        enable_test=bool(args.enable_test_execution),
        protocol=protocol,
        model=args.model,
        seed=42 if args.seed is None else int(args.seed),
        problem_oov_semantics_id=getattr(args, "problem_oov_semantics", None),
        private_trace_dir=getattr(args, "private_trace_dir", None),
        device=getattr(args, "device", None),
    )
    print(json.dumps({
        "phase": report["phase"],
        "role": report["role"],
        "freeze_id": report["freeze_id"],
        "metric_eligible_count": report["metric_eligible_count"],
    }, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kclearner")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_prepare(sub)
    _add_run(sub)
    _add_run_canonical(sub)
    _add_run_external(sub)
    _add_evaluate(sub)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            return _prepare_main(args, parser)
        if args.command == "evaluate":
            return _evaluate_main(args)
        if args.command == "run-canonical":
            return _run_canonical_main(args)
        if args.command == "run-external":
            return _run_external_main(args)
        return _run_main(args)
    except ProtocolResolutionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except DatasetDirectoryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _run_canonical_main(args: argparse.Namespace) -> int:
    from kclearner.experiments.canonical_run import execute_canonical_directory

    report = execute_canonical_directory(
        args.dataset_dir,
        runs_dir=args.runs_dir,
        dry_run=bool(args.dry_run),
        smoke=bool(args.smoke),
    )
    print(json.dumps(report, sort_keys=True))
    return 0


def _run_external_main(args: argparse.Namespace) -> int:
    from kclearner.experiments.external_execution import execute_external_directory

    report = execute_external_directory(
        args.dataset_dir,
        args.adapter,
        {"oov_state_semantics_id": args.oov_state_semantics},
        runs_dir=args.runs_dir,
    )
    print(json.dumps(report, sort_keys=True))
    return 0


def matrix_ids(protocol_path: str | Path | None = None) -> list[str]:
    """Run identifiers of the frozen formal run matrix.

    Without an explicit protocol the packaged corrected-EdNet protocol is
    used, so this works from an installed wheel as well as from a source
    checkout.
    """

    if protocol_path is None:
        protocol = resolve_protocol(None, "ednet_kt1").payload
    else:
        protocol = load_protocol(Path(protocol_path))
    return [run.run_id for run in formal_run_matrix(protocol)]


if __name__ == "__main__":
    raise SystemExit(main())
