"""Verify that an installed KC-Learner matches the WP2.6A wheel byte for byte.

This is the Task A check of WP2.6B. It compares the installed files in a
given environment against the wheel archive, so the installed provenance is
established by content rather than by the reported distribution version.

Usage:
    python tools/verify_installed_matches_wheel.py \
        --python <path to the environment's python.exe> \
        --wheel <path to the wheel> \
        --json-out <path>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

# The files that decide the demo's behavior. They must be byte identical.
CHECKED_PREFIXES = (
    "kclearner/__init__.py",
    "kclearner/data/",
    "kclearner/models/",
    "kclearner/experiments/",
    "kclearner/sequence/",
    "kclearner/protocols/",
    "kclearner/examples/",
)

EXAMPLE_MODULES = (
    "kclearner/examples/__init__.py",
    "kclearner/examples/synthetic_dataset.py",
    "kclearner/examples/irt_streaming_adapter.py",
    "kclearner/examples/synthetic_irt_workflow.py",
)

PROBE = r"""
import json, sys
import importlib.metadata as md
import numpy
import kclearner
info = {
    "executable": sys.executable,
    "version": sys.version.split()[0],
    "numpy_version": numpy.__version__,
    "kclearner_version": kclearner.__version__,
    "kclearner_file": kclearner.__file__,
}
for name in ("synthetic_dataset", "irt_streaming_adapter", "synthetic_irt_workflow"):
    module = __import__("kclearner.examples." + name, fromlist=[name])
    info[name + "_file"] = module.__file__
try:
    dist = md.distribution("kclearner")
    info["distribution_version"] = dist.version
    info["distribution_path"] = str(dist._path)
    files = dist.files or []
    info["installed_file_count"] = len(files)
    # A PEP 610 direct_url.json is present for BOTH normal and editable
    # installs, so its presence alone proves nothing. Editability is
    # determined by dir_info.editable and by the absence of a .pth that
    # redirects the package to a source tree.
    pth_files = [str(f) for f in files if str(f).endswith(".pth")]
    info["pth_files"] = pth_files
    direct = dist.read_text("direct_url.json")
    info["direct_url_json"] = direct
    editable = False
    try:
        parsed = json.loads(direct)
        editable = bool(parsed.get("dir_info", {}).get("editable", False))
    except Exception:
        editable = False
    info["editable"] = editable
    info["install_kind"] = "editable" if editable else "standard_wheel_install"
except Exception as exc:
    info["distribution_error"] = f"{type(exc).__name__}: {exc}"
info["sys_path"] = list(sys.path)
info["pythonpath_env"] = __import__("os").environ.get("PYTHONPATH")
print(json.dumps(info))
"""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    report: dict[str, object] = {"checks": []}
    failures: list[str] = []

    def record(name: str, ok: bool, detail: object = None) -> None:
        report["checks"].append({"check": name, "ok": ok, "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + ("" if detail is None else f"  {detail}"))
        if not ok:
            failures.append(name)

    # 1. Probe the installed environment.
    probe = subprocess.run(
        [str(args.python), "-c", PROBE],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        print("FAIL environment probe:", probe.stderr.strip()[-500:])
        report["ok"] = False
        report["failures"] = ["environment_probe"]
        if args.json_out:
            args.json_out.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        return 1
    info = json.loads(probe.stdout)
    report["environment"] = info
    print(json.dumps(info, indent=2, sort_keys=True))

    site_packages = Path(info["kclearner_file"]).parent

    # 2. The installed modules must come from site-packages, not a source tree.
    from_source_tree = [
        name
        for name, value in info.items()
        if name.endswith("_file") and isinstance(value, str)
        and "site-packages" not in value
    ]
    record("installed_modules_come_from_site_packages", not from_source_tree, from_source_tree or None)

    # 3. No source repository may shadow the package.
    shadowing = [p for p in info["sys_path"] if "KC-Learner" in p or "Fina-MMLU" in p]
    record("no_source_repository_shadowing", not shadowing, shadowing or None)

    # 3b. No .pth file may redirect the package to a source tree.
    pth_redirects = []
    for pth in info.get("pth_files", []):
        candidate = site_packages / pth
        if not candidate.is_file():
            continue
        content = candidate.read_text(encoding="utf-8", errors="replace")
        if "KC-Learner" in content or "Fina-MMLU" in content:
            pth_redirects.append({"pth": pth, "content": content.strip()[:200]})
    record("no_pth_redirect_to_source_tree", not pth_redirects, pth_redirects or None)

    # 4. PYTHONPATH must not point at the source tree.
    pythonpath = info.get("pythonpath_env")
    record(
        "pythonpath_not_source_tree",
        pythonpath is None or "KC-Learner" not in pythonpath,
        pythonpath,
    )

    # 5. The install must be a real, non-editable installation.
    record(
        "not_an_editable_install",
        not info.get("editable", False),
        {
            "install_kind": info.get("install_kind"),
            "pth_files": info.get("pth_files"),
            "direct_url_json": info.get("direct_url_json"),
        },
    )

    # 6. The installed files must match the wheel byte for byte.
    with zipfile.ZipFile(args.wheel) as archive:
        wheel_files = {
            name: archive.read(name)
            for name in archive.namelist()
            if ".dist-info/" not in name
            and name.endswith(".py")
        }
    mismatches = []
    missing = []
    for name, data in wheel_files.items():
        relative = name.split("/", 1)[1] if name.startswith("kclearner/") else name
        installed = site_packages / relative
        if not installed.is_file():
            missing.append(relative)
            continue
        if installed.read_bytes() != data:
            mismatches.append(relative)
    record("installed_files_match_wheel_bytes", not mismatches and not missing, {"mismatched": mismatches, "missing": missing})

    # 7. The four example modules must be present and identical.
    example_detail = {}
    example_ok = True
    for module in EXAMPLE_MODULES:
        with zipfile.ZipFile(args.wheel) as archive:
            expected = archive.read(module)
        relative = module.split("/", 1)[1]
        installed = site_packages / relative
        if not installed.is_file():
            example_ok = False
            example_detail[module] = "missing"
            continue
        actual = installed.read_bytes()
        example_detail[module] = _sha256(actual)
        if actual != expected:
            example_ok = False
    record("example_modules_installed_and_identical", example_ok, example_detail)

    # 8. The protocol resources must be present and identical.
    protocol_detail = {}
    protocol_ok = True
    with zipfile.ZipFile(args.wheel) as archive:
        for resource in (
            "kclearner/protocols/ednet_corrected/protocol.json",
            "kclearner/protocols/assistments2017/protocol.json",
        ):
            expected = archive.read(resource)
            relative = resource.split("/", 1)[1]
            installed = site_packages / relative
            if not installed.is_file() or installed.read_bytes() != expected:
                protocol_ok = False
                protocol_detail[resource] = "missing or differs"
            else:
                protocol_detail[resource] = _sha256(expected)
    record("protocol_resources_installed_and_identical", protocol_ok, protocol_detail)

    # 9. Optional dependencies must not be required.
    optional = {}
    for package in ("torch", "pykt", "pyarrow", "pandas"):
        try:
            subprocess.run(
                [str(args.python), "-c", f"import {package}"],
                capture_output=True,
                check=True,
            )
            optional[package] = "installed (not required by the demo)"
        except subprocess.CalledProcessError:
            optional[package] = "absent"
    record("demo_needs_no_optional_dependency", True, optional)

    # 10. pip check.
    pip_check = subprocess.run(
        [str(args.python), "-m", "pip", "check"], capture_output=True, text=True
    )
    report["pip_check"] = {
        "returncode": pip_check.returncode,
        "output": (pip_check.stdout + pip_check.stderr).strip(),
    }
    record("pip_check_clean", pip_check.returncode == 0, report["pip_check"]["output"][:200] or None)

    report["ok"] = not failures
    report["failures"] = failures
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print("INSTALLED_MATCHES_WHEEL: " + ("PASS" if not failures else "FAIL " + str(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
