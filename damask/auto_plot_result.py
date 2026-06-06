#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch export DAMASK proxy targets for multi-stage CNN experiments.

Default jobs:
  increment_20 -> proxy_targets/increment_20/E_store_proxy_norm01.npy
  increment_40 -> proxy_targets/final_increment/E_store_proxy_norm01.npy

Typical usage:
  python auto_plot_result_stage.py

Dry run:
  python auto_plot_result_stage.py --dry-run

Only top160 cases:
  python auto_plot_result_stage.py --case-list C:\\Users\\Yamiv\\Desktop\\grain_web\\CNN\\top160_cases.txt

Force regenerate existing targets:
  python auto_plot_result_stage.py --force
"""

import argparse
import json
import os
import sys
import subprocess
from pathlib import Path
from datetime import datetime


# =========================
# Default config
# =========================
DEFAULT_ROOT = Path(os.environ.get("DAMASK_WEB_JOBS_ROOT", r"D:\code\grain_web\damask\web_jobs"))

# IMPORTANT: point this to the modified polt_damask_result.py that supports:
#   --increment
#   --target-subdir
DEFAULT_PLOT_SCRIPT = Path(os.environ.get("DAMASK_PLOT_SCRIPT", str(Path(__file__).resolve().parent / "polt_damask_result.py")))
DEFAULT_PYTHON_EXE = os.environ.get("DAMASK_PYTHON_EXE", sys.executable)

DEFAULT_JOBS = "20:increment_20,40:final_increment"
DEFAULT_TARGET_NAME = "E_store_proxy_norm01.npy"


def case_sort_key(p: Path):
    try:
        return (0, int(p.name))
    except Exception:
        return (1, p.name)


def load_case_list(path: str | None):
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"case list not found: {p}")
    return set(x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip())


def find_cases(root: Path, case_list=None):
    if not root.exists():
        raise FileNotFoundError(f"Root not found: {root}")

    cases = sorted([p for p in root.iterdir() if p.is_dir()], key=case_sort_key)

    if case_list is not None:
        cases = [p for p in cases if p.name in case_list]

    return cases


def is_candidate_hdf5(p: Path):
    name = p.name.lower()
    if "restart" in name:
        return False
    if name.startswith("postproc_"):
        return False
    return p.suffix.lower() in [".hdf5", ".h5"]


def has_hdf5(case_dir: Path):
    search_dirs = []
    if (case_dir / "pipeline_output").exists():
        search_dirs.append(case_dir / "pipeline_output")
    search_dirs.append(case_dir)

    for d in search_dirs:
        for p in d.rglob("*.hdf5"):
            if is_candidate_hdf5(p):
                return True
        for p in d.rglob("*.h5"):
            if is_candidate_hdf5(p):
                return True
    return False


def parse_jobs(text: str):
    """
    Parse '20:increment_20,40:final_increment' into:
      [(20, 'increment_20'), (40, 'final_increment')]
    """
    jobs = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(
                f"Bad job format: {part}. Expected '<increment>:<target_subdir>', "
                f"e.g. 20:increment_20"
            )
        inc_s, subdir = part.split(":", 1)
        jobs.append((int(inc_s.strip()), subdir.strip()))
    if not jobs:
        raise ValueError("No export jobs specified.")
    return jobs


def target_exists(case_dir: Path, target_subdir: str, target_name: str):
    return (case_dir / "proxy_targets" / target_subdir / target_name).exists()


def run_one_job(
    *,
    python_exe: str,
    plot_script: Path,
    case_dir: Path,
    increment: int,
    target_subdir: str,
    target_name: str,
    dry_run: bool,
    force: bool,
    timeout: int,
):
    out_path = case_dir / "proxy_targets" / target_subdir / target_name

    if out_path.exists() and not force:
        return {
            "case": case_dir.name,
            "increment": increment,
            "target_subdir": target_subdir,
            "target_path": str(out_path),
            "status": "skipped_existing",
        }

    cmd = [
        python_exe,
        str(plot_script),
        "--case-dir",
        str(case_dir),
        "--increment",
        str(increment),
        "--target-subdir",
        target_subdir,
    ]

    if dry_run:
        return {
            "case": case_dir.name,
            "increment": increment,
            "target_subdir": target_subdir,
            "target_path": str(out_path),
            "status": "dry_run",
            "cmd": cmd,
        }

    try:
        kwargs = dict(capture_output=True, text=True)
        if timeout and timeout > 0:
            kwargs["timeout"] = timeout

        proc = subprocess.run(cmd, **kwargs)
        status = "ok" if proc.returncode == 0 and out_path.exists() else "error"

        return {
            "case": case_dir.name,
            "increment": increment,
            "target_subdir": target_subdir,
            "target_path": str(out_path),
            "status": status,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-5000:],
            "stderr": proc.stderr[-5000:],
            "cmd": cmd,
        }

    except subprocess.TimeoutExpired as e:
        return {
            "case": case_dir.name,
            "increment": increment,
            "target_subdir": target_subdir,
            "target_path": str(out_path),
            "status": "timeout",
            "returncode": -1,
            "stdout": (e.stdout or "")[-5000:] if isinstance(e.stdout, str) else "",
            "stderr": (e.stderr or "")[-5000:] if isinstance(e.stderr, str) else "",
            "cmd": cmd,
        }

    except Exception as e:
        return {
            "case": case_dir.name,
            "increment": increment,
            "target_subdir": target_subdir,
            "target_path": str(out_path),
            "status": "exception",
            "error": repr(e),
            "cmd": cmd,
        }


def build_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=str(DEFAULT_ROOT))
    parser.add_argument("--plot-script", type=str, default=str(DEFAULT_PLOT_SCRIPT))
    parser.add_argument("--python-exe", type=str, default=DEFAULT_PYTHON_EXE)
    parser.add_argument("--jobs", type=str, default=DEFAULT_JOBS,
                        help="Comma-separated jobs, e.g. '20:increment_20,40:final_increment'")
    parser.add_argument("--target-name", type=str, default=DEFAULT_TARGET_NAME)
    parser.add_argument("--case-list", type=str, default=None,
                        help="Optional txt file with case names to process, e.g. top160_cases.txt")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="Regenerate even if target npy already exists")
    parser.add_argument("--timeout", type=int, default=0, help="Seconds per job; 0 means no timeout")
    return parser


def main():
    args = build_argparser().parse_args()

    root = Path(args.root)
    plot_script = Path(args.plot_script)
    jobs = parse_jobs(args.jobs)
    case_list = load_case_list(args.case_list)

    if not plot_script.exists():
        raise FileNotFoundError(
            f"PLOT_SCRIPT not found: {plot_script}\n"
            f"Set --plot-script to the modified polt_damask_result.py."
        )

    cases = find_cases(root, case_list=case_list)

    print(f"[INFO] root        = {root}")
    print(f"[INFO] plot_script = {plot_script}")
    print(f"[INFO] python_exe  = {args.python_exe}")
    print(f"[INFO] jobs        = {jobs}")
    print(f"[INFO] target_name = {args.target_name}")
    print(f"[INFO] case_list   = {args.case_list}")
    print(f"[INFO] dry_run     = {args.dry_run}")
    print(f"[INFO] force       = {args.force}")
    print(f"[INFO] cases       = {len(cases)}")

    results = []

    for case_dir in cases:
        if not has_hdf5(case_dir):
            rep = {
                "case": case_dir.name,
                "status": "skipped_no_hdf5",
                "reason": "no normal hdf5 found",
            }
            results.append(rep)
            print(f"[SKIP] {case_dir.name}: no normal hdf5 found")
            continue

        for inc, subdir in jobs:
            print(f"[RUN ] case={case_dir.name}, increment={inc}, subdir={subdir}")
            rep = run_one_job(
                python_exe=args.python_exe,
                plot_script=plot_script,
                case_dir=case_dir,
                increment=inc,
                target_subdir=subdir,
                target_name=args.target_name,
                dry_run=args.dry_run,
                force=args.force,
                timeout=args.timeout,
            )
            results.append(rep)
            print(f"      -> {rep['status']}")

            if rep["status"] in ("error", "timeout", "exception"):
                if "stderr" in rep and rep["stderr"]:
                    print(rep["stderr"][-1200:])
                elif "error" in rep:
                    print(rep["error"])

    report = {
        "run_at": datetime.now().isoformat(),
        "root": str(root),
        "plot_script": str(plot_script),
        "python_exe": args.python_exe,
        "jobs": [{"increment": inc, "target_subdir": subdir} for inc, subdir in jobs],
        "target_name": args.target_name,
        "case_list": args.case_list,
        "dry_run": args.dry_run,
        "force": args.force,
        "timeout": args.timeout,
        "results": results,
    }

    report_path = root / f"export_multistage_proxy_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    ok = sum(1 for r in results if r.get("status") == "ok")
    skip_existing = sum(1 for r in results if r.get("status") == "skipped_existing")
    skip_hdf5 = sum(1 for r in results if r.get("status") == "skipped_no_hdf5")
    err = sum(1 for r in results if r.get("status") in ("error", "timeout", "exception"))
    dry = sum(1 for r in results if r.get("status") == "dry_run")

    print("\nDone.")
    print(f"ok={ok}, skipped_existing={skip_existing}, skipped_no_hdf5={skip_hdf5}, dry_run={dry}, error={err}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
