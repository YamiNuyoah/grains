#!/usr/bin/env python3
import argparse
import subprocess
import sys
from pathlib import Path
from datetime import datetime
import shlex
import concurrent.futures
import time
import os
import re
import shutil

try:
    import h5py
    HAS_H5PY = True
except Exception:
    HAS_H5PY = False


# ---------- 配置区 ----------
# Web 版 DAMASK 根目录：
# 默认就是当前脚本所在目录，即 D:\code\grain_web\damask
# 也可以通过环境变量 DAMASK_PROJECT_ROOT 覆盖。
WIN_PROJECT_ROOT = Path(
    os.environ.get(
        "DAMASK_PROJECT_ROOT",
        str(Path(__file__).resolve().parent)
    )
).resolve()

DOCKER_IMAGE = os.environ.get(
    "DAMASK_DOCKER_IMAGE",
    "damaskmultiphysics/damask-grid:latest"
)
# ---------- end 配置 ----------


def winpath_to_mnt(path: Path) -> str:
    p = str(path).replace("\\", "/")
    if len(p) >= 2 and p[1] == ":":
        drive = p[0].lower()
        rest = p[2:]
        if rest.startswith("/"):
            rest = rest[1:]
        return f"/mnt/{drive}/{rest}"
    return p


def find_polycrystal_for_case(case_dir: Path):
    p = case_dir / "pipeline_output" / "polycrystal.vti"
    if p.exists():
        return p

    vti_list = list((case_dir / "pipeline_output").glob("*.vti"))
    return vti_list[0] if vti_list else None


def parse_increment_from_name(name: str):
    m = re.search(r"increment_(\d+)", str(name))
    if m:
        return int(m.group(1))
    return None


def collect_increment_numbers_from_hdf5(h5_path: Path):
    """
    从 hdf5 文件中递归查找 increment_N。
    用于 restart 文件中自动判断可续跑的最新 increment。
    """
    nums = []

    if not HAS_H5PY:
        return nums

    try:
        with h5py.File(str(h5_path), "r") as h5:
            def visitor(name, obj):
                n = parse_increment_from_name(name)
                if n is not None:
                    nums.append(n)

            h5.visititems(visitor)

            # 顺便检查顶层 key
            for k in h5.keys():
                n = parse_increment_from_name(k)
                if n is not None:
                    nums.append(n)

    except Exception:
        pass

    nums = sorted(set(nums))
    return nums


def find_latest_restart_increment(pipeline_output: Path):
    """
    DAMASK 的 *_restart.hdf5 通常不保存 increment_5 / increment_10 这种结果组。
    所以 restart 文件只负责判断“有没有可续跑快照”。

    真正的 restart increment 从普通结果 hdf5 中读取：
        polycrystal_load_material_numerics.hdf5

    因为 load.yaml 里设置了：
        f_out: 5
        f_restart: 5

    所以普通结果文件里最新的 increment_N 通常就是可用 restart 点。
    """
    restart_files = sorted(
        list(pipeline_output.glob("*_restart.hdf5")) +
        list(pipeline_output.glob("*restart*.hdf5")) +
        list(pipeline_output.glob("*restart*.h5")),
        key=lambda p: p.stat().st_mtime if p.exists() else 0,
        reverse=True
    )

    restart_files = list(dict.fromkeys(restart_files))

    if not restart_files:
        return None, None, "no restart hdf5 file found"

    if not HAS_H5PY:
        return None, restart_files[0], (
            "restart file exists, but h5py is not available; "
            "cannot inspect normal result hdf5"
        )

    normal_h5_files = sorted(
        list(pipeline_output.glob("*.hdf5")) + list(pipeline_output.glob("*.h5")),
        key=lambda p: p.stat().st_mtime if p.exists() else 0,
        reverse=True
    )

    normal_h5_files = [
        p for p in normal_h5_files
        if "restart" not in p.name.lower()
    ]

    if not normal_h5_files:
        return None, restart_files[0], (
            f"restart file exists ({restart_files[0].name}), "
            "but no normal result hdf5 was found to infer increment"
        )

    best_inc = None
    best_file = None

    for h5f in normal_h5_files:
        nums = collect_increment_numbers_from_hdf5(h5f)
        if not nums:
            continue

        inc = max(nums)
        if best_inc is None or inc > best_inc:
            best_inc = inc
            best_file = h5f

    if best_inc is None:
        return None, restart_files[0], (
            f"restart file exists ({restart_files[0].name}), "
            "but no increment_N was found in normal result hdf5"
        )

    if best_inc <= 0:
        return None, restart_files[0], (
            "only increment_0 found; restart is not useful, will run from scratch"
        )

    return best_inc, restart_files[0], (
        f"restart file found: {restart_files[0].name}; "
        f"infer restart increment_{best_inc} from normal result file {best_file.name}"
    )

def backup_existing_result_hdf5(pipeline_output: Path, restart_increment: int):
    """
    restart 前可选备份已有普通结果 hdf5，避免从旧 restart 点续跑时，
    结果文件里已经存在更晚 increment 导致冲突。

    只备份非 restart 的 hdf5/h5。
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = pipeline_output / f"backup_before_restart_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    moved = []

    h5_files = list(pipeline_output.glob("*.hdf5")) + list(pipeline_output.glob("*.h5"))
    for f in h5_files:
        name_lower = f.name.lower()
        if "restart" in name_lower:
            continue

        dst = backup_dir / f.name
        shutil.move(str(f), str(dst))
        moved.append(str(dst))

    return backup_dir, moved


def build_docker_cmd(
    win_project_root: Path,
    container_geom: str,
    container_workdir: str,
    restart_increment=None,
):
    """
    Build docker run command that uses absolute container paths for material/numerics/load.
    container_workdir must be like '/wd/image/infer_result/<case>/pipeline_output'
    """
    container_material = container_workdir.rstrip("/") + "/material.yaml"
    container_numerics = container_workdir.rstrip("/") + "/numerics.yaml"
    container_load = container_workdir.rstrip("/") + "/load.yaml"

    wsl_mount_project = winpath_to_mnt(win_project_root)
    mount_src = shlex.quote(str(wsl_mount_project))

    cmd = (
        f"docker run --rm "
        f"-v {mount_src}:/wd "
        f"-w {shlex.quote(container_workdir)} "
        f"{DOCKER_IMAGE} "
        f"--geom {shlex.quote(container_geom)} "
        f"--material {shlex.quote(container_material)} "
        f"--numerics {shlex.quote(container_numerics)} "
        f"--load {shlex.quote(container_load)}"
    )

    if restart_increment is not None:
        cmd += f" --restart {int(restart_increment)}"

    return cmd


def resolve_restart_setting(
    restart_arg: str,
    pipeline_output: Path,
    skip_if_no_restart: bool,
):
    """
    restart_arg:
        none -> 不 restart
        auto -> 自动找最新 restart
        整数 -> 手动 restart increment
    """
    restart_arg = str(restart_arg).strip().lower()

    if restart_arg in ("none", "no", "false", "0"):
        return None, "restart disabled", False

    if restart_arg == "auto":
        inc, rf, msg = find_latest_restart_increment(pipeline_output)
        if inc is None:
            if skip_if_no_restart:
                return None, msg, True
            else:
                return None, msg + "; will run from scratch", False
        return inc, msg, False

    try:
        inc = int(restart_arg)
        if inc < 0:
            raise ValueError
        return inc, f"manual restart from increment_{inc}", False
    except Exception:
        raise ValueError(
            f"Invalid --restart value: {restart_arg}. "
            "Use none, auto, or an integer such as 20."
        )


def run_case(
    case_dir: Path,
    win_project_root: Path,
    out_root: Path,
    dry_run=False,
    timeout=0,
    retries=0,
    restart_arg="none",
    skip_if_no_restart=False,
    backup_hdf5_on_restart=False,
):
    case_name = case_dir.name
    pipeline_output = case_dir / "pipeline_output"

    vti = find_polycrystal_for_case(case_dir)
    if vti is None:
        return {
            "case": case_name,
            "status": "skipped",
            "reason": "polycrystal.vti not found"
        }

    material = pipeline_output / "material.yaml"
    numerics = pipeline_output / "numerics.yaml"
    load = pipeline_output / "load.yaml"

    missing = []
    for p in [material, numerics, load]:
        if not p.exists():
            missing.append(str(p))

    if missing:
        return {
            "case": case_name,
            "status": "skipped",
            "reason": "missing required DAMASK input files",
            "missing": missing,
        }

    try:
        rel = vti.relative_to(win_project_root)
        container_geom = "/wd/" + rel.as_posix()
    except Exception:
        try:
            rel2 = vti.relative_to(win_project_root / "input")
            container_geom = "/wd/input/" + rel2.as_posix()
        except Exception:
            container_geom = "/wd/input/" + vti.name

    pipeline_output.mkdir(parents=True, exist_ok=True)

    try:
        rel_pipeline = pipeline_output.relative_to(win_project_root)
        container_workdir = "/wd/" + rel_pipeline.as_posix()
    except Exception:
        try:
            rel_pipeline2 = pipeline_output.relative_to(win_project_root / "input")
            container_workdir = "/wd/input/" + rel_pipeline2.as_posix()
        except Exception:
            container_workdir = "/wd/output/" + pipeline_output.name

    restart_increment, restart_msg, should_skip = resolve_restart_setting(
        restart_arg=restart_arg,
        pipeline_output=pipeline_output,
        skip_if_no_restart=skip_if_no_restart,
    )

    if should_skip:
        return {
            "case": case_name,
            "status": "skipped",
            "reason": restart_msg,
        }

    backup_info = None
    if restart_increment is not None and backup_hdf5_on_restart and not dry_run:
        backup_dir, moved = backup_existing_result_hdf5(
            pipeline_output=pipeline_output,
            restart_increment=restart_increment,
        )
        backup_info = {
            "backup_dir": str(backup_dir),
            "moved": moved,
        }

    out_dir = pipeline_output
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_subdir = out_dir / f"run_{timestamp}"
    if not dry_run:
        run_subdir.mkdir(parents=True, exist_ok=True)

    log_path = run_subdir / "run.log"

    docker_cmd = build_docker_cmd(
        win_project_root=win_project_root,
        container_geom=container_geom,
        container_workdir=container_workdir,
        restart_increment=restart_increment,
    )

    wsl_cmd = ["wsl.exe", "bash", "-lc", docker_cmd]

    if dry_run:
        return {
            "case": case_name,
            "status": "dry-run",
            "cmd": docker_cmd,
            "restart_increment": restart_increment,
            "restart_msg": restart_msg,
            "log": str(log_path),
            "backup_info": backup_info,
        }

    attempt = 0
    while attempt <= retries:
        attempt += 1
        start = time.time()

        with log_path.open("ab") as logf:
            header = (
                f"\n\n========== RUN {datetime.now().isoformat()} ==========\n"
                f"case: {case_name}\n"
                f"restart: {restart_increment}\n"
                f"restart_msg: {restart_msg}\n"
                f"cmd: {docker_cmd}\n"
                f"attempt: {attempt}/{retries + 1}\n"
                f"========================================\n"
            )
            logf.write(header.encode("utf-8"))
            logf.flush()

            print(header)

            proc = subprocess.Popen(
                wsl_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            assert proc.stdout is not None

            try:
                for line in iter(proc.stdout.readline, b""):
                    if not line:
                        break
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()
                    logf.write(line)
                    logf.flush()

                if timeout is None or int(timeout) <= 0:
                    ret = proc.wait()
                else:
                    ret = proc.wait(timeout=int(timeout))

            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()
                logf.write(f"\n[timeout after {timeout}s]\n".encode())
                ret = -1

            except KeyboardInterrupt:
                proc.terminate()
                proc.wait()
                raise

        duration = time.time() - start

        if ret == 0:
            return {
                "case": case_name,
                "status": "ok",
                "out_dir": str(out_dir),
                "duration_s": duration,
                "restart_increment": restart_increment,
                "restart_msg": restart_msg,
                "backup_info": backup_info,
            }

        if attempt <= retries:
            with log_path.open("ab") as logf:
                logf.write(f"\n[retry attempt {attempt} after failure code {ret}]\n".encode())
            time.sleep(2)
            continue

        return {
            "case": case_name,
            "status": "error",
            "returncode": ret,
            "out_dir": str(out_dir),
            "duration_s": duration,
            "restart_increment": restart_increment,
            "restart_msg": restart_msg,
            "backup_info": backup_info,
        }


def gather_cases(root: Path):
    """
    If root itself looks like a case, return [root].
    Otherwise return sorted list of case subdirectories under root.
    """
    pipeline = root / "pipeline_output"
    if pipeline.exists() and pipeline.is_dir():
        vti_files = list(pipeline.glob("*.vti"))
        if vti_files:
            return [root]

    def case_sort_key(p: Path):
        try:
            return (0, int(p.name))
        except ValueError:
            return (1, p.name)

    subs = sorted([p for p in root.iterdir() if p.is_dir()], key=case_sort_key)

    cases = []
    for s in subs:
        p = s / "pipeline_output"
        if p.exists() and any(p.glob("*.vti")):
            cases.append(s)

    if not cases:
        cases = subs

    return cases


def main():
    parser = argparse.ArgumentParser(
        description="Batch run DAMASK for each case, with optional restart support"
    )

    parser.add_argument(
        "--root",
        type=str,
        default=r"D:\code\damask\image\infer_result_labels_no_boundary",
        help="Root folder containing case folders"
    )

    parser.add_argument(
        "--out",
        type=str,
        default=r"D:\code\damask\output"
    )

    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of concurrent runs. For DAMASK, 1 is recommended."
    )

    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument(
        "--timeout",
        type=int,
        default=0,
        help="Per-case timeout in seconds. 0 means no timeout."
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=0,
        help="Number of retries on failure"
    )

    parser.add_argument(
        "--restart",
        type=str,
        default="none",
        help="Restart mode: none, auto, or an integer increment such as 20"
    )

    parser.add_argument(
        "--skip-if-no-restart",
        action="store_true",
        help="When --restart auto is used, skip case if no restart file is found"
    )

    parser.add_argument(
        "--backup-hdf5-on-restart",
        action="store_true",
        help="Before restart, move existing non-restart .hdf5/.h5 files to backup folder"
    )

    args = parser.parse_args()

    root = Path(args.root)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    if not WIN_PROJECT_ROOT.exists():
        print("Project root not found:", WIN_PROJECT_ROOT)
        sys.exit(1)

    if not root.exists():
        print("Root not found:", root)
        sys.exit(1)

    if args.restart.lower() == "auto" and not HAS_H5PY:
        print("[WARN] h5py is not available. --restart auto cannot inspect restart files.")
        print("[WARN] Install h5py or use manual --restart N.")

    cases = gather_cases(root)
    if not cases:
        print("No case subfolders found under", root)
        sys.exit(1)

    print(f"Found {len(cases)} cases.")
    print(f"Parallel workers: {args.parallel}")
    print(f"Dry-run: {args.dry_run}")
    print(f"Restart mode: {args.restart}")
    print(f"Timeout: {args.timeout} seconds; 0 means no timeout")
    print(f"Root: {root}")

    results = []

    if args.parallel <= 1:
        for c in cases:
            print(f"\n[{datetime.now().isoformat()}] Running case {c.name} ...")
            res = run_case(
                case_dir=c,
                win_project_root=WIN_PROJECT_ROOT,
                out_root=out_root,
                dry_run=args.dry_run,
                timeout=args.timeout,
                retries=args.retries,
                restart_arg=args.restart,
                skip_if_no_restart=args.skip_if_no_restart,
                backup_hdf5_on_restart=args.backup_hdf5_on_restart,
            )
            print(f" -> {res['status']}")
            if "reason" in res:
                print(f"    reason: {res['reason']}")
            if "restart_msg" in res:
                print(f"    restart_msg: {res['restart_msg']}")
            results.append(res)

    else:
        max_workers = min(args.parallel, len(cases))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(
                    run_case,
                    c,
                    WIN_PROJECT_ROOT,
                    out_root,
                    args.dry_run,
                    args.timeout,
                    args.retries,
                    args.restart,
                    args.skip_if_no_restart,
                    args.backup_hdf5_on_restart,
                ): c
                for c in cases
            }

            for fut in concurrent.futures.as_completed(futures):
                c = futures[fut]
                try:
                    res = fut.result()
                except Exception as e:
                    res = {
                        "case": c.name,
                        "status": "error",
                        "error": str(e),
                    }
                print(f"[{datetime.now().isoformat()}] {c.name}: {res['status']}")
                results.append(res)

    ok = sum(1 for r in results if r.get("status") == "ok")
    err = sum(1 for r in results if r.get("status") == "error")
    skipped = sum(1 for r in results if r.get("status") in ("skipped", "dry-run"))

    print(f"\nBatch finished. ok={ok}, error={err}, skipped/dry-run={skipped}")


if __name__ == "__main__":
    main()