#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import shutil
import subprocess
import traceback
import re
from pathlib import Path
from datetime import datetime
import time
import signal
import numpy as np
from flask import Flask, request, jsonify

try:
    import h5py
    HAS_H5PY = True
except Exception:
    h5py = None
    HAS_H5PY = False


app = Flask(__name__)

APP_ROOT = Path(os.environ.get("APP_ROOT", "/app")).resolve()
DAMASK_PROJECT_ROOT = Path(os.environ.get("DAMASK_PROJECT_ROOT", str(APP_ROOT / "damask"))).resolve()

DAMASK_WEB_JOBS_ROOT = Path(
    os.environ.get("DAMASK_WEB_JOBS_ROOT", "/data/damask/web_jobs")
).resolve()

SRX_OUTPUT_ROOT = Path(
    os.environ.get("SRX_OUTPUT_ROOT", str(APP_ROOT / "inference" / "data" / "srx_output"))
).resolve()

PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "http://127.0.0.1:5000").rstrip("/")

PYTHON_EXE = os.environ.get("DAMASK_SERVICE_PYTHON_EXE", "python3")
DAMASK_GRID_EXE = os.environ.get("DAMASK_GRID_EXE", "/usr/bin/DAMASK_grid")

PIPELINE_SCRIPT = DAMASK_PROJECT_ROOT / "pipeline_from_labels.py"
PREPARE_SCRIPT = DAMASK_PROJECT_ROOT / "auto_prepare_damask_inputs_web.py"
PLOT_SCRIPT = DAMASK_PROJECT_ROOT / "polt_damask_result.py"


def write_log(log_path: Path, text: str):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8", errors="replace") as f:
        f.write(str(text))
        if not str(text).endswith("\n"):
            f.write("\n")


def tail_text(path: Path, max_lines=160, max_chars=60000):
    try:
        path = Path(path)
        if not path.exists():
            return ""
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        text = "\n".join(lines[-max_lines:])
        return text[-max_chars:]
    except Exception:
        return ""


def run_cmd(cmd, log_path: Path, cwd=None, stage="command", timeout=0):
    cmd = [str(x) for x in cmd]
    write_log(log_path, f"\n\n========== {datetime.now().isoformat()} | {stage} ==========")
    write_log(log_path, "CMD: " + " ".join(cmd))
    if cwd:
        write_log(log_path, f"CWD: {cwd}")

    with open(log_path, "ab") as logf:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=logf,
            stderr=subprocess.STDOUT,
            timeout=timeout if timeout and int(timeout) > 0 else None,
        )

    if proc.returncode != 0:
        raise RuntimeError(f"{stage} failed, returncode={proc.returncode}. See log: {log_path}")


def safe_copy(src, dst):
    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    try:
        if src.resolve() == dst.resolve():
            return
    except Exception:
        pass

    shutil.copy2(src, dst)


def read_pixel_size_json(pixel_size_json: Path):
    try:
        data = json.loads(Path(pixel_size_json).read_text(encoding="utf-8"))
        return float(data.get("um_per_pixel", data.get("pixel_size_um", 0.0298)))
    except Exception:
        return 0.0298


def damask_total_increment(cfg: dict):
    try:
        load = cfg.get("load", {}) or {}
        if "N" in load:
            return int(load["N"])
        n0 = int(load.get("N0", 20))
        n1 = int(load.get("N1", 20))
        return n0 + n1
    except Exception:
        return 40


def parse_increment_from_name(name: str):
    m = re.search(r"increment_(\d+)", str(name))
    if m:
        return int(m.group(1))
    return None


def read_damask_progress_from_files(pipeline_output_dir: Path):
    pipeline_output_dir = Path(pipeline_output_dir)
    h5_files = sorted(
        list(pipeline_output_dir.glob("*.hdf5")) + list(pipeline_output_dir.glob("*.h5")),
        key=lambda p: p.stat().st_mtime if p.exists() else 0,
        reverse=True,
    )
    h5_files = [p for p in h5_files if "restart" not in p.name.lower()]

    if not h5_files:
        return 0, None

    if not HAS_H5PY:
        return 1, h5_files[0]

    best_inc = 0
    best_file = h5_files[0]

    for h5_path in h5_files:
        nums = []
        try:
            with h5py.File(str(h5_path), "r") as h5:
                def visitor(name, obj):
                    n = parse_increment_from_name(name)
                    if n is not None:
                        nums.append(n)
                h5.visititems(visitor)
                for k in h5.keys():
                    n = parse_increment_from_name(k)
                    if n is not None:
                        nums.append(n)
        except Exception:
            continue

        if nums:
            inc = max(nums)
            if inc > best_inc:
                best_inc = inc
                best_file = h5_path

    return best_inc, best_file


def calc_npy_stats(path: Path):
    try:
        path = Path(path)
        if not path.exists():
            return {"mean": None, "std": None, "min": None, "max": None, "shape": []}

        a = np.asarray(np.load(path), dtype=float)
        return {
            "mean": float(np.nanmean(a)),
            "std": float(np.nanstd(a)),
            "min": float(np.nanmin(a)),
            "max": float(np.nanmax(a)),
            "shape": list(a.shape),
        }
    except Exception:
        return {"mean": None, "std": None, "min": None, "max": None, "shape": []}


def make_srx_url(path: Path):
    path = Path(path)
    if not path.exists():
        return None

    try:
        rel = path.relative_to(SRX_OUTPUT_ROOT).as_posix()
        return f"{PUBLIC_BASE_URL}/srx_output/{rel}"
    except Exception:
        return None


def build_damask_visualizations(output_dir: Path):
    output_dir = Path(output_dir)

    candidates = {
        "E_store_proxy_density": {
            "label": "DAMASK E_store Proxy Density",
            "npy": "E_store_proxy_density.npy",
            "png": "E_store_proxy_density.png",
            "unit": "proxy density",
        },
        "E_store_proxy_log10": {
            "label": "log10(DAMASK E_store Proxy)",
            "npy": "E_store_proxy_log10.npy",
            "png": "E_store_proxy_log10.png",
            "unit": "log10(proxy)",
        },
        "E_store_proxy_norm01": {
            "label": "DAMASK E_store Proxy Norm01",
            "npy": "E_store_proxy_norm01.npy",
            "png": "E_store_proxy_norm01.png",
            "unit": "0-1",
        },
        "E_store_proxy_raw": {
            "label": "DAMASK E_store Proxy Raw",
            "npy": "E_store_proxy_raw.npy",
            "png": "E_store_proxy_raw.png",
            "unit": "raw proxy",
        },
        "gamma_abs_sum": {
            "label": "DAMASK gamma abs sum",
            "npy": "gamma_abs_sum.npy",
            "png": "gamma_abs_sum.png",
            "unit": "gamma",
        },
        "xi_sum": {
            "label": "DAMASK xi sum",
            "npy": "xi_sum.npy",
            "png": "xi_sum.png",
            "unit": "xi",
        },
    }

    visualizations = {}

    for key, item in candidates.items():
        npy_path = output_dir / item["npy"]
        png_path = output_dir / item["png"]

        npy_url = make_srx_url(npy_path)
        png_url = make_srx_url(png_path)

        if npy_url or png_url:
            visualizations[key] = {
                "label": item["label"],
                "url": png_url,
                "png_url": png_url,
                "npy_url": npy_url,
                "npyUrl": npy_url,
                "unit": item["unit"],
                "stats": calc_npy_stats(npy_path) if npy_path.exists() else None,
            }

    return visualizations


def copy_proxy_targets_for_ca(case_dir: Path, output_dir: Path):
    case_dir = Path(case_dir)
    output_dir = Path(output_dir)

    proxy_dir = case_dir / "proxy_targets" / "final_increment"
    proxy_dir.mkdir(parents=True, exist_ok=True)

    names = [
        "E_store_proxy_density.npy",
        "E_store_proxy_log10.npy",
        "E_store_proxy_norm01.npy",
        "E_store_proxy_raw.npy",
        "gamma_abs_sum.npy",
        "xi_sum.npy",
    ]

    for name in names:
        src = output_dir / name
        if src.exists():
            shutil.copy2(src, proxy_dir / name)

def kill_processes_for_task(task_id, job_dir=None, sig=signal.SIGTERM):
    """
    在 grain_damask 容器内部，根据 task_id / job_dir 杀掉对应 DAMASK 任务。
    主要匹配：
    - DAMASK_grid
    - 调用 /app/damask/*.py 且命令行里带有该 job_dir 的 Python 进程
    """
    task_id = str(task_id)
    job_dir = str(job_dir or "")

    tokens = [task_id]
    if job_dir:
        tokens.append(job_dir)

    me = os.getpid()
    killed = []
    errors = []

    try:
        ps_text = subprocess.check_output(
            ["ps", "-eo", "pid=,args="],
            text=True,
            errors="replace",
        )
    except Exception as e:
        return [], [f"ps failed: {e}"]

    for line in ps_text.splitlines():
        line = line.strip()
        if not line:
            continue

        parts = line.split(None, 1)
        if len(parts) < 2:
            continue

        try:
            pid = int(parts[0])
        except Exception:
            continue

        args = parts[1]

        if pid == me:
            continue

        if "ps -eo" in args:
            continue

        matched_task = any(t and t in args for t in tokens)

        matched_process = (
            "DAMASK_grid" in args
            or "/app/damask/" in args
            or "pipeline_from_labels.py" in args
            or "auto_prepare_damask_inputs_web.py" in args
            or "polt_damask_result.py" in args
        )

        if not matched_task or not matched_process:
            continue

        try:
            os.kill(pid, sig)
            killed.append({
                "pid": pid,
                "signal": int(sig),
                "args": args[:500],
            })
        except ProcessLookupError:
            pass
        except Exception as e:
            errors.append(f"{pid}: {e}")

    return killed, errors


@app.route("/cancel/<task_id>", methods=["POST"])
def cancel_damask_task(task_id):
    """
    由 grain_system 调用。
    真正杀掉 grain_damask 容器内部正在跑的 DAMASK_grid。
    """
    data = request.get_json(silent=True) or {}
    job_dir = data.get("job_dir") or str(DAMASK_WEB_JOBS_ROOT / task_id)

    job_dir_path = Path(job_dir)
    try:
        job_dir_path.mkdir(parents=True, exist_ok=True)
        (job_dir_path / "cancel.requested").write_text(
            f"cancel requested at {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
            encoding="utf-8",
        )
    except Exception:
        pass

    killed_term, errors_term = kill_processes_for_task(
        task_id=task_id,
        job_dir=job_dir,
        sig=signal.SIGTERM,
    )

    time.sleep(2)

    killed_kill, errors_kill = kill_processes_for_task(
        task_id=task_id,
        job_dir=job_dir,
        sig=signal.SIGKILL,
    )

    return jsonify({
        "returncode": 0,
        "task_id": task_id,
        "job_dir": job_dir,
        "killed_term": killed_term,
        "killed_kill": killed_kill,
        "errors": errors_term + errors_kill,
    }), 200

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "ok": True,
        "service": "damask",
        "python": PYTHON_EXE,
        "damask_grid": DAMASK_GRID_EXE,
        "damask_project_root": str(DAMASK_PROJECT_ROOT),
        "web_jobs_root": str(DAMASK_WEB_JOBS_ROOT),
    })


@app.route("/run", methods=["POST"])
def run_damask():
    data = request.get_json(force=True)

    task_id = str(data["task_id"])
    username = str(data.get("username", ""))
    source_task_id = str(data.get("source_task_id", ""))
    cfg = data.get("config") or data.get("cfg") or {}

    labels_path = Path(data["labels_path"])
    pixel_size_json = Path(data["pixel_size_json"])

    job_dir = Path(data.get("job_dir") or (DAMASK_WEB_JOBS_ROOT / task_id))
    case_dir = Path(data.get("case_dir") or (job_dir / "case_0001"))
    damask_input_dir = Path(data.get("damask_input_dir") or (case_dir / "damask_input"))
    pipeline_output_dir = Path(data.get("pipeline_output_dir") or (case_dir / "pipeline_output"))
    output_dir = Path(data.get("output_dir") or (SRX_OUTPUT_ROOT / f"{task_id}_damask"))
    log_path = Path(data.get("log_path") or (job_dir / "damask_job.log"))

    try:
        if not labels_path.exists():
            return jsonify({"error": f"labels_path not found in damask container: {labels_path}"}), 400
        if not pixel_size_json.exists():
            return jsonify({"error": f"pixel_size_json not found in damask container: {pixel_size_json}"}), 400

        job_dir.mkdir(parents=True, exist_ok=True)
        case_dir.mkdir(parents=True, exist_ok=True)
        damask_input_dir.mkdir(parents=True, exist_ok=True)
        pipeline_output_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        safe_copy(labels_path, damask_input_dir / "labels.npy")
        safe_copy(pixel_size_json, damask_input_dir / "pixel_size.json")

        cfg_path = job_dir / "damask_config.json"
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)

        write_log(log_path, f"[DAMASK SERVICE] task_id={task_id}")
        write_log(log_path, f"[DAMASK SERVICE] username={username}")
        write_log(log_path, f"[DAMASK SERVICE] source_task_id={source_task_id}")
        write_log(log_path, f"[DAMASK SERVICE] job_dir={job_dir}")
        write_log(log_path, f"[DAMASK SERVICE] case_dir={case_dir}")
        write_log(log_path, f"[DAMASK SERVICE] damask_input_dir={damask_input_dir}")
        write_log(log_path, f"[DAMASK SERVICE] pipeline_output_dir={pipeline_output_dir}")
        write_log(log_path, f"[DAMASK SERVICE] output_dir={output_dir}")

        pixel_size_um = read_pixel_size_json(damask_input_dir / "pixel_size.json")
        pipeline_cfg = cfg.get("pipeline", {}) or {}

        run_cmd(
            [
                PYTHON_EXE,
                PIPELINE_SCRIPT,
                "--labels", damask_input_dir / "labels.npy",
                "--out", pipeline_output_dir,
                "--min-area", int(pipeline_cfg.get("min_area", 20)),
                "--patch-um", float(pipeline_cfg.get("patch_um", 0.213)),
                "--seed", int(pipeline_cfg.get("seed", 42)),
                "--um-per-px", float(pixel_size_um),
                "--zero-mode", pipeline_cfg.get("zero_mode", "fill"),
                "--save-patches",
            ],
            log_path=log_path,
            stage="Building geometry feature maps from labels",
        )

        run_cmd(
            [
                PYTHON_EXE,
                PREPARE_SCRIPT,
                "--root", job_dir,
                "--config-json", cfg_path,
                "--zero-mode", "auto",
            ],
            log_path=log_path,
            stage="Generating polycrystal.vti, material.yaml, load.yaml and numerics.yaml",
        )

        poly = pipeline_output_dir / "polycrystal.vti"
        material = pipeline_output_dir / "material.yaml"
        numerics = pipeline_output_dir / "numerics.yaml"
        load = pipeline_output_dir / "load.yaml"

        for p in [poly, material, numerics, load]:
            if not p.exists():
                raise FileNotFoundError(f"missing DAMASK input file: {p}")

        run_cfg = cfg.get("run", {}) or {}
        timeout = int(run_cfg.get("timeout", 0) or 0)

        run_cmd(
            [
                DAMASK_GRID_EXE,
                "--geom", poly,
                "--material", material,
                "--numerics", numerics,
                "--load", load,
            ],
            cwd=pipeline_output_dir,
            log_path=log_path,
            stage="Running DAMASK_grid",
            timeout=timeout,
        )

        current_increment, h5_path = read_damask_progress_from_files(pipeline_output_dir)
        if not h5_path or current_increment <= 0:
            log_tail = tail_text(log_path)
            extra = ""
            if "ERROR STOP non-zero div(const)" in log_tail:
                extra = (
                    "\n检测到 DAMASK: ERROR STOP non-zero div(const)。"
                    "这通常发生在很小/奇数 spectral 网格初始化阶段；"
                    "请使用更大输入图或提高 DAMASK_MIN_GRID_CELLS。"
                )
            raise RuntimeError(
                "DAMASK solver failed before writing a valid result HDF5/increment. "
                "Do not run E_store export. See damask_job.log." + extra
            )

        run_cmd(
            [
                PYTHON_EXE,
                PLOT_SCRIPT,
                "--case-dir", case_dir,
                "--out-dir", output_dir,
            ],
            log_path=log_path,
            stage="Exporting DAMASK stored-energy proxy fields",
        )

        copy_proxy_targets_for_ca(case_dir, output_dir)

        visualizations = build_damask_visualizations(output_dir)
        stats = calc_npy_stats(output_dir / "E_store_proxy_density.npy")
        total_increment = damask_total_increment(cfg)

        result_payload = {
            "task_id": task_id,
            "done": True,
            "returncode": 0,
            "solver_mode": "damask",
            "source_type": "history",
            "source_task_id": source_task_id,
            "username": username,
            "status": "done",
            "stage": "done",
            "stage_label": "DAMASK simulation finished",
            "progress": 100,
            "current_increment": current_increment or total_increment,
            "total_increment": total_increment,
            "case_dir": str(case_dir),
            "job_dir": str(job_dir),
            "damask_input_dir": str(damask_input_dir),
            "pipeline_output_dir": str(pipeline_output_dir),
            "output_dir": str(output_dir),
            "hdf5_path": str(h5_path) if h5_path else None,
            "log_path": str(log_path),
            "visualizations": visualizations,
            "vis": visualizations.get("E_store_proxy_density", {}).get("url"),
            "estore_energy_vis": visualizations.get("E_store_proxy_density", {}).get("url"),
            "log10_vis": visualizations.get("E_store_proxy_log10", {}).get("url"),
            "rank_vis": visualizations.get("E_store_proxy_norm01", {}).get("url"),
            "hotspot_vis": visualizations.get("E_store_proxy_raw", {}).get("url"),
            "estore_energy": visualizations.get("E_store_proxy_density", {}).get("npy_url"),
            "pred": visualizations.get("E_store_proxy_log10", {}).get("npy_url"),
            "pred_low": visualizations.get("E_store_proxy_norm01", {}).get("npy_url"),
            "pred_res": visualizations.get("E_store_proxy_raw", {}).get("npy_url"),
            "pred_mean": stats.get("mean"),
            "pred_std": stats.get("std"),
            "pred_min": stats.get("min"),
            "pred_max": stats.get("max"),
            "shape": stats.get("shape") or [],
            "log_tail": tail_text(log_path),
        }

        return jsonify(result_payload), 200

    except subprocess.TimeoutExpired:
        tb = traceback.format_exc()
        write_log(log_path, "\n[WORKER EXCEPTION - TIMEOUT]\n" + tb)
        return jsonify({
            "error": f"DAMASK service timeout. See log: {log_path}",
            "traceback": tb,
            "task_id": task_id,
            "status": "error",
            "stage": "error",
            "stage_label": "DAMASK service timeout",
            "progress": 100,
            "log_path": str(log_path),
            "log_tail": tail_text(log_path),
        }), 500

    except Exception as e:
        tb = traceback.format_exc()
        write_log(log_path, "\n[WORKER EXCEPTION]\n" + tb)
        return jsonify({
            "error": str(e),
            "traceback": tb,
            "task_id": task_id,
            "status": "error",
            "stage": "error",
            "stage_label": "DAMASK service failed",
            "progress": 100,
            "log_path": str(log_path),
            "log_tail": tail_text(log_path),
        }), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8002, threaded=True)