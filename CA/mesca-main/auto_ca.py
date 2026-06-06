# -*- coding: utf-8 -*-
r"""
auto_ca_from_proxy_raw.py

功能：
1) 自动扫描 D:\damask_output\<case>\proxy_targets\final_increment\E_store_proxy_raw.npy
2) 为每个 case 自动改写 MESCA/CA 的 calculation.json
3) 调用 mesca-main/main.py 运行 CA/SRX
4) 抽取关键结果到 compact-root/method/<case>/
5) 成功打包后自动删除原始 CA 大文件输出
6) 支持“批处理级 restart”：已完成 case 自动跳过；中断后重新运行同一命令即可继续
7) PowerShell 实时显示进度：case 进度、CA step、已保存帧数、当前 SRX 分数

放置位置建议：
  D:\code\CA\mesca-main\auto_ca_from_proxy_raw.py

典型运行：
  & "C:\Users\Yamiv\.conda\envs\latent_ca_starter\python.exe" "D:\code\CA\mesca-main\auto_ca_from_proxy_raw.py" `
    --damask-root "D:\damask_output" `
    --mesca-root "D:\code\CA\mesca-main" `
    --base-config "D:\code\CA\mesca-main\configs\calculation.json" `
    --out-root "D:\ca_raw_temp" `
    --compact-root "D:\ca_compact" `
    --method "proxy_raw_ca_f005" `
    --fraction-interval 0.05 `
    --stop-fraction 0.99 `
    --result-output-frequency 10 `
    --max-output-steps 10000 `
    --total-time 10000000000
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import traceback
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib.pyplot as plt
except Exception:  # matplotlib 不是必须；没有的话只是不生成 png
    plt = None


STATE_NAMES = ("N_SRX", "N_SRX_FRACTION", "N_GRAIN", "N_PT_GB")


class CAStallTimeout(RuntimeError):
    """SRX fraction 长时间没有有效增长，主动终止当前 case。"""


class CACaseTimeout(RuntimeError):
    """单个 case 总运行时间超过上限，主动终止当前 case。"""


# -----------------------------
# 基础工具
# -----------------------------
def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """原子写 JSON，避免并行监控时读到半截文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def save_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        for r in rows:
            for k in r.keys():
                if k not in keys:
                    keys.append(k)
        fieldnames = keys

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def append_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def safe_rel(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except Exception:
        return str(path)


def safe_name(name: str) -> str:
    # Windows 文件夹安全名
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name))


def find_first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


# -----------------------------
# 进度显示工具
# -----------------------------
def format_seconds(seconds: float | int | None) -> str:
    if seconds is None:
        return "--:--:--"
    seconds = max(0, int(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def progress_bar(value: float, total: float = 1.0, width: int = 24) -> str:
    if total <= 0:
        ratio = 0.0
    else:
        ratio = max(0.0, min(1.0, float(value) / float(total)))
    filled = int(round(ratio * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def print_dynamic(line: str, enabled: bool = True) -> None:
    if not enabled:
        return
    # \r 单行刷新，在 PowerShell 里可以看到实时进度；末尾空格用于覆盖上一行残留。
    print("\r" + line + " " * 8, end="", flush=True)

def progress_newline(enabled: bool = True) -> None:
    if enabled:
        print("", flush=True)


# -----------------------------
# case 扫描：严格优先找你的目标路径
# -----------------------------
def find_case_inputs(case_dir: Path, exact_estore_path: bool = True) -> dict[str, Path] | None:
    """定位单个 DAMASK case 需要的输入。

    必需：
      - proxy_targets/final_increment/E_store_proxy_raw.npy
      - labels.npy
    可选：
      - pixel_size.json
      - E_store_proxy_log10.npy
    """
    if exact_estore_path:
        e_raw = case_dir / "proxy_targets" / "final_increment" / "E_store_proxy_raw.npy"
        if not e_raw.exists():
            return None
    else:
        e_raw = find_first_existing([
            case_dir / "proxy_targets" / "final_increment" / "E_store_proxy_raw.npy",
            case_dir / "proxy_targets" / "E_store_proxy_raw.npy",
            case_dir / "pipeline_output" / "E_store_proxy_raw.npy",
            case_dir / "E_store_proxy_raw.npy",
        ])
        if e_raw is None:
            hits = list(case_dir.rglob("E_store_proxy_raw.npy"))
            e_raw = hits[0] if hits else None
        if e_raw is None:
            return None

    labels = find_first_existing([
        case_dir / "pipeline_output" / "labels.npy",
        case_dir / "input" / "labels.npy",
        case_dir / "labels.npy",
    ])
    if labels is None:
        hits = list(case_dir.rglob("labels.npy"))
        labels = hits[0] if hits else None
    if labels is None:
        return None

    pixel = find_first_existing([
        case_dir / "pipeline_output" / "pixel_size.json",
        case_dir / "input" / "pixel_size.json",
        case_dir / "pixel_size.json",
    ])
    if pixel is None:
        hits = list(case_dir.rglob("pixel_size.json"))
        pixel = hits[0] if hits else None

    e_log = find_first_existing([
        case_dir / "proxy_targets" / "final_increment" / "E_store_proxy_log10.npy",
        case_dir / "proxy_targets" / "E_store_proxy_log10.npy",
        case_dir / "pipeline_output" / "E_store_proxy_log10.npy",
        case_dir / "E_store_proxy_log10.npy",
    ])

    out = {"labels": labels, "E_store_proxy_raw": e_raw}
    if pixel is not None:
        out["pixel_size"] = pixel
    if e_log is not None:
        out["E_store_proxy_log10"] = e_log
    return out


def scan_cases(damask_root: Path, exact_estore_path: bool) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    cases: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    if not damask_root.exists():
        raise FileNotFoundError(f"damask-root 不存在: {damask_root}")

    for case_dir in sorted([p for p in damask_root.iterdir() if p.is_dir()], key=lambda p: p.name):
        inputs = find_case_inputs(case_dir, exact_estore_path=exact_estore_path)
        if inputs is None:
            skipped.append({
                "case_id": case_dir.name,
                "case_dir": str(case_dir),
                "reason": "missing required E_store_proxy_raw.npy or labels.npy",
            })
            continue

        case_id = case_dir.name
        cases.append({"case_id": case_id, "case_dir": case_dir, **inputs})

    return cases, skipped


# -----------------------------
# 图像/数组辅助
# -----------------------------
def make_gb_mask(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    gb = np.zeros(labels.shape, dtype=np.uint8)
    gb[1:, :] |= labels[1:, :] != labels[:-1, :]
    gb[:-1, :] |= labels[1:, :] != labels[:-1, :]
    gb[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    gb[:, :-1] |= labels[:, 1:] != labels[:, :-1]
    gb[labels <= 0] = 0
    return gb


def interface_mask(binary: np.ndarray) -> np.ndarray:
    b = np.asarray(binary).astype(bool)
    edge = np.zeros(b.shape, dtype=np.uint8)
    edge[1:, :] |= b[1:, :] != b[:-1, :]
    edge[:-1, :] |= b[1:, :] != b[:-1, :]
    edge[:, 1:] |= b[:, 1:] != b[:, :-1]
    edge[:, :-1] |= b[:, 1:] != b[:, :-1]
    return edge


def grain_boundary_within_mask(grain: np.ndarray, mask: np.ndarray) -> np.ndarray:
    g = np.asarray(grain)
    m = np.asarray(mask).astype(bool)
    edge = np.zeros(g.shape, dtype=np.uint8)

    diff = (g[1:, :] != g[:-1, :]) & m[1:, :] & m[:-1, :]
    edge[1:, :] |= diff
    edge[:-1, :] |= diff

    diff = (g[:, 1:] != g[:, :-1]) & m[:, 1:] & m[:, :-1]
    edge[:, 1:] |= diff
    edge[:, :-1] |= diff
    return edge


def normalize_log10_from_raw(raw_path: Path, out_path: Path) -> None:
    arr = np.load(raw_path)
    positive = arr[np.isfinite(arr) & (arr > 0)]
    eps = float(np.nanmin(positive)) * 1e-6 if positive.size else 1e-30
    log_arr = np.log10(np.clip(arr.astype(np.float64), eps, None)).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, log_arr)


def plot_selected_frame(out_path: Path, srx_mask: np.ndarray, original_gb: np.ndarray,
                        srx_interface: np.ndarray, recr_gb: np.ndarray) -> None:
    if plt is None:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h, w = srx_mask.shape
    img = np.ones((h, w, 3), dtype=np.float32)
    # 为了论文/检查方便，这里固定颜色。若你不想要 png，可加 --no-png。
    img[srx_mask.astype(bool)] = np.array([0.25, 0.72, 0.25], dtype=np.float32)
    img[original_gb.astype(bool)] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    img[recr_gb.astype(bool)] = np.array([0.0, 0.35, 0.0], dtype=np.float32)
    img[srx_interface.astype(bool)] = np.array([1.0, 0.55, 0.0], dtype=np.float32)
    plt.imsave(out_path, img)


def plot_mask_png(out_path: Path, srx_mask: np.ndarray) -> None:
    if plt is None:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = np.ones((*srx_mask.shape, 3), dtype=np.float32)
    img[srx_mask.astype(bool)] = np.array([0.25, 0.72, 0.25], dtype=np.float32)
    plt.imsave(out_path, img)


# -----------------------------
# config 改写 + 调用 MESCA
# -----------------------------
def prepare_config(base_config: Path, work_config: Path, case_inputs: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    cfg = read_json(base_config)

    # 每个 case 可以共用 project_name；由于 raw 输出目录按 case 隔离，不会互相覆盖。
    # 如果你希望文件名前缀带 case，可以打开下面一行。
    # cfg["project_name"] = safe_name(f"{args.method}_{case_inputs['case_id']}")

    di = cfg.setdefault("damask_input", {})
    di["labels_file"] = str(Path(case_inputs["labels"]))
    if "pixel_size" in case_inputs:
        di["pixel_size_file"] = str(Path(case_inputs["pixel_size"]))

    de = di.setdefault("deformation_energy", {})
    de["enabled"] = True
    de["file"] = str(Path(case_inputs["E_store_proxy_raw"]))
    de.setdefault("field_name", "stored_energy")

    cs = cfg.setdefault("calculation_settings", {})
    cs["result_output_frequency"] = int(args.result_output_frequency)
    cs["max_output_steps"] = int(args.max_output_steps)
    cs["stop_srx_fraction"] = float(args.stop_fraction)
    cs["output_variables"] = list(STATE_NAMES)

    loadcases = cfg.setdefault("loadcases", [])
    if not loadcases:
        raise ValueError("base-config 中缺少 loadcases，CA 无法运行")

    # 当前 mesca-main 的 SRX_SOLVER 只读取 primaryLoadcase，通常就是第一个 loadcase。
    if args.total_time is not None:
        loadcases[0]["total_time"] = float(args.total_time)
    if args.temperature is not None:
        loadcases[0]["temperature"] = float(args.temperature)

    write_json(work_config, cfg)
    return cfg


def run_mesca(work_config: Path, raw_case_root: Path, args: argparse.Namespace, log_path: Path,
              labels_for_progress: np.ndarray | None = None,
              project_name: str = "",
              case_id: str = "",
              case_no: int = 0,
              case_total: int = 0,
              progress_state_path: Path | None = None) -> int:
    raw_case_root.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(args.python_exe),
        "-u",  # 关闭子进程 stdout 缓冲，保证 PowerShell 可以实时看到进度
        str(args.mesca_root / "main.py"),
        "--config", str(work_config),
        "--output-dir", str(raw_case_root),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(args.mesca_root) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"

    step_re = re.compile(r"current\s+STEP\s*:\s*(\d+)", re.IGNORECASE)
    current_step: int | None = None
    last_print_t = 0.0
    last_print_step: int | None = None
    last_saved_frames = -1
    latest_fraction: float | None = None
    saved_frames = 0
    started = time.time()
    best_fraction_for_timeout: float | None = None
    last_fraction_improve_t = started
    last_fraction_improve_step: int | None = None

    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write("[CMD] " + " ".join(cmd) + "\n")
        log.write(f"[CWD] {args.mesca_root}\n")
        log.flush()

        proc = subprocess.Popen(
            cmd,
            cwd=str(args.mesca_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def terminate_proc_for_timeout(reason: str) -> None:
            log.write("\n[TIMEOUT] " + reason + "\n")
            log.flush()
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        def refresh_progress(force: bool = False) -> None:
            nonlocal last_print_t, last_print_step, last_saved_frames, latest_fraction, saved_frames
            nonlocal best_fraction_for_timeout, last_fraction_improve_t, last_fraction_improve_step

            now = time.time()
            step_changed_enough = (
                current_step is not None
                and last_print_step is not None
                and abs(current_step - last_print_step) >= int(args.progress_every_steps)
            )
            should_probe = force or ((now - last_print_t) >= float(args.progress_interval_sec)) or step_changed_enough
            if not should_probe:
                return

            info = latest_fraction_from_raw(raw_case_root, project_name, labels_for_progress)
            saved_frames = int(info.get("saved_frames") or 0)
            if info.get("latest_fraction") is not None:
                latest_fraction = float(info["latest_fraction"])

            frac_value = float(latest_fraction) if latest_fraction is not None else 0.0
            state = {
                "case_id": case_id,
                "case_no": case_no,
                "case_total": case_total,
                "status": "running",
                "step": current_step,
                "saved_frames": saved_frames,
                "latest_fraction": latest_fraction,
                "stop_fraction": float(args.stop_fraction),
                "elapsed_sec": now - started,
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "raw_dir": str(info.get("raw_dir") or ""),
            }
            if progress_state_path is not None:
                try:
                    atomic_write_json(progress_state_path, state)
                except Exception:
                    pass

            # ---- 自动跳过保护 ----
            # 1) case 总超时：无论 SRX 是否增长，只要单个 case 跑太久就终止。
            case_timeout_sec = max(0.0, float(getattr(args, "case_timeout_min", 0.0) or 0.0) * 60.0)
            if case_timeout_sec > 0 and (now - started) >= case_timeout_sec:
                reason = (
                    f"case runtime timeout: elapsed={format_seconds(now - started)}, "
                    f"limit={format_seconds(case_timeout_sec)}, step={current_step}, "
                    f"fraction={latest_fraction}"
                )
                terminate_proc_for_timeout(reason)
                raise CACaseTimeout(reason)

            # 2) SRX 停滞超时：超过 warmup step 后，SRX 分数长期没有超过 min_delta 的提升就终止。
            stall_timeout_sec = max(0.0, float(getattr(args, "stall_timeout_min", 0.0) or 0.0) * 60.0)
            warmup_steps = int(getattr(args, "stall_warmup_steps", 0) or 0)
            stall_min_delta = float(getattr(args, "stall_min_delta", 1e-4) or 0.0)
            monitor_ready = (stall_timeout_sec > 0 and current_step is not None and int(current_step) >= warmup_steps)
            if monitor_ready:
                frac_now = float(latest_fraction) if latest_fraction is not None else 0.0
                if best_fraction_for_timeout is None:
                    best_fraction_for_timeout = frac_now
                    last_fraction_improve_t = now
                    last_fraction_improve_step = current_step
                elif frac_now > best_fraction_for_timeout + stall_min_delta:
                    best_fraction_for_timeout = frac_now
                    last_fraction_improve_t = now
                    last_fraction_improve_step = current_step
                elif (now - last_fraction_improve_t) >= stall_timeout_sec:
                    reason = (
                        f"SRX stall timeout: no fraction improvement > {stall_min_delta:g} for "
                        f"{format_seconds(now - last_fraction_improve_t)} after warmup_step={warmup_steps}; "
                        f"step={current_step}, last_improve_step={last_fraction_improve_step}, "
                        f"best_fraction={best_fraction_for_timeout}, latest_fraction={latest_fraction}"
                    )
                    if progress_state_path is not None:
                        try:
                            atomic_write_json(progress_state_path, {**state, "status": "timeout_stalled", "error": reason})
                        except Exception:
                            pass
                    terminate_proc_for_timeout(reason)
                    raise CAStallTimeout(reason)

            should_print = bool(args.progress) and (force or saved_frames != last_saved_frames or should_probe)
            if not should_print:
                last_print_t = now
                last_print_step = current_step
                last_saved_frames = saved_frames
                return

            frac_text = "--"
            if latest_fraction is not None:
                frac_text = f"{latest_fraction:.4f}/{args.stop_fraction:.4f}"

            step_text = str(current_step) if current_step is not None else "--"
            prefix = f"[RUN {case_no}/{case_total}] {case_id}"
            line = (
                f"{prefix} | step={step_text} | saved={saved_frames} | "
                f"SRX={frac_text} {progress_bar(frac_value, args.stop_fraction)} | "
                f"elapsed={format_seconds(now - started)}"
            )
            print_dynamic(line, enabled=True)
            last_print_t = now
            last_print_step = current_step
            last_saved_frames = saved_frames

        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                log.flush()

                m = step_re.search(line)
                if m:
                    try:
                        current_step = int(m.group(1))
                    except Exception:
                        pass

                if args.show_mesca_log:
                    progress_newline(args.progress)
                    print("[MESCA] " + line.rstrip(), flush=True)

                refresh_progress(force=False)

            rc = proc.wait()
            refresh_progress(force=True)
            progress_newline(args.progress)
            return int(rc)
        except KeyboardInterrupt:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            progress_newline(args.progress)
            raise

def find_raw_output_dir(raw_case_root: Path, project_name: str) -> Path | None:
    if not raw_case_root.exists():
        return None

    npy_hits = list(raw_case_root.rglob(f"{project_name}_step*_N_SRX_FRACTION.npy"))
    if npy_hits:
        return sorted(npy_hits, key=lambda p: p.stat().st_mtime, reverse=True)[0].parent

    npy_hits = list(raw_case_root.rglob("*_step*_N_SRX_FRACTION.npy"))
    if npy_hits:
        return sorted(npy_hits, key=lambda p: p.stat().st_mtime, reverse=True)[0].parent

    return None


# -----------------------------
# 结果收集和压缩保存
# -----------------------------
def parse_time_file(raw_dir: Path, project_name: str) -> dict[int, dict[str, float]]:
    candidates = [raw_dir / f"{project_name}_time.txt"] + sorted(raw_dir.glob("*_time.txt"))
    path = find_first_existing(candidates)
    mapping: dict[int, dict[str, float]] = {}
    if path is None:
        return mapping

    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            save_step = int(parts[0])
            t = float(parts[1])
            frac = float(parts[2])
        except Exception:
            continue
        mapping[save_step] = {"time": t, "fraction_from_time_file": frac}
    return mapping


def collect_frame_records(raw_dir: Path, project_name: str, labels: np.ndarray) -> list[dict[str, Any]]:
    time_map = parse_time_file(raw_dir, project_name)
    records: list[dict[str, Any]] = []
    valid = labels > 0 if labels is not None else None

    files = sorted(raw_dir.glob(f"{project_name}_step*_N_SRX_FRACTION.npy"))
    if not files:
        files = sorted(raw_dir.glob("*_step*_N_SRX_FRACTION.npy"))

    pattern = re.compile(r"_step(\d+)_N_SRX_FRACTION\.npy$")
    for path in files:
        m = pattern.search(path.name)
        if not m:
            continue
        save_step = int(m.group(1))
        srx_fraction = np.load(path)

        if valid is not None and valid.shape == srx_fraction.shape and np.any(valid):
            frac = float(np.mean(srx_fraction[valid] > 0.5))
            mean_frac = float(np.mean(srx_fraction[valid]))
        else:
            frac = float(np.mean(srx_fraction > 0.5))
            mean_frac = float(np.mean(srx_fraction))

        rec: dict[str, Any] = {
            "save_step": save_step,
            "actual_fraction": frac,
            "mean_srx_fraction": mean_frac,
            "N_SRX_FRACTION": path,
        }
        rec.update(time_map.get(save_step, {}))

        # 尝试用同一个前缀找其他输出变量
        prefix = path.name[: path.name.rfind("_N_SRX_FRACTION.npy")]
        for name in ("N_SRX", "N_GRAIN", "N_PT_GB"):
            p = raw_dir / f"{prefix}_{name}.npy"
            if p.exists():
                rec[name] = p

        records.append(rec)

    records.sort(key=lambda r: int(r["save_step"]))
    return records


def latest_fraction_from_raw(raw_case_root: Path, project_name: str, labels: np.ndarray | None) -> dict[str, Any]:
    """从已经写出的 N_SRX_FRACTION.npy 估算当前 CA 进度。

    这个函数不要求 MESCA 主程序额外支持进度条；只要它按 result_output_frequency
    保存 npy，本脚本就能读最新一帧并显示实际 SRX fraction。
    """
    raw_dir = find_raw_output_dir(raw_case_root, project_name)
    if raw_dir is None:
        return {"saved_frames": 0, "latest_step": None, "latest_fraction": None, "raw_dir": None}

    records = collect_frame_records(raw_dir, project_name, labels if labels is not None else np.array([]))
    if not records:
        return {"saved_frames": 0, "latest_step": None, "latest_fraction": None, "raw_dir": raw_dir}

    latest = records[-1]
    return {
        "saved_frames": len(records),
        "latest_step": int(latest["save_step"]),
        "latest_fraction": float(latest["actual_fraction"]),
        "raw_dir": raw_dir,
    }


def target_fractions(interval: float, stop_fraction: float) -> list[float]:
    if interval <= 0:
        raise ValueError("fraction-interval 必须 > 0")

    vals: list[float] = []
    n = int(math.floor(stop_fraction / interval + 1e-9))
    for i in range(1, n + 1):
        vals.append(round(i * interval, 6))
    if not vals or abs(vals[-1] - stop_fraction) > 1e-9:
        vals.append(round(stop_fraction, 6))
    return vals


def select_records(records: list[dict[str, Any]], targets: list[float]) -> list[dict[str, Any]]:
    if not records:
        return []

    max_frac = max(float(r["actual_fraction"]) for r in records)
    selected: list[dict[str, Any]] = []
    used: set[tuple[float, int]] = set()

    for target in targets:
        # 如果这个 target 明显超过当前模拟最大分数，则不强行选。
        if target > max_frac + 0.01:
            continue
        best = min(records, key=lambda r: abs(float(r["actual_fraction"]) - target))
        key = (float(target), int(best["save_step"]))
        if key in used:
            continue
        used.add(key)
        row = dict(best)
        row["target_fraction"] = float(target)
        row["abs_error"] = abs(float(best["actual_fraction"]) - float(target))
        selected.append(row)

    return selected


def raw_output_looks_complete(raw_dir: Path, project_name: str, labels: np.ndarray, stop_fraction: float) -> bool:
    records = collect_frame_records(raw_dir, project_name, labels)
    if not records:
        return False
    max_frac = max(float(r["actual_fraction"]) for r in records)
    return max_frac >= float(stop_fraction) * 0.995


def pack_case(case: dict[str, Any], cfg: dict[str, Any], raw_dir: Path,
              compact_case_dir: Path, args: argparse.Namespace,
              compact_method_root: Path) -> dict[str, Any]:
    compact_case_dir.mkdir(parents=True, exist_ok=True)
    input_dir = compact_case_dir / "input"
    kinetics_dir = compact_case_dir / "kinetics"
    frames_dir = compact_case_dir / "frames"
    input_dir.mkdir(parents=True, exist_ok=True)
    kinetics_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    project_name = str(cfg.get("project_name") or args.base_config.stem)

    labels_src = Path(case["labels"])
    e_raw_src = Path(case["E_store_proxy_raw"])
    labels = np.load(labels_src)
    original_gb = make_gb_mask(labels)

    # 保存必要输入，方便以后训练 surrogate 或复现实验
    shutil.copy2(labels_src, input_dir / "labels.npy")
    shutil.copy2(e_raw_src, input_dir / "E_store_proxy_raw.npy")
    if "pixel_size" in case and Path(case["pixel_size"]).exists():
        shutil.copy2(case["pixel_size"], input_dir / "pixel_size.json")
    if "E_store_proxy_log10" in case and Path(case["E_store_proxy_log10"]).exists():
        shutil.copy2(case["E_store_proxy_log10"], input_dir / "E_store_proxy_log10.npy")
    else:
        normalize_log10_from_raw(e_raw_src, input_dir / "E_store_proxy_log10.npy")
    np.save(input_dir / "original_gb_mask.npy", original_gb.astype(np.uint8))

    write_json(input_dir / "config_used.json", cfg)
    write_json(input_dir / "input_meta.json", {
        "case_id": case["case_id"],
        "source_case_dir": str(case["case_dir"]),
        "source_labels": str(labels_src),
        "source_E_store_proxy_raw": str(e_raw_src),
    })

    records = collect_frame_records(raw_dir, project_name, labels)
    if not records:
        raise RuntimeError(f"没有在 raw 输出目录中找到 N_SRX_FRACTION: {raw_dir}")

    temperature = ""
    try:
        temperature = cfg.get("loadcases", [{}])[0].get("temperature", "")
    except Exception:
        pass

    curve_rows: list[dict[str, Any]] = []
    for r in records:
        curve_rows.append({
            "case_id": case["case_id"],
            "save_step": r["save_step"],
            "time": r.get("time", ""),
            "temperature": temperature,
            "srx_fraction": r["actual_fraction"],
            "mean_srx_fraction": r["mean_srx_fraction"],
        })
    save_csv(
        kinetics_dir / "fraction_curve.csv",
        curve_rows,
        ["case_id", "save_step", "time", "temperature", "srx_fraction", "mean_srx_fraction"],
    )

    selected = select_records(records, target_fractions(args.fraction_interval, args.stop_fraction))
    if not selected:
        # 至少保留最后一帧，避免该 case 彻底没有关键结果。
        last = dict(records[-1])
        last["target_fraction"] = float(last["actual_fraction"])
        last["abs_error"] = 0.0
        selected = [last]

    saved_frame_dirs: dict[int, Path] = {}
    selected_rows: list[dict[str, Any]] = []
    frame_rows_for_index: list[dict[str, Any]] = []

    for row in selected:
        save_step = int(row["save_step"])
        actual = float(row["actual_fraction"])
        frame_dir = saved_frame_dirs.get(save_step)

        if frame_dir is None:
            frame_name = f"step{save_step:04d}_actual{actual:.6f}"
            frame_dir = frames_dir / frame_name
            frame_dir.mkdir(parents=True, exist_ok=True)
            saved_frame_dirs[save_step] = frame_dir

            arrays: dict[str, np.ndarray] = {}
            srx_fraction = np.load(row["N_SRX_FRACTION"]).astype(np.float32)
            srx_mask = (srx_fraction > 0.5).astype(np.uint8)
            arrays["N_SRX_FRACTION"] = srx_fraction
            arrays["srx_mask"] = srx_mask
            arrays["original_gb_mask"] = original_gb.astype(np.uint8)

            for name in ("N_SRX", "N_GRAIN", "N_PT_GB"):
                if name in row and Path(row[name]).exists():
                    arrays[name] = np.load(row[name])

            if "N_GRAIN" in arrays:
                recr_gb = grain_boundary_within_mask(arrays["N_GRAIN"], srx_mask)
            else:
                recr_gb = np.zeros_like(srx_mask, dtype=np.uint8)
            srx_int = interface_mask(srx_mask)
            arrays["srx_interface_mask"] = srx_int.astype(np.uint8)
            arrays["recrystallized_gb_mask"] = recr_gb.astype(np.uint8)

            # 关键结果 1：直接可作为形貌 surrogate 的目标
            np.save(frame_dir / "srx_map.npy", srx_mask.astype(np.uint8))
            # 关键结果 2：保留全部必要状态，压缩存储
            np.savez_compressed(frame_dir / "frame_state.npz", **arrays)
            write_json(frame_dir / "frame_meta.json", {
                "case_id": case["case_id"],
                "save_step": save_step,
                "time": row.get("time", ""),
                "target_fraction": row.get("target_fraction", ""),
                "actual_fraction": actual,
                "mean_srx_fraction": row.get("mean_srx_fraction", ""),
                "contains": list(arrays.keys()),
            })

            if not args.no_png:
                plot_selected_frame(frame_dir / "srx_overlay.png", srx_mask, original_gb, srx_int, recr_gb)
                plot_mask_png(frame_dir / "srx_mask.png", srx_mask)

        srow = {
            "case_id": case["case_id"],
            "target_fraction": row["target_fraction"],
            "actual_fraction": row["actual_fraction"],
            "abs_error": row["abs_error"],
            "save_step": save_step,
            "time": row.get("time", ""),
            "temperature": temperature,
            "frame_dir": safe_rel(frame_dir, compact_method_root),
            "srx_map_path": safe_rel(frame_dir / "srx_map.npy", compact_method_root),
            "frame_state_npz": safe_rel(frame_dir / "frame_state.npz", compact_method_root),
            "labels_path": safe_rel(input_dir / "labels.npy", compact_method_root),
            "estore_raw_path": safe_rel(input_dir / "E_store_proxy_raw.npy", compact_method_root),
            "estore_log10_path": safe_rel(input_dir / "E_store_proxy_log10.npy", compact_method_root),
        }
        selected_rows.append(srow)
        frame_rows_for_index.append(srow)

    cols = [
        "case_id", "target_fraction", "actual_fraction", "abs_error", "save_step", "time", "temperature",
        "frame_dir", "srx_map_path", "frame_state_npz", "labels_path", "estore_raw_path", "estore_log10_path",
    ]
    save_csv(compact_case_dir / "selected_frames.csv", selected_rows, cols)
    save_csv(compact_case_dir / "frame_meta.csv", selected_rows, cols)

    max_frac = max(float(r["actual_fraction"]) for r in records)
    summary = {
        "case_id": case["case_id"],
        "status": "ok",
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_saved_solver_frames": len(records),
        "n_target_rows": len(selected_rows),
        "n_unique_selected_frames": len(saved_frame_dirs),
        "max_fraction": max_frac,
        "fraction_interval": args.fraction_interval,
        "stop_fraction": args.stop_fraction,
        "compact_case_dir": str(compact_case_dir),
        "raw_output_dir": str(raw_dir),
    }
    write_json(compact_case_dir / "case_summary.json", summary)
    return {"summary": summary, "frame_rows": frame_rows_for_index, "curve_rows": curve_rows}


# -----------------------------
# 命令行参数 + 主流程
# -----------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="自动扫描 DAMASK case 的 proxy_targets/final_increment/E_store_proxy_raw.npy 并批量运行 MESCA/CA。"
    )
    p.add_argument("--damask-root", type=Path, default=Path(r"D:\damask_output"))
    p.add_argument("--mesca-root", type=Path, default=None, help="mesca-main 根目录；默认是本脚本所在目录")
    p.add_argument("--base-config", type=Path, default=None, help="基础 calculation.json；默认 mesca-root/configs/calculation.json")
    p.add_argument("--out-root", type=Path, default=Path(r"D:\ca_raw_temp"), help="临时原始 CA 输出目录，成功后会删除对应 case")
    p.add_argument("--compact-root", type=Path, default=Path(r"D:\ca_compact"), help="关键结果保存根目录")
    p.add_argument("--method", required=True, help="本次批处理名称，例如 proxy_raw_ca_f005")
    p.add_argument("--parallel", type=int, default=1, help="并行运行的 case 数；默认 1。建议先用 2 或 3 测试")
    p.add_argument("--parallel-status-interval-sec", type=float, default=5.0,
                   help="parallel>1 时主进程刷新总进度的间隔；默认 5 秒")

    p.add_argument("--fraction-interval", type=float, default=0.05, help="按 SRX 分数抽帧间隔；0.05 表示 5%% 一帧")
    p.add_argument("--stop-fraction", type=float, default=0.99, help="达到该 SRX 分数后停止")
    p.add_argument("--result-output-frequency", type=int, default=10)
    p.add_argument("--max-output-steps", type=int, default=10000)
    p.add_argument("--case-timeout-min", type=float, default=0.0,
                   help="单个 case 最大运行分钟数；0 表示关闭。例如 60 表示单 case 超过 60 分钟就终止并跳过")
    p.add_argument("--stall-timeout-min", type=float, default=0.0,
                   help="SRX 分数停滞超时分钟数；0 表示关闭。例如 15 表示超过 warmup 后 15 分钟没有增长就终止并跳过")
    p.add_argument("--stall-warmup-steps", type=int, default=250,
                   help="SRX 停滞检测的预热 step；默认 250，避免刚开始还没形核就误杀")
    p.add_argument("--stall-min-delta", type=float, default=1e-4,
                   help="判定 SRX 有效增长的最小增量；默认 1e-4")
    p.add_argument("--skip-timeout-status", action="store_true",
                   help="下次运行时也跳过 case_summary.json 中 status=timeout_stalled/case_timeout 的 case")
    p.add_argument("--total-time", type=float, default=None, help="覆盖 config 第一个 loadcase 的 total_time")
    p.add_argument("--temperature", type=float, default=None, help="覆盖 config 第一个 loadcase 的 temperature，单位 K")

    p.add_argument("--start", type=int, default=0, help="从扫描结果的第几个 case 开始")
    p.add_argument("--limit", type=int, default=None, help="最多跑多少个 case，用于测试")
    p.add_argument("--python-exe", type=Path, default=Path(sys.executable))

    p.add_argument("--loose-search", action="store_true", help="不严格限制 E_store 路径；找不到标准路径时 rglob 搜索")
    p.add_argument("--force", action="store_true", help="即使 case_summary.json 显示 ok，也强制重跑")
    p.add_argument("--no-cleanup-original", action="store_true", help="成功打包后不删除 raw CA 输出")
    p.add_argument("--no-cleanup-work", action="store_true", help="成功后不删除 _work/<case> 临时 config")
    p.add_argument("--no-png", action="store_true", help="不生成 srx_overlay.png / srx_mask.png")
    p.add_argument("--no-reuse-complete-raw", action="store_true",
                   help="关闭默认行为：不复用已完整 raw 输出，始终按 case_summary 判断是否重跑")
    p.add_argument("--keep-incomplete-raw-before-rerun", action="store_true",
                   help="关闭默认行为：发现未完成 raw 输出时，重跑前不删除它")

    p.add_argument("--no-progress", dest="progress", action="store_false",
                   help="关闭 PowerShell 单行动态进度显示")
    p.set_defaults(progress=True)
    p.add_argument("--progress-every-steps", type=int, default=100,
                   help="CA step 至少变化多少才强制刷新一次进度；默认 100")
    p.add_argument("--progress-interval-sec", type=float, default=2.0,
                   help="即使 step 变化不大，也每隔多少秒刷新一次进度；默认 2 秒")
    p.add_argument("--show-mesca-log", action="store_true",
                   help="同时把 MESCA 原始输出打印到屏幕；默认只写入 run_live.log，不刷屏")
    return p


def main_serial(args: argparse.Namespace) -> int:
    args.mesca_root = args.mesca_root or Path(__file__).resolve().parent
    args.base_config = args.base_config or (args.mesca_root / "configs" / "calculation.json")

    args.damask_root = args.damask_root.resolve()
    args.mesca_root = args.mesca_root.resolve()
    args.base_config = args.base_config.resolve()
    args.out_root = args.out_root.resolve()
    args.compact_root = args.compact_root.resolve()

    if not (args.mesca_root / "main.py").exists():
        raise FileNotFoundError(f"mesca-root 下找不到 main.py: {args.mesca_root}")
    if not args.base_config.exists():
        raise FileNotFoundError(f"base-config 不存在: {args.base_config}")

    compact_method_root = args.compact_root / safe_name(args.method)
    raw_method_root = args.out_root / safe_name(args.method)
    work_root = compact_method_root / "_work"
    compact_method_root.mkdir(parents=True, exist_ok=True)
    raw_method_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    cases, skipped = scan_cases(args.damask_root, exact_estore_path=(not args.loose_search))
    selected_cases = cases[args.start:]
    if args.limit is not None:
        selected_cases = selected_cases[:args.limit]

    save_csv(compact_method_root / "skipped_scan_cases.csv", skipped, ["case_id", "case_dir", "reason"])
    write_json(compact_method_root / "run_config.json", {
        "method": args.method,
        "damask_root": str(args.damask_root),
        "mesca_root": str(args.mesca_root),
        "base_config": str(args.base_config),
        "out_root": str(args.out_root),
        "compact_root": str(args.compact_root),
        "fraction_interval": args.fraction_interval,
        "stop_fraction": args.stop_fraction,
        "result_output_frequency": args.result_output_frequency,
        "max_output_steps": args.max_output_steps,
        "case_timeout_min": args.case_timeout_min,
        "stall_timeout_min": args.stall_timeout_min,
        "stall_warmup_steps": args.stall_warmup_steps,
        "stall_min_delta": args.stall_min_delta,
        "skip_timeout_status": args.skip_timeout_status,
        "total_time": args.total_time,
        "temperature": args.temperature,
        "progress": args.progress,
        "progress_every_steps": args.progress_every_steps,
        "progress_interval_sec": args.progress_interval_sec,
        "show_mesca_log": args.show_mesca_log,
        "start": args.start,
        "limit": args.limit,
        "created_or_updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

    print(f"[SCAN] usable cases = {len(cases)} | skipped = {len(skipped)}")
    print(f"[INFO] selected cases = {len(selected_cases)} | start = {args.start} | limit = {args.limit}")
    print(f"[INFO] compact_method_root = {compact_method_root}")
    print(f"[INFO] raw_method_root = {raw_method_root}")
    print(f"[INFO] progress = {args.progress} | progress_every_steps = {args.progress_every_steps} | interval = {args.progress_interval_sec}s")
    print(f"[INFO] restart rule: skip status=ok unless --force")

    frame_index_cols = [
        "case_id", "target_fraction", "actual_fraction", "abs_error", "save_step", "time", "temperature",
        "frame_dir", "srx_map_path", "frame_state_npz", "labels_path", "estore_raw_path", "estore_log10_path",
    ]
    curve_index_cols = ["case_id", "save_step", "time", "temperature", "srx_fraction", "mean_srx_fraction"]
    case_index_rows: list[dict[str, Any]] = []

    for local_i, case in enumerate(selected_cases):
        global_i = args.start + local_i
        case_id = str(case["case_id"])
        case_name = safe_name(case_id)
        compact_case_dir = compact_method_root / case_name
        raw_case_root = raw_method_root / case_name
        work_case_dir = work_root / case_name
        work_config = work_case_dir / "calculation.json"
        run_log = compact_case_dir / "run_live.log"

        compact_case_dir.mkdir(parents=True, exist_ok=True)
        work_case_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 80)
        print(f"[CASE] {local_i + 1}/{len(selected_cases)}  scanned_index={global_i + 1}/{len(cases)}  {case_id}")
        print(f"[E] {case['E_store_proxy_raw']}")

        summary_path = compact_case_dir / "case_summary.json"
        if summary_path.exists() and not args.force:
            try:
                old = read_json(summary_path)
                old_status = str(old.get("status"))
                skip_timeout = bool(getattr(args, "skip_timeout_status", False)) and old_status in {"timeout_stalled", "case_timeout"}
                if old_status == "ok" or skip_timeout:
                    print(f"[SKIP] 已完成或已超时跳过: {summary_path} | status={old_status}")
                    case_index_rows.append({
                        "case_id": case_id,
                        "status": "skipped_" + old_status,
                        "compact_case_dir": safe_rel(compact_case_dir, compact_method_root),
                        "max_fraction": old.get("max_fraction", ""),
                        "n_unique_selected_frames": old.get("n_unique_selected_frames", ""),
                        "n_target_rows": old.get("n_target_rows", ""),
                    })
                    continue
            except Exception:
                pass

        try:
            cfg = prepare_config(args.base_config, work_config, case, args)
            shutil.copy2(work_config, compact_case_dir / "calculation.json")
            project_name = str(cfg.get("project_name") or args.base_config.stem)
            labels_for_check = np.load(case["labels"])

            # restart 辅助：如果上次 CA 已跑完但没来得及 pack，这次直接 pack，不重跑。
            raw_output_dir = find_raw_output_dir(raw_case_root, project_name)
            if raw_output_dir is not None and not args.no_reuse_complete_raw:
                if raw_output_looks_complete(raw_output_dir, project_name, labels_for_check, args.stop_fraction):
                    print(f"[RESUME] 发现完整 raw 输出，直接打包: {raw_output_dir}")
                else:
                    print(f"[RESUME] 发现未完整 raw 输出: {raw_output_dir}")
                    if not args.keep_incomplete_raw_before_rerun:
                        shutil.rmtree(raw_case_root, ignore_errors=True)
                        print(f"[CLEANUP] 删除未完成 raw，准备重跑: {raw_case_root}")
                    raw_output_dir = None

            if raw_output_dir is None:
                rc = run_mesca(
                    work_config,
                    raw_case_root,
                    args,
                    run_log,
                    labels_for_progress=labels_for_check,
                    project_name=project_name,
                    case_id=case_id,
                    case_no=local_i + 1,
                    case_total=len(selected_cases),
                    progress_state_path=compact_case_dir / "progress_state.json",
                )
                if rc != 0:
                    raise RuntimeError(f"MESCA failed with return code {rc}. See {run_log}")
                raw_output_dir = find_raw_output_dir(raw_case_root, project_name)
                if raw_output_dir is None:
                    raise RuntimeError(f"MESCA 结束但找不到 N_SRX_FRACTION 输出: {raw_case_root}")

            print(f"[PACK] 提取关键结果: {raw_output_dir}")
            packed = pack_case(case, cfg, raw_output_dir, compact_case_dir, args, compact_method_root)
            append_csv(compact_method_root / "frame_index.csv", packed["frame_rows"], frame_index_cols)
            append_csv(compact_method_root / "curve_index.csv", packed["curve_rows"], curve_index_cols)

            case_index_rows.append({
                "case_id": case_id,
                "status": "ok",
                "compact_case_dir": safe_rel(compact_case_dir, compact_method_root),
                "max_fraction": packed["summary"]["max_fraction"],
                "n_unique_selected_frames": packed["summary"]["n_unique_selected_frames"],
                "n_target_rows": packed["summary"]["n_target_rows"],
            })
            print(
                f"[DONE] {case_id} | max_fraction={packed['summary']['max_fraction']:.6f} | "
                f"unique_frames={packed['summary']['n_unique_selected_frames']}"
            )

            if not args.no_cleanup_original and raw_case_root.exists():
                shutil.rmtree(raw_case_root, ignore_errors=True)
                print(f"[CLEANUP] removed raw output: {raw_case_root}")
            if (not args.no_cleanup_work) and work_case_dir.exists():
                shutil.rmtree(work_case_dir, ignore_errors=True)

        except KeyboardInterrupt:
            print("\n[INTERRUPTED] 用户中断。已经完成的 case 保留；下次运行同一命令会跳过 status=ok 的 case。")
            save_csv(compact_method_root / "case_index_last_run.csv", case_index_rows)
            return 130
        except (CAStallTimeout, CACaseTimeout) as exc:
            status = "timeout_stalled" if isinstance(exc, CAStallTimeout) else "case_timeout"
            err = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            print(f"[{status.upper()}] {case_id}: {err}")
            write_json(compact_case_dir / "case_summary.json", {
                "case_id": case_id,
                "status": status,
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "error": err,
                "traceback": traceback.format_exc(),
            })
            case_index_rows.append({
                "case_id": case_id,
                "status": status,
                "compact_case_dir": safe_rel(compact_case_dir, compact_method_root),
                "error": err,
            })
            if not args.no_cleanup_original and raw_case_root.exists():
                shutil.rmtree(raw_case_root, ignore_errors=True)
            if (not args.no_cleanup_work) and work_case_dir.exists():
                shutil.rmtree(work_case_dir, ignore_errors=True)
            continue
        except Exception as exc:
            err = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            print(f"[ERROR] {case_id}: {err}")
            write_json(compact_case_dir / "case_summary.json", {
                "case_id": case_id,
                "status": "error",
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "error": err,
                "traceback": traceback.format_exc(),
            })
            case_index_rows.append({
                "case_id": case_id,
                "status": "error",
                "compact_case_dir": safe_rel(compact_case_dir, compact_method_root),
                "error": err,
            })
            # 不中断整个批处理，继续下一个 case。
            continue

    save_csv(compact_method_root / "case_index_last_run.csv", case_index_rows)
    print("\n" + "=" * 80)
    print(f"[ALL DONE] compact_method_root = {compact_method_root}")
    print(f"[INDEX] {compact_method_root / 'case_index_last_run.csv'}")
    print(f"[INDEX] {compact_method_root / 'frame_index.csv'}")
    print(f"[INDEX] {compact_method_root / 'curve_index.csv'}")
    return 0



def process_one_case_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """并行 worker：一个子进程只处理一个 case。"""
    case: dict[str, Any] = payload["case"]
    args = argparse.Namespace(**payload["args"])
    local_i = int(payload["local_i"])
    global_i = int(payload["global_i"])
    n_selected = int(payload["n_selected"])
    n_cases = int(payload["n_cases"])
    compact_method_root = Path(payload["compact_method_root"])
    raw_method_root = Path(payload["raw_method_root"])
    work_root = Path(payload["work_root"])

    case_id = str(case["case_id"])
    case_name = safe_name(case_id)
    compact_case_dir = compact_method_root / case_name
    raw_case_root = raw_method_root / case_name
    work_case_dir = work_root / case_name
    work_config = work_case_dir / "calculation.json"
    run_log = compact_case_dir / "run_live.log"
    progress_state = compact_case_dir / "progress_state.json"

    compact_case_dir.mkdir(parents=True, exist_ok=True)
    work_case_dir.mkdir(parents=True, exist_ok=True)

    # 子进程不直接刷动态进度，防止多个 \r 互相覆盖；进度写 JSON，由主进程统一显示。
    args.progress = False
    args.show_mesca_log = False

    def set_state(status: str, **extra: Any) -> None:
        state = {
            "case_id": case_id,
            "case_no": local_i + 1,
            "case_total": n_selected,
            "scanned_index": global_i + 1,
            "scanned_total": n_cases,
            "status": status,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        state.update(extra)
        try:
            atomic_write_json(progress_state, state)
        except Exception:
            pass

    set_state("queued")
    summary_path = compact_case_dir / "case_summary.json"

    try:
        if summary_path.exists() and not args.force:
            try:
                old = read_json(summary_path)
                old_status = str(old.get("status"))
                skip_timeout = bool(getattr(args, "skip_timeout_status", False)) and old_status in {"timeout_stalled", "case_timeout"}
                if old_status == "ok" or skip_timeout:
                    skipped_status = "skipped_" + old_status
                    set_state(skipped_status, max_fraction=old.get("max_fraction", ""))
                    return {
                        "case_id": case_id,
                        "status": skipped_status,
                        "case_index_row": {
                            "case_id": case_id,
                            "status": skipped_status,
                            "compact_case_dir": safe_rel(compact_case_dir, compact_method_root),
                            "max_fraction": old.get("max_fraction", ""),
                            "n_unique_selected_frames": old.get("n_unique_selected_frames", ""),
                            "n_target_rows": old.get("n_target_rows", ""),
                        },
                        "frame_rows": [],
                        "curve_rows": [],
                    }
            except Exception:
                pass

        set_state("preparing")
        cfg = prepare_config(args.base_config, work_config, case, args)
        shutil.copy2(work_config, compact_case_dir / "calculation.json")
        project_name = str(cfg.get("project_name") or args.base_config.stem)
        labels_for_check = np.load(case["labels"])

        raw_output_dir = find_raw_output_dir(raw_case_root, project_name)
        if raw_output_dir is not None and not args.no_reuse_complete_raw:
            if raw_output_looks_complete(raw_output_dir, project_name, labels_for_check, args.stop_fraction):
                set_state("reuse_complete_raw", raw_dir=str(raw_output_dir))
            else:
                if not args.keep_incomplete_raw_before_rerun:
                    shutil.rmtree(raw_case_root, ignore_errors=True)
                raw_output_dir = None

        if raw_output_dir is None:
            set_state("running", step=None, saved_frames=0, latest_fraction=None, stop_fraction=float(args.stop_fraction))
            rc = run_mesca(
                work_config,
                raw_case_root,
                args,
                run_log,
                labels_for_progress=labels_for_check,
                project_name=project_name,
                case_id=case_id,
                case_no=local_i + 1,
                case_total=n_selected,
                progress_state_path=progress_state,
            )
            if rc != 0:
                raise RuntimeError(f"MESCA failed with return code {rc}. See {run_log}")
            raw_output_dir = find_raw_output_dir(raw_case_root, project_name)
            if raw_output_dir is None:
                raise RuntimeError(f"MESCA 结束但找不到 N_SRX_FRACTION 输出: {raw_case_root}")

        set_state("packing", raw_dir=str(raw_output_dir))
        packed = pack_case(case, cfg, raw_output_dir, compact_case_dir, args, compact_method_root)
        max_fraction = packed["summary"]["max_fraction"]

        if not args.no_cleanup_original and raw_case_root.exists():
            shutil.rmtree(raw_case_root, ignore_errors=True)
        if (not args.no_cleanup_work) and work_case_dir.exists():
            shutil.rmtree(work_case_dir, ignore_errors=True)

        set_state(
            "ok",
            max_fraction=max_fraction,
            n_unique_selected_frames=packed["summary"].get("n_unique_selected_frames", ""),
            n_target_rows=packed["summary"].get("n_target_rows", ""),
        )
        return {
            "case_id": case_id,
            "status": "ok",
            "case_index_row": {
                "case_id": case_id,
                "status": "ok",
                "compact_case_dir": safe_rel(compact_case_dir, compact_method_root),
                "max_fraction": max_fraction,
                "n_unique_selected_frames": packed["summary"]["n_unique_selected_frames"],
                "n_target_rows": packed["summary"]["n_target_rows"],
            },
            "frame_rows": packed["frame_rows"],
            "curve_rows": packed["curve_rows"],
        }

    except KeyboardInterrupt:
        set_state("interrupted")
        raise
    except (CAStallTimeout, CACaseTimeout) as exc:
        status = "timeout_stalled" if isinstance(exc, CAStallTimeout) else "case_timeout"
        err = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        set_state(status, error=err)
        write_json(compact_case_dir / "case_summary.json", {
            "case_id": case_id,
            "status": status,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "error": err,
            "traceback": traceback.format_exc(),
        })
        if not args.no_cleanup_original and raw_case_root.exists():
            shutil.rmtree(raw_case_root, ignore_errors=True)
        if (not args.no_cleanup_work) and work_case_dir.exists():
            shutil.rmtree(work_case_dir, ignore_errors=True)
        return {
            "case_id": case_id,
            "status": status,
            "case_index_row": {
                "case_id": case_id,
                "status": status,
                "compact_case_dir": safe_rel(compact_case_dir, compact_method_root),
                "error": err,
            },
            "frame_rows": [],
            "curve_rows": [],
            "error": err,
        }
    except Exception as exc:
        err = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        set_state("error", error=err)
        write_json(compact_case_dir / "case_summary.json", {
            "case_id": case_id,
            "status": "error",
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "error": err,
            "traceback": traceback.format_exc(),
        })
        return {
            "case_id": case_id,
            "status": "error",
            "case_index_row": {
                "case_id": case_id,
                "status": "error",
                "compact_case_dir": safe_rel(compact_case_dir, compact_method_root),
                "error": err,
            },
            "frame_rows": [],
            "curve_rows": [],
            "error": err,
        }


def read_progress_state_safely(path: Path) -> dict[str, Any] | None:
    try:
        if not path.exists():
            return None
        return read_json(path)
    except Exception:
        return None


def print_parallel_status(active: dict[Any, dict[str, Any]], done_count: int, total: int) -> None:
    """只显示真正正在处理的 case，不显示等待队列中的全部 case。

    注意：ProcessPoolExecutor 里 active 变量保存的是“尚未完成的所有 future”，
    其中包括还没有被 worker 取走的排队任务。旧版会把这些 future 全部打印出来，
    所以一开 parallel 就会看到很多 case。新版只读取已经写出 progress_state.json，
    且状态属于 preparing/running/reuse_complete_raw/packing 的 case。
    """
    visible_status = {"preparing", "running", "reuse_complete_raw", "packing"}
    rows: list[tuple[dict[str, Any], dict[str, Any]]] = []

    for info in active.values():
        st = read_progress_state_safely(Path(info["progress_state"]))
        if not st:
            # 还没有 progress_state，说明这个 future 大概率还在等待 worker，不显示。
            continue
        status = str(st.get("status", ""))
        if status not in visible_status:
            # queued / skipped_ok / ok / error 等状态不放到实时区里。
            continue
        rows.append((info, st))

    print("\n" + "-" * 80, flush=True)
    print(
        f"[PARALLEL] done={done_count}/{total} | running_now={len(rows)} | waiting_or_finishing={max(0, len(active) - len(rows))}",
        flush=True,
    )

    if not rows:
        print("  当前没有可显示的 running case，可能正在等待 worker 启动或正在跳过已完成 case。", flush=True)
        return

    for info, st in rows:
        case_id = info["case_id"]
        status = st.get("status", "running")
        step = st.get("step", "--")
        saved = st.get("saved_frames", "--")
        frac = st.get("latest_fraction", None)
        stop = st.get("stop_fraction", None)
        elapsed = st.get("elapsed_sec", None)
        if isinstance(frac, (int, float)) and isinstance(stop, (int, float)):
            frac_text = f"{frac:.4f}/{stop:.4f} {progress_bar(float(frac), float(stop), width=18)}"
        elif isinstance(frac, (int, float)):
            frac_text = f"{frac:.4f}"
        else:
            frac_text = "--"
        print(
            f"  [{info['slot']}] {case_id} | {status} | step={step} | saved={saved} | "
            f"SRX={frac_text} | elapsed={format_seconds(elapsed)}",
            flush=True,
        )


def main_parallel(args: argparse.Namespace) -> int:
    args.mesca_root = args.mesca_root or Path(__file__).resolve().parent
    args.base_config = args.base_config or (args.mesca_root / "configs" / "calculation.json")

    args.damask_root = args.damask_root.resolve()
    args.mesca_root = args.mesca_root.resolve()
    args.base_config = args.base_config.resolve()
    args.out_root = args.out_root.resolve()
    args.compact_root = args.compact_root.resolve()

    if not (args.mesca_root / "main.py").exists():
        raise FileNotFoundError(f"mesca-root 下找不到 main.py: {args.mesca_root}")
    if not args.base_config.exists():
        raise FileNotFoundError(f"base-config 不存在: {args.base_config}")

    compact_method_root = args.compact_root / safe_name(args.method)
    raw_method_root = args.out_root / safe_name(args.method)
    work_root = compact_method_root / "_work"
    compact_method_root.mkdir(parents=True, exist_ok=True)
    raw_method_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    cases, skipped = scan_cases(args.damask_root, exact_estore_path=(not args.loose_search))
    selected_cases = cases[args.start:]
    if args.limit is not None:
        selected_cases = selected_cases[:args.limit]

    save_csv(compact_method_root / "skipped_scan_cases.csv", skipped, ["case_id", "case_dir", "reason"])
    write_json(compact_method_root / "run_config.json", {
        "method": args.method,
        "parallel": int(args.parallel),
        "damask_root": str(args.damask_root),
        "mesca_root": str(args.mesca_root),
        "base_config": str(args.base_config),
        "out_root": str(args.out_root),
        "compact_root": str(args.compact_root),
        "fraction_interval": args.fraction_interval,
        "stop_fraction": args.stop_fraction,
        "result_output_frequency": args.result_output_frequency,
        "max_output_steps": args.max_output_steps,
        "case_timeout_min": args.case_timeout_min,
        "stall_timeout_min": args.stall_timeout_min,
        "stall_warmup_steps": args.stall_warmup_steps,
        "stall_min_delta": args.stall_min_delta,
        "skip_timeout_status": args.skip_timeout_status,
        "total_time": args.total_time,
        "temperature": args.temperature,
        "start": args.start,
        "limit": args.limit,
        "created_or_updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

    print(f"[SCAN] usable cases = {len(cases)} | skipped = {len(skipped)}")
    print(f"[INFO] selected cases = {len(selected_cases)} | start = {args.start} | limit = {args.limit}")
    print(f"[INFO] parallel = {args.parallel}")
    print(f"[INFO] compact_method_root = {compact_method_root}")
    print(f"[INFO] raw_method_root = {raw_method_root}")
    print(f"[INFO] restart rule: skip status=ok unless --force")

    frame_index_cols = [
        "case_id", "target_fraction", "actual_fraction", "abs_error", "save_step", "time", "temperature",
        "frame_dir", "srx_map_path", "frame_state_npz", "labels_path", "estore_raw_path", "estore_log10_path",
    ]
    curve_index_cols = ["case_id", "save_step", "time", "temperature", "srx_fraction", "mean_srx_fraction"]
    case_index_rows: list[dict[str, Any]] = []

    if not selected_cases:
        save_csv(compact_method_root / "case_index_last_run.csv", [])
        print("[DONE] 没有可运行 case。")
        return 0

    args_payload = dict(vars(args))
    total = len(selected_cases)
    active: dict[Any, dict[str, Any]] = {}
    done_count = 0

    max_workers = max(1, int(args.parallel))
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for local_i, case in enumerate(selected_cases):
            global_i = args.start + local_i
            case_id = str(case["case_id"])
            progress_state = compact_method_root / safe_name(case_id) / "progress_state.json"
            payload = {
                "case": case,
                "args": args_payload,
                "local_i": local_i,
                "global_i": global_i,
                "n_selected": total,
                "n_cases": len(cases),
                "compact_method_root": compact_method_root,
                "raw_method_root": raw_method_root,
                "work_root": work_root,
            }
            fut = executor.submit(process_one_case_worker, payload)
            futures.append(fut)
            active[fut] = {
                "case_id": case_id,
                "slot": local_i + 1,
                "progress_state": str(progress_state),
            }

        pending = set(futures)
        try:
            while pending:
                done, pending = concurrent.futures.wait(
                    pending,
                    timeout=float(args.parallel_status_interval_sec),
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )

                for fut in done:
                    info = active.pop(fut, {})
                    done_count += 1
                    try:
                        result = fut.result()
                    except Exception as exc:
                        err = "".join(traceback.format_exception_only(type(exc), exc)).strip()
                        case_id = info.get("case_id", "unknown")
                        print(f"\n[ERROR] worker crashed: {case_id}: {err}", flush=True)
                        case_index_rows.append({"case_id": case_id, "status": "worker_error", "error": err})
                        continue

                    row = result.get("case_index_row")
                    if row:
                        case_index_rows.append(row)
                    if result.get("frame_rows"):
                        append_csv(compact_method_root / "frame_index.csv", result["frame_rows"], frame_index_cols)
                    if result.get("curve_rows"):
                        append_csv(compact_method_root / "curve_index.csv", result["curve_rows"], curve_index_cols)

                    status = result.get("status")
                    case_id = result.get("case_id")
                    if status == "ok":
                        mf = row.get("max_fraction", "") if row else ""
                        print(f"\n[DONE] {done_count}/{total} {case_id} | max_fraction={mf}", flush=True)
                    elif str(status).startswith("skipped_"):
                        print(f"\n[SKIP] {done_count}/{total} {case_id} | {status}", flush=True)
                    else:
                        print(f"\n[{str(status).upper()}] {done_count}/{total} {case_id} {result.get('error', '')}", flush=True)

                if active:
                    print_parallel_status(active, done_count, total)

        except KeyboardInterrupt:
            print("\n[INTERRUPTED] 用户中断。已完成的 case 已写入索引；未完成 case 下次可继续。", flush=True)
            for fut in pending:
                fut.cancel()
            save_csv(compact_method_root / "case_index_last_run.csv", case_index_rows)
            return 130

    save_csv(compact_method_root / "case_index_last_run.csv", case_index_rows)
    print("\n" + "=" * 80)
    print(f"[ALL DONE] compact_method_root = {compact_method_root}")
    print(f"[INDEX] {compact_method_root / 'case_index_last_run.csv'}")
    print(f"[INDEX] {compact_method_root / 'frame_index.csv'}")
    print(f"[INDEX] {compact_method_root / 'curve_index.csv'}")
    return 0


def main() -> int:
    args = build_parser().parse_args()
    if int(args.parallel) > 1:
        return main_parallel(args)
    return main_serial(args)


if __name__ == "__main__":
    raise SystemExit(main())
