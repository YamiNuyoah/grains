# -*- coding: utf-8 -*-
"""
Run MESCA/CA once per case, keep only the compact "master" data needed for
CA surrogate training, and delete raw per-step output after each case.

Designed for:
  - morphology surrogate: E_store + labels + T + target_fraction -> SRX_map
  - kinetics surrogate:   E_store + labels + T + time -> SRX_fraction (S curve)
  - future boundary surrogate: selected N_GRAIN / N_PT_GB based boundary maps

Example:
python .\run_ca_master_dataset.py `
  --damask-root "D:\damask_output" `
  --mesca-root "D:\code\CA\mesca-main" `
  --base-config "D:\code\CA\runs\ca_surrogate_dataset\ca_raw_train_20260510_115301\default\calculation.json" `
  --out-root "D:\o" `
  --compact-root "D:\ca_master" `
  --method master_f0025 `
  --fraction-interval 0.0025 `
  --stop-fraction 0.99 `
  --result-output-frequency 10 `
  --max-output-steps 10000 `
  --total-time 10000000000 `
  --start 0 `
  --limit 1 `
  --cleanup-original
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
except Exception:  # pragma: no cover
    plt = None
    ListedColormap = None


STATE_NAMES = ("N_SRX", "N_SRX_FRACTION", "N_GRAIN", "N_PT_GB")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build compact CA master dataset from DAMASK cases.")
    p.add_argument("--damask-root", required=True, type=Path)
    p.add_argument("--mesca-root", required=True, type=Path)
    p.add_argument("--base-config", required=True, type=Path)
    p.add_argument("--out-root", required=True, type=Path, help="Temporary raw CA output root.")
    p.add_argument("--compact-root", required=True, type=Path, help="Compact master dataset root.")
    p.add_argument("--method", required=True, help="Run name, e.g. master_f0025_part0.")

    p.add_argument("--fraction-interval", type=float, default=0.0025)
    p.add_argument("--stop-fraction", type=float, default=0.99)
    p.add_argument("--result-output-frequency", type=int, default=10)
    p.add_argument("--max-output-steps", type=int, default=10000)
    p.add_argument("--total-time", type=float, default=None)
    p.add_argument("--temperature", type=float, default=None, help="Override first loadcase temperature, Kelvin.")

    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--python-exe", type=Path, default=Path(sys.executable))
    p.add_argument("--cleanup-original", action="store_true", help="Delete raw CA output after compact packing.")
    p.add_argument("--skip-existing", action="store_true", help="Skip case if case_summary.json already exists.")
    p.add_argument("--no-png", action="store_true", help="Do not generate selected-frame PNG previews.")
    return p.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def safe_rel(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except Exception:
        return str(path)


def find_first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def find_case_inputs(case_dir: Path) -> dict[str, Path] | None:
    """Locate labels, pixel_size and DAMASK E_store in a DAMASK case directory."""
    labels = find_first_existing([
        case_dir / "pipeline_output" / "labels.npy",
        case_dir / "input" / "labels.npy",
        case_dir / "labels.npy",
    ])
    if labels is None:
        hits = list(case_dir.rglob("labels.npy"))
        labels = hits[0] if hits else None

    pixel = find_first_existing([
        case_dir / "pipeline_output" / "pixel_size.json",
        case_dir / "input" / "pixel_size.json",
        case_dir / "pixel_size.json",
    ])
    if pixel is None:
        hits = list(case_dir.rglob("pixel_size.json"))
        pixel = hits[0] if hits else None

    e_raw = find_first_existing([
        case_dir / "proxy_targets" / "final_increment" / "E_store_proxy_raw.npy",
        case_dir / "proxy_targets" / "E_store_proxy_raw.npy",
        case_dir / "pipeline_output" / "E_store_proxy_raw.npy",
        case_dir / "E_store_proxy_raw.npy",
    ])
    if e_raw is None:
        hits = list(case_dir.rglob("E_store_proxy_raw.npy"))
        e_raw = hits[0] if hits else None

    e_log = find_first_existing([
        case_dir / "proxy_targets" / "final_increment" / "E_store_proxy_log10.npy",
        case_dir / "proxy_targets" / "E_store_proxy_log10.npy",
        case_dir / "pipeline_output" / "E_store_proxy_log10.npy",
        case_dir / "E_store_proxy_log10.npy",
    ])
    if e_log is None:
        hits = list(case_dir.rglob("E_store_proxy_log10.npy"))
        e_log = hits[0] if hits else None

    if labels is None or e_raw is None:
        return None
    out = {"labels": labels, "E_store_proxy_raw": e_raw}
    if pixel is not None:
        out["pixel_size"] = pixel
    if e_log is not None:
        out["E_store_proxy_log10"] = e_log
    return out


def scan_cases(damask_root: Path) -> list[dict[str, Any]]:
    cases = []
    for case_dir in sorted([p for p in damask_root.iterdir() if p.is_dir()]):
        inputs = find_case_inputs(case_dir)
        if inputs is None:
            continue
        case_id = case_dir.name
        cases.append({"case_id": case_id, "case_dir": case_dir, **inputs})
    return cases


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
    np.save(out_path, log_arr)


def prepare_config(base_config: Path, work_config: Path, case_inputs: dict[str, Path], args: argparse.Namespace) -> dict[str, Any]:
    cfg = read_json(base_config)
    di = cfg.setdefault("damask_input", {})
    di["labels_file"] = str(case_inputs["labels"])
    if "pixel_size" in case_inputs:
        di["pixel_size_file"] = str(case_inputs["pixel_size"])
    de = di.setdefault("deformation_energy", {})
    de["enabled"] = True
    de["file"] = str(case_inputs["E_store_proxy_raw"])
    cs = cfg.setdefault("calculation_settings", {})
    cs["result_output_frequency"] = int(args.result_output_frequency)
    cs["max_output_steps"] = int(args.max_output_steps)
    cs["stop_srx_fraction"] = float(args.stop_fraction)
    cs["output_variables"] = list(STATE_NAMES)

    loadcases = cfg.setdefault("loadcases", [])
    if loadcases:
        if args.total_time is not None and "total_time" in loadcases[0]:
            loadcases[0]["total_time"] = float(args.total_time)
        if args.temperature is not None and "temperature" in loadcases[0]:
            loadcases[0]["temperature"] = float(args.temperature)

    write_json(work_config, cfg)
    return cfg


def run_mesca(work_config: Path, raw_case_root: Path, args: argparse.Namespace, log_path: Path) -> int:
    raw_case_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(args.python_exe),
        str(args.mesca_root / "main.py"),
        "--config", str(work_config),
        "--output-dir", str(raw_case_root),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(args.mesca_root) + os.pathsep + env.get("PYTHONPATH", "")
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write("[CMD] " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=str(args.mesca_root), env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
        return int(proc.returncode)


def find_raw_output_dir(raw_case_root: Path, project_name: str) -> Path:
    npy_hits = list(raw_case_root.rglob(f"{project_name}_step*_N_SRX_FRACTION.npy"))
    if npy_hits:
        return sorted(npy_hits, key=lambda p: p.stat().st_mtime, reverse=True)[0].parent
    npy_hits = list(raw_case_root.rglob(f"{project_name}_step*_N_SRX.npy"))
    if npy_hits:
        return sorted(npy_hits, key=lambda p: p.stat().st_mtime, reverse=True)[0].parent
    # fallback: newest directory
    dirs = [p for p in raw_case_root.rglob("*") if p.is_dir()]
    if not dirs:
        return raw_case_root
    return sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)[0]


def parse_time_file(raw_dir: Path, project_name: str) -> dict[int, dict[str, float]]:
    path = raw_dir / f"{project_name}_time.txt"
    mapping: dict[int, dict[str, float]] = {}
    if not path.exists():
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
    pattern = re.compile(rf"{re.escape(project_name)}_step(\d+)_N_SRX_FRACTION\.npy$")
    records = []
    valid = labels > 0 if labels is not None else None
    for path in sorted(raw_dir.glob(f"{project_name}_step*_N_SRX_FRACTION.npy")):
        m = pattern.match(path.name)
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
        rec = {
            "save_step": save_step,
            "actual_fraction": frac,
            "mean_srx_fraction": mean_frac,
            "N_SRX_FRACTION": path,
        }
        rec.update(time_map.get(save_step, {}))
        for name in ("N_SRX", "N_GRAIN", "N_PT_GB"):
            p = raw_dir / f"{project_name}_step{save_step:04d}_{name}.npy"
            if p.exists():
                rec[name] = p
        records.append(rec)
    return records


def target_fractions(interval: float, stop_fraction: float) -> list[float]:
    if interval <= 0:
        raise ValueError("fraction interval must be positive")
    vals = []
    n = int(math.floor(stop_fraction / interval + 1e-9))
    for i in range(1, n + 1):
        vals.append(round(i * interval, 6))
    if not vals or abs(vals[-1] - stop_fraction) > 1e-9:
        vals.append(round(stop_fraction, 6))
    return vals


def select_records(records: list[dict[str, Any]], targets: list[float]) -> list[dict[str, Any]]:
    if not records:
        return []
    max_frac = max(r["actual_fraction"] for r in records)
    selected = []
    for target in targets:
        if target > max_frac + 0.01:
            continue
        best = min(records, key=lambda r: abs(r["actual_fraction"] - target))
        row = dict(best)
        row["target_fraction"] = float(target)
        row["abs_error"] = abs(best["actual_fraction"] - target)
        selected.append(row)
    return selected


def save_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys = []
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


def plot_selected_frame(out_path: Path, srx_mask: np.ndarray, original_gb: np.ndarray, srx_interface: np.ndarray, recr_gb: np.ndarray) -> None:
    if plt is None:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # White background, green SRX, black original GB, orange SRX interface, dark green recrystallized GB.
    h, w = srx_mask.shape
    img = np.ones((h, w, 3), dtype=np.float32)
    img[srx_mask.astype(bool)] = np.array([0.25, 0.72, 0.25], dtype=np.float32)
    img[original_gb.astype(bool)] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    img[recr_gb.astype(bool)] = np.array([0.0, 0.35, 0.0], dtype=np.float32)
    img[srx_interface.astype(bool)] = np.array([1.0, 0.55, 0.0], dtype=np.float32)
    plt.imsave(out_path, img)


def pack_case(case: dict[str, Any], cfg: dict[str, Any], raw_dir: Path, compact_case_dir: Path, args: argparse.Namespace, compact_run_root: Path) -> dict[str, Any]:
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
        raise RuntimeError(f"No N_SRX_FRACTION frames found in {raw_dir}")

    curve_rows = []
    for r in records:
        curve_rows.append({
            "case_id": case["case_id"],
            "save_step": r["save_step"],
            "time": r.get("time", ""),
            "srx_fraction": r["actual_fraction"],
            "mean_srx_fraction": r["mean_srx_fraction"],
            "temperature": cfg.get("loadcases", [{}])[0].get("temperature", ""),
        })
    save_csv(kinetics_dir / "fraction_curve.csv", curve_rows,
             ["case_id", "save_step", "time", "temperature", "srx_fraction", "mean_srx_fraction"])

    targets = target_fractions(args.fraction_interval, args.stop_fraction)
    selected = select_records(records, targets)

    # Save each unique source save_step once; selected_frames.csv can map many target_fraction values to it.
    saved_frame_dirs: dict[int, Path] = {}
    selected_rows = []
    frame_rows_for_index = []
    for row in selected:
        save_step = int(row["save_step"])
        actual = float(row["actual_fraction"])
        frame_dir = saved_frame_dirs.get(save_step)
        if frame_dir is None:
            frame_name = f"step{save_step:04d}_actual{actual:.6f}"
            frame_dir = frames_dir / frame_name
            frame_dir.mkdir(parents=True, exist_ok=True)
            saved_frame_dirs[save_step] = frame_dir

            arrays = {}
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

            # One direct training target for first version.
            np.save(frame_dir / "srx_map.npy", srx_mask.astype(np.uint8))
            # Compressed package for all future targets.
            np.savez_compressed(frame_dir / "frame_state.npz", **arrays)
            write_json(frame_dir / "frame_meta.json", {
                "case_id": case["case_id"],
                "save_step": save_step,
                "time": row.get("time", ""),
                "actual_fraction": actual,
                "mean_srx_fraction": row.get("mean_srx_fraction", ""),
                "contains": list(arrays.keys()),
            })

            if not args.no_png:
                plot_selected_frame(frame_dir / "srx_overlay.png", srx_mask, original_gb, srx_int, recr_gb)
                if plt is not None:
                    # simple mask png: white / green only
                    mask_img = np.ones((*srx_mask.shape, 3), dtype=np.float32)
                    mask_img[srx_mask.astype(bool)] = np.array([0.25, 0.72, 0.25], dtype=np.float32)
                    plt.imsave(frame_dir / "srx_mask.png", mask_img)

        rel_frame_dir = safe_rel(frame_dir, compact_run_root)
        srow = {
            "case_id": case["case_id"],
            "target_fraction": row["target_fraction"],
            "actual_fraction": row["actual_fraction"],
            "abs_error": row["abs_error"],
            "save_step": save_step,
            "time": row.get("time", ""),
            "temperature": cfg.get("loadcases", [{}])[0].get("temperature", ""),
            "frame_dir": rel_frame_dir,
            "srx_map_path": safe_rel(frame_dir / "srx_map.npy", compact_run_root),
            "frame_state_npz": safe_rel(frame_dir / "frame_state.npz", compact_run_root),
            "labels_path": safe_rel(input_dir / "labels.npy", compact_run_root),
            "estore_raw_path": safe_rel(input_dir / "E_store_proxy_raw.npy", compact_run_root),
            "estore_log10_path": safe_rel(input_dir / "E_store_proxy_log10.npy", compact_run_root),
        }
        selected_rows.append(srow)
        frame_rows_for_index.append(srow)

    cols = [
        "case_id", "target_fraction", "actual_fraction", "abs_error", "save_step", "time", "temperature",
        "frame_dir", "srx_map_path", "frame_state_npz", "labels_path", "estore_raw_path", "estore_log10_path",
    ]
    save_csv(compact_case_dir / "selected_frames.csv", selected_rows, cols)
    save_csv(compact_case_dir / "frame_meta.csv", selected_rows, cols)

    max_frac = max(r["actual_fraction"] for r in records)
    summary = {
        "case_id": case["case_id"],
        "status": "packed",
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


def main() -> int:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    compact_run_root = args.compact_root / f"{args.method}_{timestamp}"
    compact_method_root = compact_run_root / args.method
    raw_method_root = args.out_root / args.method
    work_root = compact_run_root / "_work"
    compact_method_root.mkdir(parents=True, exist_ok=True)
    raw_method_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    cases = scan_cases(args.damask_root)
    selected_cases = cases[args.start:]
    if args.limit is not None:
        selected_cases = selected_cases[:args.limit]

    print(f"[SCAN] usable={len(cases)}")
    print(f"[INFO] selected cases={len(selected_cases)} start={args.start} limit={args.limit}")
    print(f"[INFO] compact_run_root={compact_run_root}")
    print(f"[INFO] fraction_interval={args.fraction_interval}")
    print(f"[INFO] stop_fraction={args.stop_fraction}")

    case_index_rows = []
    frame_index_cols = [
        "case_id", "target_fraction", "actual_fraction", "abs_error", "save_step", "time", "temperature",
        "frame_dir", "srx_map_path", "frame_state_npz", "labels_path", "estore_raw_path", "estore_log10_path",
    ]
    curve_index_cols = ["case_id", "save_step", "time", "temperature", "srx_fraction", "mean_srx_fraction"]

    for idx, case in enumerate(selected_cases, start=args.start):
        case_id = case["case_id"]
        print(f"\n[CASE] {idx}: {case_id}")
        compact_case_dir = compact_method_root / case_id
        raw_case_root = raw_method_root / case_id
        work_case_dir = work_root / case_id
        work_config = work_case_dir / "calculation.json"
        run_log = compact_case_dir / "run_live.log"
        compact_case_dir.mkdir(parents=True, exist_ok=True)
        work_case_dir.mkdir(parents=True, exist_ok=True)

        if args.skip_existing and (compact_case_dir / "case_summary.json").exists():
            print(f"[SKIP] existing {compact_case_dir}")
            continue

        try:
            cfg = prepare_config(args.base_config, work_config, case, args)
            shutil.copy2(work_config, compact_case_dir / "calculation.json")
            rc = run_mesca(work_config, raw_case_root, args, run_log)
            if rc != 0:
                raise RuntimeError(f"MESCA failed with return code {rc}. See {run_log}")

            project_name = str(cfg.get("project_name") or args.base_config.stem)
            raw_output_dir = find_raw_output_dir(raw_case_root, project_name)
            packed = pack_case(case, cfg, raw_output_dir, compact_case_dir, args, compact_run_root)

            append_csv(compact_run_root / "frame_index.csv", packed["frame_rows"], frame_index_cols)
            append_csv(compact_run_root / "curve_index.csv", packed["curve_rows"], curve_index_cols)
            case_index_rows.append({
                "case_id": case_id,
                "status": "ok",
                "compact_case_dir": safe_rel(compact_case_dir, compact_run_root),
                "max_fraction": packed["summary"]["max_fraction"],
                "n_unique_selected_frames": packed["summary"]["n_unique_selected_frames"],
                "n_target_rows": packed["summary"]["n_target_rows"],
            })
            print(f"[DONE] max_fraction={packed['summary']['max_fraction']:.6f}, unique_frames={packed['summary']['n_unique_selected_frames']}")

        except Exception as exc:
            print(f"[ERROR] {case_id}: {exc}")
            write_json(compact_case_dir / "case_summary.json", {"case_id": case_id, "status": "error", "error": str(exc)})
            case_index_rows.append({"case_id": case_id, "status": "error", "compact_case_dir": safe_rel(compact_case_dir, compact_run_root), "error": str(exc)})
        finally:
            if args.cleanup_original and raw_case_root.exists():
                shutil.rmtree(raw_case_root, ignore_errors=True)
                print(f"[CLEANUP] removed {raw_case_root}")

    save_csv(compact_run_root / "case_index.csv", case_index_rows)
    write_json(compact_run_root / "run_summary.json", {
        "method": args.method,
        "created_at": timestamp,
        "damask_root": str(args.damask_root),
        "base_config": str(args.base_config),
        "fraction_interval": args.fraction_interval,
        "stop_fraction": args.stop_fraction,
        "result_output_frequency": args.result_output_frequency,
        "max_output_steps": args.max_output_steps,
        "n_cases": len(selected_cases),
    })
    print(f"\n[ALL DONE] compact_run_root={compact_run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
