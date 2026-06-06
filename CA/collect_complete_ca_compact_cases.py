#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
collect_complete_ca_compact_cases.py

作用：
  从 D:\ca_compact\proxy_raw_ca_f0025_parallel\<case名> 这种结构中，
  自动筛选“完整”的 CA compact case，然后复制/移动到一个新的清晰数据集目录，
  并生成统一的 frame_index.csv，用于后续 CA surrogate model 训练。

适配你现在的 case 结构：
  <case>/
    case_summary.json
    selected_frames.csv
    frame_meta.csv
    input/
      labels.npy
      E_store_proxy_raw.npy
      E_store_proxy_log10.npy
      ...
    frames/
      stepXXXX_actual.../
        frame_meta.json
        frame_state.npz
        srx_map.npy
        srx_mask.png
        srx_overlay.png
    kinetics/
      fraction_curve.csv

完整性判断默认要求：
  1. case_summary.json 存在，且 status 为 ok 或 skipped_ok
  2. max_fraction >= 0.9875
  3. frame_meta.csv 或 selected_frames.csv 存在
  4. target_fraction 覆盖 0.025, 0.050, ..., 0.975, 0.990
  5. 每一行对应的 srx_map.npy、frame_state.npz、labels.npy、E_store_proxy_raw.npy、E_store_proxy_log10.npy 都存在
  6. kinetics/fraction_curve.csv 存在

典型用法：
  conda activate grains
  cd D:\code\CA

  # 先 dry-run，只检查，不复制
  python .\collect_complete_ca_compact_cases.py `
    --src-root "D:\ca_compact\proxy_raw_ca_f0025_parallel" `
    --dst-root "D:\ca_dataset\proxy_raw_ca_f0025_complete" `
    --fraction-interval 0.025 `
    --stop-fraction 0.99 `
    --dry-run

  # 确认没问题后复制完整 case
  python .\collect_complete_ca_compact_cases.py `
    --src-root "D:\ca_compact\proxy_raw_ca_f0025_parallel" `
    --dst-root "D:\ca_dataset\proxy_raw_ca_f0025_complete" `
    --fraction-interval 0.025 `
    --stop-fraction 0.99 `
    --mode copy

  # 如果想移动而不是复制
  python .\collect_complete_ca_compact_cases.py `
    --src-root "D:\ca_compact\proxy_raw_ca_f0025_parallel" `
    --dst-root "D:\ca_dataset\proxy_raw_ca_f0025_complete" `
    --fraction-interval 0.025 `
    --stop-fraction 0.99 `
    --mode move

输出：
  <dst-root>/
    <case1>/
    <case2>/
    ...
    _reports/
      collect_report.csv
      complete_cases.txt
      incomplete_cases.txt
      frame_index.csv
      run_config.json
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(obj: Any, p: Path):
    ensure_dir(p.parent)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def norm_rel_path(s: Any) -> str:
    if s is None:
        return ""
    t = str(s).strip()
    if not t or t.lower() == "nan":
        return ""
    return t.replace("\\", "/")


def resolve_case_path(src_root: Path, case_dir: Path, raw: Any) -> Path | None:
    """
    frame_meta.csv 里的路径通常是：
      case_name/frames/.../srx_map.npy
    它是相对 src_root 的，不是相对 case_dir 的。
    这里做多种兼容：
      1. 绝对路径
      2. src_root / raw
      3. case_dir / raw
      4. case_dir / 去掉 case_name 前缀后的 raw
    """
    s = norm_rel_path(raw)
    if not s:
        return None

    p = Path(s)
    if p.is_absolute():
        return p if p.exists() else p

    cand1 = src_root / Path(s)
    if cand1.exists():
        return cand1

    cand2 = case_dir / Path(s)
    if cand2.exists():
        return cand2

    parts = Path(s).parts
    if parts and parts[0] == case_dir.name:
        cand3 = case_dir / Path(*parts[1:])
        if cand3.exists():
            return cand3

    # 返回最可能的路径，供报错记录
    return cand1


def make_target_fractions(interval: float, stop_fraction: float) -> list[float]:
    """
    interval=0.025, stop=0.99:
      0.025, 0.050, ..., 0.975, 0.990
    interval=0.05, stop=0.99:
      0.05, 0.10, ..., 0.95, 0.99
    """
    interval = float(interval)
    stop = float(stop_fraction)
    if interval <= 0:
        raise ValueError("--fraction-interval must > 0")

    out = []
    k = 1
    while True:
        v = round(k * interval, 10)
        if v >= stop:
            break
        out.append(v)
        k += 1

    out.append(stop)
    return sorted(set(out))


def read_frame_table(case_dir: Path) -> tuple[pd.DataFrame | None, str]:
    for name in ["frame_meta.csv", "selected_frames.csv"]:
        p = case_dir / name
        if p.exists():
            try:
                df = pd.read_csv(p)
                return df, name
            except Exception:
                return None, f"{name}:read_error"
    return None, "missing_frame_meta_or_selected_frames"


def check_targets_present(df: pd.DataFrame, targets: list[float], tol: float = 1e-6) -> tuple[bool, list[float]]:
    if "target_fraction" not in df.columns:
        return False, targets

    vals = pd.to_numeric(df["target_fraction"], errors="coerce").dropna().values.astype(float)
    missing = []
    for t in targets:
        if not np.any(np.abs(vals - float(t)) <= tol):
            missing.append(float(t))
    return len(missing) == 0, missing


def check_required_files(src_root: Path, case_dir: Path, df: pd.DataFrame, max_missing_report: int = 20) -> tuple[bool, list[str]]:
    """
    检查 frame_meta 每一行对应的关键文件是否存在。
    """
    required_cols = [
        "srx_map_path",
        "frame_state_npz",
        "labels_path",
        "estore_raw_path",
        "estore_log10_path",
    ]

    missing = []

    for col in required_cols:
        if col not in df.columns:
            missing.append(f"missing_column:{col}")

    if missing:
        return False, missing

    # 每行都检查 srx_map 和 frame_state；input 文件重复多，可以只要每行路径存在即可
    for i, row in df.iterrows():
        for col in required_cols:
            p = resolve_case_path(src_root, case_dir, row.get(col, ""))
            if p is None or not p.exists():
                missing.append(f"row{i}:{col}:{row.get(col, '')}")
                if len(missing) >= max_missing_report:
                    return False, missing

    # 额外检查顶层必须文件
    top_required = [
        case_dir / "case_summary.json",
        case_dir / "input" / "labels.npy",
        case_dir / "input" / "E_store_proxy_raw.npy",
        case_dir / "input" / "E_store_proxy_log10.npy",
        case_dir / "kinetics" / "fraction_curve.csv",
    ]
    for p in top_required:
        if not p.exists():
            missing.append(f"missing_file:{p.name}:{p}")

    return len(missing) == 0, missing


def validate_npy_shapes(src_root: Path, case_dir: Path, df: pd.DataFrame, max_check_rows: int = 3) -> tuple[bool, str]:
    """
    可选深度检查：读取 labels、estore、若干 srx_map，确认 shape 一致。
    """
    try:
        labels_path = resolve_case_path(src_root, case_dir, df.iloc[0]["labels_path"])
        estore_path = resolve_case_path(src_root, case_dir, df.iloc[0]["estore_log10_path"])
        if labels_path is None or estore_path is None:
            return False, "labels_or_estore_path_resolve_failed"
        labels = np.load(labels_path, mmap_mode="r")
        estore = np.load(estore_path, mmap_mode="r")
        if labels.shape != estore.shape:
            return False, f"shape_mismatch labels={labels.shape} estore={estore.shape}"

        n = min(max_check_rows, len(df))
        for i in range(n):
            p = resolve_case_path(src_root, case_dir, df.iloc[i]["srx_map_path"])
            if p is None:
                return False, f"srx_map_path_resolve_failed row={i}"
            arr = np.load(p, mmap_mode="r")
            if arr.shape != labels.shape:
                return False, f"shape_mismatch row={i} srx={arr.shape} labels={labels.shape}"

        return True, "ok"
    except Exception as e:
        return False, f"npy_validate_error:{e}"


def evaluate_case(
    src_root: Path,
    case_dir: Path,
    targets: list[float],
    min_max_fraction: float,
    target_tol: float,
    validate_npy: bool,
) -> tuple[bool, dict, pd.DataFrame | None]:
    case_id = case_dir.name
    reasons = []

    summary_path = case_dir / "case_summary.json"
    if not summary_path.exists():
        return False, {
            "case_id": case_id,
            "complete": False,
            "reason": "missing_case_summary",
            "max_fraction": 0.0,
            "n_rows": 0,
        }, None

    try:
        summary = load_json(summary_path)
    except Exception as e:
        return False, {
            "case_id": case_id,
            "complete": False,
            "reason": f"case_summary_read_error:{e}",
            "max_fraction": 0.0,
            "n_rows": 0,
        }, None

    status = str(summary.get("status", "")).lower()
    max_fraction = float(summary.get("max_fraction", 0.0) or 0.0)
    n_target_rows_summary = int(summary.get("n_target_rows", 0) or 0)
    n_unique_summary = int(summary.get("n_unique_selected_frames", 0) or 0)

    # status 兼容：ok / skipped_ok 都算完成
    if status not in {"ok", "skipped_ok", "done", "complete", "completed"}:
        reasons.append(f"bad_status:{status}")

    if max_fraction < float(min_max_fraction):
        reasons.append(f"max_fraction<{min_max_fraction}: {max_fraction:.8f}")

    df, source_name = read_frame_table(case_dir)
    if df is None:
        reasons.append(source_name)
        n_rows = 0
    else:
        n_rows = len(df)
        if n_rows == 0:
            reasons.append("empty_frame_table")

        ok_targets, missing_targets = check_targets_present(df, targets, tol=target_tol)
        if not ok_targets:
            reasons.append("missing_targets:" + ",".join([f"{x:.6g}" for x in missing_targets[:10]]) + ("..." if len(missing_targets) > 10 else ""))

        ok_files, missing_files = check_required_files(src_root, case_dir, df)
        if not ok_files:
            reasons.append("missing_files:" + " | ".join(missing_files[:10]) + ("..." if len(missing_files) > 10 else ""))

        if validate_npy:
            ok_npy, msg = validate_npy_shapes(src_root, case_dir, df)
            if not ok_npy:
                reasons.append(msg)

    complete = len(reasons) == 0

    rep = {
        "case_id": case_id,
        "complete": bool(complete),
        "reason": "ok" if complete else "; ".join(reasons),
        "status": status,
        "max_fraction": max_fraction,
        "n_rows": n_rows,
        "n_target_rows_summary": n_target_rows_summary,
        "n_unique_selected_frames_summary": n_unique_summary,
        "frame_table": source_name,
        "case_dir": str(case_dir),
    }
    return complete, rep, df


def copy_or_move_case(src_case: Path, dst_case: Path, mode: str, overwrite: bool, dry_run: bool) -> str:
    """
    返回 action 状态。
    """
    if dst_case.exists():
        if overwrite:
            if not dry_run:
                shutil.rmtree(dst_case)
        else:
            return "dst_exists_skip_copy"

    if dry_run:
        return f"dry_run_{mode}"

    ensure_dir(dst_case.parent)

    if mode == "copy":
        shutil.copytree(src_case, dst_case)
        return "copied"

    if mode == "move":
        shutil.move(str(src_case), str(dst_case))
        return "moved"

    raise ValueError(f"unknown mode: {mode}")


def rewrite_frame_paths_for_dst(df: pd.DataFrame, case_id: str) -> pd.DataFrame:
    """
    让输出 frame_index.csv 中的路径以 case_id/ 开头，适合相对 dst_root 使用。
    你的原 frame_meta 已经基本是这种形式，这里只做规范化。
    """
    out = df.copy()
    path_cols = [
        "frame_dir",
        "srx_map_path",
        "frame_state_npz",
        "labels_path",
        "estore_raw_path",
        "estore_log10_path",
    ]
    for col in path_cols:
        if col in out.columns:
            vals = []
            for x in out[col].tolist():
                s = norm_rel_path(x)
                if not s:
                    vals.append("")
                    continue
                p = Path(s)
                if p.is_absolute():
                    # 绝对路径不写入总索引，改成 case_id/相对文件名的形式很难可靠推断，这里保留原字符串
                    vals.append(str(p))
                    continue
                parts = Path(s).parts
                if parts and parts[0] == case_id:
                    vals.append("/".join(parts))
                else:
                    vals.append("/".join((case_id, *parts)))
            out[col] = vals

    out["compact_case_dir"] = case_id
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", required=True, help=r"源目录，例如 D:\ca_compact\proxy_raw_ca_f0025_parallel")
    ap.add_argument("--dst-root", required=True, help=r"目标清晰数据集目录，例如 D:\ca_dataset\proxy_raw_ca_f0025_complete")
    ap.add_argument("--mode", choices=["copy", "move"], default="copy")
    ap.add_argument("--fraction-interval", type=float, default=0.025)
    ap.add_argument("--stop-fraction", type=float, default=0.9875)
    ap.add_argument("--min-max-fraction", type=float, default=0.9875)
    ap.add_argument("--target-tol", type=float, default=1e-6)
    ap.add_argument("--validate-npy", action="store_true", help="读取少量 npy 检查 shape，一般更稳但会慢一点")
    ap.add_argument("--overwrite", action="store_true", help="如果目标 case 已存在，删除后重新复制/移动")
    ap.add_argument("--dry-run", action="store_true", help="只检查，不复制/移动")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    src_root = Path(args.src_root).resolve()
    dst_root = Path(args.dst_root).resolve()
    if not src_root.exists():
        raise FileNotFoundError(f"src-root not found: {src_root}")

    targets = make_target_fractions(args.fraction_interval, args.stop_fraction)

    case_dirs = sorted([p for p in src_root.iterdir() if p.is_dir() and not p.name.startswith("_")])
    if args.limit and args.limit > 0:
        case_dirs = case_dirs[:args.limit]

    reports = []
    frame_index_parts = []

    print("[INFO] src_root        =", src_root)
    print("[INFO] dst_root        =", dst_root)
    print("[INFO] cases           =", len(case_dirs))
    print("[INFO] mode            =", args.mode)
    print("[INFO] fraction targets=", len(targets), targets[:5], "...", targets[-3:])
    print("[INFO] min_max_fraction=", args.min_max_fraction)
    print("[INFO] dry_run         =", args.dry_run)

    for i, case_dir in enumerate(case_dirs, 1):
        case_id = case_dir.name
        print(f"\n[CASE {i}/{len(case_dirs)}] {case_id}")

        complete, rep, df = evaluate_case(
            src_root=src_root,
            case_dir=case_dir,
            targets=targets,
            min_max_fraction=args.min_max_fraction,
            target_tol=args.target_tol,
            validate_npy=args.validate_npy,
        )

        dst_case = dst_root / case_id
        rep["dst_case_dir"] = str(dst_case)

        if complete:
            action = copy_or_move_case(case_dir, dst_case, args.mode, args.overwrite, args.dry_run)
            rep["action"] = action
            print(f"  [OK] max_fraction={rep['max_fraction']:.6f}, rows={rep['n_rows']}, action={action}")

            if df is not None:
                df2 = rewrite_frame_paths_for_dst(df, case_id)
                frame_index_parts.append(df2)
        else:
            rep["action"] = "skip_incomplete"
            print(f"  [SKIP] {rep['reason']}")

        reports.append(rep)

    # 输出报告
    report_dir = ensure_dir(dst_root / "_reports")
    report_df = pd.DataFrame(reports)
    report_csv = report_dir / "collect_report.csv"
    report_df.to_csv(report_csv, index=False, encoding="utf-8-sig")

    complete_cases = [r["case_id"] for r in reports if r.get("complete")]
    incomplete_cases = [r["case_id"] for r in reports if not r.get("complete")]

    (report_dir / "complete_cases.txt").write_text("\n".join(complete_cases) + ("\n" if complete_cases else ""), encoding="utf-8")
    (report_dir / "incomplete_cases.txt").write_text("\n".join(incomplete_cases) + ("\n" if incomplete_cases else ""), encoding="utf-8")

    if frame_index_parts:
        frame_index = pd.concat(frame_index_parts, ignore_index=True)
    else:
        frame_index = pd.DataFrame()

    frame_index_csv = report_dir / "frame_index.csv"
    frame_index.to_csv(frame_index_csv, index=False, encoding="utf-8-sig")

    save_json({
        "src_root": str(src_root),
        "dst_root": str(dst_root),
        "mode": args.mode,
        "dry_run": args.dry_run,
        "fraction_interval": args.fraction_interval,
        "stop_fraction": args.stop_fraction,
        "min_max_fraction": args.min_max_fraction,
        "n_cases_scanned": len(case_dirs),
        "n_complete": len(complete_cases),
        "n_incomplete": len(incomplete_cases),
        "n_frame_index_rows": int(len(frame_index)),
        "targets": targets,
        "report_csv": str(report_csv),
        "frame_index_csv": str(frame_index_csv),
    }, report_dir / "run_config.json")

    print("\n========== DONE ==========")
    print(f"complete   : {len(complete_cases)}")
    print(f"incomplete : {len(incomplete_cases)}")
    print(f"report     : {report_csv}")
    print(f"frame_index: {frame_index_csv}")


if __name__ == "__main__":
    main()
