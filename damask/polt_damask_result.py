#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import h5py

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


# =========================
# 默认配置
# =========================
DEFAULT_ROOT = Path(r"D:\damask_output")

# 只是用于可选物理量纲换算；主训练建议先用 E_store_proxy_raw 或 log10
MU_SHEAR = 126e9
BURGERS = 2.73e-10


# =========================
# 基础工具
# =========================
def is_valid_hdf5(path: Path) -> bool:
    try:
        return path.exists() and path.is_file() and h5py.is_hdf5(str(path))
    except Exception:
        return False


def is_result_hdf5(path: Path) -> bool:
    name = path.name.lower()
    if "restart" in name:
        return False
    if name.endswith(".h5") and name.startswith("postproc_"):
        return False
    return path.suffix.lower() in [".hdf5", ".h5"] and is_valid_hdf5(path)


def h5_has_increment_and_geometry(path: Path) -> bool:
    try:
        with h5py.File(str(path), "r") as h5:
            inc_names = [k for k in h5.keys() if k.startswith("increment_")]
            has_inc = len(inc_names) > 0

            has_geom_root = "geometry" in h5 and "cells" in h5["geometry"]
            has_geom_inc = any(
                ("geometry" in h5[k] and "cells" in h5[k]["geometry"])
                for k in inc_names
            )

            has_mech = False
            for k in inc_names:
                inc = h5[k]
                if "phase" not in inc:
                    continue
                for ph in inc["phase"].keys():
                    phg = inc["phase"][ph]
                    if "mechanical" not in phg:
                        continue
                    mech = phg["mechanical"]
                    if "gamma_sl" in mech and "xi_sl" in mech:
                        has_mech = True
                        break
                if has_mech:
                    break

            return has_inc and (has_geom_root or has_geom_inc) and has_mech
    except Exception:
        return False


def find_hdf5_for_case(case_dir: Path) -> Path:
    """
    优先找 case_dir/pipeline_output 下的普通 DAMASK hdf5；
    找不到再在 case_dir 递归找。
    """
    case_dir = Path(case_dir)

    search_dirs = []
    if (case_dir / "pipeline_output").exists():
        search_dirs.append(case_dir / "pipeline_output")
    search_dirs.append(case_dir)

    candidates = []
    for d in search_dirs:
        for p in d.rglob("*.hdf5"):
            if is_result_hdf5(p) and h5_has_increment_and_geometry(p):
                candidates.append(p)
        for p in d.rglob("*.h5"):
            if is_result_hdf5(p) and h5_has_increment_and_geometry(p):
                candidates.append(p)

    # 去重
    candidates = list(dict.fromkeys(candidates))

    if not candidates:
        raise FileNotFoundError(f"No valid DAMASK result hdf5 found under: {case_dir}")

    # 通常真正结果文件叫 polycrystal_load_material_numerics.hdf5，优先
    preferred = [
        p for p in candidates
        if "polycrystal" in p.name.lower()
        and "load" in p.name.lower()
        and "material" in p.name.lower()
        and "numerics" in p.name.lower()
    ]
    if preferred:
        return max(preferred, key=lambda p: p.stat().st_mtime)

    return max(candidates, key=lambda p: p.stat().st_mtime)


def get_geometry_cells(h5, selected_inc: str):
    if "geometry" in h5 and "cells" in h5["geometry"]:
        return np.asarray(h5["geometry"]["cells"][()])

    inc_grp = h5[selected_inc]
    if "geometry" in inc_grp and "cells" in inc_grp["geometry"]:
        return np.asarray(inc_grp["geometry"]["cells"][()])

    raise KeyError(f"Cannot find geometry/cells in root or in {selected_inc}")


def resolve_input_h5(args) -> Path:
    if args.h5 is not None:
        h5_path = Path(args.h5)
        if not is_result_hdf5(h5_path):
            raise OSError(f"Not a valid normal DAMASK result hdf5: {h5_path}")
        return h5_path

    if args.case_dir is not None:
        return find_hdf5_for_case(Path(args.case_dir))

    raise ValueError("Please provide --h5 or --case-dir")


def increment_index(name: str) -> int:
    try:
        return int(name.split("_", 1)[1])
    except Exception:
        return -1


def find_latest_increment(h5) -> str:
    incs = [k for k in h5.keys() if k.startswith("increment_")]
    if not incs:
        raise RuntimeError("No increment_* groups found.")
    return max(incs, key=increment_index)


def find_increment_by_index(h5, idx: int) -> str:
    name = f"increment_{int(idx)}"
    if name not in h5:
        available = sorted([k for k in h5.keys() if k.startswith("increment_")], key=increment_index)
        raise KeyError(f"Cannot find {name}. Available increments: {available}")
    return name


def get_phase_name(inc_grp) -> str:
    if "phase" not in inc_grp:
        raise RuntimeError("No phase group found in increment.")
    keys = list(inc_grp["phase"].keys())
    if not keys:
        raise RuntimeError("phase group is empty.")
    if "MoRe" in keys:
        return "MoRe"
    return keys[0]


def dataset_by_alias(group, names):
    for name in names:
        if name in group:
            return name, group[name][()]
    return None, None


def reshape_cells(arr, nx, ny, nz, name="array", order="F"):
    arr = np.asarray(arr)
    n_cells = nx * ny * nz

    if arr.shape[0] != n_cells:
        raise ValueError(f"{name}: first dim {arr.shape[0]} != n_cells {n_cells}")

    new_shape = (nz, ny, nx) + arr.shape[1:]
    return arr.reshape(new_shape, order=order)


def reduce_slip_to_cell(arr, n_cells, name):
    """
    把 cell-wise + slip-wise 数据压成每个 cell 一个值。

    支持：
    - (N,)
    - (N, n_slip)
    - (N, n_slip, ...)
    """
    arr = np.asarray(arr, dtype=np.float64)

    if arr.shape[0] != n_cells:
        # 有些数据可能被保存成一维 N*n_slip，这里无法可靠知道 n_slip，直接报错更安全
        raise ValueError(
            f"{name}: first dim {arr.shape[0]} != n_cells {n_cells}. "
            f"shape={arr.shape}"
        )

    if arr.ndim == 1:
        return arr

    axes = tuple(range(1, arr.ndim))
    return np.sum(arr, axis=axes)


def compatible_energy_from_gamma_xi(gamma, xi, n_cells):
    """
    主 proxy:
        E_raw(cell) = sum_s xi_s(cell) * abs(gamma_s(cell))

    如果 gamma 和 xi 形状一致，直接逐元素乘后对 slip 维求和。
    如果其中一个是 (N,) 而另一个是 (N, n_slip)，则自动广播。
    """
    gamma = np.asarray(gamma, dtype=np.float64)
    xi = np.asarray(xi, dtype=np.float64)

    if gamma.shape[0] != n_cells:
        raise ValueError(f"gamma first dim mismatch: {gamma.shape[0]} != {n_cells}")
    if xi.shape[0] != n_cells:
        raise ValueError(f"xi first dim mismatch: {xi.shape[0]} != {n_cells}")

    g = np.abs(gamma)

    # 尽量直接广播
    try:
        e = g * xi
    except ValueError:
        # 处理 gamma=(N,n), xi=(N,) 或 gamma=(N,), xi=(N,n)
        if gamma.ndim > 1 and xi.ndim == 1:
            e = g * xi.reshape((n_cells,) + (1,) * (gamma.ndim - 1))
        elif gamma.ndim == 1 and xi.ndim > 1:
            e = g.reshape((n_cells,) + (1,) * (xi.ndim - 1)) * xi
        else:
            raise

    if e.ndim == 1:
        return e

    axes = tuple(range(1, e.ndim))
    return np.sum(e, axis=axes)


def robust_minmax_norm(arr, pmin=1.0, pmax=99.0):
    arr = np.asarray(arr, dtype=np.float64)
    finite = arr[np.isfinite(arr)]

    if finite.size == 0:
        return np.zeros_like(arr, dtype=np.float32)

    lo = np.percentile(finite, pmin)
    hi = np.percentile(finite, pmax)

    if not np.isfinite(lo) or not np.isfinite(hi) or np.isclose(lo, hi):
        lo = np.min(finite)
        hi = np.max(finite)

    if np.isclose(lo, hi):
        return np.zeros_like(arr, dtype=np.float32)

    out = (arr - lo) / (hi - lo)
    out = np.clip(out, 0.0, 1.0)
    return out.astype(np.float32)


def save_im(arr2d, title, fname, cmap="viridis"):
    arr2d = np.asarray(arr2d, dtype=np.float64)
    flat = arr2d.ravel()
    finite = flat[np.isfinite(flat)]

    if finite.size == 0:
        print(f"[WARN] Skip image {fname}: no finite values")
        return

    vmin = float(np.nanpercentile(finite, 1))
    vmax = float(np.nanpercentile(finite, 99))

    if not np.isfinite(vmin) or not np.isfinite(vmax) or np.isclose(vmin, vmax):
        vmin = float(np.nanmin(finite))
        vmax = float(np.nanmax(finite))
        if np.isclose(vmin, vmax):
            vmax = vmin + abs(vmin) * 1e-6 + 1e-12

    plt.figure(figsize=(6, 5))
    plt.imshow(arr2d, origin="lower", cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax))
    plt.colorbar(label=title)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(str(fname), dpi=200)
    plt.close()


def save_im_fixed(arr2d, title, fname, cmap="viridis", vmin=0.0, vmax=1.0):
    """Save a 2D field with a fixed color range.

    This is useful for probability-like maps such as the DAMASK-derived
    hotspot map, where 0 means background and 1 means strongest hotspot.
    """
    arr2d = np.asarray(arr2d, dtype=np.float64)
    finite = arr2d[np.isfinite(arr2d)]
    if finite.size == 0:
        print(f"[WARN] Skip image {fname}: no finite values")
        return

    plt.figure(figsize=(6, 5))
    plt.imshow(arr2d, origin="lower", cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax))
    plt.colorbar(label=title)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(str(fname), dpi=200)
    plt.close()


def make_hotspot_probability(norm01_grid, threshold=0.85, power=1.0):
    """Convert a 0-1 normalized DAMASK proxy field into a hotspot map.

    The output is not a trained probability. It is a deterministic
    high-energy-region indicator:
        hotspot = clip((norm01 - threshold) / (1 - threshold), 0, 1) ** power

    Recommended use:
    - lower threshold, e.g. 0.75: larger hotspot regions
    - higher threshold, e.g. 0.90: only the strongest local regions
    """
    arr = np.asarray(norm01_grid, dtype=np.float64)
    thr = float(threshold)
    thr = min(max(thr, 0.0), 0.999999)
    denom = max(1.0 - thr, 1e-12)
    out = np.clip((arr - thr) / denom, 0.0, 1.0)

    p = float(power)
    if np.isfinite(p) and p > 0 and not np.isclose(p, 1.0):
        out = np.power(out, p)

    out = np.where(np.isfinite(out), out, 0.0)
    return out.astype(np.float32)


def summarize(name, arr):
    arr = np.asarray(arr)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {
            "name": name,
            "shape": list(arr.shape),
            "finite": 0,
        }
    return {
        "name": name,
        "shape": list(arr.shape),
        "finite": int(finite.size),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
    }


def infer_case_dir_from_h5(h5_path: Path):
    """
    hdf5 通常在 case/pipeline_output 下。
    若不是，也尽量返回父目录。
    """
    if h5_path.parent.name == "pipeline_output":
        return h5_path.parent.parent
    return h5_path.parent


def make_output_dir(h5_path: Path, args) -> Path:
    if args.out_dir is not None:
        out = Path(args.out_dir)
    else:
        case_dir = infer_case_dir_from_h5(h5_path)
        if args.target_subdir is not None:
            subdir = args.target_subdir
        elif args.increment is None:
            subdir = "final_increment"
        else:
            subdir = f"increment_{int(args.increment)}"
        out = case_dir / "proxy_targets" / subdir

    out.mkdir(parents=True, exist_ok=True)
    return out


# =========================
# 主处理
# =========================
def process_one(args):
    input_h5 = resolve_input_h5(args)
    out_dir = make_output_dir(input_h5, args)

    print(f"[INFO] INPUT_H5 = {input_h5}")
    print(f"[INFO] OUT_DIR  = {out_dir}")

    with h5py.File(str(input_h5), "r") as h5:
        if args.increment is None:
            selected_inc = find_latest_increment(h5)
        else:
            selected_inc = find_increment_by_index(h5, args.increment)
        selected_idx = increment_index(selected_inc)

        cells = get_geometry_cells(h5, selected_inc)
        nx, ny, nz = map(int, cells[:3])
        n_cells = nx * ny * nz

        inc_grp = h5[selected_inc]
        phase = get_phase_name(inc_grp)
        mech = inc_grp["phase"][phase]["mechanical"]

        print(f"[INFO] selected increment = {selected_inc}")
        print(f"[INFO] phase = {phase}")
        print(f"[INFO] grid cells: nx={nx}, ny={ny}, nz={nz}")
        print(f"[INFO] mechanical datasets = {list(mech.keys())}")

        gamma_name, gamma = dataset_by_alias(mech, ["gamma_sl", "gamma_sl", "gamma"])
        xi_name, xi = dataset_by_alias(mech, ["xi_sl", "xi_sl", "xi"])

        if gamma is None:
            raise RuntimeError("Cannot find gamma dataset. Tried: gamma_sl, gamma_sl, gamma")

        if xi is None:
            raise RuntimeError("Cannot find xi dataset. Tried: xi_sl, xi_sl, xi")

        print(f"[INFO] using gamma dataset: {gamma_name}, shape={np.asarray(gamma).shape}")
        print(f"[INFO] using xi dataset:    {xi_name}, shape={np.asarray(xi).shape}")

        # 主 proxy：sum_s xi_s * abs(gamma_s)
        e_raw_1d = compatible_energy_from_gamma_xi(gamma, xi, n_cells)

        # 可选：如果有 L_p，也保存 Lp_norm 作为参考
        lp_name, L_p = dataset_by_alias(mech, ["L_p", "Lp"])
        lp_norm_1d = None
        if L_p is not None:
            Lp_grid = reshape_cells(L_p, nx, ny, nz, name=lp_name, order="F")
            lp_norm = np.sqrt(np.sum(np.square(Lp_grid), axis=(-2, -1)))
            lp_norm_1d = lp_norm.reshape(-1, order="F")

        # reshape 到二维/三维
        e_raw_grid = reshape_cells(e_raw_1d, nx, ny, nz, name="E_store_proxy_raw", order="F")

        # 非负化：如果 xi 里有异常负值，训练目标不建议保留负值
        e_raw_grid = np.asarray(e_raw_grid, dtype=np.float64)
        e_raw_grid = np.where(np.isfinite(e_raw_grid), e_raw_grid, 0.0)
        e_raw_grid = np.maximum(e_raw_grid, 0.0)

        # 工程量纲版：把 raw proxy 归一化到等效 rho，再转成能量密度形式
        e_norm_grid = robust_minmax_norm(e_raw_grid, 1, 99)
        rho_eff_grid = 1e14 + e_norm_grid.astype(np.float64) * 9e14
        e_density_proxy_grid = 0.5 * MU_SHEAR * (BURGERS ** 2) * rho_eff_grid

        # log 训练版
        e_log10_grid = np.log10(e_raw_grid + 1e-20)

        # DAMASK hotspot 图：
        # 注意：这不是神经网络输出的概率，而是从 E_store_proxy_norm01 中提取的高能区指示图。
        # 它的作用是让 DAMASK full simulation 结果也能像 surrogate model 一样展示第 4 张 hotspot 图。
        e_hotspot_grid = make_hotspot_probability(
            e_norm_grid,
            threshold=getattr(args, "hotspot_threshold", 0.85),
            power=getattr(args, "hotspot_power", 1.0),
        )

        # z=0 输出为 2D
        e_raw_2d = e_raw_grid[0].astype(np.float32)
        e_norm_2d = e_norm_grid[0].astype(np.float32)
        e_density_2d = e_density_proxy_grid[0].astype(np.float32)
        e_log10_2d = e_log10_grid[0].astype(np.float32)
        e_hotspot_2d = e_hotspot_grid[0].astype(np.float32)

        # 保存 npy
        np.save(out_dir / "E_store_proxy_raw.npy", np.ascontiguousarray(e_raw_2d))
        np.save(out_dir / "E_store_proxy_norm01.npy", np.ascontiguousarray(e_norm_2d))
        np.save(out_dir / "E_store_proxy_density.npy", np.ascontiguousarray(e_density_2d))
        np.save(out_dir / "E_store_proxy_log10.npy", np.ascontiguousarray(e_log10_2d))
        np.save(out_dir / "E_store_proxy_hotspot.npy", np.ascontiguousarray(e_hotspot_2d))

        # 也保存 3D，虽然你的 nz 大概率是 1
        np.save(out_dir / "E_store_proxy_raw_3d.npy", np.ascontiguousarray(e_raw_grid.astype(np.float32)))

        # 保存 gamma/xi 的简化参考图
        gamma_sum_1d = reduce_slip_to_cell(np.abs(gamma), n_cells, gamma_name)
        xi_sum_1d = reduce_slip_to_cell(xi, n_cells, xi_name)

        gamma_sum_grid = reshape_cells(gamma_sum_1d, nx, ny, nz, name="gamma_abs_sum", order="F")
        xi_sum_grid = reshape_cells(xi_sum_1d, nx, ny, nz, name="xi_sum", order="F")

        np.save(out_dir / "gamma_abs_sum.npy", np.ascontiguousarray(gamma_sum_grid[0].astype(np.float32)))
        np.save(out_dir / "xi_sum.npy", np.ascontiguousarray(xi_sum_grid[0].astype(np.float32)))

        if lp_norm_1d is not None:
            lp_norm_grid = reshape_cells(lp_norm_1d, nx, ny, nz, name="Lp_norm_flat", order="F")
            np.save(out_dir / "Lp_norm.npy", np.ascontiguousarray(lp_norm_grid[0].astype(np.float32)))

        # 图片
        save_im(e_density_2d, f"{selected_inc} | E_store_proxy_density", out_dir / "E_store_proxy_density.png", cmap="viridis")
        save_im(e_raw_2d, f"{selected_inc} | E_store_proxy_raw", out_dir / "E_store_proxy_raw.png", cmap="magma")
        save_im(e_norm_2d, f"{selected_inc} | E_store_proxy_norm01", out_dir / "E_store_proxy_norm01.png", cmap="magma")
        save_im(e_log10_2d, f"{selected_inc} | log10(E_store_proxy_raw)", out_dir / "E_store_proxy_log10.png", cmap="magma")
        save_im_fixed(e_hotspot_2d, f"{selected_inc} | DAMASK hotspot probability", out_dir / "E_store_proxy_hotspot.png", cmap="viridis", vmin=0.0, vmax=1.0)
        save_im(gamma_sum_grid[0], f"{selected_inc} | gamma_abs_sum", out_dir / "gamma_abs_sum.png", cmap="inferno")
        save_im(xi_sum_grid[0], f"{selected_inc} | xi_sum", out_dir / "xi_sum.png", cmap="cividis")

        # 保存 metadata
        meta = {
            "source_h5": str(input_h5),
            "created_at": datetime.now().isoformat(),
            "selected_increment": selected_inc,
            "selected_increment_index": selected_idx,
            "phase": phase,
            "nx": nx,
            "ny": ny,
            "nz": nz,
            "reshape_order": "F",
            "gamma_dataset": gamma_name,
            "xi_dataset": xi_name,
            "formula": "E_store_proxy_raw = sum_s xi_s * abs(gamma_s)",
            "note": "This is a DAMASK-derived stored-energy proxy, not a directly measured true stored energy.",
            "summaries": {
                "gamma": summarize(gamma_name, gamma),
                "xi": summarize(xi_name, xi),
                "E_store_proxy_raw_2d": summarize("E_store_proxy_raw_2d", e_raw_2d),
                "E_store_proxy_norm01_2d": summarize("E_store_proxy_norm01_2d", e_norm_2d),
                "E_store_proxy_density_2d": summarize("E_store_proxy_density_2d", e_density_2d),
                "E_store_proxy_log10_2d": summarize("E_store_proxy_log10_2d", e_log10_2d),
                "E_store_proxy_hotspot_2d": summarize("E_store_proxy_hotspot_2d", e_hotspot_2d),
            },
            "hotspot": {
                "formula": "clip((E_store_proxy_norm01 - threshold) / (1 - threshold), 0, 1) ** power",
                "threshold": float(getattr(args, "hotspot_threshold", 0.85)),
                "power": float(getattr(args, "hotspot_power", 1.0)),
                "note": "This is a deterministic high-energy-region indicator derived from DAMASK proxy norm01, not a trained neural-network probability.",
            },
        }

        with open(out_dir / "E_store_proxy_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"[OK] Saved E_store_proxy for {selected_inc} to: {out_dir}")
    return out_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", type=str, default=None, help="Explicit DAMASK result hdf5 path")
    parser.add_argument("--case-dir", type=str, default=None, help="One case directory")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--increment", type=int, default=None, help="DAMASK increment index to export, e.g. 20 or 40. Default: latest increment.")
    parser.add_argument("--target-subdir", type=str, default=None, help="proxy_targets subdirectory name. Default: final_increment for latest, otherwise increment_<N>.")
    parser.add_argument("--hotspot-threshold", type=float, default=0.85,
                        help="Threshold on E_store_proxy_norm01 for DAMASK hotspot map. Default: 0.85")
    parser.add_argument("--hotspot-power", type=float, default=1.0,
                        help="Power applied to DAMASK hotspot map after thresholding. Default: 1.0")
    args = parser.parse_args()

    process_one(args)


if __name__ == "__main__":
    main()