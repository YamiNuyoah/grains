
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_estore_package_from_labels.py

把第一部分输出的 labels.npy + pixel_size.json 转换成第二部分 all-overfit / fullres-hotrank
推理所需的标准 zip 包。

输入：
  - labels.npy
  - pixel_size.json，可选。如果不传，会尝试从 labels.npy 同目录读取。
输出 zip 标准结构：
  sample_xxx/
    input/
      labels.npy
      pixel_size.json
      material.yaml
      load.yaml
      numerics.yaml
      grain_stats.csv
      metadata.json
    data/input/                      # 兼容旧 infer_srxnet 的 global vector 读取习惯
      labels.npy
      pixel_size.json
      material.yaml
      load.yaml
      numerics.yaml
    features/step_0/
      GS_map.npy
      LGB_map.npy
      LGC_map.npy
      GB_mask.npy
      quat_0.npy ~ quat_3.npy
      valid_mask.npy
      boundary_invalid_mask.npy
      TJ_mask.npy
      distance_to_GB.npy
      distance_to_TJ.npy
      gb_misori_mean.npy
      gb_misori_max.npy
      schmid_*.npy
      load_*.npy
      useful_channels_allfast_v2.txt
    useful_channels_allfast_v2.txt
    standard_package_manifest.json

用法示例：
  conda activate grains
  cd D:\code\grain_web

  python .\CNN\prepare_estore_package_from_labels.py ^
    --labels "inference\data\output\0001_inference\result_xxx\labels.npy" ^
    --out-root "inference\data\srx_packages" ^
    --sample-name sample_0001 ^
    --zip-out "inference\data\srx_packages\sample_0001_estore_input.zip"
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage import measure

try:
    import yaml
except Exception as e:
    raise RuntimeError("缺少 PyYAML，请先运行：python -m pip install pyyaml") from e


# =========================================================
# allfast 41 通道列表：需要和 all-overfit checkpoint 中 ckpt['channels'] 一致
# =========================================================
ALLFAST_CHANNELS = [
    "GS_map.npy",
    "LGB_map.npy",
    "LGC_map.npy",
    "GB_mask.npy",
    "quat_0.npy",
    "quat_1.npy",
    "quat_2.npy",
    "quat_3.npy",
    "valid_mask.npy",
    "boundary_invalid_mask.npy",
    "TJ_mask.npy",
    "distance_to_GB.npy",
    "distance_to_TJ.npy",
    "gb_misori_mean.npy",
    "gb_misori_max.npy",
    "schmid_max_y.npy",
    "schmid_top3_mean_y.npy",
    "schmid_anisotropy_y.npy",
    "schmid_trace_cos2_y.npy",
    "schmid_trace_sin2_y.npy",
    "schmid_max_z.npy",
    "schmid_top3_mean_z.npy",
    "schmid_anisotropy_z.npy",
    "schmid_trace_cos2_z.npy",
    "schmid_trace_sin2_z.npy",
    "schmid_max_y_RT.npy",
    "schmid_top3_mean_y_RT.npy",
    "schmid_anisotropy_y_RT.npy",
    "schmid_trace_cos2_y_RT.npy",
    "schmid_trace_sin2_y_RT.npy",
    "schmid_max_z_RT.npy",
    "schmid_top3_mean_z_RT.npy",
    "schmid_anisotropy_z_RT.npy",
    "schmid_trace_cos2_z_RT.npy",
    "schmid_trace_sin2_z_RT.npy",
    "load_n_steps.npy",
    "load_total_t.npy",
    "load_total_N.npy",
    "load_dotF_yy_0.npy",
    "load_dotF_yy_1.npy",
    "load_dotF_absmax.npy",
]

SCHMID_SUFFIXES = ["y", "z", "y_RT", "z_RT"]
IMAGE_PLANE_NORMAL = np.array([0.0, 0.0, 1.0], dtype=np.float64)


# =========================================================
# 基础 IO
# =========================================================
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def save_json(obj, p: Path):
    ensure_dir(p.parent)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(p: Path, default=None):
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def deterministic_seed(name: str, base_seed: int = 2026) -> int:
    h = hashlib.md5(name.encode("utf-8")).hexdigest()
    return (int(h[:8], 16) + int(base_seed)) % (2**32 - 1)


def load_labels(labels_path: Path) -> np.ndarray:
    arr = np.load(labels_path)
    if arr.ndim != 2:
        raise ValueError(f"labels.npy 必须是 2D，当前 shape={arr.shape}")
    return arr.astype(np.int64)


def fill_zero_with_nearest_label(labels: np.ndarray) -> np.ndarray:
    labels = labels.copy()
    zero = labels == 0
    if not zero.any():
        return labels
    if not np.any(labels != 0):
        raise ValueError("labels 全部为 0，无法填充。")
    _, idx = ndi.distance_transform_edt(zero, return_distances=True, return_indices=True)
    labels[zero] = labels[idx[0][zero], idx[1][zero]]
    return labels


def merge_small_regions(labels: np.ndarray, min_area: int = 20, dilation_iters: int = 2) -> np.ndarray:
    labels = labels.copy()
    # skimage regionprops 默认忽略 label 0；为了不误伤 0，先整体 +1
    props = measure.regionprops(labels.astype(np.int64) + 1)
    small = []
    for p in props:
        old_gid = int(p.label - 1)
        if p.area < min_area:
            small.append(old_gid)
    for gid in small:
        mask = labels == gid
        if not mask.any():
            continue
        nb = ndi.binary_dilation(mask, iterations=dilation_iters)
        ids = labels[nb]
        ids = ids[ids != gid]
        if ids.size == 0:
            continue
        vals, cnt = np.unique(ids, return_counts=True)
        labels[mask] = vals[np.argmax(cnt)]
    return labels


def relabel_zero_based(labels: np.ndarray):
    u = np.unique(labels)
    id_map = {int(old): int(new) for new, old in enumerate(u)}
    out = np.vectorize(id_map.get, otypes=[np.int32])(labels)
    return out.astype(np.int32), id_map


# =========================================================
# 几何图
# =========================================================
def compute_gb_mask(labels: np.ndarray) -> np.ndarray:
    gb = np.zeros(labels.shape, dtype=np.uint8)
    d = labels[:-1, :] != labels[1:, :]
    gb[:-1, :] |= d
    gb[1:, :] |= d
    d = labels[:, :-1] != labels[:, 1:]
    gb[:, :-1] |= d
    gb[:, 1:] |= d
    return gb.astype(np.float32)


def compute_geometry_maps(labels: np.ndarray, um_per_px: float):
    h, w = labels.shape
    gb = compute_gb_mask(labels)
    lgb = ndi.distance_transform_edt(1 - gb.astype(np.uint8)).astype(np.float32) * float(um_per_px)

    gs = np.zeros((h, w), dtype=np.float32)
    lgc = np.zeros((h, w), dtype=np.float32)

    props = measure.regionprops(labels.astype(np.int64) + 1)
    for p in props:
        gid = int(p.label - 1)
        mask = labels == gid
        if not mask.any():
            continue
        area = float(p.area)
        eq_d = math.sqrt(4.0 * area / math.pi) * float(um_per_px)
        gs[mask] = eq_d

        cy, cx = p.centroid
        yy, xx = np.where(mask)
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        dmax = max(float(dist.max()), 1e-8)
        lgc[yy, xx] = (dist / dmax).astype(np.float32)

    return gs.astype(np.float32), lgb.astype(np.float32), lgc.astype(np.float32), gb.astype(np.float32)


def save_grain_stats(labels: np.ndarray, um_per_px: float, out_csv: Path):
    props = measure.regionprops(labels.astype(np.int64) + 1)
    ensure_dir(out_csv.parent)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["grain_id", "area_px", "area_um2", "eq_diameter_px", "eq_diameter_um", "centroid_x_px", "centroid_y_px"])
        for p in props:
            gid = int(p.label - 1)
            area_px = float(p.area)
            eq_px = math.sqrt(4.0 * area_px / math.pi)
            cy, cx = p.centroid
            wr.writerow([gid, area_px, area_px * um_per_px * um_per_px, eq_px, eq_px * um_per_px, cx, cy])


# =========================================================
# 取向与 Schmid
# =========================================================
def random_quaternions(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4)).astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    q[q[:, 0] < 0] *= -1.0
    return q.astype(np.float32)


def normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def canonical_vec(v: np.ndarray) -> np.ndarray:
    for x in v:
        if abs(float(x)) > 1e-12:
            return -v if x < 0 else v
    return v


def unique_dirs(raw_dirs) -> np.ndarray:
    out, keys = [], set()
    for v in raw_dirs:
        v = canonical_vec(normalize(np.asarray(v, dtype=np.float64)))
        key = tuple(np.round(v, 8))
        if key not in keys:
            keys.add(key)
            out.append(v)
    return np.asarray(out, dtype=np.float64)


def permutations_with_signs(base):
    import itertools
    arrs = set()
    for p in set(itertools.permutations(base)):
        nz = [i for i, x in enumerate(p) if abs(x) > 1e-12]
        for signs in itertools.product([-1, 1], repeat=len(nz)):
            v = list(p)
            for idx, s in zip(nz, signs):
                v[idx] *= s
            arrs.add(tuple(v))
    return [np.asarray(v, dtype=np.float64) for v in arrs]


def make_bcc_slip_systems():
    import itertools
    dirs_111 = unique_dirs([np.array(s, dtype=np.float64) for s in itertools.product([-1, 1], repeat=3)])
    normal_raw = []
    normal_raw += permutations_with_signs((1, 1, 0))
    normal_raw += permutations_with_signs((1, 1, 2))
    normal_raw += permutations_with_signs((1, 2, 3))
    normals = unique_dirs(normal_raw)

    slip_dirs, slip_normals, keys = [], [], set()
    for n in normals:
        for d in dirs_111:
            if abs(float(np.dot(n, d))) < 1e-8:
                nn, dd = canonical_vec(n), canonical_vec(d)
                key = tuple(np.round(np.concatenate([nn, dd]), 8))
                if key not in keys:
                    keys.add(key)
                    slip_normals.append(nn)
                    slip_dirs.append(dd)
    return np.asarray(slip_dirs, dtype=np.float64), np.asarray(slip_normals, dtype=np.float64)


SLIP_DIRS_C, SLIP_NORMALS_C = make_bcc_slip_systems()


def normalize_quat_field(q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), eps)
    q[q[..., 0] < 0] *= -1.0
    return q


def quat_wxyz_to_matrix(q: np.ndarray, use_r_transpose: bool = False) -> np.ndarray:
    q = normalize_quat_field(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1 - 2 * (y*y + z*z)
    R[..., 0, 1] = 2 * (x*y - w*z)
    R[..., 0, 2] = 2 * (x*z + w*y)
    R[..., 1, 0] = 2 * (x*y + w*z)
    R[..., 1, 1] = 1 - 2 * (x*x + z*z)
    R[..., 1, 2] = 2 * (y*z - w*x)
    R[..., 2, 0] = 2 * (x*z - w*y)
    R[..., 2, 1] = 2 * (y*z + w*x)
    R[..., 2, 2] = 1 - 2 * (x*x + y*y)
    return np.swapaxes(R, -1, -2) if use_r_transpose else R


def compute_schmid_maps(q_field: np.ndarray, load_dir: np.ndarray, suffix: str, use_r_transpose: bool) -> dict[str, np.ndarray]:
    h, w, _ = q_field.shape
    R = quat_wxyz_to_matrix(q_field.reshape(-1, 4), use_r_transpose=use_r_transpose)
    L = normalize(np.asarray(load_dir, dtype=np.float64).reshape(1, 3))[0]
    plane_n = normalize(IMAGE_PLANE_NORMAL.reshape(1, 3))[0]

    d_s = np.einsum("nij,sj->nsi", R, SLIP_DIRS_C)
    n_s = np.einsum("nij,sj->nsi", R, SLIP_NORMALS_C)
    schmid = np.abs(np.einsum("nsi,i->ns", d_s, L) * np.einsum("nsi,i->ns", n_s, L))
    mx = schmid.max(axis=1)
    top3 = np.sort(schmid, axis=1)[:, -3:].mean(axis=1)

    idx = schmid.argmax(axis=1)
    active_n = n_s[np.arange(n_s.shape[0]), idx]
    active_d = d_s[np.arange(d_s.shape[0]), idx]
    trace = np.cross(active_n, plane_n[None, :])
    bad = np.linalg.norm(trace[:, :2], axis=1) < 1e-8
    trace[bad] = active_d[bad]
    txy = normalize(trace[:, :2])
    tx, ty = txy[:, 0], txy[:, 1]
    cos2 = tx * tx - ty * ty
    sin2 = 2.0 * tx * ty

    mx = mx.reshape(h, w).astype(np.float32)
    top3 = top3.reshape(h, w).astype(np.float32)
    return {
        f"schmid_max_{suffix}.npy": mx,
        f"schmid_top3_mean_{suffix}.npy": top3,
        f"schmid_anisotropy_{suffix}.npy": np.clip(mx - top3, 0, 1).astype(np.float32),
        f"schmid_trace_cos2_{suffix}.npy": cos2.reshape(h, w).astype(np.float32),
        f"schmid_trace_sin2_{suffix}.npy": sin2.reshape(h, w).astype(np.float32),
    }


def quat_misori_norm01(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    dot = np.clip(np.abs(np.sum(q1 * q2, axis=-1)), 0.0, 1.0)
    angle = np.minimum(2.0 * np.arccos(dot), np.pi)
    return (angle / np.pi).astype(np.float32)


def max_filter2d(a: np.ndarray, iters: int = 1) -> np.ndarray:
    out = a.astype(np.float32)
    for _ in range(max(0, int(iters))):
        out = ndi.maximum_filter(out, size=3, mode="nearest")
    return out.astype(np.float32)


def compute_gb_misori_maps(q: np.ndarray, labels: np.ndarray, valid: np.ndarray) -> dict[str, np.ndarray]:
    q = normalize_quat_field(q)
    h, w = labels.shape
    valid = valid > 0.5
    sum_map = np.zeros((h, w), dtype=np.float32)
    cnt_map = np.zeros((h, w), dtype=np.float32)
    max_map = np.zeros((h, w), dtype=np.float32)

    def add_pair(a, b):
        nonlocal sum_map, cnt_map, max_map
        is_gb = (labels[a] != labels[b]) & valid[a] & valid[b]
        ang = quat_misori_norm01(q[a], q[b])
        ta = np.zeros((h, w), dtype=np.float32)
        tb = np.zeros((h, w), dtype=np.float32)
        ta[a] = ang * is_gb
        tb[b] = ang * is_gb
        sum_map += ta + tb
        cnt_map += (ta > 0).astype(np.float32) + (tb > 0).astype(np.float32)
        max_map = np.maximum(max_map, np.maximum(ta, tb))

    add_pair((slice(None), slice(0, w-1)), (slice(None), slice(1, w)))
    add_pair((slice(0, h-1), slice(None)), (slice(1, h), slice(None)))

    mean = np.zeros((h, w), dtype=np.float32)
    ok = cnt_map > 0
    mean[ok] = sum_map[ok] / cnt_map[ok]
    return {
        "gb_misori_mean.npy": max_filter2d(mean, 1),
        "gb_misori_max.npy": max_filter2d(max_map, 1),
    }


def normalize_distance(d: np.ndarray) -> np.ndarray:
    finite = d[np.isfinite(d)]
    if finite.size == 0:
        return np.zeros_like(d, dtype=np.float32)
    hi = float(np.percentile(finite, 99.0))
    if hi <= 1e-8:
        return np.zeros_like(d, dtype=np.float32)
    return np.clip(d / hi, 0.0, 1.0).astype(np.float32)


def distance_to_mask(mask: np.ndarray) -> np.ndarray:
    m = mask > 0.5
    if m.sum() == 0:
        return np.ones(mask.shape, dtype=np.float32)
    return normalize_distance(ndi.distance_transform_edt(~m).astype(np.float32))


def tj_mask_from_labels(labels: np.ndarray, valid_mask: np.ndarray, gb_mask: np.ndarray) -> np.ndarray:
    valid = valid_mask > 0.5
    h, w = labels.shape
    tj = np.zeros((h, w), dtype=bool)
    pl = np.pad(labels, 1, mode="edge")
    pv = np.pad(valid, 1, mode="constant", constant_values=False)
    for y in range(h):
        for x in range(w):
            vv = pv[y:y+3, x:x+3]
            if not vv.any():
                continue
            ids = pl[y:y+3, x:x+3][vv]
            if np.unique(ids).size >= 3:
                tj[y, x] = True
    tj &= ndi.binary_dilation(gb_mask > 0.5, iterations=2)
    lab, n = ndi.label(tj)
    out = np.zeros_like(tj, dtype=bool)
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if ys.size:
            out[int(round(float(ys.mean()))), int(round(float(xs.mean())))] = True
    return out.astype(np.float32)


# =========================================================
# yaml 和 load 常量
# =========================================================
def default_load_yaml(dotf0: float, dotf1: float, n0: int, n1: int, t0: float, t1: float):
    data = {
        "solver": {"mechanical": "spectral_basic"},
        "loadstep": [
            {
                "boundary_conditions": {
                    "mechanical": {
                        "dot_F": [["x", 0.0, 0.0], [0.0, float(dotf0), 0.0], [0.0, 0.0, 0.0]],
                        "P": [[0.0, "x", "x"], ["x", "x", "x"], ["x", "x", "x"]],
                    }
                },
                "discretization": {"t": float(t0), "N": int(n0)},
                "f_out": 10,
                "f_restart": 10,
            },
            {
                "boundary_conditions": {
                    "mechanical": {
                        "dot_F": [["x", 0.0, 0.0], [0.0, float(dotf1), 0.0], [0.0, 0.0, 0.0]],
                        "P": [[0.0, "x", "x"], ["x", "x", "x"], ["x", "x", "x"]],
                    }
                },
                "discretization": {"t": float(t1), "N": int(n1)},
                "f_out": 10,
                "f_restart": 10,
            },
        ],
    }
    return data


def default_material_yaml(quats: np.ndarray):
    data = {
        "homogenization": {"SX": {"N_constituents": 1, "mechanical": {"type": "pass"}}},
        "phase": {
            "MoRe": {
                "lattice": "cI",
                "mechanical": {
                    "output": ["F", "P", "F_e", "F_p", "L_p", "O", "xi_sl", "gamma_sl"],
                    "elastic": {"type": "Hooke", "C_11": 4.63e11, "C_12": 1.67e11, "C_44": 1.09e11},
                    "plastic": {
                        "type": "phenopowerlaw",
                        "N_sl": [12, 12, 24],
                        "a_sl": [2.25, 2.25, 2.25],
                        "dot_gamma_0_sl": [1e-3, 1e-3, 1e-3],
                        "h_0_sl-sl": [1.5e9, 1.5e9, 1.5e9],
                        "h_sl-sl": [1.2] * 48,
                        "n_sl": [20, 20, 20],
                        "xi_0_sl": [4.0e8, 4.5e8, 5.0e8],
                        "xi_inf_sl": [9.0e8, 9.0e8, 9.0e8],
                        "output": ["xi_sl", "gamma_sl"],
                    },
                },
            }
        },
        "material": [],
    }
    for q in quats:
        data["material"].append({"homogenization": "SX", "constituents": [{"phase": "MoRe", "v": 1.0, "O": [float(x) for x in q]}]})
    return data


def default_numerics_yaml():
    return {
        "solver": {
            "grid": {
                "N_staggered_iter_max": 10,
                "N_cutback_max": 3,
                "mechanical": {
                    "N_iter_min": 1,
                    "N_iter_max": 100,
                    "eps_abs_div(P)": 1.0e-4,
                    "eps_rel_div(P)": 5.0e-4,
                    "eps_abs_P": 1.0e3,
                    "eps_rel_P": 1.0e-3,
                    "eps_abs_curl(F)": 1.0e-10,
                    "eps_rel_curl(F)": 5.0e-4,
                    "alpha": 1.0,
                    "beta": 1.0,
                    "update_gamma": False,
                },
                "FFT": {"memory_efficient": True, "divergence_correction": "size+grid", "derivative": "continuous"},
            }
        },
        "generic": {"random_seed": 0},
    }


def write_yaml(obj, p: Path):
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


def load_channel_values(load_data, shape):
    steps = load_data.get("loadstep", []) or []
    vals = {name: 0.0 for name in ALLFAST_CHANNELS if name.startswith("load_")}
    vals["load_n_steps.npy"] = float(len(steps))
    total_t = 0.0
    total_N = 0.0
    absmax = 0.0
    for i, st in enumerate(steps):
        disc = st.get("discretization", {}) or {}
        total_t += float(disc.get("t", 0.0) or 0.0)
        total_N += float(disc.get("N", 0.0) or 0.0)
        dotF = (((st.get("boundary_conditions", {}) or {}).get("mechanical", {}) or {}).get("dot_F", None))
        if dotF is not None:
            for row in dotF:
                for v in row:
                    if isinstance(v, (int, float)):
                        absmax = max(absmax, abs(float(v)))
            if len(dotF) > 1 and len(dotF[1]) > 1 and isinstance(dotF[1][1], (int, float)):
                if i == 0:
                    vals["load_dotF_yy_0.npy"] = float(dotF[1][1])
                elif i == 1:
                    vals["load_dotF_yy_1.npy"] = float(dotF[1][1])
    vals["load_total_t.npy"] = total_t
    vals["load_total_N.npy"] = total_N
    vals["load_dotF_absmax.npy"] = absmax
    return {k: np.full(shape, float(v), dtype=np.float32) for k, v in vals.items()}


# =========================================================
# 标准包构建
# =========================================================
def write_feature(step_dir: Path, name: str, arr: np.ndarray):
    ensure_dir(step_dir)
    np.save(step_dir / name, np.asarray(arr, dtype=np.float32))



def resolve_labels_and_pixel_args(args):
    """
    支持两种输入方式：

    方式 1：直接传 labels.npy
      --labels D:\code\grain_web\inference\data\output\0034_inference\damask_input\labels.npy

    方式 2：直接传第一部分的 damask_input 文件夹
      --damask-input-dir D:\code\grain_web\inference\data\output\0034_inference\damask_input

    也兼容把 --labels 写成文件夹路径的情况。
    """
    damask_input_dir = Path(args.damask_input_dir) if getattr(args, "damask_input_dir", None) else None

    labels_arg = getattr(args, "labels", None)
    if labels_arg:
        lp = Path(labels_arg)
        if lp.is_dir():
            damask_input_dir = lp
            labels_path = lp / "labels.npy"
        else:
            labels_path = lp
    elif damask_input_dir is not None:
        labels_path = damask_input_dir / "labels.npy"
    else:
        raise ValueError("必须提供 --labels 或 --damask-input-dir")

    if not labels_path.exists():
        raise FileNotFoundError(f"找不到 labels.npy: {labels_path}")

    if getattr(args, "pixel_size_json", None):
        pixel_json = Path(args.pixel_size_json)
    elif damask_input_dir is not None and (damask_input_dir / "pixel_size.json").exists():
        pixel_json = damask_input_dir / "pixel_size.json"
    else:
        pixel_json = labels_path.parent / "pixel_size.json"

    return labels_path, pixel_json, damask_input_dir


def build_standard_sample(args):
    labels_path, pixel_json, source_damask_input_dir = resolve_labels_and_pixel_args(args)

    sample_name = args.sample_name
    if not sample_name:
        sample_name = "sample_" + labels_path.stem

    out_root = Path(args.out_root)
    sample_dir = out_root / sample_name
    if sample_dir.exists() and args.overwrite:
        shutil.rmtree(sample_dir)
    ensure_dir(sample_dir)

    input_dir = sample_dir / "input"
    data_input_dir = sample_dir / "data" / "input"
    # 新增：保留一份 damask_input，供第二部分推理结束后继续复制到 RVE 结果目录
    damask_input_dir = sample_dir / "damask_input"
    step_dir = sample_dir / "features" / "step_0"
    ensure_dir(input_dir)
    ensure_dir(data_input_dir)
    ensure_dir(damask_input_dir)
    ensure_dir(step_dir)

    # pixel size
    um_per_px = args.um_per_px
    if um_per_px is None:
        pj = load_json(pixel_json, {}) if pixel_json.exists() else {}
        um_per_px = float(pj.get("um_per_pixel", pj.get("pixel_size_um", 0.2123)))

    labels_raw = load_labels(labels_path)
    if args.zero_mode == "fill":
        labels_raw = fill_zero_with_nearest_label(labels_raw)
    if args.min_area and args.min_area > 0:
        labels_raw = merge_small_regions(labels_raw, min_area=args.min_area)
    labels, id_map = relabel_zero_based(labels_raw)

    h, w = labels.shape
    n_grains = int(labels.max() + 1)

    # 几何
    gs, lgb, lgc, gb = compute_geometry_maps(labels, um_per_px)
    valid = np.ones((h, w), dtype=np.float32)
    invalid = np.zeros((h, w), dtype=np.float32)
    tj = tj_mask_from_labels(labels, valid, gb)

    # 取向。若没有 EBSD，使用 deterministic random orientation。
    seed = deterministic_seed(sample_name, args.seed)
    grain_quats = random_quaternions(n_grains, seed=seed)
    q_field = grain_quats[labels]
    for i in range(4):
        write_feature(step_dir, f"quat_{i}.npy", q_field[..., i])

    # load/material/numerics
    load_data = default_load_yaml(args.dotf_yy_0, args.dotf_yy_1, args.load_N0, args.load_N1, args.load_t0, args.load_t1)
    material_data = default_material_yaml(grain_quats)
    numerics_data = default_numerics_yaml()

    write_yaml(load_data, input_dir / "load.yaml")
    write_yaml(material_data, input_dir / "material.yaml")
    write_yaml(numerics_data, input_dir / "numerics.yaml")

    # input 和 data/input 同步，兼容旧接口。
    np.save(input_dir / "labels.npy", labels.astype(np.int32))
    save_json({"um_per_pixel": float(um_per_px)}, input_dir / "pixel_size.json")
    for fn in ["labels.npy", "pixel_size.json", "load.yaml", "material.yaml", "numerics.yaml"]:
        shutil.copy2(input_dir / fn, data_input_dir / fn)

    # 第三部分 CA surrogate 只需要 labels.npy 和 pixel_size.json。
    # 这里在 zip 顶层保留 damask_input/，第二部分推理结束时会自动复制到 RVE 输出目录。
    for fn in ["labels.npy", "pixel_size.json"]:
        shutil.copy2(input_dir / fn, damask_input_dir / fn)

    # 基础 feature
    write_feature(step_dir, "GS_map.npy", gs)
    write_feature(step_dir, "LGB_map.npy", lgb)
    write_feature(step_dir, "LGC_map.npy", lgc)
    write_feature(step_dir, "GB_mask.npy", gb)
    write_feature(step_dir, "valid_mask.npy", valid)
    write_feature(step_dir, "boundary_invalid_mask.npy", invalid)
    write_feature(step_dir, "TJ_mask.npy", tj)
    write_feature(step_dir, "distance_to_GB.npy", distance_to_mask(gb))
    write_feature(step_dir, "distance_to_TJ.npy", distance_to_mask(tj))
    np.save(step_dir / "labels.npy", labels.astype(np.int32))
    np.savez_compressed(step_dir / "orientation_fields.npz", quat_0=q_field[...,0], quat_1=q_field[...,1], quat_2=q_field[...,2], quat_3=q_field[...,3])

    # misorientation
    for name, arr in compute_gb_misori_maps(q_field, labels, valid).items():
        write_feature(step_dir, name, arr)

    # Schmid
    configs = [
        ("y", np.array([0.0, 1.0, 0.0]), False),
        ("z", np.array([0.0, 0.0, 1.0]), False),
        ("y_RT", np.array([0.0, 1.0, 0.0]), True),
        ("z_RT", np.array([0.0, 0.0, 1.0]), True),
    ]
    for suffix, load_dir, use_rt in configs:
        for name, arr in compute_schmid_maps(q_field, load_dir, suffix, use_rt).items():
            write_feature(step_dir, name, arr)

    # load scalar maps
    for name, arr in load_channel_values(load_data, labels.shape).items():
        write_feature(step_dir, name, arr)

    # stats / metadata
    save_grain_stats(labels, float(um_per_px), input_dir / "grain_stats.csv")
    save_json({
        "sample_name": sample_name,
        "shape": [int(h), int(w)],
        "n_grains": n_grains,
        "um_per_pixel": float(um_per_px),
        "source_labels": str(labels_path),
        "source_pixel_size_json": str(pixel_json) if pixel_json and Path(pixel_json).exists() else None,
        "source_damask_input_dir": str(source_damask_input_dir) if source_damask_input_dir is not None else None,
        "packaged_damask_input_dir": str(damask_input_dir),
        "zero_mode": args.zero_mode,
        "min_area": int(args.min_area),
        "orientation_mode": "deterministic_random_quaternion_per_grain",
        "orientation_seed": int(seed),
        "old_to_new": {str(k): int(v) for k, v in id_map.items()},
        "note": "This package contains the standard non-target inputs required by all-overfit E_store inference. For true trained-case reconstruction, use the same orientation fields as training if available.",
    }, input_dir / "metadata.json")
    shutil.copy2(input_dir / "metadata.json", sample_dir / "metadata.json")
    shutil.copy2(input_dir / "grain_stats.csv", data_input_dir / "grain_stats.csv")

    ch_text = "\n".join(ALLFAST_CHANNELS) + "\n"
    (step_dir / "useful_channels_allfast_v2.txt").write_text(ch_text, encoding="utf-8")
    (sample_dir / "useful_channels_allfast_v2.txt").write_text(ch_text, encoding="utf-8")

    # 完整性检查
    missing = [c for c in ALLFAST_CHANNELS if not (step_dir / c).exists()]
    if missing:
        raise RuntimeError(f"标准包缺少通道: {missing}")

    manifest = {
        "format": "estore_standard_input_zip_v1",
        "sample_name": sample_name,
        "sample_dir": str(sample_dir),
        "required_for_infer": {
            "feature_dir": "features/step_0",
            "channels": ALLFAST_CHANNELS,
            "checkpoint": "外部提供 best_model.pth，不放入 zip",
        },
        "bridge_to_ca_surrogate": {
            "damask_input_dir": "damask_input",
            "labels": "damask_input/labels.npy",
            "pixel_size_json": "damask_input/pixel_size.json",
            "note": "第二部分 infer_estore_overfit_bridge.py 会把这里复制到 RVE 输出目录。",
        },
        "n_channels": len(ALLFAST_CHANNELS),
        "missing_channels": missing,
    }
    save_json(manifest, sample_dir / "standard_package_manifest.json")

    # zip
    zip_out = Path(args.zip_out) if args.zip_out else out_root / f"{sample_name}_estore_input.zip"
    ensure_dir(zip_out.parent)
    if zip_out.exists():
        zip_out.unlink()
    with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sample_dir.rglob("*"):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(out_root)))

    print("[DONE]")
    print("sample_dir:", sample_dir)
    print("zip_out:   ", zip_out)
    print("channels:  ", len(ALLFAST_CHANNELS))
    print("shape:     ", labels.shape)
    print("n_grains:  ", n_grains)
    return sample_dir, zip_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=None, help="第一部分输出的 labels.npy；也可以直接传 damask_input 文件夹")
    ap.add_argument("--damask-input-dir", default=None, help="第一部分输出文件夹中的 damask_input 目录，里面应包含 labels.npy 和 pixel_size.json")
    ap.add_argument("--pixel-size-json", default=None, help="第一部分输出的 pixel_size.json，可选；不传则优先使用 damask_input/pixel_size.json")
    ap.add_argument("--um-per-px", type=float, default=None, help="覆盖 pixel_size.json 中的 um_per_pixel")
    ap.add_argument("--out-root", required=True, help="标准 sample 文件夹和 zip 的输出根目录")
    ap.add_argument("--sample-name", default=None, help="zip 顶层 sample 文件夹名")
    ap.add_argument("--zip-out", default=None, help="输出 zip 路径")
    ap.add_argument("--min-area", type=int, default=20)
    ap.add_argument("--zero-mode", choices=["fill", "keep"], default="fill")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--overwrite", action="store_true")

    # load 参数，之后可以从前端表单传进来
    ap.add_argument("--dotf-yy-0", type=float, default=-0.02)
    ap.add_argument("--dotf-yy-1", type=float, default=-0.04)
    ap.add_argument("--load-N0", type=int, default=20)
    ap.add_argument("--load-N1", type=int, default=20)
    ap.add_argument("--load-t0", type=float, default=1.0)
    ap.add_argument("--load-t1", type=float, default=1.0)

    args = ap.parse_args()
    build_standard_sample(args)


if __name__ == "__main__":
    main()
