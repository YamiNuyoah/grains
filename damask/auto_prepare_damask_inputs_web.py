#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auto_prepare_damask_inputs_phenopowerlaw.py

从 pipeline_output/labels.npy 批量生成 DAMASK 输入文件：
  - polycrystal.vti
  - material.yaml       # MoRe + phenopowerlaw
  - load.yaml           # 按用户给定 load.yaml 格式
  - numerics.yaml       # 按用户给定 numerics.yaml 格式
  - quat_0.npy ~ quat_3.npy / orientation_fields.npz
  - prepare_report.json / material_source.json

目录约定：
  ROOT/case_id/pipeline_output/labels.npy

运行示例：
  python auto_prepare_damask_inputs_phenopowerlaw.py

  python auto_prepare_damask_inputs_phenopowerlaw.py --root "C:\\Users\\Yamiv\\Desktop\\grain_web\\damask\\image\\infer_result"
"""

import argparse
import hashlib
import json
import traceback
from pathlib import Path
from datetime import datetime

import numpy as np
from scipy import ndimage as ndi
import yaml
import damask

# =========================
# 配置区
# =========================
ROOT = Path(r"D:\code\grain_web\damask\web_jobs")
DAMASK_INPUT_SUBDIR = "damask_input"
PIPELINE_SUBDIR = "pipeline_output"

DEFAULT_PX_UM = 0.2123
BASE_SEED = 42
OVERWRITE = True
ZERO_LABEL_MODE = "auto"  # auto/keep/fill；auto 会只把“像边界网络的 0”填入最近晶粒

# =========================
# Mo-Re / phenopowerlaw 参数
# =========================
MORE_CONFIRMED = {
    "alloy": "Mo-14Re",
    "lattice": "cI",
    "elastic": {
        "C_11": 4.63e11,
        "C_12": 1.67e11,
        "C_44": 1.09e11,
    },
}

# 按你给的 material.yaml 形式写入
PHENOPOWERLAW_V1 = {
    "N_sl": [12, 12, 24],
    "a_sl": [2.25, 2.25, 2.25],
    "dot_gamma_0_sl": [1.0e-3, 1.0e-3, 1.0e-3],
    "h_0_sl-sl": [1.5e9, 1.5e9, 1.5e9],
    # 12 + 12 + 24 = 48 个滑移系，对应 48 个相互作用值
    "h_sl-sl": [1.2] * 48,
    "n_sl": [20, 20, 20],
    "xi_0_sl": [4.0e8, 4.5e8, 5.0e8],
    "xi_inf_sl": [9.0e8, 9.0e8, 9.0e8],
}

PHASE_MECH_OUTPUT = [
    "F", "P", "F_e", "F_p", "L_p", "O", "xi_sl", "gamma_sl"
]

PLASTIC_OUTPUT = ["xi_sl", "gamma_sl"]


WEB_CONFIG = None

def deep_merge_dict(base_obj, update_obj):
    if not isinstance(update_obj, dict):
        return base_obj
    out = dict(base_obj)
    for k, v in update_obj.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def default_web_config():
    return {
        "material": {
            "preset": "Mo-14Re",
            "phase_name": "MoRe",
            "alloy": "Mo-14Re",
            "lattice": MORE_CONFIRMED["lattice"],
            "elastic": dict(MORE_CONFIRMED["elastic"]),
            "plastic_model": "phenopowerlaw",
            "plastic": dict(PHENOPOWERLAW_V1),
        },
        "load": {
            "solver": "spectral_basic",
            "f_out": 10,
            "f_restart": 10,
            "steps": [
                {
                    "name": "step_1",
                    "dot_F": [["x", 0.0, 0.0], [0.0, -0.02, 0.0], [0.0, 0.0, 0.0]],
                    "P": [[0.0, "x", "x"], ["x", "x", "x"], ["x", "x", "x"]],
                    "t": 1.0,
                    "N": 20,
                },
                {
                    "name": "step_2",
                    "dot_F": [["x", 0.0, 0.0], [0.0, -0.04, 0.0], [0.0, 0.0, 0.0]],
                    "P": [[0.0, "x", "x"], ["x", "x", "x"], ["x", "x", "x"]],
                    "t": 1.0,
                    "N": 20,
                },
            ],
        },
        "numerics": {
            "N_staggered_iter_max": 10,
            "N_cutback_max": 3,
            "N_iter_min": 1,
            "N_iter_max": 100,
            "eps_abs_div_P": 1.0e-4,
            "eps_rel_div_P": 5.0e-4,
            "eps_abs_P": 1.0e3,
            "eps_rel_P": 1.0e-3,
            "eps_abs_curl_F": 1.0e-10,
            "eps_rel_curl_F": 5.0e-4,
            "alpha": 1.0,
            "beta": 1.0,
            "update_gamma": False,
        },
    }


def load_web_config(path=None):
    cfg = default_web_config()
    if path:
        p = Path(path)
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                user_cfg = json.load(f)
            cfg = deep_merge_dict(cfg, user_cfg)
    return cfg


def cfg_material(config=None):
    return (config or WEB_CONFIG or default_web_config()).get("material", {})


def cfg_load(config=None):
    return (config or WEB_CONFIG or default_web_config()).get("load", {})


def cfg_numerics(config=None):
    return (config or WEB_CONFIG or default_web_config()).get("numerics", {})


# =========================
# 通用工具
# =========================
def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def deterministic_case_seed(case_name: str, base_seed: int = BASE_SEED) -> int:
    """
    不用 Python 内置 hash()，避免每次启动 Python 后 hash salt 不同导致取向变化。
    """
    h = hashlib.md5(case_name.encode("utf-8")).hexdigest()
    return int(h[:8], 16) + int(base_seed)


def renumber_labels_zero_based(labels: np.ndarray):
    unique_ids = np.unique(labels)
    id_map = {int(old): int(new) for new, old in enumerate(unique_ids)}
    labels_new = np.vectorize(id_map.get, otypes=[np.int32])(labels)
    return labels_new, id_map


def analyze_zero_label(labels: np.ndarray) -> dict:
    """
    判断 labels==0 更像“正常晶粒 0”还是“边界/背景 0”。

    pipeline_from_labels.py 输出通常已经是 0-based，所以 0 经常是正常晶粒。
    因此这里默认不盲目填 0，而是看 0 是否接触大量不同邻居：
    - 如果 0 是一圈晶界网络，它会接触很多 grain id；
    - 如果 0 是一个普通晶粒，它通常只接触少数邻居。
    """
    labels = labels.astype(np.int32, copy=False)
    zero_mask = labels == 0
    total = int(labels.size)
    zero_count = int(zero_mask.sum())
    unique_ids = np.unique(labels)
    positive_ids = unique_ids[unique_ids > 0]

    neighbors = set()

    def add_neighbors(a, b):
        # a/b 是相邻像素标签数组
        m = (a == 0) & (b > 0)
        if np.any(m):
            neighbors.update(int(x) for x in np.unique(b[m]))
        m = (b == 0) & (a > 0)
        if np.any(m):
            neighbors.update(int(x) for x in np.unique(a[m]))

    if zero_count > 0:
        add_neighbors(labels[:-1, :], labels[1:, :])
        add_neighbors(labels[:, :-1], labels[:, 1:])

    zero_fraction = zero_count / total if total else 0.0
    n_positive = int(len(positive_ids))
    n_zero_neighbors = int(len(neighbors))

    # 自适应阈值：晶粒越多，边界网络会接触更多邻居。
    # min(..., n_positive) 避免小晶粒数时阈值超过可用邻居数。
    if n_positive <= 0:
        neighbor_threshold = 0
    else:
        neighbor_threshold = min(max(5, int(round(0.25 * n_positive))), n_positive)

    zero_is_boundary_like = bool(
        zero_count > 0
        and zero_fraction > 0.002
        and n_zero_neighbors >= neighbor_threshold
    )

    return {
        "has_zero": bool(zero_count > 0),
        "zero_count": zero_count,
        "zero_fraction": float(zero_fraction),
        "n_unique": int(len(unique_ids)),
        "min_label": int(labels.min()) if labels.size else None,
        "max_label": int(labels.max()) if labels.size else None,
        "n_positive_labels": n_positive,
        "n_zero_neighbor_labels": n_zero_neighbors,
        "zero_neighbor_threshold": int(neighbor_threshold),
        "zero_neighbor_labels_preview": sorted(list(neighbors))[:50],
        "zero_is_boundary_like": zero_is_boundary_like,
    }


def fill_zero_with_nearest_label(labels: np.ndarray) -> np.ndarray:
    """把 labels==0 的区域填充成最近的非 0 label。"""
    labels = labels.copy().astype(np.int32)
    zero_mask = labels == 0

    if not np.any(zero_mask):
        return labels

    if not np.any(labels != 0):
        raise ValueError("labels 全部为 0，无法填充到最近晶粒。")

    _, indices = ndi.distance_transform_edt(
        zero_mask,
        return_distances=True,
        return_indices=True,
    )

    labels[zero_mask] = labels[
        indices[0][zero_mask],
        indices[1][zero_mask],
    ]

    return labels


def handle_zero_label_before_vti(labels: np.ndarray, mode: str = ZERO_LABEL_MODE):
    """
    生成 VTI 前处理 labels==0。

    mode:
      keep: 永远保留 0，认为它是正常 grain id；
      fill: 永远把 0 当边界/背景填掉；
      auto: 只有当 0 看起来像边界网络时才填掉。
    """
    mode = str(mode).lower().strip()
    if mode not in ("auto", "keep", "fill"):
        raise ValueError("ZERO_LABEL_MODE must be 'auto', 'keep', or 'fill'")

    before = analyze_zero_label(labels)
    action = "keep"

    if mode == "fill" and before["has_zero"]:
        labels = fill_zero_with_nearest_label(labels)
        action = "fill"
    elif mode == "auto" and before["zero_is_boundary_like"]:
        labels = fill_zero_with_nearest_label(labels)
        action = "fill_auto_boundary_like"

    after = analyze_zero_label(labels)
    return labels.astype(np.int32), {
        "mode": mode,
        "action": action,
        "before": before,
        "after": after,
    }


def random_quaternion_damask():
    q = damask.Rotation.from_random().quaternion
    return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def save_material_source_info(pipeline_output_dir: Path):
    info = {
        "model_type": "phenopowerlaw",
        "strategy": {
            "note": (
                "Switched from dislotungsten to phenopowerlaw for faster DAMASK runs. "
                "The generated material.yaml follows the user-provided phenopowerlaw template. "
                "rho_mob/rho_dip/tau_pass/Lambda_sl are not available in phenopowerlaw output; "
                "use F/F_e/F_p/L_p/O/P/xi_sl/gamma_sl to construct proxy fields if needed."
            ),
            "orientation": (
                "Each grain receives one random DAMASK quaternion O. "
                "The same O values are saved to quat_0.npy ~ quat_3.npy for CNN input."
            ),
        },
        "MoRe_confirmed": MORE_CONFIRMED,
        "phenopowerlaw_current_v1": PHENOPOWERLAW_V1,
        "phase_mechanical_output": PHASE_MECH_OUTPUT,
        "plastic_output": PLASTIC_OUTPUT,
    }
    save_json(info, pipeline_output_dir / "material_source.json")


# =========================
# Step 1: 生成 VTI
# =========================
def make_vti_from_pipeline_output(pipeline_output_dir: Path, verbose=True):
    labels_path = pipeline_output_dir / "labels.npy"
    if not labels_path.exists():
        return False, f"labels.npy not found in {pipeline_output_dir}"

    labels = np.load(labels_path)
    if labels.ndim != 2:
        return False, f"labels.npy shape={labels.shape}, expected 2D"

    labels = labels.astype(np.int32, copy=False)

    # 保险检查：pipeline_output/labels.npy 通常是 0-based，0 可能是正常晶粒；
    # 只有当 0 看起来像“边界网络”时才自动填掉。
    labels, zero_report = handle_zero_label_before_vti(labels, mode=ZERO_LABEL_MODE)

    if verbose:
        b = zero_report["before"]
        a = zero_report["after"]
        print(
            f"[zero-check] mode={zero_report['mode']}, action={zero_report['action']}, "
            f"before: has_zero={b['has_zero']}, frac={b['zero_fraction']:.4%}, "
            f"zero_neighbors={b['n_zero_neighbor_labels']}/{b['n_positive_labels']}, "
            f"boundary_like={b['zero_is_boundary_like']}; "
            f"after: has_zero={a['has_zero']}, frac={a['zero_fraction']:.4%}"
        )

    ny, nx = labels.shape

    pixel_file = pipeline_output_dir / "pixel_size.json"
    px_um = DEFAULT_PX_UM
    if pixel_file.exists():
        pj = load_json(pixel_file, {})
        px_um = float(pj.get("um_per_pixel", DEFAULT_PX_UM))

    labels_new, id_map = renumber_labels_zero_based(labels)

    save_json(zero_report, pipeline_output_dir / "zero_label_check.json")

    voxel = px_um * 1e-6
    size = [nx * voxel, ny * voxel, voxel]
    material = labels_new.reshape(ny, nx, 1).astype(np.int32)

    geom = damask.GeomGrid(material=material, size=size)
    out_vti = pipeline_output_dir / "polycrystal.vti"
    geom.save(out_vti)

    # 同时把 0-based labels 覆盖保存到 pipeline_output，保证后续 material[i] 对应 grain id i
    np.save(pipeline_output_dir / "labels.npy", labels_new.astype(np.int32))

    save_json(
        {
            "old_to_new": {str(k): v for k, v in id_map.items()},
            "zero_label_mode": ZERO_LABEL_MODE,
            "zero_label_action": zero_report["action"],
            "zero_label_before": zero_report["before"],
            "zero_label_after": zero_report["after"],
            "n_grains": int(len(id_map)),
            "shape": [int(ny), int(nx), 1],
            "voxel_size_m": voxel,
            "um_per_pixel": px_um,
        },
        pipeline_output_dir / "grain_id_map.json",
    )

    return True, f"Saved {out_vti}; labels.npy renumbered to 0-based consecutive IDs"


# =========================
# Step 2: 生成 material.yaml
# =========================
def read_vti_grains(vti_file: Path):
    geom = damask.GeomGrid.load(vti_file)
    grain_ids = np.unique(geom.material)
    return np.sort(grain_ids.astype(int))


def generate_material_yaml(grain_ids, output_file: Path, seed=None, material_config=None):
    if seed is not None:
        np.random.seed(seed)

    material_config = material_config or cfg_material()
    elastic = material_config.get("elastic", MORE_CONFIRMED["elastic"])
    plastic = material_config.get("plastic", PHENOPOWERLAW_V1)
    phase_name = material_config.get("phase_name", "MoRe")
    lattice = material_config.get("lattice", MORE_CONFIRMED["lattice"])

    def get_plastic(name, default=None):
        if default is None:
            default = PHENOPOWERLAW_V1.get(name)
        return plastic.get(name, default)

    data = {
        "homogenization": {
            "SX": {
                "N_constituents": 1,
                "mechanical": {"type": "pass"},
            }
        },
        "phase": {
            phase_name: {
                "lattice": lattice,
                "mechanical": {
                    "output": PHASE_MECH_OUTPUT,
                    "elastic": {
                        "type": "Hooke",
                        "C_11": float(elastic.get("C_11", MORE_CONFIRMED["elastic"]["C_11"])),
                        "C_12": float(elastic.get("C_12", MORE_CONFIRMED["elastic"]["C_12"])),
                        "C_44": float(elastic.get("C_44", MORE_CONFIRMED["elastic"]["C_44"])),
                    },
                    "plastic": {
                        "type": material_config.get("plastic_model", "phenopowerlaw"),
                        "N_sl": get_plastic("N_sl"),
                        "a_sl": get_plastic("a_sl"),
                        "dot_gamma_0_sl": get_plastic("dot_gamma_0_sl"),
                        "h_0_sl-sl": get_plastic("h_0_sl-sl"),
                        "h_sl-sl": get_plastic("h_sl-sl"),
                        "n_sl": get_plastic("n_sl"),
                        "xi_0_sl": get_plastic("xi_0_sl"),
                        "xi_inf_sl": get_plastic("xi_inf_sl"),
                        "output": PLASTIC_OUTPUT,
                    },
                },
            }
        },
    }

    materials = []
    for _gid in grain_ids:
        quat = random_quaternion_damask()
        materials.append(
            {
                "homogenization": "SX",
                "constituents": [
                    {
                        "phase": phase_name,
                        "v": 1.0,
                        "O": quat,
                    }
                ],
            }
        )

    data["material"] = materials

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    return len(materials)


def make_material_from_vti(pipeline_output_dir: Path, seed=None, material_config=None):
    vti_file = pipeline_output_dir / "polycrystal.vti"
    if not vti_file.exists():
        return False, f"{vti_file} not found"

    grain_ids = read_vti_grains(vti_file)
    out_yaml = pipeline_output_dir / "material.yaml"
    nmat = generate_material_yaml(grain_ids, out_yaml, seed=seed, material_config=material_config)
    plastic_type = (material_config or cfg_material()).get("plastic_model", "phenopowerlaw")
    return True, f"Wrote {out_yaml} with {nmat} materials; plastic.type={plastic_type}"

def build_orientation_fields_from_material(pipeline_output_dir: Path):
    """
    从 pipeline_output/labels.npy + material.yaml 构建逐像素四元数字段。
    约定：
      - labels.npy 是 0-based 连续 grain id
      - material.yaml 中第 i 个 material 条目对应 grain id = i
    输出：
      quat_0.npy, quat_1.npy, quat_2.npy, quat_3.npy
      orientation_fields.npz
    """
    labels_path = pipeline_output_dir / "labels.npy"
    material_path = pipeline_output_dir / "material.yaml"

    if not labels_path.exists():
        return False, f"{labels_path} not found"
    if not material_path.exists():
        return False, f"{material_path} not found"

    labels = np.load(labels_path)
    if labels.ndim != 2:
        return False, f"labels.npy shape={labels.shape}, expected 2D"

    with open(material_path, "r", encoding="utf-8") as f:
        mat_data = yaml.safe_load(f)

    materials = mat_data.get("material", None)
    if materials is None or not isinstance(materials, list) or len(materials) == 0:
        return False, "material.yaml does not contain valid 'material' list"

    n_materials = len(materials)
    max_gid = int(labels.max())
    min_gid = int(labels.min())

    if min_gid < 0 or max_gid >= n_materials:
        return False, (
            f"labels grain id range = [{min_gid}, {max_gid}], but material count = {n_materials}. "
            "material.yaml and labels.npy are inconsistent."
        )

    quats = np.zeros((n_materials, 4), dtype=np.float32)

    for i, m in enumerate(materials):
        try:
            q = m["constituents"][0]["O"]
            if len(q) != 4:
                return False, f"material[{i}] quaternion length != 4"
            quats[i] = np.asarray(q, dtype=np.float32)
        except Exception as e:
            return False, f"failed to parse quaternion for material[{i}]: {e}"

    quat_0 = quats[labels, 0]
    quat_1 = quats[labels, 1]
    quat_2 = quats[labels, 2]
    quat_3 = quats[labels, 3]

    np.save(pipeline_output_dir / "quat_0.npy", quat_0.astype(np.float32))
    np.save(pipeline_output_dir / "quat_1.npy", quat_1.astype(np.float32))
    np.save(pipeline_output_dir / "quat_2.npy", quat_2.astype(np.float32))
    np.save(pipeline_output_dir / "quat_3.npy", quat_3.astype(np.float32))

    np.savez_compressed(
        pipeline_output_dir / "orientation_fields.npz",
        quat_0=quat_0.astype(np.float32),
        quat_1=quat_1.astype(np.float32),
        quat_2=quat_2.astype(np.float32),
        quat_3=quat_3.astype(np.float32),
    )

    return True, f"Wrote quaternion fields to {pipeline_output_dir}"


# =========================
# Step 3: 生成 load.yaml
# =========================
def write_load_yaml(output_path: Path, load_config=None):
    load_config = load_config or cfg_load()
    f_out = int(load_config.get("f_out", 10))
    f_restart = int(load_config.get("f_restart", 10))
    steps = load_config.get("steps") or default_web_config()["load"]["steps"]

    data = {
        "solver": {
            "mechanical": load_config.get("solver", "spectral_basic")
        },
        "loadstep": []
    }

    for step in steps:
        data["loadstep"].append({
            "boundary_conditions": {
                "mechanical": {
                    "dot_F": step.get("dot_F"),
                    "P": step.get("P"),
                }
            },
            "discretization": {
                "t": float(step.get("t", 1.0)),
                "N": int(float(step.get("N", 20))),
            },
            "f_out": f_out,
            "f_restart": f_restart,
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    return True, f"Wrote {output_path}"

# =========================
# Step 4: 生成 numerics.yaml
# =========================
def write_numerics_yaml(output_path: Path, numerics_config=None):
    ncfg = numerics_config or cfg_numerics()
    data = {
        "solver": {
            "grid": {
                "N_staggered_iter_max": int(ncfg.get("N_staggered_iter_max", 10)),
                "N_cutback_max": int(ncfg.get("N_cutback_max", 3)),
                "mechanical": {
                    "N_iter_min": int(ncfg.get("N_iter_min", 1)),
                    "N_iter_max": int(ncfg.get("N_iter_max", 100)),
                    "eps_abs_div(P)": float(ncfg.get("eps_abs_div_P", 1.0e-4)),
                    "eps_rel_div(P)": float(ncfg.get("eps_rel_div_P", 5.0e-4)),
                    "eps_abs_P": float(ncfg.get("eps_abs_P", 1.0e3)),
                    "eps_rel_P": float(ncfg.get("eps_rel_P", 1.0e-3)),
                    "eps_abs_curl(F)": float(ncfg.get("eps_abs_curl_F", 1.0e-10)),
                    "eps_rel_curl(F)": float(ncfg.get("eps_rel_curl_F", 5.0e-4)),
                    "alpha": float(ncfg.get("alpha", 1.0)),
                    "beta": float(ncfg.get("beta", 1.0)),
                    "update_gamma": bool(ncfg.get("update_gamma", False)),
                    "PETSc_options": ncfg.get("PETSc_options", "-snes_type ngmres -snes_ngmres_anderson"),
                },
                "FFT": {
                    "memory_efficient": bool(ncfg.get("memory_efficient", True)),
                    "divergence_correction": ncfg.get("divergence_correction", "size+grid"),
                    "derivative": ncfg.get("derivative", "continuous"),
                    "FFTW_plan_mode": ncfg.get("FFTW_plan_mode", "FFTW_MEASURE"),
                    "FFTW_timelimit": float(ncfg.get("FFTW_timelimit", -1.0)),
                },
            },
            "phase": {
                "mechanical": {
                    "r_cutback_min": float(ncfg.get("r_cutback_min", 1.0e-3)),
                    "r_cutback": float(ncfg.get("r_cutback", 0.25)),
                    "r_increase": float(ncfg.get("r_increase", 1.5)),
                    "eps_rel_state": float(ncfg.get("eps_rel_state", 1.0e-6)),
                    "N_iter_state_max": int(ncfg.get("N_iter_state_max", 10)),
                    "plastic": {
                        "r_linesearch_Lp": float(ncfg.get("r_linesearch_Lp", 0.5)),
                        "eps_rel_Lp": float(ncfg.get("eps_rel_Lp", 1.0e-6)),
                        "eps_abs_Lp": float(ncfg.get("eps_abs_Lp", 1.0e-8)),
                        "N_iter_Lp_max": int(ncfg.get("N_iter_Lp_max", 40)),
                        "f_update_jacobi_Lp": int(ncfg.get("f_update_jacobi_Lp", 1)),
                        "integrator_state": ncfg.get("integrator_state", "FPI"),
                    },
                }
            },
        },
        "generic": {
            "random_seed": int(ncfg.get("random_seed", 0)),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    return True, f"Wrote {output_path}"

# =========================
# 单 case 处理
# =========================
def process_case(case_dir: Path, verbose=True, base_seed=BASE_SEED, damask_config=None):
    pipeline_output = case_dir / PIPELINE_SUBDIR
    if not pipeline_output.exists():
        return {
            "case": case_dir.name,
            "status": "skipped",
            "reason": f"{PIPELINE_SUBDIR} not found",
        }

    report = {
        "case": case_dir.name,
        "status": "ok",
        "steps": [],
    }

    try:
        ok, msg = make_vti_from_pipeline_output(pipeline_output, verbose=verbose)
        report["steps"].append({"step": "make_vti", "ok": ok, "message": msg})
        if not ok:
            report["status"] = "error"
            return report

        case_seed = deterministic_case_seed(case_dir.name, base_seed=base_seed)
        ok, msg = make_material_from_vti(pipeline_output, seed=case_seed, material_config=cfg_material(damask_config))
        report["steps"].append({"step": "make_material", "ok": ok, "message": msg})
        if not ok:
            report["status"] = "error"
            return report

        save_material_source_info(pipeline_output)
        save_json(damask_config or default_web_config(), pipeline_output / "damask_config_used.json")

        ok, msg = build_orientation_fields_from_material(pipeline_output)
        report["steps"].append({"step": "build_orientation_fields", "ok": ok, "message": msg})
        if not ok:
            report["status"] = "error"
            return report

        ok, msg = write_load_yaml(pipeline_output / "load.yaml", load_config=cfg_load(damask_config))
        report["steps"].append({"step": "write_load", "ok": ok, "message": msg})
        if not ok:
            report["status"] = "error"
            return report

        ok, msg = write_numerics_yaml(pipeline_output / "numerics.yaml", numerics_config=cfg_numerics(damask_config))
        report["steps"].append({"step": "write_numerics", "ok": ok, "message": msg})
        if not ok:
            report["status"] = "error"
            return report

        save_json(report, pipeline_output / "prepare_report.json")
        return report

    except Exception as e:
        report["status"] = "error"
        report["error"] = str(e)
        report["traceback"] = traceback.format_exc()
        try:
            save_json(report, pipeline_output / "prepare_report.json")
        except Exception:
            pass
        return report


# =========================
# 批处理
# =========================
def batch_prepare(root=ROOT, verbose=True, base_seed=BASE_SEED, damask_config=None):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"{root} not found")

    summaries = []
    subs = sorted([p for p in root.iterdir() if p.is_dir()])

    for sub in subs:
        if verbose:
            print(f"[{datetime.now().isoformat()}] Processing case {sub.name} ...")
        rep = process_case(sub, verbose=verbose, base_seed=base_seed, damask_config=damask_config)
        summaries.append(rep)
        if verbose:
            print(f" -> {rep['status']}")
            if rep.get("status") != "ok":
                print(f"    reason/error: {rep.get('reason') or rep.get('error')}")

    batch_report = {
        "run_at": datetime.now().isoformat(),
        "root": str(root),
        "model_type": "phenopowerlaw",
        "cases": summaries,
    }

    report_path = root / f"prepare_damask_phenopowerlaw_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    save_json(batch_report, report_path)

    print(f"\nBatch finished. Report saved to {report_path}")
    return summaries


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=str(ROOT), help="infer_result root path")
    parser.add_argument("--base-seed", type=int, default=BASE_SEED, help="base random seed for orientations")
    parser.add_argument(
        "--zero-mode",
        type=str,
        default=ZERO_LABEL_MODE,
        choices=["auto", "keep", "fill"],
        help="生成 VTI 前如何处理 labels==0：auto=只填边界网络状 0；keep=保留 0 为正常晶粒；fill=强制填掉 0",
    )
    parser.add_argument("--config-json", type=str, default=None, help="Web DAMASK config JSON for material/load/numerics")
    parser.add_argument("--quiet", action="store_true", help="less console output")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ZERO_LABEL_MODE = args.zero_mode
    WEB_CONFIG = load_web_config(args.config_json)
    batch_prepare(root=Path(args.root), verbose=not args.quiet, base_seed=args.base_seed, damask_config=WEB_CONFIG)
