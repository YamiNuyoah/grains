#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
simple_prepare_damask_from_image.py

简化版 DAMASK 输入文件生成脚本。

用途：
  从一张分割图 / 边界图 / labels.npy 生成：
    - labels.npy
    - pixel_size.json
    - grain_id_map.json
    - polycrystal.vti
    - material.yaml      可选，默认生成
    - load.yaml          可选，默认生成
    - numerics.yaml      可选，默认生成

设计目标：
  1. 不再扫描 ROOT/case_id/pipeline_output/labels.npy；
  2. 直接在终端输入图片路径；
  3. 去掉 Web 配置、批处理、surrogate 几何特征图、逐像素 quat 场、复杂报告等功能；
  4. 默认适配“白色晶粒 + 黑色晶界”的二值/灰度图；
  5. 仍然保留 labels.npy -> polycrystal.vti 的核心逻辑。

推荐用法：
  python simple_prepare_damask_from_image.py ^
    --image "D:\code\damask\image\256\RGMask39_3_4_preprocessed_black_for_infer.png" ^
    --out "D:\code\damask\single_case\pipeline_output" ^
    --um-per-px 0.2123 ^
    --mode boundary

如果输入已经是 labels.npy：
  python simple_prepare_damask_from_image.py ^
    --image "D:\code\damask\case_0001\labels.npy" ^
    --out "D:\code\damask\single_case\pipeline_output" ^
    --um-per-px 0.2123 ^
    --mode label
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
from scipy import ndimage as ndi

try:
    from PIL import Image
except Exception:
    Image = None

try:
    import yaml
except Exception:
    yaml = None


DEFAULT_UM_PER_PX = 0.2123


# ----------------------------------------------------------------------
# 基础工具
# ----------------------------------------------------------------------
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(obj, path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def relabel_zero_based(labels: np.ndarray) -> Tuple[np.ndarray, Dict[int, int]]:
    """把任意整数标签重编号为 0, 1, 2, ...，保证 material[i] 和 grain id=i 对应。"""
    labels = labels.astype(np.int64, copy=False)
    unique_ids = np.unique(labels)
    id_map = {int(old): int(new) for new, old in enumerate(unique_ids)}
    labels_new = np.vectorize(id_map.get, otypes=[np.int32])(labels)
    return labels_new.astype(np.int32), id_map


def fill_mask_with_nearest_label(labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    把 mask=True 的像素填充为最近的非 mask 标签。
    用于：
      - 把二值边界图中的晶界像素融入最近晶粒；
      - 把 labels==0 的背景/边界融入最近晶粒。
    """
    labels = labels.copy().astype(np.int32)
    mask = mask.astype(bool)

    if not np.any(mask):
        return labels

    if not np.any(~mask):
        raise ValueError("整张图都被判定为边界/背景，无法生成晶粒标签。请调整 --boundary-thr 或 --boundary-is。")

    _, indices = ndi.distance_transform_edt(
        mask,
        return_distances=True,
        return_indices=True,
    )

    labels[mask] = labels[
        indices[0][mask],
        indices[1][mask],
    ]
    return labels


def merge_small_regions(labels: np.ndarray, min_area: int = 0, dilation_iters: int = 2) -> np.ndarray:
    """
    合并小晶粒。
    min_area<=0 时不处理。
    为了避免额外依赖 skimage，这里只用 numpy/scipy。
    """
    if min_area <= 0:
        return labels.astype(np.int32, copy=True)

    labels = labels.copy().astype(np.int32)
    ids, counts = np.unique(labels, return_counts=True)
    small_ids = [int(i) for i, c in zip(ids, counts) if int(c) < int(min_area)]

    for gid in small_ids:
        mask = labels == gid
        if not np.any(mask):
            continue

        neigh = ndi.binary_dilation(mask, iterations=dilation_iters)
        neigh_ids = labels[neigh & (~mask)]

        if neigh_ids.size == 0:
            continue

        vals, cnts = np.unique(neigh_ids, return_counts=True)
        target = int(vals[np.argmax(cnts)])
        labels[mask] = target

    return labels.astype(np.int32)


def analyze_zero_like_boundary(labels: np.ndarray) -> bool:
    """
    判断 labels==0 更像晶界/背景还是正常 grain id。
    简化版启发式：如果 0 接触很多不同正标签，通常它是晶界网络。
    """
    labels = labels.astype(np.int32, copy=False)
    if not np.any(labels == 0):
        return False

    positive = np.unique(labels[labels > 0])
    if len(positive) == 0:
        return False

    neighbors = set()

    def add_neighbors(a: np.ndarray, b: np.ndarray) -> None:
        m = (a == 0) & (b > 0)
        if np.any(m):
            neighbors.update(int(x) for x in np.unique(b[m]))
        m = (b == 0) & (a > 0)
        if np.any(m):
            neighbors.update(int(x) for x in np.unique(a[m]))

    add_neighbors(labels[:-1, :], labels[1:, :])
    add_neighbors(labels[:, :-1], labels[:, 1:])

    zero_fraction = float(np.mean(labels == 0))
    threshold = min(max(5, int(round(0.25 * len(positive)))), len(positive))
    return zero_fraction > 0.002 and len(neighbors) >= threshold


def clean_label_array(labels: np.ndarray, zero_mode: str, min_area: int) -> Tuple[np.ndarray, Dict[int, int], Dict]:
    """
    清洗任意 labels：
      1. 可选把 0 当边界/背景填掉；
      2. 可选合并小区域；
      3. 重编号为 0-based 连续整数。
    """
    if labels.ndim != 2:
        raise ValueError(f"labels 必须是二维数组，但得到 shape={labels.shape}")

    labels = labels.astype(np.int32, copy=False)
    zero_mode = zero_mode.lower().strip()
    if zero_mode not in {"auto", "keep", "fill"}:
        raise ValueError("--zero-mode 只能是 auto / keep / fill")

    before = {
        "shape": list(labels.shape),
        "min": int(labels.min()),
        "max": int(labels.max()),
        "n_unique": int(len(np.unique(labels))),
        "has_zero": bool(np.any(labels == 0)),
        "zero_fraction": float(np.mean(labels == 0)),
    }

    zero_action = "keep"
    if zero_mode == "fill" and np.any(labels == 0):
        labels = fill_mask_with_nearest_label(labels, labels == 0)
        zero_action = "fill"
    elif zero_mode == "auto" and analyze_zero_like_boundary(labels):
        labels = fill_mask_with_nearest_label(labels, labels == 0)
        zero_action = "fill_auto_boundary_like"

    labels = merge_small_regions(labels, min_area=min_area)
    labels_new, id_map = relabel_zero_based(labels)

    after = {
        "shape": list(labels_new.shape),
        "min": int(labels_new.min()),
        "max": int(labels_new.max()),
        "n_grains": int(labels_new.max() + 1),
        "n_unique": int(len(np.unique(labels_new))),
    }

    return labels_new, id_map, {
        "zero_mode": zero_mode,
        "zero_action": zero_action,
        "before": before,
        "after": after,
    }


# ----------------------------------------------------------------------
# 图片 / labels.npy -> labels
# ----------------------------------------------------------------------
def load_input_array(path: Path) -> np.ndarray:
    """
    支持：
      - .npy：直接读取二维 labels
      - .png/.jpg/.tif：读取图片数组
    """
    if not path.exists():
        raise FileNotFoundError(f"输入文件不存在：{path}")

    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        if arr.ndim != 2:
            raise ValueError(f".npy 输入必须是二维 labels，但得到 shape={arr.shape}")
        return arr.astype(np.int32)

    if Image is None:
        raise RuntimeError("当前环境没有 Pillow。请先安装：pip install pillow")

    img = Image.open(path)
    arr = np.asarray(img)

    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]

    return arr


def to_gray(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr.astype(np.float32)

    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[:, :, :3].astype(np.float32)
        return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    raise ValueError(f"无法转换为灰度图，shape={arr.shape}")


def image_as_boundary_labels(
    arr: np.ndarray,
    boundary_thr: float = 128,
    boundary_is: str = "dark",
) -> np.ndarray:
    """
    将“晶界图”转成 labels。
    默认：灰度值 < 128 的黑色区域是晶界，白色区域是晶粒内部。
    """
    gray = to_gray(arr)
    boundary_is = boundary_is.lower().strip()
    if boundary_is not in {"dark", "bright"}:
        raise ValueError("--boundary-is 只能是 dark / bright")

    if boundary_is == "dark":
        boundary = gray < float(boundary_thr)
    else:
        boundary = gray > float(boundary_thr)

    interior = ~boundary
    cc, n = ndi.label(interior)

    if n <= 0:
        raise ValueError(
            "没有检测到晶粒内部区域。请检查图片是否为黑色晶界/白色晶内，"
            "或调整 --boundary-thr / --boundary-is。"
        )

    labels = fill_mask_with_nearest_label(cc.astype(np.int32), boundary)
    return labels.astype(np.int32)


def image_as_label_map(arr: np.ndarray) -> np.ndarray:
    """
    将“已经有标签的图片”转成 labels。
    - 灰度图：不同灰度值代表不同晶粒；
    - RGB 图：不同 RGB 颜色代表不同晶粒。
    注意：如果你的图只是黑白晶界图，不要用 label 模式，要用 boundary 模式。
    """
    if arr.ndim == 2:
        labels, _ = relabel_zero_based(arr.astype(np.int64))
        return labels

    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[:, :, :3].astype(np.int64)
        h, w, _ = rgb.shape
        flat = rgb.reshape(-1, 3)

        _, inverse = np.unique(flat, axis=0, return_inverse=True)
        labels = inverse.reshape(h, w).astype(np.int32)
        return labels

    raise ValueError(f"无法作为标签图读取，shape={arr.shape}")


def auto_choose_mode(arr: np.ndarray) -> str:
    """
    简单自动判断：
      - RGB 且唯一颜色数量不多：label；
      - 其他：boundary。
    """
    if arr.ndim == 2 and np.issubdtype(arr.dtype, np.integer):
        unique = np.unique(arr)
        if len(unique) <= 4:
            return "boundary"
        return "label"

    if arr.ndim == 3 and arr.shape[2] >= 3:
        flat = arr[:, :, :3].reshape(-1, 3)
        if flat.shape[0] > 200000:
            idx = np.linspace(0, flat.shape[0] - 1, 200000).astype(np.int64)
            flat_sample = flat[idx]
        else:
            flat_sample = flat
        n_colors = len(np.unique(flat_sample, axis=0))
        if 2 < n_colors <= 1024:
            return "label"
        return "boundary"

    return "boundary"


def build_labels_from_input(
    input_path: Path,
    mode: str,
    boundary_thr: float,
    boundary_is: str,
    zero_mode: str,
    min_area: int,
) -> Tuple[np.ndarray, Dict[int, int], Dict]:
    arr = load_input_array(input_path)

    if input_path.suffix.lower() == ".npy":
        raw_labels = arr.astype(np.int32)
        used_mode = "label_npy"
    else:
        mode = mode.lower().strip()
        if mode == "auto":
            mode = auto_choose_mode(arr)

        if mode == "boundary":
            raw_labels = image_as_boundary_labels(
                arr,
                boundary_thr=boundary_thr,
                boundary_is=boundary_is,
            )
            used_mode = "boundary"
        elif mode == "label":
            raw_labels = image_as_label_map(arr)
            used_mode = "label_image"
        else:
            raise ValueError("--mode 只能是 auto / boundary / label")

    labels, id_map, clean_report = clean_label_array(
        raw_labels,
        zero_mode=zero_mode,
        min_area=min_area,
    )

    clean_report["input_path"] = str(input_path)
    clean_report["used_input_mode"] = used_mode
    return labels, id_map, clean_report


# ----------------------------------------------------------------------
# 写 VTI / YAML
# ----------------------------------------------------------------------
def write_vti(labels: np.ndarray, out_vti: Path, um_per_px: float) -> str:
    """
    优先用 damask.GeomGrid 保存 VTI；
    如果当前 Python 环境没有 damask 包，则写一个基础 XML VTI 作为兜底。
    """
    ensure_dir(out_vti.parent)

    labels = labels.astype(np.int32, copy=False)
    ny, nx = labels.shape
    voxel = float(um_per_px) * 1e-6
    size = [nx * voxel, ny * voxel, voxel]

    try:
        import damask  # type: ignore

        material = labels.reshape(ny, nx, 1).astype(np.int32)
        geom = damask.GeomGrid(material=material, size=size)
        geom.save(out_vti)
        return "damask.GeomGrid"
    except Exception as e:
        material_text = " ".join(str(int(x)) for x in labels.ravel(order="C"))
        xml = f"""<?xml version="1.0"?>
<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian">
  <ImageData WholeExtent="0 {nx} 0 {ny} 0 1" Origin="0 0 0" Spacing="{voxel} {voxel} {voxel}">
    <Piece Extent="0 {nx} 0 {ny} 0 1">
      <CellData Scalars="material">
        <DataArray type="Int32" Name="material" NumberOfComponents="1" format="ascii">
          {material_text}
        </DataArray>
      </CellData>
    </Piece>
  </ImageData>
</VTKFile>
"""
        out_vti.write_text(xml, encoding="utf-8")
        return f"plain XML fallback; damask import/save failed: {e}"


def random_quaternion(rng: np.random.Generator) -> list:
    q = rng.normal(size=4)
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return [float(x) for x in q]


def write_material_yaml(out_file: Path, n_grains: int, seed: int = 42) -> None:
    if yaml is None:
        raise RuntimeError("当前环境没有 PyYAML。请先安装：pip install pyyaml")

    rng = np.random.default_rng(seed)

    more_elastic = {
        "C_11": 4.63e11,
        "C_12": 1.67e11,
        "C_44": 1.09e11,
    }

    phenopowerlaw = {
        "N_sl": [12, 12, 24],
        "a_sl": [2.25, 2.25, 2.25],
        "dot_gamma_0_sl": [1.0e-3, 1.0e-3, 1.0e-3],
        "h_0_sl-sl": [1.5e9, 1.5e9, 1.5e9],
        "h_sl-sl": [1.2] * 48,
        "n_sl": [20, 20, 20],
        "xi_0_sl": [4.0e8, 4.5e8, 5.0e8],
        "xi_inf_sl": [9.0e8, 9.0e8, 9.0e8],
        "output": ["xi_sl", "gamma_sl"],
    }

    data = {
        "homogenization": {
            "SX": {
                "N_constituents": 1,
                "mechanical": {"type": "pass"},
            }
        },
        "phase": {
            "MoRe": {
                "lattice": "cI",
                "mechanical": {
                    "output": ["F", "P", "F_e", "F_p", "L_p", "O", "xi_sl", "gamma_sl"],
                    "elastic": {
                        "type": "Hooke",
                        **more_elastic,
                    },
                    "plastic": {
                        "type": "phenopowerlaw",
                        **phenopowerlaw,
                    },
                },
            }
        },
        "material": [],
    }

    for _ in range(int(n_grains)):
        data["material"].append({
            "homogenization": "SX",
            "constituents": [
                {
                    "phase": "MoRe",
                    "v": 1.0,
                    "O": random_quaternion(rng),
                }
            ],
        })

    ensure_dir(out_file.parent)
    with open(out_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def write_load_yaml(out_file: Path) -> None:
    if yaml is None:
        raise RuntimeError("当前环境没有 PyYAML。请先安装：pip install pyyaml")

    data = {
        "solver": {
            "mechanical": "spectral_basic",
        },
        "loadstep": [
            {
                "boundary_conditions": {
                    "mechanical": {
                        "dot_F": [["x", 0.0, 0.0], [0.0, -0.02, 0.0], [0.0, 0.0, 0.0]],
                        "P": [[0.0, "x", "x"], ["x", "x", "x"], ["x", "x", "x"]],
                    }
                },
                "discretization": {"t": 1.0, "N": 20},
                "f_out": 10,
                "f_restart": 10,
            },
            {
                "boundary_conditions": {
                    "mechanical": {
                        "dot_F": [["x", 0.0, 0.0], [0.0, -0.04, 0.0], [0.0, 0.0, 0.0]],
                        "P": [[0.0, "x", "x"], ["x", "x", "x"], ["x", "x", "x"]],
                    }
                },
                "discretization": {"t": 1.0, "N": 20},
                "f_out": 10,
                "f_restart": 10,
            },
        ],
    }

    ensure_dir(out_file.parent)
    with open(out_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def write_numerics_yaml(out_file: Path) -> None:
    if yaml is None:
        raise RuntimeError("当前环境没有 PyYAML。请先安装：pip install pyyaml")

    data = {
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
                    "PETSc_options": "-snes_type ngmres -snes_ngmres_anderson",
                },
                "FFT": {
                    "memory_efficient": True,
                    "divergence_correction": "size+grid",
                    "derivative": "continuous",
                    "FFTW_plan_mode": "FFTW_MEASURE",
                    "FFTW_timelimit": -1.0,
                },
            },
            "phase": {
                "mechanical": {
                    "r_cutback_min": 1.0e-3,
                    "r_cutback": 0.25,
                    "r_increase": 1.5,
                    "eps_rel_state": 1.0e-6,
                    "N_iter_state_max": 10,
                    "plastic": {
                        "r_linesearch_Lp": 0.5,
                        "eps_rel_Lp": 1.0e-6,
                        "eps_abs_Lp": 1.0e-8,
                        "N_iter_Lp_max": 40,
                        "f_update_jacobi_Lp": 1,
                        "integrator_state": "FPI",
                    },
                }
            },
        },
        "generic": {
            "random_seed": 0,
        },
    }

    ensure_dir(out_file.parent)
    with open(out_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def prepare_one(
    image_path: Path,
    out_dir: Path,
    um_per_px: float,
    mode: str,
    boundary_thr: float,
    boundary_is: str,
    zero_mode: str,
    min_area: int,
    seed: int,
    write_yamls: bool,
) -> None:
    ensure_dir(out_dir)

    labels, id_map, clean_report = build_labels_from_input(
        input_path=image_path,
        mode=mode,
        boundary_thr=boundary_thr,
        boundary_is=boundary_is,
        zero_mode=zero_mode,
        min_area=min_area,
    )

    np.save(out_dir / "labels.npy", labels.astype(np.int32))
    save_json({"um_per_pixel": float(um_per_px)}, out_dir / "pixel_size.json")

    vti_method = write_vti(
        labels=labels,
        out_vti=out_dir / "polycrystal.vti",
        um_per_px=um_per_px,
    )

    n_grains = int(labels.max() + 1)

    if write_yamls:
        write_material_yaml(out_dir / "material.yaml", n_grains=n_grains, seed=seed)
        write_load_yaml(out_dir / "load.yaml")
        write_numerics_yaml(out_dir / "numerics.yaml")

    save_json(
        {
            "input": str(image_path),
            "out_dir": str(out_dir),
            "um_per_pixel": float(um_per_px),
            "shape": [int(labels.shape[0]), int(labels.shape[1]), 1],
            "n_grains": n_grains,
            "min_area": int(min_area),
            "vti_writer": vti_method,
            "old_to_new": {str(k): int(v) for k, v in id_map.items()},
            "clean_report": clean_report,
            "files": {
                "labels": str(out_dir / "labels.npy"),
                "vti": str(out_dir / "polycrystal.vti"),
                "material": str(out_dir / "material.yaml") if write_yamls else None,
                "load": str(out_dir / "load.yaml") if write_yamls else None,
                "numerics": str(out_dir / "numerics.yaml") if write_yamls else None,
            },
        },
        out_dir / "prepare_simple_report.json",
    )

    print("\n[OK] DAMASK input prepared.")
    print(f"  input       : {image_path}")
    print(f"  out_dir     : {out_dir}")
    print(f"  shape       : {labels.shape[1]} x {labels.shape[0]} x 1")
    print(f"  n_grains    : {n_grains}")
    print(f"  vti         : {out_dir / 'polycrystal.vti'}")
    print(f"  vti_writer  : {vti_method}")
    if write_yamls:
        print(f"  material    : {out_dir / 'material.yaml'}")
        print(f"  load        : {out_dir / 'load.yaml'}")
        print(f"  numerics    : {out_dir / 'numerics.yaml'}")
    print(f"  report      : {out_dir / 'prepare_simple_report.json'}")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simple DAMASK input generator: image/labels.npy -> polycrystal.vti (+ optional yaml files)"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="输入图片路径。支持 png/jpg/tif 等图片，也支持二维 labels.npy。",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="输出文件夹。默认：输入文件同级 damask_input_<文件名>。",
    )
    parser.add_argument(
        "--um-per-px",
        type=float,
        default=DEFAULT_UM_PER_PX,
        help="像素尺寸，单位 um/px。默认 0.2123。",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "boundary", "label"],
        help="输入解释方式：boundary=黑/白晶界图；label=标签图；auto=自动判断。默认 auto。",
    )
    parser.add_argument(
        "--boundary-thr",
        type=float,
        default=128,
        help="boundary 模式阈值。默认 128。",
    )
    parser.add_argument(
        "--boundary-is",
        type=str,
        default="dark",
        choices=["dark", "bright"],
        help="boundary 模式中晶界是暗色还是亮色。默认 dark，即黑色晶界。",
    )
    parser.add_argument(
        "--zero-mode",
        type=str,
        default="auto",
        choices=["auto", "keep", "fill"],
        help="labels 中 0 的处理：auto=像边界才填；keep=保留为普通晶粒；fill=强制填入邻近晶粒。",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=0,
        help="小于该像素面积的晶粒会合并到邻居；0 表示不合并。默认 0。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="material.yaml 随机取向种子。默认 42。",
    )
    parser.add_argument(
        "--no-yamls",
        action="store_true",
        help="只输出 labels.npy / pixel_size.json / polycrystal.vti，不生成 material/load/numerics yaml。",
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> None:
    args = parse_args(argv)

    image_path = Path(args.image)
    if args.out is None:
        out_dir = image_path.parent / f"damask_input_{image_path.stem}"
    else:
        out_dir = Path(args.out)

    prepare_one(
        image_path=image_path,
        out_dir=out_dir,
        um_per_px=args.um_per_px,
        mode=args.mode,
        boundary_thr=args.boundary_thr,
        boundary_is=args.boundary_is,
        zero_mode=args.zero_mode,
        min_area=args.min_area,
        seed=args.seed,
        write_yamls=not args.no_yamls,
    )


if __name__ == "__main__":
    main()
