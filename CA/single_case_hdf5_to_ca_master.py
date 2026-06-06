# -*- coding: utf-8 -*-
r"""
Single-case full pipeline:

DAMASK HDF5 / existing E_store npy
  -> E_store_proxy_raw.npy + E_store_proxy_log10.npy
  -> run MESCA/CA once
  -> sample frames by SRX fraction interval, default 0.0025
  -> save compact CA master data for:
       1) morphology surrogate: E_store + labels + T + target_fraction -> SRX_map
       2) kinetics surrogate:   E_store + labels + T + time -> SRX_fraction / S-curve
       3) future boundary model: N_GRAIN / N_PT_GB / derived boundary masks
  -> optionally delete raw CA step outputs to save disk space.

Example:
conda activate latent_ca_starter
cd D:\code\CA
python .\single_case_hdf5_to_ca_master.py `
  --case-dir "D:\damask_output\img_00413_RGMask5_1_3_preprocessed_black_for_infer" `
  --mesca-root "D:\code\CA\mesca-main" `
  --base-config "D:\code\CA\runs\ca_surrogate_dataset\ca_raw_train_20260510_115301\default\calculation.json" `
  --out-root "D:\o" `
  --compact-root "D:\ca_master" `
  --method single_master_f0025 `
  --fraction-interval 0.0025 `
  --stop-fraction 0.9999 `
  --result-output-frequency 10 `
  --max-output-steps 10000 `
  --total-time 10000000000 `
  --cleanup-original `
  --progress-interval 30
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
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

STATE_NAMES = ("N_SRX", "N_SRX_FRACTION", "N_GRAIN", "N_PT_GB")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Single-case DAMASK HDF5/E_store -> CA master compact dataset."
    )
    p.add_argument("--case-dir", required=True, type=Path,
                   help="Single DAMASK case directory, e.g. D:\\damask_output\\<case>.")
    p.add_argument("--mesca-root", required=True, type=Path, help="Path to mesca-main.")
    p.add_argument("--base-config", required=True, type=Path, help="Base calculation.json.")
    p.add_argument("--out-root", required=True, type=Path, help="Temporary raw CA output root, e.g. D:\\o.")
    p.add_argument("--compact-root", required=True, type=Path, help="Compact master dataset root, e.g. D:\\ca_master.")
    p.add_argument("--method", default="single_master_f0025", help="Run name.")

    # Optional direct inputs. If omitted, script searches inside --case-dir.
    p.add_argument("--hdf5", type=Path, default=None, help="DAMASK HDF5/H5 file. Used only if E_store npy is missing or --overwrite-estore is set.")
    p.add_argument("--labels", type=Path, default=None, help="labels.npy. If omitted, search in case-dir.")
    p.add_argument("--pixel-size", type=Path, default=None, help="pixel_size.json. If omitted, search in case-dir.")
    p.add_argument("--estore-raw", type=Path, default=None, help="Existing E_store_proxy_raw.npy. If omitted, search or extract from HDF5.")
    p.add_argument("--estore-log10", type=Path, default=None, help="Existing E_store_proxy_log10.npy. If omitted, search or generate from raw.")
    p.add_argument("--overwrite-estore", action="store_true", help="Force extracting E_store from HDF5 even if E_store npy exists.")
    p.add_argument("--final-increment", type=int, default=None,
                   help="Prefer a specific DAMASK increment, e.g. 40. If omitted, prefer largest increment found.")
    p.add_argument("--hdf5-keywords", default="E_store,stored_energy,estore,Estore",
                   help="Comma-separated dataset name keywords for HDF5 extraction.")

    # CA controls.
    p.add_argument("--fraction-interval", type=float, default=0.0025)
    p.add_argument("--stop-fraction", type=float, default=0.99)
    p.add_argument("--result-output-frequency", type=int, default=10)
    p.add_argument("--max-output-steps", type=int, default=10000)
    p.add_argument("--total-time", type=float, default=None)
    p.add_argument("--temperature", type=float, default=None, help="Override first loadcase temperature, Kelvin.")
    p.add_argument("--python-exe", type=Path, default=Path(sys.executable))
    p.add_argument("--cleanup-original", action="store_true", help="Delete raw CA output after compact packing.")
    p.add_argument("--no-png", action="store_true", help="Do not generate PNG previews.")
    p.add_argument("--progress-interval", type=float, default=30.0)
    p.add_argument("--print-mesca-lines", action="store_true", help="Also print selected MESCA stdout lines.")
    p.add_argument("--skip-ca", action="store_true", help="Only prepare/extract E_store and config, do not run MESCA.")

    # Morphology guard: avoid CA results that are only a green SRX mask with too few recrystallized grain IDs.
    p.add_argument("--morphology-preset", choices=["none", "safe"], default=os.environ.get("CA_MORPHOLOGY_PRESET", "safe"),
                   help="safe: boost nucleation and suppress excessive coarsening so N_GRAIN/N_SRX morphology is visible.")
    p.add_argument("--min-srx-grain-ids", type=int, default=int(os.environ.get("CA_MIN_SRX_GRAIN_IDS", "8")),
                   help="Minimum number of new SRX grain IDs required inside the final SRX mask.")
    p.add_argument("--min-recr-gb-pixels", type=int, default=int(os.environ.get("CA_MIN_RECR_GB_PIXELS", "128")),
                   help="Minimum recrystallized-grain-boundary pixels required for morphology quality.")
    p.add_argument("--max-retune-attempts", type=int, default=int(os.environ.get("CA_MAX_RETUNE_ATTEMPTS", "2")),
                   help="Extra CA reruns with stronger nucleation if morphology quality is poor.")
    p.add_argument("--no-auto-retune-grains", action="store_true",
                   help="Disable automatic rerun when N_GRAIN/N_SRX morphology is too poor.")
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
        if p and p.exists():
            return p
    return None


def find_first_recursive(root: Path, names: list[str]) -> Path | None:
    for name in names:
        hits = list(root.rglob(name))
        if hits:
            return sorted(hits, key=lambda p: len(str(p)))[0]
    return None


def find_case_inputs(args: argparse.Namespace) -> dict[str, Path]:
    case_dir = args.case_dir.resolve()
    if not case_dir.exists():
        raise FileNotFoundError(f"case-dir not found: {case_dir}")

    labels = args.labels or find_first_existing([
        case_dir / "pipeline_output" / "labels.npy",
        case_dir / "input" / "labels.npy",
        case_dir / "labels.npy",
    ]) or find_first_recursive(case_dir, ["labels.npy"])
    if labels is None or not labels.exists():
        raise FileNotFoundError("labels.npy not found. Pass --labels explicitly.")

    pixel = args.pixel_size or find_first_existing([
        case_dir / "pipeline_output" / "pixel_size.json",
        case_dir / "input" / "pixel_size.json",
        case_dir / "pixel_size.json",
    ]) or find_first_recursive(case_dir, ["pixel_size.json"])

    e_raw = args.estore_raw or find_first_existing([
        case_dir / "proxy_targets" / "final_increment" / "E_store_proxy_raw.npy",
        case_dir / "proxy_targets" / "E_store_proxy_raw.npy",
        case_dir / "pipeline_output" / "E_store_proxy_raw.npy",
        case_dir / "E_store_proxy_raw.npy",
    ]) or find_first_recursive(case_dir, ["E_store_proxy_raw.npy"])

    e_log = args.estore_log10 or find_first_existing([
        case_dir / "proxy_targets" / "final_increment" / "E_store_proxy_log10.npy",
        case_dir / "proxy_targets" / "E_store_proxy_log10.npy",
        case_dir / "pipeline_output" / "E_store_proxy_log10.npy",
        case_dir / "E_store_proxy_log10.npy",
    ]) or find_first_recursive(case_dir, ["E_store_proxy_log10.npy"])

    hdf5 = args.hdf5 or find_first_recursive(case_dir, ["*.hdf5", "*.h5"])
    # find_first_recursive doesn't support glob patterns; do it manually.
    if hdf5 is None:
        hits = list(case_dir.rglob("*.hdf5")) + list(case_dir.rglob("*.h5"))
        hdf5 = sorted(hits, key=lambda p: p.stat().st_mtime, reverse=True)[0] if hits else None

    out = {"case_dir": case_dir, "case_id": case_dir.name, "labels": labels.resolve()}
    if pixel is not None and pixel.exists():
        out["pixel_size"] = pixel.resolve()
    if e_raw is not None and e_raw.exists() and not args.overwrite_estore:
        out["E_store_proxy_raw"] = e_raw.resolve()
    if e_log is not None and e_log.exists() and not args.overwrite_estore:
        out["E_store_proxy_log10"] = e_log.resolve()
    if hdf5 is not None and hdf5.exists():
        out["hdf5"] = hdf5.resolve()
    return out


def normalize_log10_from_raw(raw_path: Path, out_path: Path) -> None:
    arr = np.load(raw_path)
    positive = arr[np.isfinite(arr) & (arr > 0)]
    eps = float(np.nanmin(positive)) * 1e-6 if positive.size else 1e-30
    log_arr = np.log10(np.clip(arr.astype(np.float64), eps, None)).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, log_arr)


def _shape_convertible(shape: tuple[int, ...], labels_shape: tuple[int, ...]) -> bool:
    n = int(np.prod(labels_shape))
    if tuple(shape) == tuple(labels_shape):
        return True
    if int(np.prod(shape)) == n:
        return True
    if len(shape) >= 2 and (shape[0] == n or shape[-1] == n):
        return True
    if len(shape) == 2 and (shape[0] > 1 and shape[1] == n):
        return True
    return False


def _increment_score(path: str, final_increment: int | None) -> tuple[int, int]:
    pl = path.lower()
    nums = [int(x) for x in re.findall(r"increment[_\-/]?(\d+)", pl)]
    if not nums:
        nums = [int(x) for x in re.findall(r"inc[_\-/]?(\d+)", pl)]
    inc = max(nums) if nums else -1
    if final_increment is not None:
        return (100000 if inc == final_increment else 0, inc)
    return (0, inc)


def _dataset_score(path: str, shape: tuple[int, ...], labels_shape: tuple[int, ...], keywords: list[str], final_increment: int | None) -> int:
    pl = path.lower()
    score = 0
    for kw in keywords:
        if kw.lower() in pl:
            score += 1000
    if not _shape_convertible(shape, labels_shape):
        return -10**9
    inc_bonus, inc = _increment_score(path, final_increment)
    score += inc_bonus + max(inc, 0)
    # Prefer final/increment/stored-energy-like paths.
    if "final" in pl:
        score += 50
    if "stored" in pl:
        score += 50
    if "energy" in pl:
        score += 30
    if "e_store" in pl:
        score += 100
    return score


def _array_to_labels_shape(arr: np.ndarray, labels_shape: tuple[int, ...], final_increment: int | None = None) -> np.ndarray:
    arr = np.asarray(arr)
    arr = np.squeeze(arr)
    n = int(np.prod(labels_shape))
    if arr.shape == labels_shape:
        return arr.astype(np.float32)
    if arr.size == n:
        return arr.reshape(labels_shape).astype(np.float32)
    if arr.ndim == 2:
        if arr.shape[0] == n:
            return arr[:, 0].reshape(labels_shape).astype(np.float32)
        if arr.shape[1] == n:
            idx = -1
            if final_increment is not None and 0 <= final_increment < arr.shape[0]:
                idx = final_increment
            return arr[idx, :].reshape(labels_shape).astype(np.float32)
    if arr.ndim >= 2:
        if arr.shape[0] == n:
            return arr.reshape(n, -1)[:, 0].reshape(labels_shape).astype(np.float32)
        if arr.shape[-1] == n:
            flat = arr.reshape(-1, n)
            idx = -1
            if final_increment is not None and 0 <= final_increment < flat.shape[0]:
                idx = final_increment
            return flat[idx].reshape(labels_shape).astype(np.float32)
    raise ValueError(f"Cannot reshape HDF5 dataset shape={arr.shape} to labels shape={labels_shape}")


def extract_estore_from_hdf5(hdf5_path: Path, labels_path: Path, out_raw: Path, *, keywords: list[str], final_increment: int | None) -> Path:
    try:
        import h5py  # type: ignore
    except Exception as exc:
        raise RuntimeError("h5py is required to extract E_store from HDF5. Install h5py or provide --estore-raw.") from exc

    labels = np.load(labels_path)
    labels_shape = tuple(labels.shape)
    candidates: list[tuple[int, str, tuple[int, ...], str]] = []
    with h5py.File(hdf5_path, "r") as h5:
        def visitor(name: str, obj: Any) -> None:
            try:
                if isinstance(obj, h5py.Dataset):
                    shape = tuple(int(x) for x in obj.shape)
                    score = _dataset_score(name, shape, labels_shape, keywords, final_increment)
                    if score > -10**8:
                        candidates.append((score, name, shape, str(obj.dtype)))
            except Exception:
                return
        h5.visititems(visitor)

        candidates = sorted(candidates, key=lambda x: x[0], reverse=True)
        if not candidates:
            raise RuntimeError(
                "No convertible E_store/stored_energy dataset found in HDF5. "
                "Try --hdf5-keywords or provide --estore-raw."
            )

        errors = []
        for score, name, shape, dtype in candidates[:20]:
            try:
                arr = h5[name][...]
                out = _array_to_labels_shape(arr, labels_shape, final_increment)
                out_raw.parent.mkdir(parents=True, exist_ok=True)
                np.save(out_raw, out.astype(np.float32))
                print(f"[HDF5] extracted dataset: /{name} shape={shape} dtype={dtype} score={score}")
                print(f"[HDF5] saved raw E_store: {out_raw}")
                return out_raw
            except Exception as exc:
                errors.append(f"/{name} shape={shape} dtype={dtype}: {exc}")

    raise RuntimeError("Found candidates but failed to extract. Top errors:\n" + "\n".join(errors[:10]))


def ensure_estore(case_inputs: dict[str, Path], args: argparse.Namespace) -> dict[str, Path]:
    case_dir = case_inputs["case_dir"]
    out_dir = case_dir / "proxy_targets" / "final_increment"
    raw_out = out_dir / "E_store_proxy_raw.npy"
    log_out = out_dir / "E_store_proxy_log10.npy"

    if "E_store_proxy_raw" not in case_inputs or args.overwrite_estore:
        hdf5 = case_inputs.get("hdf5")
        if hdf5 is None:
            raise FileNotFoundError(
                "E_store_proxy_raw.npy not found and no HDF5 found. "
                "Pass --hdf5 or --estore-raw."
            )
        keywords = [x.strip() for x in str(args.hdf5_keywords).split(",") if x.strip()]
        raw = extract_estore_from_hdf5(hdf5, case_inputs["labels"], raw_out,
                                       keywords=keywords, final_increment=args.final_increment)
        case_inputs["E_store_proxy_raw"] = raw.resolve()
    else:
        print(f"[E_STORE] use existing raw: {case_inputs['E_store_proxy_raw']}")

    if "E_store_proxy_log10" not in case_inputs or args.overwrite_estore:
        normalize_log10_from_raw(case_inputs["E_store_proxy_raw"], log_out)
        case_inputs["E_store_proxy_log10"] = log_out.resolve()
        print(f"[E_STORE] saved log10: {log_out}")
    else:
        print(f"[E_STORE] use existing log10: {case_inputs['E_store_proxy_log10']}")
    return case_inputs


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



def _active_phase_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the phase_property entry used by calculation_settings.enabled_phase."""
    calc = cfg.setdefault("calculation_settings", {})
    enabled = int(calc.get("enabled_phase", 2))
    phases = cfg.setdefault("phase_property", [])
    if not phases:
        raise ValueError("calculation.json has no phase_property entries")
    for ph in phases:
        try:
            if int(ph.get("phase_index", enabled)) == enabled:
                return ph
        except Exception:
            continue
    return phases[0]


def apply_morphology_preset(cfg: dict[str, Any], args: argparse.Namespace, attempt: int = 0) -> None:
    """Modify CA config to make recrystallized grain morphology visible.

    The green-only failure happens when N_SRX_FRACTION reaches the target but
    N_GRAIN contains only a few SRX grain IDs. In that situation the result is
    a transformed-area mask, not a useful recrystallized-grain morphology map.

    This preset intentionally increases nucleation opportunities and slows down
    boundary coarsening/swallowing. If the first run still has too few grain IDs,
    later auto-retune attempts strengthen the nucleation terms further.
    """
    calc = cfg.setdefault("calculation_settings", {})
    out_vars = list(calc.get("output_variables", []))
    for name in ("N_SRX", "N_SRX_FRACTION", "N_GRAIN", "N_PT_GB"):
        if name not in out_vars:
            out_vars.append(name)
    calc["output_variables"] = out_vars

    # Solver-level morphology guard. The patched mesca-main/core/srx/srx_solver.py
    # reads these fields and pre-seeds well-spaced SRX nuclei before the first CA step.
    calc["force_min_initial_nuclei"] = max(int(calc.get("force_min_initial_nuclei", 0) or 0), int(getattr(args, "min_srx_grain_ids", 8)))
    calc["min_initial_nuclei_spacing"] = int(calc.get("min_initial_nuclei_spacing", 0) or 0)

    if getattr(args, "morphology_preset", "safe") == "none":
        return

    ph = _active_phase_config(cfg)
    srx = ph.setdefault("srx", {})
    mp = ph.setdefault("material_properties", {})
    mobility = ph.setdefault("mobility", {})

    # Stronger attempts are used only after quality check fails.
    # attempt 0 is already safer than the literature config; attempt 1/2 are fallback.
    boost = [1.0, 3.0, 10.0, 30.0][min(max(int(attempt), 0), 3)]

    # More nuclei: raise both high-energy and low/mid-energy nucleation paths.
    srx["c0"] = max(float(srx.get("c0", 1.0e18)), 1.0e24 * boost)
    srx["nucleation_ratio1"] = max(float(srx.get("nucleation_ratio1", 1.0)), 50.0 * boost)
    srx["nucleation_ratio2"] = max(float(srx.get("nucleation_ratio2", 1.0)), 5.0 * boost)

    # Make nucleation less concentrated only in the very top-energy pixels.
    srx["criticle_ratio1"] = min(float(srx.get("criticle_ratio1", 0.7)), 0.60)
    srx["criticle_ratio2"] = min(float(srx.get("criticle_ratio2", 0.3)), 0.20)

    # Keep growth from one or two early nuclei from instantly consuming everything.
    if "c1" in srx:
        srx["c1"] = min(float(srx.get("c1", 10.0)), 5.0)

    # Preserve boundaries between SRX grains; otherwise coarsening can collapse the label map.
    if "c2" in srx:
        srx["c2"] = min(float(srx.get("c2", 500.0)), 50.0)
    srx["coarsening_frequency"] = max(int(srx.get("coarsening_frequency", 5)), 50)
    srx["enable_coarsening"] = int(srx.get("enable_coarsening", 1))

    # If the Mo-Re activation energy is very high and temperature is moderate,
    # a modest mobility boost helps fronts move without deleting label diversity.
    mobility["scale"] = max(float(mobility.get("scale", 2.0)), 2.0)


def _unique_nonzero(arr: np.ndarray) -> np.ndarray:
    vals = np.unique(np.asarray(arr))
    return vals[vals != 0]


def morphology_quality_from_arrays(arrays: dict[str, np.ndarray], cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    srx_mask = np.asarray(arrays.get("srx_mask", np.zeros((1, 1), dtype=np.uint8))).astype(bool)
    n_srx_pixels = int(np.sum(srx_mask))
    calc = cfg.get("calculation_settings", {}) if isinstance(cfg, dict) else {}
    srx_start = int(calc.get("srx_grain_start", 100000))

    n_grain_total = 0
    n_srx_grain_ids = 0
    n_grain_inside_srx = 0
    if "N_GRAIN" in arrays:
        g = np.asarray(arrays["N_GRAIN"])
        n_grain_total = int(len(_unique_nonzero(g)))
        if n_srx_pixels > 0 and g.shape == srx_mask.shape:
            ids_inside = _unique_nonzero(g[srx_mask])
            n_grain_inside_srx = int(len(ids_inside))
            n_srx_grain_ids = int(np.sum(ids_inside >= srx_start))
            # Some configs do not use srx_grain_start; fall back to all IDs inside SRX.
            if n_srx_grain_ids == 0:
                n_srx_grain_ids = n_grain_inside_srx

    n_srx_state_ids = 0
    if "N_SRX" in arrays:
        n_srx_state_ids = int(len(_unique_nonzero(arrays["N_SRX"])))

    recr_gb_pixels = int(np.sum(np.asarray(arrays.get("recrystallized_gb_mask", 0)).astype(bool)))
    srx_fraction_area = float(np.mean(srx_mask)) if srx_mask.size else 0.0

    min_ids = int(getattr(args, "min_srx_grain_ids", 8))
    min_gb = int(getattr(args, "min_recr_gb_pixels", 128))
    ok = (n_srx_grain_ids >= min_ids) or (recr_gb_pixels >= min_gb)

    return {
        "ok": bool(ok),
        "n_srx_pixels": n_srx_pixels,
        "srx_fraction_area": srx_fraction_area,
        "n_grain_total": n_grain_total,
        "n_grain_inside_srx": n_grain_inside_srx,
        "n_srx_grain_ids": n_srx_grain_ids,
        "n_srx_state_ids": n_srx_state_ids,
        "recrystallized_gb_pixels": recr_gb_pixels,
        "min_srx_grain_ids": min_ids,
        "min_recr_gb_pixels": min_gb,
    }


def save_label_map_png(out_path: Path, arr: np.ndarray, title: str) -> None:
    if plt is None:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(arr)
    fig, ax = plt.subplots(figsize=(6, 6), dpi=160)
    im = ax.imshow(arr, cmap="tab20", interpolation="nearest", origin="lower")
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_recrystallized_grain_morphology_png(
    out_path: Path,
    arrays: dict[str, np.ndarray],
    cfg: dict[str, Any],
) -> None:
    """
    Save morphology visualization where recrystallized grains overwrite old grains.

    Rule:
    - Outside SRX: show original grain boundaries.
    - Inside SRX: hide original grain boundaries.
    - Inside SRX: show recrystallized N_GRAIN labels and recrystallized boundaries.
    """
    if plt is None or "N_GRAIN" not in arrays:
        return

    srx_mask = np.asarray(arrays.get("srx_mask")).astype(bool)
    n_grain = np.asarray(arrays["N_GRAIN"])
    original_gb = np.asarray(
        arrays.get("original_gb_mask", np.zeros_like(srx_mask))
    ).astype(bool)
    recr_gb = np.asarray(
        arrays.get("recrystallized_gb_mask", np.zeros_like(srx_mask))
    ).astype(bool)
    srx_int = np.asarray(
        arrays.get("srx_interface_mask", np.zeros_like(srx_mask))
    ).astype(bool)

    # 原始晶界只允许显示在 SRX 区域外。
    original_gb_visible = original_gb & (~srx_mask)

    # 再结晶晶界只允许显示在 SRX 区域内。
    recr_gb_visible = recr_gb & srx_mask

    # 只在 SRX 区域内显示再结晶后的 N_GRAIN label。
    show = np.zeros_like(n_grain, dtype=np.int64)
    show[srx_mask] = n_grain[srx_mask].astype(np.int64)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 7), dpi=180)

    # 1) 白色背景 + 绿色 SRX 区域。
    base = np.ones((*srx_mask.shape, 3), dtype=np.float32)
    base[srx_mask] = np.array([0.25, 0.72, 0.25], dtype=np.float32)
    ax.imshow(base, origin="lower")

    # 2) SRX 内部叠加再结晶晶粒 label。
    #    注意 alpha 只在 SRX 区域内有效，区域外完全透明。
    alpha = np.where(srx_mask, 0.75, 0.0)
    ax.imshow(
        show,
        cmap="tab20",
        interpolation="nearest",
        origin="lower",
        alpha=alpha,
    )

    # 3) 原始晶界只画在未再结晶区域，SRX 内部不再显示原晶粒。
    if np.any(original_gb_visible):
        ax.contour(
            original_gb_visible.astype(float),
            levels=[0.5],
            colors="black",
            linewidths=0.35,
            alpha=0.75,
        )

    # 4) 再结晶晶界画在 SRX 内部。
    if np.any(recr_gb_visible):
        ax.contour(
            recr_gb_visible.astype(float),
            levels=[0.5],
            colors="darkgreen",
            linewidths=0.85,
        )

    # 5) SRX 前沿边界放在最上层。
    if np.any(srx_int):
        ax.contour(
            srx_int.astype(float),
            levels=[0.5],
            colors="orange",
            linewidths=0.9,
        )

    ax.set_title("Recrystallized grains overwrite original grains")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def prepare_config(base_config: Path, work_config: Path, case_inputs: dict[str, Path], args: argparse.Namespace, attempt: int = 0) -> dict[str, Any]:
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

    apply_morphology_preset(cfg, args, attempt=attempt)

    loadcases = cfg.setdefault("loadcases", [])
    if loadcases:
        if args.total_time is not None and "total_time" in loadcases[0]:
            loadcases[0]["total_time"] = float(args.total_time)
        if args.temperature is not None and "temperature" in loadcases[0]:
            loadcases[0]["temperature"] = float(args.temperature)

    write_json(work_config, cfg)
    return cfg


def _latest_fraction_frame(raw_case_root: Path, project_name: str) -> tuple[int, float, Path] | None:
    pattern = re.compile(rf"{re.escape(project_name)}_step(\d+)_N_SRX_FRACTION\.npy$")
    hits: list[tuple[int, Path]] = []
    for p in raw_case_root.rglob(f"{project_name}_step*_N_SRX_FRACTION.npy"):
        m = pattern.match(p.name)
        if m:
            hits.append((int(m.group(1)), p))
    if not hits:
        return None
    step, path = max(hits, key=lambda x: x[0])
    try:
        arr = np.load(path)
        frac = float(np.mean(arr > 0.5))
    except Exception:
        frac = float("nan")
    return step, frac, path


def _raw_size_mb(raw_case_root: Path) -> float:
    total = 0
    try:
        for p in raw_case_root.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    except Exception:
        pass
    return total / (1024.0 * 1024.0)


def _progress_monitor(raw_case_root: Path, project_name: str, stop_fraction: float, interval: float, stop_event: threading.Event) -> None:
    start = time.time()
    last_msg = None
    while not stop_event.wait(max(1.0, float(interval))):
        elapsed = time.time() - start
        latest = _latest_fraction_frame(raw_case_root, project_name)
        try:
            n_frac_files = sum(1 for _ in raw_case_root.rglob(f"{project_name}_step*_N_SRX_FRACTION.npy"))
        except Exception:
            n_frac_files = 0
        size_mb = _raw_size_mb(raw_case_root)
        if latest is None:
            msg = f"[RUNNING] elapsed={elapsed/60:.1f} min | saved_fraction_frames=0 | raw_size={size_mb:.1f} MB | waiting for first CA output..."
        else:
            step, frac, _ = latest
            pct = 100.0 * frac / max(stop_fraction, 1e-12)
            msg = (f"[PROGRESS] elapsed={elapsed/60:.1f} min | saved_fraction_frames={n_frac_files} | "
                   f"latest_save_step={step:04d} | SRX_fraction={frac:.6f} | "
                   f"target={stop_fraction:.4f} | {pct:.1f}% of target | raw_size={size_mb:.1f} MB")
        if msg != last_msg:
            print(msg, flush=True)
            last_msg = msg


def run_mesca(work_config: Path, raw_case_root: Path, args: argparse.Namespace, log_path: Path, project_name: str) -> int:
    raw_case_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(args.python_exe),
        "-u",
        str(args.mesca_root / "main.py"),
        "--config", str(work_config),
        "--output-dir", str(raw_case_root),
    ]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(args.mesca_root) + os.pathsep + env.get("PYTHONPATH", "")

    stop_event = threading.Event()
    monitor = threading.Thread(
        target=_progress_monitor,
        args=(raw_case_root, project_name, float(args.stop_fraction), float(args.progress_interval), stop_event),
        daemon=True,
    )
    interesting = re.compile(r"(current STEP|STEP:|fraction|SRX|save|output|stop|error|warning)", re.IGNORECASE)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write("[CMD] " + " ".join(cmd) + "\n")
        log.flush()
        print("[MESCA] started. Live log:", log_path, flush=True)
        monitor.start()
        proc = subprocess.Popen(
            cmd,
            cwd=str(args.mesca_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if args.print_mesca_lines and interesting.search(line):
                print("[MESCA] " + line.rstrip(), flush=True)
        rc = proc.wait()
        stop_event.set()
        monitor.join(timeout=2.0)
        latest = _latest_fraction_frame(raw_case_root, project_name)
        if latest is not None:
            step, frac, _ = latest
            print(f"[MESCA DONE] returncode={rc} | latest_save_step={step:04d} | SRX_fraction={frac:.6f}", flush=True)
        else:
            print(f"[MESCA DONE] returncode={rc} | no N_SRX_FRACTION output found yet", flush=True)
        return int(rc)


def find_raw_output_dir(raw_case_root: Path, project_name: str) -> Path:
    hits = list(raw_case_root.rglob(f"{project_name}_step*_N_SRX_FRACTION.npy"))
    if hits:
        return sorted(hits, key=lambda p: p.stat().st_mtime, reverse=True)[0].parent
    hits = list(raw_case_root.rglob(f"{project_name}_step*_N_SRX.npy"))
    if hits:
        return sorted(hits, key=lambda p: p.stat().st_mtime, reverse=True)[0].parent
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
    records: list[dict[str, Any]] = []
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
        rec: dict[str, Any] = {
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
    selected: list[dict[str, Any]] = []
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


def plot_selected_frame(
    out_path: Path,
    srx_mask: np.ndarray,
    original_gb: np.ndarray,
    srx_interface: np.ndarray,
    recr_gb: np.ndarray,
) -> None:
    """
    Visualization rule:
    - White background: untransformed grain interior.
    - Black lines: original grain boundaries ONLY outside SRX region.
    - Green area: recrystallized/SRX region, covering old grains.
    - Dark green lines: recrystallized grain boundaries inside SRX region.
    - Orange line: SRX front/interface.

    Important:
    Original grain boundaries inside SRX mask are intentionally hidden,
    because recrystallized grains should overwrite the old grains.
    """
    if plt is None:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)

    srx_bool = np.asarray(srx_mask).astype(bool)
    original_gb_bool = np.asarray(original_gb).astype(bool)
    recr_gb_bool = np.asarray(recr_gb).astype(bool)
    srx_interface_bool = np.asarray(srx_interface).astype(bool)

    h, w = srx_bool.shape
    img = np.ones((h, w, 3), dtype=np.float32)

    # 1) 原始晶界只保留在未再结晶区域。
    original_gb_visible = original_gb_bool & (~srx_bool)
    img[original_gb_visible] = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    # 2) SRX 绿色区域覆盖原始晶粒和原始晶界。
    img[srx_bool] = np.array([0.25, 0.72, 0.25], dtype=np.float32)

    # 3) 再结晶晶界只显示在 SRX 区域内部。
    recr_gb_visible = recr_gb_bool & srx_bool
    img[recr_gb_visible] = np.array([0.0, 0.35, 0.0], dtype=np.float32)

    # 4) SRX 前沿边界放在最上层。
    img[srx_interface_bool] = np.array([1.0, 0.55, 0.0], dtype=np.float32)

    plt.imsave(out_path, img)


def pack_case(case: dict[str, Path], cfg: dict[str, Any], raw_dir: Path, compact_case_dir: Path, args: argparse.Namespace, compact_run_root: Path) -> dict[str, Any]:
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
        "case_id": str(case["case_id"]),
        "source_case_dir": str(case["case_dir"]),
        "source_labels": str(labels_src),
        "source_E_store_proxy_raw": str(e_raw_src),
        "source_hdf5": str(case.get("hdf5", "")),
    })

    records = collect_frame_records(raw_dir, project_name, labels)
    if not records:
        raise RuntimeError(f"No N_SRX_FRACTION frames found in {raw_dir}")

    temperature = cfg.get("loadcases", [{}])[0].get("temperature", "")
    curve_rows: list[dict[str, Any]] = []
    for r in records:
        curve_rows.append({
            "case_id": str(case["case_id"]),
            "save_step": r["save_step"],
            "time": r.get("time", ""),
            "temperature": temperature,
            "srx_fraction": r["actual_fraction"],
            "mean_srx_fraction": r["mean_srx_fraction"],
        })
    save_csv(kinetics_dir / "fraction_curve.csv", curve_rows,
             ["case_id", "save_step", "time", "temperature", "srx_fraction", "mean_srx_fraction"])

    targets = target_fractions(args.fraction_interval, args.stop_fraction)
    selected = select_records(records, targets)

    saved_frame_dirs: dict[int, Path] = {}
    selected_rows: list[dict[str, Any]] = []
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
            recr_gb = grain_boundary_within_mask(arrays["N_GRAIN"], srx_mask) if "N_GRAIN" in arrays else np.zeros_like(srx_mask, dtype=np.uint8)
            srx_int = interface_mask(srx_mask)
            arrays["srx_interface_mask"] = srx_int.astype(np.uint8)
            arrays["recrystallized_gb_mask"] = recr_gb.astype(np.uint8)

            quality = morphology_quality_from_arrays(arrays, cfg, args)

            np.save(frame_dir / "srx_map.npy", srx_mask.astype(np.uint8))
            np.savez_compressed(frame_dir / "frame_state.npz", **arrays)
            write_json(frame_dir / "frame_meta.json", {
                "case_id": str(case["case_id"]),
                "save_step": save_step,
                "time": row.get("time", ""),
                "actual_fraction": actual,
                "mean_srx_fraction": row.get("mean_srx_fraction", ""),
                "contains": list(arrays.keys()),
                "morphology_quality": quality,
            })
            if not args.no_png:
                plot_selected_frame(frame_dir / "srx_overlay.png", srx_mask, original_gb, srx_int, recr_gb)
                if plt is not None:
                    mask_img = np.ones((*srx_mask.shape, 3), dtype=np.float32)
                    mask_img[srx_mask.astype(bool)] = np.array([0.25, 0.72, 0.25], dtype=np.float32)
                    plt.imsave(frame_dir / "srx_mask.png", mask_img)
                    if "N_GRAIN" in arrays:
                        save_label_map_png(frame_dir / "N_GRAIN_label_map.png", arrays["N_GRAIN"], "N_GRAIN label map")
                        save_recrystallized_grain_morphology_png(frame_dir / "recrystallized_grain_morphology.png", arrays, cfg)
                    if "N_SRX" in arrays:
                        save_label_map_png(frame_dir / "N_SRX_label_map.png", arrays["N_SRX"], "N_SRX label map")
                    if "N_PT_GB" in arrays:
                        save_label_map_png(frame_dir / "N_PT_GB_label_map.png", arrays["N_PT_GB"], "N_PT_GB label map")

        assert frame_dir is not None
        srow = {
            "case_id": str(case["case_id"]),
            "target_fraction": row["target_fraction"],
            "actual_fraction": row["actual_fraction"],
            "abs_error": row["abs_error"],
            "save_step": save_step,
            "time": row.get("time", ""),
            "temperature": temperature,
            "frame_dir": safe_rel(frame_dir, compact_run_root),
            "srx_map_path": safe_rel(frame_dir / "srx_map.npy", compact_run_root),
            "frame_state_npz": safe_rel(frame_dir / "frame_state.npz", compact_run_root),
            "srx_overlay_png": safe_rel(frame_dir / "srx_overlay.png", compact_run_root),
            "srx_mask_png": safe_rel(frame_dir / "srx_mask.png", compact_run_root),
            "recrystallized_grain_morphology_png": safe_rel(frame_dir / "recrystallized_grain_morphology.png", compact_run_root),
            "N_GRAIN_label_png": safe_rel(frame_dir / "N_GRAIN_label_map.png", compact_run_root),
            "N_SRX_label_png": safe_rel(frame_dir / "N_SRX_label_map.png", compact_run_root),
            "labels_path": safe_rel(input_dir / "labels.npy", compact_run_root),
            "estore_raw_path": safe_rel(input_dir / "E_store_proxy_raw.npy", compact_run_root),
            "estore_log10_path": safe_rel(input_dir / "E_store_proxy_log10.npy", compact_run_root),
        }
        selected_rows.append(srow)

    cols = [
        "case_id", "target_fraction", "actual_fraction", "abs_error", "save_step", "time", "temperature",
        "frame_dir", "srx_map_path", "frame_state_npz",
        "srx_overlay_png", "srx_mask_png", "recrystallized_grain_morphology_png", "N_GRAIN_label_png", "N_SRX_label_png",
        "labels_path", "estore_raw_path", "estore_log10_path",
    ]
    save_csv(compact_case_dir / "selected_frames.csv", selected_rows, cols)
    save_csv(compact_case_dir / "frame_meta.csv", selected_rows, cols)
    save_csv(compact_run_root / "frame_index.csv", selected_rows, cols)
    save_csv(compact_run_root / "curve_index.csv", curve_rows,
             ["case_id", "save_step", "time", "temperature", "srx_fraction", "mean_srx_fraction"])

    max_frac = max(r["actual_fraction"] for r in records)

    # Quality check on the final selected frame: avoid green-only masks with no SRX grain morphology.
    final_quality = {"ok": False, "reason": "no selected frame"}
    if saved_frame_dirs:
        # choose frame with largest actual SRX fraction
        best_step = max(saved_frame_dirs.keys())
        try:
            best_npz = saved_frame_dirs[best_step] / "frame_state.npz"
            z = np.load(best_npz)
            arrays_for_quality = {k: z[k] for k in z.files}
            final_quality = morphology_quality_from_arrays(arrays_for_quality, cfg, args)
        except Exception as exc:
            final_quality = {"ok": False, "reason": repr(exc)}

    summary = {
        "case_id": str(case["case_id"]),
        "status": "packed",
        "n_saved_solver_frames": len(records),
        "n_target_rows": len(selected_rows),
        "n_unique_selected_frames": len(saved_frame_dirs),
        "max_fraction": max_frac,
        "fraction_interval": args.fraction_interval,
        "stop_fraction": args.stop_fraction,
        "compact_case_dir": str(compact_case_dir),
        "raw_output_dir": str(raw_dir),
        "morphology_quality": final_quality,
    }
    write_json(compact_case_dir / "case_summary.json", summary)
    write_json(compact_run_root / "case_index.json", summary)
    return summary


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

    case_inputs = find_case_inputs(args)
    case_inputs = ensure_estore(case_inputs, args)
    case_id = str(case_inputs["case_id"])

    compact_case_dir = compact_method_root / case_id
    raw_case_root = raw_method_root / case_id
    work_case_dir = work_root / case_id
    work_config = work_case_dir / "calculation.json"
    run_log = compact_case_dir / "run_live.log"
    compact_case_dir.mkdir(parents=True, exist_ok=True)
    work_case_dir.mkdir(parents=True, exist_ok=True)

    print("[SINGLE CASE PIPELINE]")
    print(f"[CASE] {case_id}")
    print(f"[HDF5] {case_inputs.get('hdf5', '')}")
    print(f"[LABELS] {case_inputs['labels']}")
    print(f"[E_STORE_RAW] {case_inputs['E_store_proxy_raw']}")
    print(f"[COMPACT] {compact_run_root}")
    print(f"[CONFIG] fraction_interval={args.fraction_interval} | stop_fraction={args.stop_fraction}")

    auto_retune = not bool(getattr(args, "no_auto_retune_grains", False))
    max_attempts = 1 + (int(args.max_retune_attempts) if auto_retune else 0)
    summary = None

    for attempt in range(max_attempts):
        attempt_tag = "base" if attempt == 0 else f"retune{attempt}"
        print(f"\n[CA ATTEMPT] {attempt_tag} / {max_attempts - 1}", flush=True)

        # Clean previous poor attempt outputs, but keep the final compact_run_root structure.
        if compact_case_dir.exists():
            shutil.rmtree(compact_case_dir, ignore_errors=True)
        if raw_case_root.exists():
            shutil.rmtree(raw_case_root, ignore_errors=True)
        compact_case_dir.mkdir(parents=True, exist_ok=True)
        work_case_dir.mkdir(parents=True, exist_ok=True)

        work_config = work_case_dir / f"calculation_{attempt_tag}.json"
        run_log = compact_case_dir / "run_live.log"

        cfg = prepare_config(args.base_config, work_config, case_inputs, args, attempt=attempt)
        shutil.copy2(work_config, compact_case_dir / "calculation.json")
        project_name = str(cfg.get("project_name") or args.base_config.stem)

        print(f"[CONFIG] attempt={attempt_tag} | result_output_frequency={cfg.get('calculation_settings', {}).get('result_output_frequency')} | output_variables={cfg.get('calculation_settings', {}).get('output_variables')}")
        ph = _active_phase_config(cfg)
        print(f"[MORPHOLOGY PRESET] {args.morphology_preset} | srx={ph.get('srx', {})}", flush=True)

        if args.skip_ca:
            print("[SKIP_CA] Prepared E_store and calculation.json only.")
            print(f"[WORK_CONFIG] {work_config}")
            return 0

        try:
            rc = run_mesca(work_config, raw_case_root, args, run_log, project_name)
            if rc != 0:
                raise RuntimeError(f"MESCA failed with return code {rc}. See {run_log}")
            raw_output_dir = find_raw_output_dir(raw_case_root, project_name)
            summary = pack_case(case_inputs, cfg, raw_output_dir, compact_case_dir, args, compact_run_root)
            q = summary.get("morphology_quality", {})
            print(f"[DONE] max_fraction={summary['max_fraction']:.6f}, unique_frames={summary['n_unique_selected_frames']}, target_rows={summary['n_target_rows']}")
            print(f"[MORPHOLOGY QUALITY] {q}", flush=True)

            if q.get("ok", False):
                print("[MORPHOLOGY OK] Recrystallized grain morphology is available.", flush=True)
                break

            if attempt < max_attempts - 1:
                print("[MORPHOLOGY RETUNE] Too few recrystallized grain IDs/boundaries. Rerun with stronger nucleation and weaker coarsening.", flush=True)
                continue

            print("[MORPHOLOGY WARNING] Final result is still mask-dominated. Keep outputs but mark quality as poor.", flush=True)
            break

        finally:
            if args.cleanup_original and raw_case_root.exists():
                shutil.rmtree(raw_case_root, ignore_errors=True)
                print(f"[CLEANUP] removed {raw_case_root}")

    write_json(compact_run_root / "run_summary.json", {
        "method": args.method,
        "created_at": timestamp,
        "case_id": case_id,
        "case_dir": str(args.case_dir),
        "base_config": str(args.base_config),
        "fraction_interval": args.fraction_interval,
        "stop_fraction": args.stop_fraction,
        "result_output_frequency": args.result_output_frequency,
        "max_output_steps": args.max_output_steps,
        "compact_case_dir": str(compact_case_dir),
        "morphology_quality": (summary or {}).get("morphology_quality", {}),
    })

    print(f"\n[ALL DONE] compact_run_root={compact_run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
