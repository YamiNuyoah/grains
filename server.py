import os
import sys
import time
import re
import subprocess
import signal
import traceback
from pathlib import Path
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import threading, uuid
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
from web.backend.database import init_db, save_inference, get_history_list, get_history_detail
import zipfile
import shutil
from RVE.infer_estore_overfit import single_inference_srxnet
from inference.unet_model.unet import UNet
from inference.unet_model.inference.infer import single_inference, refine_inference_from_boundary
from inference.unet_model.denoise import DenoiseNet
from types import SimpleNamespace
from urllib.parse import urlparse, unquote
from RVE.prepare_estore_package_from_labels import build_standard_sample
import json
import csv
from flask import send_file
from datetime import datetime
import requests

try:
    import h5py
    HAS_H5PY = True
except Exception:
    h5py = None
    HAS_H5PY = False

from flask import send_from_directory


BASE_DIR = os.path.dirname(__file__)  # grain_web
DB_PATH = os.path.join(BASE_DIR, "web", "backend", "users.db")

OUTPUT_ROOT = "inference/data/output"
INPUT_DIR = "inference/data/input"
PACKAGE_OUTPUT_ROOT = "inference/data/packages"
SRX_INPUT_DIR = "inference/data/srx_input"
SRX_OUTPUT_ROOT = "inference/data/srx_output"
ESTORE_PACKAGE_ROOT = "inference/data/estore_packages"

# ---------------- DAMASK full simulation integration ----------------
SERVICE_MODE = os.environ.get("SERVICE_MODE", "local").lower()

DMR_SERVICE_URL = os.environ.get("DMR_SERVICE_URL", "http://dmr:8001")
DAMASK_SERVICE_URL = os.environ.get("DAMASK_SERVICE_URL", "http://damask:8002")
CA_SERVICE_URL = os.environ.get("CA_SERVICE_URL", "http://ca:8003")

DAMASK_PROJECT_ROOT = Path(os.environ.get("DAMASK_PROJECT_ROOT", str(Path(BASE_DIR) / "damask")))
DAMASK_WEB_JOBS_ROOT = Path(os.environ.get("DAMASK_WEB_JOBS_ROOT", str(DAMASK_PROJECT_ROOT / "web_jobs")))
DAMASK_PYTHON_EXE = os.environ.get("DAMASK_PYTHON_EXE", sys.executable)
DAMASK_PIPELINE_SCRIPT = Path(os.environ.get("DAMASK_PIPELINE_SCRIPT", str(DAMASK_PROJECT_ROOT / "pipeline_from_labels.py")))
DAMASK_PREPARE_SCRIPT = Path(os.environ.get("DAMASK_PREPARE_SCRIPT", str(DAMASK_PROJECT_ROOT / "auto_prepare_damask_inputs_web.py")))
DAMASK_RUN_SCRIPT = Path(os.environ.get("DAMASK_RUN_SCRIPT", str(DAMASK_PROJECT_ROOT / "auto_run_damask.py")))
DAMASK_PLOT_SCRIPT = Path(os.environ.get("DAMASK_PLOT_SCRIPT", str(DAMASK_PROJECT_ROOT / "polt_damask_result.py")))
DAMASK_JOB_POLL_INTERVAL = int(os.environ.get("DAMASK_JOB_POLL_INTERVAL", "5"))

# ---------------- CA / Recrystallization integration ----------------
# 默认和 server.py 使用同一个 Python；用 grains 启动 server.py 后，CA/MESCA 也使用 grains。
CA_PROJECT_ROOT = Path(os.environ.get("CA_PROJECT_ROOT", str(Path(BASE_DIR) / "CA")))
CA_SCRIPT = Path(os.environ.get("CA_SCRIPT", str(CA_PROJECT_ROOT / "single_case_hdf5_to_ca_master.py")))
CA_MESCA_ROOT = Path(os.environ.get("CA_MESCA_ROOT", str(CA_PROJECT_ROOT / "mesca-main")))
# CA base calculation.json: prefer env, then legacy training config, then mesca-main/configs/calculation.json.
# Do not hard-code only one path; Web deployments may keep CA inside D:\code\grain_web\CA.
CA_BASE_CONFIG_ENV = os.environ.get("CA_BASE_CONFIG", "").strip()
CA_BASE_CONFIG = Path(CA_BASE_CONFIG_ENV) if CA_BASE_CONFIG_ENV else (
    CA_PROJECT_ROOT / "runs" / "ca_surrogate_dataset" / "ca_raw_train_20260510_115301" / "default" / "calculation.json"
)
CA_WEB_JOBS_ROOT = Path(os.environ.get("CA_WEB_JOBS_ROOT", str(CA_PROJECT_ROOT / "web_jobs")))
CA_RAW_ROOT = Path(os.environ.get("CA_RAW_ROOT", str(CA_PROJECT_ROOT / "web_raw")))
CA_COMPACT_ROOT = Path(os.environ.get("CA_COMPACT_ROOT", str(CA_PROJECT_ROOT / "web_compact")))
CA_PYTHON_EXE = os.environ.get("CA_PYTHON_EXE", sys.executable)
CA_JOB_POLL_INTERVAL = int(os.environ.get("CA_JOB_POLL_INTERVAL", "5"))


def resolve_ca_base_config_path(log_path=None):
    """Find a usable MESCA base calculation.json for CA Web runs.

    Priority:
    1) CA_BASE_CONFIG environment variable
    2) legacy training dataset path under CA/runs/.../default/calculation.json
    3) mesca-main/configs/calculation.json
    4) any calculation.json under CA/runs or mesca-main/configs, excluding web output folders
    """
    checked = []

    candidates = []
    if CA_BASE_CONFIG_ENV:
        candidates.append(Path(CA_BASE_CONFIG_ENV))

    candidates.extend([
        CA_BASE_CONFIG,
        CA_PROJECT_ROOT / "runs" / "ca_surrogate_dataset" / "ca_raw_train_20260510_115301" / "default" / "calculation.json",
        CA_MESCA_ROOT / "configs" / "calculation.json",
        CA_MESCA_ROOT / "config" / "calculation.json",
        CA_PROJECT_ROOT / "calculation.json",
    ])

    seen = set()
    for p in candidates:
        p = Path(p)
        key = str(p.resolve()) if p.exists() else str(p)
        if key in seen:
            continue
        seen.add(key)
        checked.append(str(p))
        if p.exists() and p.is_file():
            if log_path:
                write_job_log(log_path, f"[CA CONFIG] using base_config: {p}\n")
            return p.resolve()

    # recursive fallback, but avoid web output dirs to prevent selecting generated work configs.
    search_roots = [CA_PROJECT_ROOT / "runs", CA_MESCA_ROOT / "configs"]
    for root in search_roots:
        if not root.exists():
            checked.append(str(root) + "  [missing search root]")
            continue
        for p in sorted(root.rglob("calculation.json"), key=lambda x: len(str(x))):
            lower = str(p).lower()
            if "web_jobs" in lower or "web_raw" in lower or "web_compact" in lower or "_work" in lower:
                continue
            checked.append(str(p))
            if p.exists() and p.is_file():
                if log_path:
                    write_job_log(log_path, f"[CA CONFIG] using discovered base_config: {p}\n")
                return p.resolve()

    message = (
        "找不到 CA base calculation.json。请把 MESCA 的 calculation.json 放到以下任一位置，"
        "或启动 server 前设置 $env:CA_BASE_CONFIG：\n" + "\n".join(checked)
    )
    if log_path:
        write_job_log(log_path, "[CA CONFIG ERROR] " + message + "\n")
    raise FileNotFoundError(message)


tasks = {}
DAMASK_PROCESSES = {}
DAMASK_CANCEL_FLAGS = {}
CA_PROCESSES = {}
CA_CANCEL_FLAGS = {}

app = Flask(__name__, static_url_path='/output', static_folder=OUTPUT_ROOT)
CORS(app)



def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.execute("""CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL
                )""")

    c.execute("""CREATE TABLE IF NOT EXISTS inference_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    username TEXT NOT NULL,
                    input_image TEXT NOT NULL,
                    label_image TEXT,
                    prob_image TEXT,
                    grain_count INTEGER,
                    mean_diameter REAL,
                    pixel_size REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )""")

    c.execute("""CREATE TABLE IF NOT EXISTS rve_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL UNIQUE,
                    username TEXT NOT NULL,
                    source_type TEXT,
                    source_task_id TEXT,
                    input_mode TEXT,
                    solver_mode TEXT,
                    status TEXT,
                    stage TEXT,
                    stage_label TEXT,
                    progress REAL,
                    current_increment INTEGER,
                    total_increment INTEGER,
                    loading_condition TEXT,
                    strain_rate TEXT,
                    sample_dir TEXT,
                    output_dir TEXT,
                    input_zip_path TEXT,
                    job_dir TEXT,
                    params_json TEXT,
                    log_tail TEXT,
                    error TEXT,
                    estore_energy_vis TEXT,
                    log10_vis TEXT,
                    rank_vis TEXT,
                    hotspot_vis TEXT,
                    estore_energy_npy TEXT,
                    pred_log10_npy TEXT,
                    rank_npy TEXT,
                    hotspot_npy TEXT,
                    visualizations_json TEXT,
                    pred_mean REAL,
                    pred_std REAL,
                    pred_min REAL,
                    pred_max REAL,
                    shape_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    finished_at TIMESTAMP
                )""")

    c.execute("""CREATE TABLE IF NOT EXISTS damask_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL UNIQUE,
                    username TEXT NOT NULL,
                    source_task_id TEXT,
                    solver_mode TEXT DEFAULT 'damask',
                    status TEXT,
                    stage TEXT,
                    stage_label TEXT,
                    progress REAL,
                    current_increment INTEGER,
                    total_increment INTEGER,
                    f_out INTEGER,
                    f_restart INTEGER,
                    case_dir TEXT,
                    job_dir TEXT,
                    pipeline_output_dir TEXT,
                    hdf5_path TEXT,
                    log_path TEXT,
                    log_tail TEXT,
                    params_json TEXT,
                    result_json TEXT,
                    visualizations_json TEXT,
                    error TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    finished_at TIMESTAMP
                )""")

    c.execute("""CREATE TABLE IF NOT EXISTS ca_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL UNIQUE,
                    username TEXT NOT NULL,
                    source_rve_task_id TEXT,
                    source_reconstruction_task_id TEXT,
                    solver_mode TEXT DEFAULT 'ca',
                    status TEXT,
                    stage TEXT,
                    stage_label TEXT,
                    progress REAL,
                    current_fraction REAL,
                    target_fraction REAL,
                    latest_save_step INTEGER,
                    raw_size_mb REAL,
                    case_dir TEXT,
                    job_dir TEXT,
                    raw_out_dir TEXT,
                    compact_run_root TEXT,
                    compact_case_dir TEXT,
                    log_path TEXT,
                    log_tail TEXT,
                    params_json TEXT,
                    result_json TEXT,
                    visualizations_json TEXT,
                    error TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    finished_at TIMESTAMP
                )""")

    # 兼容旧数据库：已有表缺列时自动补列
    def ensure_columns(table, required_cols):
        c.execute(f"PRAGMA table_info({table})")
        existing = {row[1] for row in c.fetchall()}
        for col, ddl in required_cols.items():
            if col not in existing:
                c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")

    ensure_columns("rve_history", {
        "source_type": "TEXT",
        "source_task_id": "TEXT",
        "input_mode": "TEXT",
        "solver_mode": "TEXT",
        "status": "TEXT",
        "stage": "TEXT",
        "stage_label": "TEXT",
        "progress": "REAL",
        "current_increment": "INTEGER",
        "total_increment": "INTEGER",
        "loading_condition": "TEXT",
        "strain_rate": "TEXT",
        "sample_dir": "TEXT",
        "output_dir": "TEXT",
        "input_zip_path": "TEXT",
        "job_dir": "TEXT",
        "params_json": "TEXT",
        "log_tail": "TEXT",
        "error": "TEXT",
        "estore_energy_vis": "TEXT",
        "log10_vis": "TEXT",
        "rank_vis": "TEXT",
        "hotspot_vis": "TEXT",
        "estore_energy_npy": "TEXT",
        "pred_log10_npy": "TEXT",
        "rank_npy": "TEXT",
        "hotspot_npy": "TEXT",
        "visualizations_json": "TEXT",
        "pred_mean": "REAL",
        "pred_std": "REAL",
        "pred_min": "REAL",
        "pred_max": "REAL",
        "shape_json": "TEXT",
        "created_at": "TIMESTAMP",
        "updated_at": "TIMESTAMP",
        "finished_at": "TIMESTAMP",
    })

    ensure_columns("damask_jobs", {
        "username": "TEXT",
        "source_task_id": "TEXT",
        "solver_mode": "TEXT",
        "status": "TEXT",
        "stage": "TEXT",
        "stage_label": "TEXT",
        "progress": "REAL",
        "current_increment": "INTEGER",
        "total_increment": "INTEGER",
        "f_out": "INTEGER",
        "f_restart": "INTEGER",
        "case_dir": "TEXT",
        "job_dir": "TEXT",
        "pipeline_output_dir": "TEXT",
        "hdf5_path": "TEXT",
        "log_path": "TEXT",
        "log_tail": "TEXT",
        "params_json": "TEXT",
        "result_json": "TEXT",
        "visualizations_json": "TEXT",
        "error": "TEXT",
        "created_at": "TIMESTAMP",
        "updated_at": "TIMESTAMP",
        "finished_at": "TIMESTAMP",
    })

    ensure_columns("ca_jobs", {
        "username": "TEXT",
        "source_rve_task_id": "TEXT",
        "source_reconstruction_task_id": "TEXT",
        "solver_mode": "TEXT",
        "status": "TEXT",
        "stage": "TEXT",
        "stage_label": "TEXT",
        "progress": "REAL",
        "current_fraction": "REAL",
        "target_fraction": "REAL",
        "latest_save_step": "INTEGER",
        "raw_size_mb": "REAL",
        "case_dir": "TEXT",
        "job_dir": "TEXT",
        "raw_out_dir": "TEXT",
        "compact_run_root": "TEXT",
        "compact_case_dir": "TEXT",
        "log_path": "TEXT",
        "log_tail": "TEXT",
        "params_json": "TEXT",
        "result_json": "TEXT",
        "visualizations_json": "TEXT",
        "error": "TEXT",
        "created_at": "TIMESTAMP",
        "updated_at": "TIMESTAMP",
        "finished_at": "TIMESTAMP",
    })

    conn.commit()
    conn.close()

def post_service_json(url, payload, timeout=None):
    resp = requests.post(url, json=payload, timeout=timeout)
    try:
        data = resp.json()
    except Exception:
        data = {"raw_text": resp.text}

    if not resp.ok:
        raise RuntimeError(
            f"Service request failed: {url}\n"
            f"status={resp.status_code}\n"
            f"response={data}"
        )

    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(str(data.get("error")))

    return data

@app.route("/auth/register", methods=["POST"])
def register():
    data = request.json
    username = data.get("username")
    email = data.get("email")
    password = data.get("password")

    if not username or not email or not password:
        return jsonify({"error": "缺少必要字段"}), 400

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username=? OR email=?", (username, email))
    if c.fetchone():
        conn.close()
        return jsonify({"error": "用户已存在"}), 400

    password_hash = generate_password_hash(password)
    c.execute("INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
              (username, email, password_hash))
    conn.commit()
    conn.close()
    return jsonify({"msg": "注册成功"}), 200

@app.route("/auth/login", methods=["POST"])
def login():
    data = request.json
    username = data.get("username")
    password = data.get("password")

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT password_hash FROM users WHERE username=?", (username,))
    row = c.fetchone()
    conn.close()

    if not row or not check_password_hash(row[0], password):
        return jsonify({"error": "用户名或密码错误"}), 401

    return jsonify({"msg": "登录成功"}), 200

# ---------------- 推理部分 ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "inference/weights/best.pth"
model = UNet(in_channels=1, out_channels=1)

denoise_model = DenoiseNet().to(device)
denoise_model.eval()

ckpt = torch.load(model_path, map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model.to(device)
model.eval()

@app.route("/defaults", methods=["GET"])
def get_default_parameters():
    return jsonify({"n": 500, "s": 4, "p1": 0.5})


def safe_json_dumps(obj):
    return json.dumps(obj, ensure_ascii=False, default=str)


def safe_json_loads(text, fallback=None):
    if not text:
        return fallback
    try:
        return json.loads(text)
    except Exception:
        return fallback


def get_reconstruction_history_rows(username):
    """读取第一部分 Reconstruction 历史，并额外推断可编辑二值晶界图 URL。"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT task_id, input_image, label_image, created_at
                 FROM inference_history
                 WHERE username=?
                 ORDER BY created_at DESC""", (username,))
    rows = c.fetchall()
    conn.close()

    result = []
    for r in rows:
        task_id = r[0]
        input_image = r[1]
        label_image = r[2]
        created_at = r[3]

        boundary_url = None
        try:
            label_path = output_url_to_local_path(label_image)
            boundary_path = guess_boundary_edit_path_from_label_path(label_path)
            boundary_url = local_output_path_to_url(boundary_path)
        except Exception:
            boundary_url = None

        result.append({
            "history_type": "reconstruction",
            "type": "reconstruction",
            "type_label": "Reconstruction",
            "task_id": task_id,
            "input_image": input_image,
            "label_image": label_image,
            "boundary_edit_image": boundary_url,
            "boundary_edit": boundary_url,
            "created_at": created_at,
        })

    return result


def get_rve_history_rows(username):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT task_id, source_type, source_task_id,
                        loading_condition, strain_rate,
                        estore_energy_vis, rank_vis, hotspot_vis,
                        pred_mean, pred_std, pred_min, pred_max,
                        shape_json, created_at,
                        solver_mode, status, progress, current_increment, total_increment,
                        stage_label, error
                 FROM rve_history
                 WHERE username=?
                 ORDER BY created_at DESC""", (username,))
    rows = c.fetchall()
    conn.close()

    out = []
    for r in rows:
        shape = safe_json_loads(r[12], [])
        solver_mode = r[14] or "surrogate"
        status = r[15] or "done"
        out.append({
            "history_type": "rve",
            "type_label": "RVE / Stored Energy",
            "task_id": r[0],
            "source_type": r[1],
            "source_task_id": r[2],
            "loading_condition": r[3],
            "strain_rate": r[4],
            "input_image": r[5],
            "label_image": r[6],
            "estore_energy_vis": r[5],
            "rank_vis": r[6],
            "hotspot_vis": r[7],
            "pred_mean": r[8],
            "pred_std": r[9],
            "pred_min": r[10],
            "pred_max": r[11],
            "shape": shape,
            "created_at": r[13],
            "solver_mode": solver_mode,
            "status": status,
            "progress": r[16] if r[16] is not None else (100 if status == "done" else 0),
            "current_increment": r[17],
            "total_increment": r[18],
            "stage_label": r[19],
            "error": r[20],
        })
    return out


def get_ca_history_rows(username):
    """读取第三部分 CA / Recrystallization 历史。"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT task_id, source_rve_task_id, source_reconstruction_task_id,
                        status, stage, stage_label, progress,
                        current_fraction, target_fraction, latest_save_step, raw_size_mb,
                        case_dir, compact_case_dir, visualizations_json, result_json,
                        error, created_at, updated_at, finished_at
                 FROM ca_jobs
                 WHERE username=?
                 ORDER BY created_at DESC""", (username,))
    rows = c.fetchall()
    conn.close()

    out = []
    for r in rows:
        visualizations = safe_json_loads(r[13], {}) or {}
        result_json = safe_json_loads(r[14], {}) or {}
        preview_url = result_json.get("preview_url")
        if not preview_url:
            for v in visualizations.values():
                if isinstance(v, dict) and (v.get("url") or v.get("png_url")):
                    preview_url = v.get("url") or v.get("png_url")
                    break
        status = r[3] or "queued"
        out.append({
            "history_type": "ca",
            "type": "ca",
            "type_label": "CA / Recrystallization",
            "task_id": r[0],
            "source_type": "damask",
            "source_rve_task_id": r[1],
            "source_reconstruction_task_id": r[2],
            "solver_mode": "ca",
            "status": status,
            "stage": r[4],
            "stage_label": r[5],
            "progress": r[6] if r[6] is not None else (100 if status == "done" else 0),
            "current_fraction": r[7] or 0,
            "target_fraction": r[8] or 0,
            "latest_save_step": r[9],
            "raw_size_mb": r[10],
            "case_dir": r[11],
            "compact_case_dir": r[12],
            "preview_url": preview_url,
            "input_image": preview_url,
            "label_image": None,
            "error": r[15],
            "created_at": r[16],
            "updated_at": r[17],
            "finished_at": r[18],
        })
    return out


def get_rve_history_detail(task_id, username):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT task_id, username, source_type, source_task_id,
                        input_mode, loading_condition, strain_rate,
                        sample_dir, output_dir, input_zip_path,
                        estore_energy_vis, log10_vis, rank_vis, hotspot_vis,
                        estore_energy_npy, pred_log10_npy, rank_npy, hotspot_npy,
                        visualizations_json,
                        pred_mean, pred_std, pred_min, pred_max,
                        shape_json, created_at,
                        solver_mode, status, stage, stage_label, progress,
                        current_increment, total_increment, job_dir, params_json,
                        log_tail, error, updated_at, finished_at
                 FROM rve_history
                 WHERE task_id=? AND username=?""", (task_id, username))
    row = c.fetchone()
    conn.close()

    if not row:
        return None

    visualizations = safe_json_loads(row[18], {}) or {}
    shape = safe_json_loads(row[23], []) or []
    params = safe_json_loads(row[33], {}) or {}

    return {
        "history_type": "rve",
        "type_label": "RVE / Stored Energy",
        "task_id": row[0],
        "username": row[1],
        "source_type": row[2],
        "source_task_id": row[3],
        "input_mode": row[4],
        "loading_condition": row[5],
        "strain_rate": row[6],
        "sample_dir": row[7],
        "output_dir": row[8],
        "input_zip_path": row[9],
        "estore_energy_vis": row[10],
        "log10_vis": row[11],
        "rank_vis": row[12],
        "hotspot_vis": row[13],
        "estore_energy_npy": row[14],
        "pred_log10_npy": row[15],
        "rank_npy": row[16],
        "hotspot_npy": row[17],
        "visualizations": visualizations,
        "pred_mean": row[19],
        "pred_std": row[20],
        "pred_min": row[21],
        "pred_max": row[22],
        "shape": shape,
        "created_at": row[24],
        "solver_mode": row[25] or "surrogate",
        "status": row[26] or "done",
        "stage": row[27],
        "stage_label": row[28],
        "progress": row[29] if row[29] is not None else 100,
        "current_increment": row[30],
        "total_increment": row[31],
        "job_dir": row[32],
        "params": params,
        "log_tail": row[34],
        "error": row[35],
        "updated_at": row[36],
        "finished_at": row[37],
    }


def save_rve_history(task_payload, username, source_type=None, source_task_id=None,
                     input_mode=None, loading_condition=None, strain_rate=None,
                     sample_dir=None, output_dir=None, input_zip_path=None,
                     solver_mode="surrogate", status="done", stage="done",
                     stage_label="Done", progress=100, current_increment=None,
                     total_increment=None, job_dir=None, params=None,
                     log_tail=None, error=None):
    """保存第二部分 RVE / Stored Energy 推理历史。"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    finished_at_expr = "datetime('now')" if status in ("done", "error", "cancelled") else "NULL"

    sql = f"""INSERT OR REPLACE INTO rve_history
                 (task_id, username, source_type, source_task_id, input_mode,
                  solver_mode, status, stage, stage_label, progress,
                  current_increment, total_increment,
                  loading_condition, strain_rate, sample_dir, output_dir, input_zip_path,
                  job_dir, params_json, log_tail, error,
                  estore_energy_vis, log10_vis, rank_vis, hotspot_vis,
                  estore_energy_npy, pred_log10_npy, rank_npy, hotspot_npy,
                  visualizations_json,
                  pred_mean, pred_std, pred_min, pred_max,
                  shape_json, created_at, updated_at, finished_at)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                         COALESCE((SELECT created_at FROM rve_history WHERE task_id=?), datetime('now')),
                         datetime('now'), {finished_at_expr})"""
    values = (
        task_payload.get("task_id"),
        username,
        source_type,
        source_task_id,
        input_mode,
        solver_mode,
        status,
        stage,
        stage_label,
        progress,
        current_increment,
        total_increment,
        loading_condition,
        strain_rate,
        str(sample_dir) if sample_dir else None,
        str(output_dir) if output_dir else None,
        str(input_zip_path) if input_zip_path else None,
        str(job_dir) if job_dir else None,
        safe_json_dumps(params or task_payload.get("params") or {}),
        log_tail,
        error,
        task_payload.get("estore_energy_vis"),
        task_payload.get("log10_vis"),
        task_payload.get("rank_vis"),
        task_payload.get("hotspot_vis"),
        task_payload.get("estore_energy") or task_payload.get("estore_energy_npy"),
        task_payload.get("pred") or task_payload.get("pred_npy"),
        task_payload.get("pred_low") or task_payload.get("pred_low_npy"),
        task_payload.get("pred_res") or task_payload.get("pred_res_npy"),
        safe_json_dumps(task_payload.get("visualizations") or {}),
        task_payload.get("pred_mean"),
        task_payload.get("pred_std"),
        task_payload.get("pred_min"),
        task_payload.get("pred_max"),
        safe_json_dumps(task_payload.get("shape") or []),
        task_payload.get("task_id"),
    )

    c.execute(sql, values)
    conn.commit()
    conn.close()

def do_inference(task_id, filepath, out_path, folder_id, base_name, username):
    try:
        result = single_inference(
            image_path=filepath,
            model=model,
            device=next(model.parameters()).device,
            output_path=out_path,
            denoise_model=denoise_model,
            min_grain_area=30
        )

        rel_input = os.path.relpath(result["input_image"], OUTPUT_ROOT).replace("\\", "/")
        rel_label = os.path.relpath(result["labels_path"], OUTPUT_ROOT).replace("\\", "/")
        rel_prob = os.path.relpath(result["prob_path"], OUTPUT_ROOT).replace("\\", "/")

        boundary_edit_url = None
        if result.get("boundary_edit_path") and os.path.exists(result["boundary_edit_path"]):
            rel_boundary = os.path.relpath(result["boundary_edit_path"], OUTPUT_ROOT).replace("\\", "/")
            boundary_edit_url = f"http://127.0.0.1:5000/output/{rel_boundary}"

        estore_zip_url = None
        if result.get("estore_zip_path") and os.path.exists(result["estore_zip_path"]):
            rel_estore_zip = os.path.relpath(result["estore_zip_path"], OUTPUT_ROOT).replace("\\", "/")
            estore_zip_url = f"http://127.0.0.1:5000/output/{rel_estore_zip}"

        tasks[task_id] = {
            "done": True,
            "returncode": 0,
            "folder_id": folder_id,
            "base_name": base_name,
            "input": f"http://127.0.0.1:5000/output/{rel_input}",
            "label": f"http://127.0.0.1:5000/output/{rel_label}",
            "prob": f"http://127.0.0.1:5000/output/{rel_prob}",
            "boundary_edit": boundary_edit_url,
            "boundary_edit_image": boundary_edit_url,
            "grain_count": result["grain_count"],
            "mean_diameter_um": result["mean_diameter_um"],

            # 新增
            "damask_dir": result.get("damask_dir"),
            "labels_npy_path": result.get("labels_npy_path"),
            "pixel_size_json_path": result.get("pixel_size_json_path"),
            "estore_sample_dir": result.get("estore_sample_dir"),
            "estore_zip_path": result.get("estore_zip_path"),
            "estore_zip": estore_zip_url,
        }

        # 保存到数据库
        save_inference(
            task_id=task_id,
            username=username,  # 使用传入的用户名
            input_image=tasks[task_id]["input"],
            label_image=tasks[task_id]["label"],
            prob_image=tasks[task_id]["prob"],
            grain_count=result["grain_count"],
            mean_diameter=result["mean_diameter_um"],
            pixel_size=result["pixel_size_um"]
        )

    except Exception as e:
        tasks[task_id] = {"done": True, "returncode": 1, "error": str(e)}



@app.route("/history/list", methods=["GET"])
def history_list():
    """
    type=reconstruction  默认只返回第一部分历史，用于第二部分 From History 下拉框。
    type=rve             只返回第二部分 RVE / Stored Energy 历史。
    type=all             History 页面使用，同时返回两类历史。
    """
    username = request.args.get("username")
    history_type = request.args.get("type", "reconstruction")

    if not username:
        return jsonify({"error": "缺少用户名"}), 400

    try:
        if history_type in ["reconstruction", "first", "step1"]:
            return jsonify(get_reconstruction_history_rows(username))

        if history_type in ["rve", "step2"]:
            return jsonify(get_rve_history_rows(username))

        if history_type in ["ca", "step3", "recrystallization"]:
            return jsonify(get_ca_history_rows(username))

        if history_type == "all":
            rows = get_reconstruction_history_rows(username) + get_rve_history_rows(username) + get_ca_history_rows(username)
            rows.sort(key=lambda x: x.get("created_at") or "", reverse=True)
            return jsonify(rows)

        return jsonify({"error": "未知 history type"}), 400

    except Exception as e:
        return jsonify({"error": "获取历史记录失败：" + str(e)}), 500


@app.route("/history/<task_id>", methods=["GET"])
def history_detail(task_id):
    username = request.args.get("username")
    if not username:
        return jsonify({"error": "缺少用户名"}), 400

    # 先查第一部分历史
    detail = get_history_detail(task_id, username)
    if detail:
        label_path = output_url_to_local_path(detail.get("label_image"))
        boundary_path = guess_boundary_edit_path_from_label_path(label_path)
        boundary_url = local_output_path_to_url(boundary_path)
        detail["history_type"] = "reconstruction"
        detail["type_label"] = "Reconstruction"
        detail["boundary_edit"] = boundary_url
        detail["boundary_edit_image"] = boundary_url
        return jsonify(detail)

    # 再查第二部分 RVE 历史
    rve_detail = get_rve_history_detail(task_id, username)
    if rve_detail:
        return jsonify(rve_detail)

    # 最后查第三部分 CA / Recrystallization 历史
    try:
        ca_detail = get_ca_job_payload(task_id, username=username)
    except NameError:
        ca_detail = None
    if ca_detail:
        ca_detail["type_label"] = "CA / Recrystallization"
        return jsonify(ca_detail)

    return jsonify({"error": "任务不存在或无权限"}), 404

@app.route("/inference", methods=["POST"])
def run_inference():
    if "file" not in request.files:
        return jsonify({"error": "没有上传文件"}), 400

    file = request.files["file"]
    username = request.form.get("username")
    if not username:
        return jsonify({"error": "缺少用户名"}), 400

    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    filepath = os.path.join(INPUT_DIR, file.filename)
    file.save(filepath)

    existing = [d for d in os.listdir(OUTPUT_ROOT) if d.endswith("_inference")]
    next_id = len(existing) + 1
    folder_id = f"{next_id:04d}_inference"
    output_dir = os.path.join(OUTPUT_ROOT, folder_id)
    os.makedirs(output_dir, exist_ok=True)

    base_name = Path(file.filename).stem
    out_path = os.path.join(output_dir, f"result_{base_name}")

    task_id = str(uuid.uuid4())
    tasks[task_id] = {"done": False}

    threading.Thread(
        target=do_inference,
        args=(task_id, filepath, out_path, folder_id, base_name, username)
    ).start()

    return jsonify({"returncode": 0, "task_id": task_id}), 200


@app.route("/result/<task_id>", methods=["GET"])
def get_result(task_id):
    if task_id in tasks:
        return jsonify(tasks[task_id])

    # DAMASK 任务允许用户关闭网页后再回来查看，所以这里从数据库兜底读取
    username = request.args.get("username")
    job = get_damask_job_payload(task_id, username=username)
    if job:
        return jsonify(job)

    try:
        ca_job = get_ca_job_payload(task_id, username=username)
    except NameError:
        ca_job = None
    if ca_job:
        return jsonify(ca_job)

    return jsonify({"error": "任务不存在"}), 404


@app.route("/export_reconstruction_package", methods=["POST"])
def export_reconstruction_package():
    data = request.get_json(silent=True) or request.form

    task_id = data.get("task_id")
    username = data.get("username")
    package_type = data.get("package_type", "segmentation")

    if not task_id:
        return jsonify({"error": "缺少 task_id"}), 400

    if not username:
        return jsonify({"error": "缺少 username"}), 400

    if package_type not in ["segmentation", "segmentation_estore"]:
        return jsonify({"error": "package_type 只能是 segmentation 或 segmentation_estore"}), 400

    try:
        os.makedirs(PACKAGE_OUTPUT_ROOT, exist_ok=True)

        recon_files = find_reconstruction_files(task_id, username)
        safe_id = safe_task_name(task_id)

        if package_type == "segmentation":
            package_dir = Path(PACKAGE_OUTPUT_ROOT) / f"segmentation_{safe_id}"
            if package_dir.exists():
                shutil.rmtree(package_dir)
            package_dir.mkdir(parents=True, exist_ok=True)

            input_dir = package_dir / "input"
            input_dir.mkdir(parents=True, exist_ok=True)

            # 不复制 prob/debug 图
            if recon_files.get("input_image_path") and os.path.exists(recon_files["input_image_path"]):
                shutil.copy2(recon_files["input_image_path"], input_dir / "reconstruction_input.png")

            if recon_files.get("label_image_path") and os.path.exists(recon_files["label_image_path"]):
                shutil.copy2(recon_files["label_image_path"], input_dir / "reconstruction_label.png")

            if recon_files.get("boundary_edit_path") and os.path.exists(recon_files["boundary_edit_path"]):
                shutil.copy2(recon_files["boundary_edit_path"], input_dir / "reconstruction_boundary_edit.png")

            shutil.copy2(recon_files["labels_path"], input_dir / "labels.npy")
            shutil.copy2(recon_files["pixel_size_json"], input_dir / "pixel_size.json")

            manifest = {
                "package_type": "segmentation",
                "task_id": str(task_id),
                "contains_estore_input": False,
                "contains_debug_prob": False,
                "files": {
                    "reconstruction_input": "input/reconstruction_input.png",
                    "reconstruction_label": "input/reconstruction_label.png",
                    "reconstruction_boundary_edit": "input/reconstruction_boundary_edit.png",
                    "labels": "input/labels.npy",
                    "pixel_size": "input/pixel_size.json",
                },
                "grain_count": recon_files.get("grain_count"),
                "mean_diameter_um": recon_files.get("mean_diameter_um"),
            }

            with open(package_dir / "package_manifest.json", "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, ensure_ascii=False)

            zip_path = Path(PACKAGE_OUTPUT_ROOT) / f"segmentation_{safe_id}.zip"
            zip_dir_with_root(package_dir, zip_path)

        else:
            sample_name = f"estore_{safe_id}"
            zip_path = Path(PACKAGE_OUTPUT_ROOT) / f"{sample_name}.zip"

            args = SimpleNamespace(
                labels=recon_files["labels_path"],
                pixel_size_json=recon_files["pixel_size_json"],
                um_per_px=None,
                out_root=PACKAGE_OUTPUT_ROOT,
                sample_name=sample_name,
                zip_out=str(zip_path),

                min_area=20,
                zero_mode="fill",
                seed=2026,
                overwrite=True,

                dotf_yy_0=-0.02,
                dotf_yy_1=-0.04,
                load_N0=20,
                load_N1=20,
                load_t0=1.0,
                load_t1=1.0,
            )

            sample_dir, _ = build_standard_sample(args)
            sample_dir = Path(sample_dir)

            # 关键：把第一部分输入图和分割结果图写进标准 E_store sample
            copy_reconstruction_preview_into_sample(sample_dir, recon_files, task_id)

            package_manifest = {
                "package_type": "segmentation_estore",
                "task_id": str(task_id),
                "contains_estore_input": True,
                "contains_reconstruction_preview": True,
                "contains_debug_prob": False,
                "runnable_by_step2_upload_zip": True,
            }

            with open(sample_dir / "package_manifest.json", "w", encoding="utf-8") as f:
                json.dump(package_manifest, f, indent=2, ensure_ascii=False)

            # build_standard_sample 可能先生成过 zip；这里重新压缩，保证新增 png 也进 zip
            zip_dir_with_root(sample_dir, zip_path)

        return jsonify({
            "returncode": 0,
            "task_id": str(task_id),
            "package_type": package_type,
            "download_url": make_package_url(zip_path),
            "zip_path": str(zip_path),
        }), 200

    except Exception as e:
        return jsonify({"error": "导出保存包失败：" + str(e)}), 500

@app.route("/inspect_srx_zip", methods=["POST"])
def inspect_srx_zip():
    if "file" not in request.files:
        return jsonify({"error": "没有上传 zip 文件"}), 400

    file = request.files["file"]

    if not file.filename.lower().endswith(".zip"):
        return jsonify({"error": "请上传 zip 压缩包"}), 400

    try:
        inspect_id = str(uuid.uuid4())
        inspect_root = os.path.join(SRX_INPUT_DIR, "_inspect", inspect_id)
        os.makedirs(inspect_root, exist_ok=True)

        zip_save_path = os.path.join(inspect_root, file.filename)
        file.save(zip_save_path)

        extract_root = os.path.join(inspect_root, "extracted")
        sample_dir = extract_zip_to_task_dir(zip_save_path, extract_root)

        preview = detect_reconstruction_preview(sample_dir)

        input_url = make_srx_input_url(preview["input_image"]) if preview.get("input_image") else None
        label_url = make_srx_input_url(preview["label_image"]) if preview.get("label_image") else None
        boundary_url = make_srx_input_url(preview["boundary_edit_image"]) if preview.get("boundary_edit_image") else None

        return jsonify({
            "returncode": 0,
            "has_reconstruction_preview": bool(input_url or label_url or boundary_url),
            "input_image": input_url,
            "label_image": label_url,
            "boundary_edit_image": boundary_url,
            "inspect_id": inspect_id,
        }), 200

    except Exception as e:
        return jsonify({"error": "检测 zip 失败：" + str(e)}), 500

@app.route("/refine_reconstruction_boundary", methods=["POST"])
def refine_reconstruction_boundary_route():
    if "file" not in request.files:
        return jsonify({"error": "没有上传编辑后的晶界图"}), 400

    task_id = request.form.get("task_id")
    username = request.form.get("username")

    if not task_id:
        return jsonify({"error": "缺少 task_id"}), 400

    if not username:
        return jsonify({"error": "缺少用户名"}), 400

    try:
        recon_files = find_reconstruction_files(task_id, username)

        original_image_path = recon_files.get("input_image_path")
        if not original_image_path or not os.path.exists(original_image_path):
            raise FileNotFoundError(f"找不到原始输入图: {original_image_path}")

        pixel_size_um = read_pixel_size_json(recon_files["pixel_size_json"])

        version_dir, version_name = next_refine_version_dir(recon_files["result_root"])
        edited_boundary_path = version_dir / "edited_boundary_mask.png"
        request.files["file"].save(str(edited_boundary_path))

        output_path = str(version_dir / "result_refined")

        result = refine_inference_from_boundary(
            original_image_path=original_image_path,
            edited_boundary_path=str(edited_boundary_path),
            output_path=output_path,
            model=model,
            device=next(model.parameters()).device,
            denoise_model=denoise_model,
            min_grain_area=30,
            pixel_size_um=pixel_size_um,
            refined_from=task_id,
        )

        input_url = local_output_path_to_url(result.get("input_image"))
        label_url = local_output_path_to_url(result.get("labels_path"))
        prob_url = local_output_path_to_url(result.get("prob_path"))
        boundary_url = local_output_path_to_url(result.get("boundary_edit_path"))

        if not label_url:
            raise RuntimeError("手动修正后没有生成 labels 结果图")

        tasks[task_id] = {
            "done": True,
            "returncode": 0,
            "input": input_url,
            "label": label_url,
            "prob": prob_url,
            "boundary_edit": boundary_url,
            "boundary_edit_image": boundary_url,
            "grain_count": result.get("grain_count"),
            "mean_diameter_um": result.get("mean_diameter_um"),
            "pixel_size_um": result.get("pixel_size_um"),
            "damask_dir": result.get("damask_dir"),
            "labels_npy_path": result.get("labels_npy_path"),
            "pixel_size_json_path": result.get("pixel_size_json_path"),
            "estore_sample_dir": result.get("estore_sample_dir"),
            "estore_zip_path": result.get("estore_zip_path"),
            "manual_refine_version": version_name,
            "manual_refine_dir": str(version_dir),
        }

        update_history_after_refine(
            task_id=task_id,
            username=username,
            input_url=input_url,
            label_url=label_url,
            prob_url=prob_url,
            grain_count=result.get("grain_count"),
            mean_diameter=result.get("mean_diameter_um"),
            pixel_size=result.get("pixel_size_um"),
        )

        return jsonify({
            "returncode": 0,
            "task_id": task_id,
            "manual_refine_version": version_name,
            "input": input_url,
            "label": label_url,
            "prob": prob_url,
            "boundary_edit": boundary_url,
            "boundary_edit_image": boundary_url,
            "grain_count": result.get("grain_count"),
            "mean_diameter_um": result.get("mean_diameter_um"),
            "pixel_size_um": result.get("pixel_size_um"),
        }), 200

    except Exception as e:
        return jsonify({"error": "手动修正边界失败：" + str(e)}), 500


@app.route("/inference_srxnet", methods=["POST"])
def run_inference_srxnet():
    if "file" not in request.files:
        return jsonify({"error": "没有上传 zip 文件"}), 400

    file = request.files["file"]
    username = request.form.get("username")
    loading_condition = request.form.get("loading_condition", "Uniaxial")
    strain_rate = request.form.get("strain_rate", "0.001")

    if not username:
        return jsonify({"error": "缺少用户名"}), 400

    if not file.filename.lower().endswith(".zip"):
        return jsonify({"error": "请上传 zip 压缩包"}), 400

    os.makedirs(SRX_INPUT_DIR, exist_ok=True)
    os.makedirs(SRX_OUTPUT_ROOT, exist_ok=True)

    task_id = str(uuid.uuid4())
    zip_save_path = os.path.join(SRX_INPUT_DIR, f"{task_id}.zip")
    file.save(zip_save_path)

    tasks[task_id] = {"done": False}

    threading.Thread(
        target=do_inference_srxnet,
        args=(task_id, zip_save_path, username, loading_condition, strain_rate, "zip", None, zip_save_path)
    ).start()

    return jsonify({"returncode": 0, "task_id": task_id}), 200

def extract_zip_to_task_dir(zip_path, extract_root):
    os.makedirs(extract_root, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_root)

    entries = [os.path.join(extract_root, x) for x in os.listdir(extract_root)]
    dirs = [p for p in entries if os.path.isdir(p)]

    # 如果 zip 解压后只有一个顶层目录，就把它当 sample_dir
    if len(dirs) == 1:
        return dirs[0]

    # 否则直接把 extract_root 当 sample_dir
    return extract_root

def output_url_to_local_path(url: str):
    """
    把数据库里保存的 http://127.0.0.1:5000/output/... 转成本地路径。
    例如：
    http://127.0.0.1:5000/output/0001_inference/result_xxx_labels.png
    -> inference/data/output/0001_inference/result_xxx_labels.png
    """
    if not url:
        return None

    parsed = urlparse(url)
    path = unquote(parsed.path)

    marker = "/output/"
    if marker not in path:
        return None

    rel = path.split(marker, 1)[1]
    return os.path.join(OUTPUT_ROOT, rel.replace("/", os.sep))

def local_output_path_to_url(path):
    if not path:
        return None
    path = str(path)
    if not os.path.exists(path):
        return None
    rel = os.path.relpath(path, OUTPUT_ROOT).replace("\\", "/")
    return f"http://127.0.0.1:5000/output/{rel}"


def guess_boundary_edit_path_from_label_path(label_path):
    if not label_path:
        return None
    label_path = str(label_path)
    if label_path.endswith("_labels.png"):
        candidate = label_path[:-len("_labels.png")] + "_boundary_edit.png"
        if os.path.exists(candidate):
            return candidate
    candidate = os.path.join(os.path.dirname(label_path), "result_refined_boundary_edit.png")
    if os.path.exists(candidate):
        return candidate
    return None


def read_pixel_size_json(pixel_size_json):
    try:
        with open(pixel_size_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        return float(data.get("um_per_pixel", data.get("pixel_size_um", 0.0298)))
    except Exception:
        return 0.0298


def prepare_damask_labels_for_web(labels_path, pixel_size_json_path, log_path=None, min_cells=None):
    """
    Web-DAMASK 专用预处理：
    - DAMASK spectral/grid solver 对很小、奇数尺寸网格更容易在初始化阶段失败。
    - 如果 labels 尺寸小于 min_cells，或宽/高为奇数，则用最近邻方式放大/补齐到偶数尺寸。
    - 同时调整 um_per_pixel，尽量保持物理尺寸不变。

    这个处理只作用于 web_jobs/<task_id>/case_0001/damask_input/labels.npy，
    不会修改第一部分 Reconstruction 的原始 labels.npy。
    """
    import numpy as np

    labels_path = Path(labels_path)
    pixel_size_json_path = Path(pixel_size_json_path)

    if min_cells is None:
        min_cells = int(os.environ.get("DAMASK_MIN_GRID_CELLS", "128"))

    labels = np.load(str(labels_path))
    if labels.ndim != 2:
        write_job_log(log_path, f"[DAMASK PREPROCESS] skip resize: labels ndim={labels.ndim}, shape={labels.shape}")
        return {
            "resized": False,
            "reason": f"ndim={labels.ndim}",
            "old_shape": list(labels.shape),
            "new_shape": list(labels.shape),
        }

    old_h, old_w = map(int, labels.shape)

    def target_size(n):
        t = max(int(n), int(min_cells))
        if t % 2 != 0:
            t += 1
        return t

    new_h = target_size(old_h)
    new_w = target_size(old_w)

    # 正常大图且本来就是偶数尺寸，不处理。
    if new_h == old_h and new_w == old_w:
        info = {
            "resized": False,
            "old_shape": [old_h, old_w],
            "new_shape": [old_h, old_w],
            "min_cells": min_cells,
        }
        try:
            (labels_path.parent / "damask_preprocess_info.json").write_text(
                json.dumps(info, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass
        write_job_log(log_path, f"[DAMASK PREPROCESS] labels shape OK: {old_h}x{old_w}")
        return info

    # 最近邻重采样，保证标签仍然是整数晶粒 ID。
    y_idx = np.floor(np.linspace(0, old_h - 1, new_h)).astype(np.int64)
    x_idx = np.floor(np.linspace(0, old_w - 1, new_w)).astype(np.int64)
    resized = labels[np.ix_(y_idx, x_idx)].astype(labels.dtype, copy=False)
    np.save(str(labels_path), resized)

    old_um = read_pixel_size_json(pixel_size_json_path)
    # 因为当前 pixel_size.json 只有一个各向同性标尺，非方形时取 x/y 缩放平均值。
    scale_y = old_h / max(new_h, 1)
    scale_x = old_w / max(new_w, 1)
    new_um = float(old_um * 0.5 * (scale_y + scale_x))

    try:
        data = {}
        if pixel_size_json_path.exists():
            data = json.loads(pixel_size_json_path.read_text(encoding="utf-8"))
        data.setdefault("original_um_per_pixel", old_um)
        data["um_per_pixel"] = new_um
        data["pixel_size_um"] = new_um
        data["damask_grid_resampled"] = True
        data["damask_original_shape"] = [old_h, old_w]
        data["damask_resampled_shape"] = [new_h, new_w]
        data["damask_resample_reason"] = f"min_cells={min_cells}, even grid required"
        pixel_size_json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        write_job_log(log_path, f"[DAMASK PREPROCESS] failed to update pixel_size.json: {e}")

    info = {
        "resized": True,
        "old_shape": [old_h, old_w],
        "new_shape": [new_h, new_w],
        "old_um_per_pixel": old_um,
        "new_um_per_pixel": new_um,
        "min_cells": min_cells,
    }
    try:
        (labels_path.parent / "damask_preprocess_info.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass

    write_job_log(
        log_path,
        "[DAMASK PREPROCESS] resized labels "
        f"{old_h}x{old_w} -> {new_h}x{new_w}; "
        f"um_per_pixel {old_um:.8g} -> {new_um:.8g}"
    )
    return info


def next_refine_version_dir(result_root):
    refine_root = Path(result_root) / "manual_refine"
    refine_root.mkdir(parents=True, exist_ok=True)
    idx = 1
    while True:
        vdir = refine_root / f"v{idx:03d}"
        if not vdir.exists():
            vdir.mkdir(parents=True, exist_ok=False)
            return vdir, f"v{idx:03d}"
        idx += 1


def update_history_after_refine(task_id, username, input_url, label_url, prob_url, grain_count, mean_diameter, pixel_size):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""UPDATE inference_history
                 SET input_image=?, label_image=?, prob_image=?,
                     grain_count=?, mean_diameter=?, pixel_size=?
                 WHERE task_id=? AND username=?""",
              (input_url, label_url, prob_url, grain_count, mean_diameter, pixel_size, task_id, username))
    conn.commit()
    conn.close()


def safe_task_name(task_id: str):
    return str(task_id).replace("/", "_").replace("\\", "_").replace(":", "_")


def zip_dir_with_root(src_dir, zip_path):
    """
    把 src_dir 整个目录作为 zip 顶层目录压缩。
    例如 src_dir = sample_xxx，则 zip 内部是 sample_xxx/...
    """
    src_dir = Path(src_dir)
    zip_path = Path(zip_path)

    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in src_dir.rglob("*"):
            if p.is_file():
                arcname = p.relative_to(src_dir.parent)
                zf.write(p, arcname)


def make_package_url(path):
    path = str(path)
    rel = os.path.relpath(path, PACKAGE_OUTPUT_ROOT).replace("\\", "/")
    return f"http://127.0.0.1:5000/packages/{rel}"


def make_srx_input_url(path):
    path = str(path)
    rel = os.path.relpath(path, SRX_INPUT_DIR).replace("\\", "/")
    return f"http://127.0.0.1:5000/srx_input/{rel}"


def find_reconstruction_files(task_id, username=None):
    """
    支持两种来源：
    1. 当前内存 tasks 里的第一部分结果
    2. 已保存到数据库的 history 结果
    """
    input_image_path = None
    label_image_path = None
    labels_path = None
    pixel_size_json = None
    boundary_edit_path = None
    grain_count = None
    mean_diameter_um = None

    # 1. 优先从当前 tasks 取，适合第一部分刚跑完后直接保存
    t = tasks.get(task_id)
    if t and t.get("returncode") == 0:
        input_image_path = output_url_to_local_path(t.get("input"))
        label_image_path = output_url_to_local_path(t.get("label"))
        boundary_edit_path = output_url_to_local_path(t.get("boundary_edit"))

        labels_path = t.get("labels_npy_path")
        pixel_size_json = t.get("pixel_size_json_path")

        grain_count = t.get("grain_count")
        mean_diameter_um = t.get("mean_diameter_um")

    # 2. 如果 tasks 没有，再从 history 查
    if not input_image_path or not label_image_path:
        if not username:
            raise FileNotFoundError("缺少用户名，无法从历史记录查找结果")

        detail = get_history_detail(task_id, username)
        if not detail:
            raise FileNotFoundError("历史记录不存在或无权限")

        input_image_path = output_url_to_local_path(detail.get("input_image"))
        label_image_path = output_url_to_local_path(detail.get("label_image"))
        boundary_edit_path = guess_boundary_edit_path_from_label_path(label_image_path)

        grain_count = detail.get("grain_count")
        mean_diameter_um = detail.get("mean_diameter_um")

    if not label_image_path:
        raise FileNotFoundError("找不到第一部分分割结果图")

    result_root = os.path.dirname(label_image_path)
    damask_dir = os.path.join(result_root, "damask_input")

    if not labels_path:
        labels_path = os.path.join(damask_dir, "labels.npy")

    if not pixel_size_json:
        pixel_size_json = os.path.join(damask_dir, "pixel_size.json")

    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"找不到 labels.npy: {labels_path}")

    if not os.path.exists(pixel_size_json):
        raise FileNotFoundError(f"找不到 pixel_size.json: {pixel_size_json}")

    if not boundary_edit_path:
        boundary_edit_path = guess_boundary_edit_path_from_label_path(label_image_path)

    return {
        "input_image_path": input_image_path,
        "label_image_path": label_image_path,
        "boundary_edit_path": boundary_edit_path,
        "labels_path": labels_path,
        "pixel_size_json": pixel_size_json,
        "result_root": result_root,
        "damask_dir": damask_dir,
        "grain_count": grain_count,
        "mean_diameter_um": mean_diameter_um,
    }


def copy_reconstruction_preview_into_sample(sample_dir, recon_files, task_id):
    """
    把第一部分输入图和分割结果图放进第二部分标准 sample/input 里。
    不复制 prob/debug 图。
    """
    sample_dir = Path(sample_dir)
    input_dir = sample_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    recon_input = input_dir / "reconstruction_input.png"
    recon_label = input_dir / "reconstruction_label.png"
    recon_boundary = input_dir / "reconstruction_boundary_edit.png"

    if recon_files.get("input_image_path") and os.path.exists(recon_files["input_image_path"]):
        shutil.copy2(recon_files["input_image_path"], recon_input)

    if recon_files.get("label_image_path") and os.path.exists(recon_files["label_image_path"]):
        shutil.copy2(recon_files["label_image_path"], recon_label)

    if recon_files.get("boundary_edit_path") and os.path.exists(recon_files["boundary_edit_path"]):
        shutil.copy2(recon_files["boundary_edit_path"], recon_boundary)

    manifest = {
        "source": "reconstruction",
        "source_task_id": str(task_id),
        "contains_reconstruction_preview": True,
        "files": {
            "reconstruction_input": "input/reconstruction_input.png",
            "reconstruction_label": "input/reconstruction_label.png",
            "reconstruction_boundary_edit": "input/reconstruction_boundary_edit.png",
        },
        "note": "prob/debug image is intentionally not included",
    }

    with open(input_dir / "reconstruction_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def detect_reconstruction_preview(sample_dir):
    """
    检测一个第二部分 zip/sample_dir 里是否带有第一部分输入图和分割结果图。
    """
    sample_dir = Path(sample_dir)

    candidates = {
        "input_image": [
            sample_dir / "input" / "reconstruction_input.png",
            sample_dir / "input" / "input_image.png",
            sample_dir / "reconstruction_input.png",
        ],
        "label_image": [
            sample_dir / "input" / "reconstruction_label.png",
            sample_dir / "input" / "label_image.png",
            sample_dir / "reconstruction_label.png",
        ],
        "boundary_edit_image": [
            sample_dir / "input" / "reconstruction_boundary_edit.png",
            sample_dir / "input" / "boundary_edit.png",
            sample_dir / "reconstruction_boundary_edit.png",
        ],
    }

    found = {}

    for key, paths in candidates.items():
        found[key] = None
        for p in paths:
            if p.exists():
                found[key] = str(p)
                break

    return found

def find_reconstruction_damask_files_from_history(task_id, username):
    """
    根据历史记录里的 label_image URL，反推出第一部分输出目录，
    然后找到 damask_input/labels.npy 和 pixel_size.json。
    """
    detail = get_history_detail(task_id, username)
    if not detail:
        raise FileNotFoundError("历史记录不存在或无权限")

    label_image_url = detail.get("label_image") or detail.get("label")
    if not label_image_url:
        raise FileNotFoundError("历史记录中没有 label_image 字段")

    label_png_path = output_url_to_local_path(label_image_url)
    if not label_png_path:
        raise FileNotFoundError(f"无法解析历史结果路径: {label_image_url}")

    # label_png_path 形如：
    # inference/data/output/0001_inference/result_xxx_labels.png
    result_root = os.path.dirname(label_png_path)

    damask_dir = os.path.join(result_root, "damask_input")
    labels_path = os.path.join(damask_dir, "labels.npy")
    pixel_size_json = os.path.join(damask_dir, "pixel_size.json")

    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"找不到 labels.npy: {labels_path}")

    if not os.path.exists(pixel_size_json):
        raise FileNotFoundError(f"找不到 pixel_size.json: {pixel_size_json}")

    return {
        "history_detail": detail,
        "result_root": result_root,
        "damask_dir": damask_dir,
        "labels_path": labels_path,
        "pixel_size_json": pixel_size_json,
    }


@app.route("/inference_srxnet_from_history", methods=["POST"])
def run_inference_srxnet_from_history():
    source_task_id = request.form.get("source_task_id")
    username = request.form.get("username")
    loading_condition = request.form.get("loading_condition", "Uniaxial")
    strain_rate = request.form.get("strain_rate", "0.001")

    if not source_task_id:
        return jsonify({"error": "缺少 source_task_id"}), 400

    if not username:
        return jsonify({"error": "缺少用户名"}), 400

    try:
        files = find_reconstruction_damask_files_from_history(
            source_task_id,
            username
        )

        os.makedirs(ESTORE_PACKAGE_ROOT, exist_ok=True)

        sample_name = f"history_{source_task_id}_estore"
        zip_out = os.path.join(
            ESTORE_PACKAGE_ROOT,
            f"{sample_name}.zip"
        )

        args = SimpleNamespace(
            labels=files["labels_path"],
            pixel_size_json=files["pixel_size_json"],
            um_per_px=None,
            out_root=ESTORE_PACKAGE_ROOT,
            sample_name=sample_name,
            zip_out=zip_out,

            min_area=20,
            zero_mode="fill",
            seed=2026,
            overwrite=True,

            dotf_yy_0=-0.02,
            dotf_yy_1=-0.04,
            load_N0=20,
            load_N1=20,
            load_t0=1.0,
            load_t1=1.0,
        )

        sample_dir, estore_zip_path = build_standard_sample(args)

        # 从第一部分历史进入第二部分时，把原图/分割图/边界图也写入 sample，方便后续历史详情和 zip 检测展示
        try:
            recon_files = find_reconstruction_files(source_task_id, username)
            copy_reconstruction_preview_into_sample(sample_dir, recon_files, source_task_id)
            zip_dir_with_root(Path(sample_dir), Path(estore_zip_path))
        except Exception as preview_err:
            print("[WARN] copy reconstruction preview into estore sample failed:", preview_err)

        # 关键：Path / WindowsPath 先转成字符串
        sample_dir = str(sample_dir)
        estore_zip_path = str(estore_zip_path)

        task_id = str(uuid.uuid4())
        tasks[task_id] = {"done": False}

        threading.Thread(
            target=do_inference_srxnet,
            args=(task_id, estore_zip_path, username, loading_condition, strain_rate, "history", source_task_id, estore_zip_path)
        ).start()

        return jsonify({
            "returncode": 0,
            "task_id": task_id,
            "source_task_id": str(source_task_id),
            "estore_sample_dir": sample_dir,
            "estore_zip_path": estore_zip_path,
        }), 200

    except Exception as e:
        return jsonify({
            "error": "从历史记录生成并运行 E_store 推理失败：" + str(e)
        }), 500

def do_inference_srxnet(task_id, zip_path, username, loading_condition, strain_rate, source_type="zip", source_task_id=None, input_zip_path=None):
    try:
        task_root = os.path.join(SRX_INPUT_DIR, task_id)
        sample_dir = extract_zip_to_task_dir(zip_path, task_root)

        os.makedirs(SRX_OUTPUT_ROOT, exist_ok=True)
        output_dir = os.path.join(SRX_OUTPUT_ROOT, f"{task_id}_srxnet")
        os.makedirs(output_dir, exist_ok=True)

        result = single_inference_srxnet(
            sample_dir=sample_dir,
            output_dir=output_dir,
            loading_condition=loading_condition,
            strain_rate=strain_rate
        )

        def make_srx_url(path):
            if not path:
                return None
            path = str(path)
            if not os.path.exists(path):
                return None
            rel = os.path.relpath(path, SRX_OUTPUT_ROOT).replace("\\", "/")
            return f"http://127.0.0.1:5000/srx_output/{rel}"

        log10_vis_url = make_srx_url(result.get("vis_path"))
        energy_vis_url = make_srx_url(result.get("estore_energy_vis_path"))
        rank_vis_url = make_srx_url(result.get("rank_vis_path"))
        hotspot_vis_url = make_srx_url(result.get("hotspot_vis_path"))

        pred_url = make_srx_url(result.get("pred_path"))
        pred_low_url = make_srx_url(result.get("pred_low_path"))
        pred_res_url = make_srx_url(result.get("pred_res_path"))
        estore_energy_url = make_srx_url(result.get("estore_energy_path"))

        visualizations = {}

        # 新版：每个 visualization 同时返回 png url 和原始 npy_url。
        # 前端优先用 npy_url 进入 vtk.js 交互显示；url 只作为 fallback。
        for key, item in (result.get("visualizations") or {}).items():
            url = make_srx_url(item.get("path"))
            npy_url = make_srx_url(
                item.get("npy_path") or item.get("npy") or item.get("data_path")
            )

            if url or npy_url:
                visualizations[key] = {
                    "label": item.get("label", key),
                    "url": url,
                    "png_url": url,
                    "npy_url": npy_url,
                    "npyUrl": npy_url,
                    "stats": item.get("stats"),
                    "unit": item.get("unit", ""),
                }

        # 兜底，防止某些旧结果没有 visualizations 字段
        if "E_store_energy" not in visualizations and (energy_vis_url or estore_energy_url):
            visualizations["E_store_energy"] = {
                "label": "E_store Energy",
                "url": energy_vis_url,
                "png_url": energy_vis_url,
                "npy_url": estore_energy_url,
                "npyUrl": estore_energy_url,
                "unit": "E_store",
            }

        if "pred_log10" not in visualizations and (log10_vis_url or pred_url):
            visualizations["pred_log10"] = {
                "label": "log10(E_store)",
                "url": log10_vis_url,
                "png_url": log10_vis_url,
                "npy_url": pred_url,
                "npyUrl": pred_url,
                "unit": "log10(E_store)",
            }

        if "rank01" not in visualizations and (rank_vis_url or pred_low_url):
            visualizations["rank01"] = {
                "label": "Energy Rank Field",
                "url": rank_vis_url,
                "png_url": rank_vis_url,
                "npy_url": pred_low_url,
                "npyUrl": pred_low_url,
                "unit": "rank01",
            }

        if "hotspot" not in visualizations and (hotspot_vis_url or pred_res_url):
            visualizations["hotspot"] = {
                "label": "Hotspot Probability",
                "url": hotspot_vis_url,
                "png_url": hotspot_vis_url,
                "npy_url": pred_res_url,
                "npyUrl": pred_res_url,
                "unit": "probability",
            }

        task_payload = {
            "task_id": task_id,
            "done": True,
            "returncode": 0,

            # 默认 vis 仍保留 PNG 预览，前端主要用 visualizations[*].npy_url 进行 vtk.js 交互显示
            "vis": energy_vis_url or log10_vis_url,

            # 单独保留各个 PNG 图
            "estore_energy_vis": energy_vis_url,
            "log10_vis": log10_vis_url,
            "rank_vis": rank_vis_url,
            "hotspot_vis": hotspot_vis_url,

            # 给前端下拉框和历史详情使用
            "visualizations": visualizations,

            # 原始 npy 下载地址 / vtk.js 数据源
            "pred": pred_url,
            "pred_npy": pred_url,
            "pred_low": pred_low_url,
            "pred_low_npy": pred_low_url,
            "pred_res": pred_res_url,
            "pred_res_npy": pred_res_url,
            "estore_energy": estore_energy_url,
            "estore_energy_npy": estore_energy_url,

            "pred_mean": result["pred_mean"],
            "pred_std": result["pred_std"],
            "pred_min": result["pred_min"],
            "pred_max": result["pred_max"],
            "shape": result["shape"],

            "source_type": source_type,
            "source_task_id": source_task_id,
            "loading_condition": loading_condition,
            "strain_rate": strain_rate,
        }

        tasks[task_id] = task_payload

        # 保存第二部分历史
        save_rve_history(
            task_payload=task_payload,
            username=username,
            source_type=source_type,
            source_task_id=source_task_id,
            input_mode=source_type,
            loading_condition=loading_condition,
            strain_rate=strain_rate,
            sample_dir=sample_dir,
            output_dir=output_dir,
            input_zip_path=input_zip_path or zip_path,
            solver_mode="surrogate",
            status="done",
            stage="done",
            stage_label="Surrogate model inference finished",
            progress=100,
        )

    except Exception as e:
        tasks[task_id] = {
            "done": True,
            "returncode": 1,
            "error": str(e)
        }


# =========================================================
# DAMASK full simulation mode
# =========================================================

def damask_default_config():
    return {
        "material": {
            "preset": "Mo-14Re",
            "phase_name": "MoRe",
            "alloy": "Mo-14Re",
            "lattice": "cI",
            "elastic": {
                "C_11": 4.63e11,
                "C_12": 1.67e11,
                "C_44": 1.09e11,
            },
            "plastic_model": "phenopowerlaw",
            "plastic": {
                "N_sl": [12, 12, 24],
                "a_sl": [2.25, 2.25, 2.25],
                "dot_gamma_0_sl": [1.0e-3, 1.0e-3, 1.0e-3],
                "h_0_sl-sl": [1.5e9, 1.5e9, 1.5e9],
                "h_sl-sl": [1.2] * 48,
                "n_sl": [20, 20, 20],
                "xi_0_sl": [4.0e8, 4.5e8, 5.0e8],
                "xi_inf_sl": [9.0e8, 9.0e8, 9.0e8],
            },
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
        "pipeline": {
            "min_area": 20,
            "patch_um": 0.213,
            "zero_mode": "fill",
            "seed": 42,
        },
        "run": {
            "restart": "none",
            "timeout": 0,
            "parallel": 1,
        },
    }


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


def normalize_damask_config(user_config=None):
    cfg = damask_default_config()
    cfg = deep_merge_dict(cfg, user_config or {})

    # 防止前端传空字符串导致 int/float 崩溃
    for step in cfg.get("load", {}).get("steps", []):
        step["N"] = int(float(step.get("N", 20)))
        step["t"] = float(step.get("t", 1.0))
    cfg["load"]["f_out"] = int(float(cfg["load"].get("f_out", 10)))
    cfg["load"]["f_restart"] = int(float(cfg["load"].get("f_restart", 10)))
    return cfg


def damask_total_increment(cfg):
    return int(sum(int(s.get("N", 0)) for s in cfg.get("load", {}).get("steps", [])))


def damask_f_out(cfg):
    return int(cfg.get("load", {}).get("f_out", 10))


def damask_f_restart(cfg):
    return int(cfg.get("load", {}).get("f_restart", 10))


def tail_text(path, max_lines=80, max_chars=12000):
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        return ""
    try:
        data = p.read_bytes()[-max_chars:]
        text = data.decode("utf-8", errors="replace")
        lines = text.splitlines()
        return "\n".join(lines[-max_lines:])
    except Exception:
        return ""


def find_normal_hdf5(pipeline_output_dir):
    p = Path(pipeline_output_dir)
    candidates = []
    for ext in ("*.hdf5", "*.h5"):
        candidates.extend(p.glob(ext))
        candidates.extend(p.rglob(ext))
    candidates = [x for x in candidates if "restart" not in x.name.lower() and x.is_file()]
    if not candidates:
        return None
    preferred = [x for x in candidates if "polycrystal" in x.name.lower()]
    if preferred:
        return max(preferred, key=lambda q: q.stat().st_mtime)
    return max(candidates, key=lambda q: q.stat().st_mtime)


def collect_hdf5_increments(h5_path):
    if not h5_path or not HAS_H5PY:
        return []
    h5_path = Path(h5_path)
    if not h5_path.exists():
        return []
    nums = set()
    try:
        with h5py.File(str(h5_path), "r") as h5:
            def visitor(name, obj):
                m = re.search(r"increment_(\d+)", str(name))
                if m:
                    nums.add(int(m.group(1)))
            h5.visititems(visitor)
            for k in h5.keys():
                m = re.search(r"increment_(\d+)", str(k))
                if m:
                    nums.add(int(m.group(1)))
    except Exception:
        return []
    return sorted(nums)


def read_damask_progress_from_files(pipeline_output_dir):
    h5 = find_normal_hdf5(pipeline_output_dir)
    incs = collect_hdf5_increments(h5)
    current = max(incs) if incs else 0
    return current, str(h5) if h5 else None


def make_srx_url(path):
    if not path:
        return None
    path = str(path)
    if not os.path.exists(path):
        return None
    rel = os.path.relpath(path, SRX_OUTPUT_ROOT).replace("\\", "/")
    return f"http://127.0.0.1:5000/srx_output/{rel}"


def update_damask_job(task_id, **fields):
    if not fields:
        return
    fields["updated_at"] = "__NOW__"

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    set_parts = []
    values = []
    for k, v in fields.items():
        if k == "updated_at" and v == "__NOW__":
            set_parts.append("updated_at=datetime('now')")
        elif k == "finished_at" and v == "__NOW__":
            set_parts.append("finished_at=datetime('now')")
        else:
            set_parts.append(f"{k}=?")
            if isinstance(v, (dict, list)):
                values.append(safe_json_dumps(v))
            else:
                values.append(v)
    values.append(task_id)

    c.execute(f"UPDATE damask_jobs SET {', '.join(set_parts)} WHERE task_id=?", values)

    # 同步更新 rve_history，让用户关闭网页后在 History 里也能看到运行进度
    mirror_keys = {
        "status", "stage", "stage_label", "progress", "current_increment", "total_increment",
        "log_tail", "error", "visualizations_json"
    }
    mirror_fields = {k: v for k, v in fields.items() if k in mirror_keys}
    if mirror_fields:
        set_parts = []
        values = []
        for k, v in mirror_fields.items():
            set_parts.append(f"{k}=?")
            values.append(safe_json_dumps(v) if isinstance(v, (dict, list)) else v)
        set_parts.append("updated_at=datetime('now')")
        if fields.get("finished_at") == "__NOW__":
            set_parts.append("finished_at=datetime('now')")
        values.append(task_id)
        c.execute(f"UPDATE rve_history SET {', '.join(set_parts)} WHERE task_id=?", values)

    conn.commit()
    conn.close()


def get_damask_job_payload(task_id, username=None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    if username:
        c.execute("""SELECT task_id, username, source_task_id, status, stage, stage_label,
                            progress, current_increment, total_increment, f_out, f_restart,
                            case_dir, job_dir, pipeline_output_dir, hdf5_path, log_path,
                            params_json, result_json, visualizations_json, error,
                            created_at, updated_at, finished_at
                     FROM damask_jobs WHERE task_id=? AND username=?""", (task_id, username))
    else:
        c.execute("""SELECT task_id, username, source_task_id, status, stage, stage_label,
                            progress, current_increment, total_increment, f_out, f_restart,
                            case_dir, job_dir, pipeline_output_dir, hdf5_path, log_path,
                            params_json, result_json, visualizations_json, error,
                            created_at, updated_at, finished_at
                     FROM damask_jobs WHERE task_id=?""", (task_id,))

    row = c.fetchone()
    conn.close()

    if not row:
        return None

    params = safe_json_loads(row[16], {}) or {}
    result_json = safe_json_loads(row[17], {}) or {}
    visualizations = safe_json_loads(row[18], {}) or result_json.get("visualizations") or {}

    status = row[3] or result_json.get("status") or "running"
    stage = row[4] or result_json.get("stage") or "running"
    stage_label = row[5] or result_json.get("stage_label") or "Running DAMASK full simulation"

    progress = row[6]
    if progress is None:
        progress = result_json.get("progress", 0)

    current_increment = row[7] or 0
    total_increment = row[8] or result_json.get("total_increment") or 0
    hdf5_path = row[14] or result_json.get("hdf5_path")
    log_path = row[15] or result_json.get("log_path")

    # 关键：每次请求都直接从共享 /data 读取最新日志，而不是依赖数据库里的旧 log_tail
    live_log_tail = ""
    try:
        if log_path and Path(log_path).exists():
            live_log_tail = tail_text(log_path, max_lines=260, max_chars=100000)
    except Exception as e:
        print("[WARN] get_damask_job_payload read log failed:", e, flush=True)

    if not live_log_tail:
        live_log_tail = result_json.get("log_tail") or ""

    # 运行中时，尽量从 HDF5 或日志推断实时 increment / progress
    if status not in ("done", "error", "cancelled", "cleaned"):
        try:
            if row[13] and Path(row[13]).exists():
                inc2, h5_2 = read_damask_progress_from_files(Path(row[13]))
                if inc2 is not None and int(inc2) > int(current_increment or 0):
                    current_increment = int(inc2)
                if h5_2:
                    hdf5_path = str(h5_2)
        except Exception as e:
            print("[WARN] read DAMASK hdf5 progress failed:", e, flush=True)

        # 如果 HDF5 还没刷新，就从日志里的 "Increment 22/40" 推断
        try:
            if live_log_tail:
                matches = re.findall(r"Increment\s+(\d+)\s*/\s*(\d+)", live_log_tail)
                if matches:
                    last_inc, last_total = matches[-1]
                    current_increment = max(int(current_increment or 0), int(last_inc))
                    if not total_increment:
                        total_increment = int(last_total)
        except Exception as e:
            print("[WARN] parse DAMASK log increment failed:", e, flush=True)

        if total_increment and int(total_increment) > 0:
            frac = min(max(float(current_increment or 0) / float(total_increment), 0.0), 1.0)

            # 保持和你旧版 run_damask_process_with_monitor 类似：DAMASK 阶段用 20%~100%
            if current_increment and int(current_increment) > 0:
                stage = "running_damask"
                stage_label = "Running DAMASK full simulation"
                progress = round(frac * 95, 2)
            else:
                progress = max(float(progress or 0), 10.0)

        # 通过日志内容判断当前阶段，避免页面一直显示 Submitting
        if live_log_tail:
            if "Running DAMASK_grid" in live_log_tail or "Increment" in live_log_tail:
                stage = "running_damask"
                stage_label = "Running DAMASK full simulation"
                progress = max(float(progress or 0), 1.0)
            elif "Generating polycrystal.vti" in live_log_tail:
                stage = "preparing_damask_inputs"
                stage_label = "Generating polycrystal.vti, material.yaml, load.yaml and numerics.yaml"
                progress = max(float(progress or 0), 35.0)
            elif "Building geometry feature maps" in live_log_tail:
                stage = "pipeline_from_labels"
                stage_label = "Building geometry feature maps from labels"
                progress = max(float(progress or 0), 15.0)

    # 先保留 result_json 里的结果字段，比如 vis / pred / visualizations
    payload = {}
    payload.update(result_json)

    # 再用数据库和实时日志字段覆盖，避免 result_json 里的旧空字段覆盖实时信息
    payload.update({
        "task_id": row[0],
        "username": row[1],
        "source_task_id": row[2],
        "solver_mode": "damask",
        "source_type": "history",

        "status": status,
        "stage": stage,
        "stage_label": stage_label,
        "progress": progress,

        "current_increment": current_increment or 0,
        "total_increment": total_increment or 0,
        "f_out": row[9],
        "f_restart": row[10],

        "case_dir": row[11] or result_json.get("case_dir"),
        "job_dir": row[12] or result_json.get("job_dir"),
        "pipeline_output_dir": row[13] or result_json.get("pipeline_output_dir"),
        "hdf5_path": hdf5_path,
        "log_path": log_path,

        "params": params,
        "visualizations": visualizations,

        # 最关键：实时日志永远用最新读到的 live_log_tail
        "log_tail": live_log_tail,

        "error": row[19] or result_json.get("error"),
        "created_at": row[20],
        "updated_at": row[21],
        "finished_at": row[22],

        "done": status in ("done", "error", "cancelled", "cleaned"),
        "returncode": 0 if status == "done" else (1 if status == "error" else None),
    })

    return payload


def create_damask_job_record(task_id, username, source_task_id, cfg, case_dir, job_dir, pipeline_output_dir, log_path):
    total_increment = damask_total_increment(cfg)
    f_out = damask_f_out(cfg)
    f_restart = damask_f_restart(cfg)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""INSERT OR REPLACE INTO damask_jobs
                 (task_id, username, source_task_id, solver_mode, status, stage, stage_label,
                  progress, current_increment, total_increment, f_out, f_restart,
                  case_dir, job_dir, pipeline_output_dir, log_path, params_json,
                  created_at, updated_at)
                 VALUES (?, ?, ?, 'damask', 'queued', 'queued', 'Queued DAMASK job',
                         0, 0, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))""",
              (task_id, username, source_task_id, total_increment, f_out, f_restart,
               str(case_dir), str(job_dir), str(pipeline_output_dir), str(log_path), safe_json_dumps(cfg)))
    conn.commit()
    conn.close()

    save_rve_history(
        task_payload={"task_id": task_id, "shape": []},
        username=username,
        source_type="history",
        source_task_id=source_task_id,
        input_mode="history",
        solver_mode="damask",
        status="queued",
        stage="queued",
        stage_label="Queued DAMASK job",
        progress=0,
        current_increment=0,
        total_increment=total_increment,
        job_dir=job_dir,
        params=cfg,
        log_tail="",
        loading_condition="DAMASK",
        strain_rate="config",
    )


def run_logged_command(cmd, task_id, stage, stage_label, progress, log_path, cwd=None):
    update_damask_job(
        task_id,
        status="running",
        stage=stage,
        stage_label=stage_label,
        progress=progress,
        log_tail=tail_text(log_path),
    )
    with open(log_path, "ab") as logf:
        header = f"\n\n========== {datetime.now().isoformat()} | {stage_label} ==========\nCMD: {' '.join(map(str, cmd))}\n"
        logf.write(header.encode("utf-8", errors="replace"))
        logf.flush()
        proc = subprocess.run(
            [str(x) for x in cmd],
            cwd=str(cwd) if cwd else None,
            stdout=logf,
            stderr=subprocess.STDOUT,
            text=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"{stage_label} failed, returncode={proc.returncode}. See log: {log_path}")


def write_job_log(log_path, text):
    try:
        p = Path(log_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "ab") as f:
            f.write((str(text) + "\n").encode("utf-8", errors="replace"))
    except Exception:
        pass


def damask_cancel_flag_path(task_id, job_dir=None):
    if job_dir:
        return Path(job_dir) / "cancel.requested"
    return DAMASK_WEB_JOBS_ROOT / str(task_id) / "cancel.requested"


def is_damask_cancel_requested(task_id, job_dir=None):
    return damask_cancel_flag_path(task_id, job_dir).exists()


def terminate_process_tree(proc):
    """尽量终止 DAMASK 子进程树。Windows 下用 taskkill /T /F。"""
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
    except Exception:
        pass

    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_damask_process_with_monitor(cmd, task_id, pipeline_output_dir, total_increment, log_path, timeout=0):
    job_dir = Path(pipeline_output_dir).parent.parent
    cancel_flag = damask_cancel_flag_path(task_id, job_dir)
    if cancel_flag.exists():
        cancel_flag.unlink()

    update_damask_job(
        task_id,
        status="running",
        stage="running_damask",
        stage_label="Running DAMASK full simulation",
        progress=0,
        current_increment=0,
        total_increment=total_increment,
        log_tail=tail_text(log_path),
    )

    with open(log_path, "ab") as logf:
        header = f"\n\n========== {datetime.now().isoformat()} | Running DAMASK ==========\nCMD: {' '.join(map(str, cmd))}\n"
        logf.write(header.encode("utf-8", errors="replace"))
        logf.flush()

        popen_kwargs = {
            "stdout": logf,
            "stderr": subprocess.STDOUT,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen([str(x) for x in cmd], **popen_kwargs)
        DAMASK_PROCESSES[task_id] = proc

        start_time = time.time()
        try:
            while True:
                ret = proc.poll()
                current_increment, h5_path = read_damask_progress_from_files(pipeline_output_dir)

                if total_increment > 0:
                    frac = min(max(current_increment / total_increment, 0.0), 1.0)
                    progress = frac * 95
                else:
                    progress = 20

                update_damask_job(
                    task_id,
                    status="running",
                    stage="running_damask",
                    stage_label="Running DAMASK full simulation",
                    progress=round(progress, 2),
                    current_increment=current_increment,
                    total_increment=total_increment,
                    hdf5_path=h5_path,
                    log_tail=tail_text(log_path),
                )
                tasks[task_id] = get_damask_job_payload(task_id) or tasks.get(task_id, {})

                if is_damask_cancel_requested(task_id, job_dir):
                    write_job_log(log_path, f"[CANCEL] User requested cancellation at {datetime.now().isoformat()}")
                    terminate_process_tree(proc)
                    try:
                        proc.wait(timeout=10)
                    except Exception:
                        pass
                    raise RuntimeError("DAMASK job cancelled by user")

                if ret is not None:
                    break
                if timeout and int(timeout) > 0 and (time.time() - start_time) > int(timeout):
                    terminate_process_tree(proc)
                    try:
                        proc.wait(timeout=10)
                    except Exception:
                        pass
                    raise TimeoutError(f"DAMASK run timeout after {timeout}s")
                time.sleep(DAMASK_JOB_POLL_INTERVAL)
        finally:
            DAMASK_PROCESSES.pop(task_id, None)

    if proc.returncode != 0:
        if is_damask_cancel_requested(task_id, job_dir):
            raise RuntimeError("DAMASK job cancelled by user")
        raise RuntimeError(f"DAMASK failed, returncode={proc.returncode}. See log: {log_path}")

    current_increment, h5_path = read_damask_progress_from_files(pipeline_output_dir)
    if not h5_path or current_increment <= 0:
        raise RuntimeError(
            "DAMASK finished without a valid result HDF5/increment. "
            "This usually means the solver failed before increment_1. "
            f"See log: {log_path}"
        )



# ---------------- DAMASK full output bridge: copy labels/pixel_size to final srx_output ----------------
def _write_bridge_log(log_path, msg):
    """Small safe logger used by DAMASK full output sync."""
    try:
        if log_path:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(str(msg).rstrip() + "\n")
    except Exception:
        pass


def sync_damask_input_to_srx_output(case_dir, output_dir, log_path=None):
    """
    Copy the labels/pixel_size used by DAMASK full simulation into the final
    second-stage result directory, so CA full and CA surrogate can use the same
    source discovery logic as SRXNet/RVE surrogate outputs.

    Preferred source:
      case_dir/pipeline_output/labels.npy
      case_dir/pipeline_output/pixel_size.json

    Fallback source:
      case_dir/damask_input/labels.npy
      case_dir/damask_input/pixel_size.json

    Output:
      output_dir/labels.npy
      output_dir/pixel_size.json
      output_dir/damask_input/labels.npy
      output_dir/damask_input/pixel_size.json
      output_dir/damask_input_sync.json
    """
    case_dir = Path(case_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_input_dir = output_dir / "damask_input"
    out_input_dir.mkdir(parents=True, exist_ok=True)

    source_candidates = {
        "labels.npy": [
            case_dir / "pipeline_output" / "labels.npy",
            case_dir / "damask_input" / "labels.npy",
        ],
        "pixel_size.json": [
            case_dir / "pipeline_output" / "pixel_size.json",
            case_dir / "damask_input" / "pixel_size.json",
        ],
    }

    copied = {}
    missing = []

    for name, candidates in source_candidates.items():
        src = next((p for p in candidates if p.exists()), None)
        if src is None:
            missing.append(name)
            copied[name] = None
            _write_bridge_log(log_path, f"[DAMASK-FULL-SYNC][WARN] missing {name}; tried: " + "; ".join(str(p) for p in candidates))
            continue

        dst_root = output_dir / name
        dst_input = out_input_dir / name
        shutil.copy2(src, dst_root)
        shutil.copy2(src, dst_input)

        copied[name] = {
            "src": str(src),
            "dst_root": str(dst_root),
            "dst_damask_input": str(dst_input),
        }
        _write_bridge_log(log_path, f"[DAMASK-FULL-SYNC] {src} -> {dst_input}")

    meta = {
        "case_dir": str(case_dir),
        "output_dir": str(output_dir),
        "damask_input_dir": str(out_input_dir),
        "copied": copied,
        "missing": missing,
        "ok": len(missing) == 0,
        "note": (
            "DAMASK full output bridge. labels.npy and pixel_size.json are copied "
            "into final srx_output so CA full / CA surrogate can consume DAMASK full "
            "results with the same layout as RVE surrogate results."
        ),
    }

    try:
        with open(output_dir / "damask_input_sync.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
    except Exception as e:
        _write_bridge_log(log_path, f"[DAMASK-FULL-SYNC][WARN] failed to write meta: {e}")

    if missing:
        _write_bridge_log(log_path, f"[DAMASK-FULL-SYNC][WARN] missing files: {missing}")
    else:
        _write_bridge_log(log_path, "[DAMASK-FULL-SYNC] labels.npy and pixel_size.json copied to final output.")

    return meta


def attach_damask_input_visualizations(visualizations, output_dir):
    """
    Add labels/pixel_size entries into visualizations_json without changing DB schema.
    """
    visualizations = dict(visualizations or {})
    output_dir = Path(output_dir)

    labels_path = output_dir / "damask_input" / "labels.npy"
    pixel_path = output_dir / "damask_input" / "pixel_size.json"

    labels_url = make_srx_url(labels_path)
    pixel_url = make_srx_url(pixel_path)

    if labels_url:
        visualizations["labels"] = {
            "label": "DAMASK full labels.npy",
            "url": None,
            "png_url": None,
            "npy_url": labels_url,
            "npyUrl": labels_url,
            "unit": "grain label",
            "stats": None,
        }

    if pixel_url:
        visualizations["pixel_size"] = {
            "label": "DAMASK full pixel_size.json",
            "url": pixel_url,
            "png_url": None,
            "npy_url": None,
            "npyUrl": None,
            "json_url": pixel_url,
            "unit": "um_per_pixel",
            "stats": None,
        }

    return visualizations

def build_damask_visualizations(output_dir):
    out = Path(output_dir)
    items = {
        "E_store_proxy_density": ("DAMASK E_store Proxy Density", "E_store_proxy_density.npy", "E_store_proxy_raw.png", "proxy density"),
        "E_store_proxy_log10": ("log10(DAMASK E_store Proxy)", "E_store_proxy_log10.npy", "E_store_proxy_log10.png", "log10(proxy)"),
        "E_store_proxy_norm01": ("DAMASK E_store Proxy Norm01", "E_store_proxy_norm01.npy", "E_store_proxy_norm01.png", "0-1"),
        "E_store_proxy_raw": ("DAMASK E_store Proxy Raw", "E_store_proxy_raw.npy", "E_store_proxy_raw.png", "raw proxy"),
        "gamma_abs_sum": ("DAMASK gamma abs sum", "gamma_abs_sum.npy", "gamma_abs_sum.png", "gamma"),
        "xi_sum": ("DAMASK xi sum", "xi_sum.npy", "xi_sum.png", "xi"),
    }
    vis = {}
    for key, (label, npy_name, png_name, unit) in items.items():
        npy_path = out / npy_name
        png_path = out / png_name
        npy_url = make_srx_url(npy_path)
        png_url = make_srx_url(png_path)
        if npy_url or png_url:
            vis[key] = {
                "label": label,
                "url": png_url,
                "png_url": png_url,
                "npy_url": npy_url,
                "npyUrl": npy_url,
                "unit": unit,
                "stats": None,
            }
    return vis


def calc_npy_stats(path):
    try:
        import numpy as np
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


def do_inference_damask(task_id, username, source_task_id, cfg):
    job_dir = DAMASK_WEB_JOBS_ROOT / task_id
    case_dir = job_dir / "case_0001"
    damask_input_dir = case_dir / "damask_input"
    pipeline_output_dir = case_dir / "pipeline_output"
    log_path = job_dir / "damask_job.log"
    output_dir = Path(SRX_OUTPUT_ROOT) / f"{task_id}_damask"

    try:
        job_dir.mkdir(parents=True, exist_ok=True)
        damask_input_dir.mkdir(parents=True, exist_ok=True)
        pipeline_output_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        create_damask_job_record(
            task_id,
            username,
            source_task_id,
            cfg,
            case_dir,
            job_dir,
            pipeline_output_dir,
            log_path,
        )

        tasks[task_id] = get_damask_job_payload(task_id) or {
            "task_id": task_id,
            "done": False,
            "solver_mode": "damask",
            "status": "running",
            "stage": "preparing_case",
            "stage_label": "Preparing DAMASK case",
            "progress": 1,
        }

        update_damask_job(
            task_id,
            status="running",
            stage="preparing_case",
            stage_label="Copying labels and pixel size",
            progress=5,
        )

        recon_files = find_reconstruction_files(source_task_id, username)
        shutil.copy2(recon_files["labels_path"], damask_input_dir / "labels.npy")
        shutil.copy2(recon_files["pixel_size_json"], damask_input_dir / "pixel_size.json")

        prepare_damask_labels_for_web(
            damask_input_dir / "labels.npy",
            damask_input_dir / "pixel_size.json",
            log_path=log_path,
            min_cells=int(os.environ.get("DAMASK_MIN_GRID_CELLS", "128")),
        )

        with open(job_dir / "damask_config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)

        update_damask_job(
            task_id,
            status="running",
            stage="submitting_to_damask_service",
            stage_label="Submitting job to DAMASK service",
            progress=10,
            log_tail=tail_text(log_path),
        )

        payload = {
            "task_id": str(task_id),
            "username": str(username),
            "source_task_id": str(source_task_id),
            "labels_path": str((damask_input_dir / "labels.npy").resolve()),
            "pixel_size_json": str((damask_input_dir / "pixel_size.json").resolve()),
            "job_dir": str(job_dir.resolve()),
            "case_dir": str(case_dir.resolve()),
            "damask_input_dir": str(damask_input_dir.resolve()),
            "pipeline_output_dir": str(pipeline_output_dir.resolve()),
            "output_dir": str(output_dir.resolve()),
            "log_path": str(log_path.resolve()),
            "config": cfg,
            "cfg": cfg,
        }

        service_url = DAMASK_SERVICE_URL.rstrip("/") + "/run"

        result_payload = post_service_json(
            service_url,
            payload,
            timeout=None,
        )

        total_increment = int(
            result_payload.get("total_increment")
            or damask_total_increment(cfg)
        )

        current_increment = int(
            result_payload.get("current_increment")
            or total_increment
        )

        output_dir = Path(result_payload.get("output_dir") or output_dir)
        case_dir = Path(result_payload.get("case_dir") or case_dir)
        input_sync = sync_damask_input_to_srx_output(case_dir, output_dir, log_path=log_path)

        visualizations = result_payload.get("visualizations") or {}
        visualizations = attach_damask_input_visualizations(visualizations, output_dir)
        stats = {
            "mean": result_payload.get("pred_mean"),
            "std": result_payload.get("pred_std"),
            "min": result_payload.get("pred_min"),
            "max": result_payload.get("pred_max"),
            "shape": result_payload.get("shape") or [],
        }

        result_payload.update({
            "task_id": task_id,
            "done": True,
            "input_sync": input_sync,
            "damask_input_dir": str((output_dir / "damask_input").resolve()),
            "labels_npy_path": str((output_dir / "damask_input" / "labels.npy").resolve()),
            "pixel_size_json_path": str((output_dir / "damask_input" / "pixel_size.json").resolve()),
            "labels_npy": make_srx_url(output_dir / "damask_input" / "labels.npy"),
            "pixel_size_json": make_srx_url(output_dir / "damask_input" / "pixel_size.json"),
            "returncode": 0,
            "solver_mode": "damask",
            "source_type": "history",
            "source_task_id": source_task_id,
            "status": "done",
            "stage": "done",
            "stage_label": "DAMASK simulation finished",
            "progress": 100,
            "current_increment": current_increment,
            "total_increment": total_increment,
            "visualizations": visualizations,
            "vis": result_payload.get("vis") or visualizations.get("E_store_proxy_density", {}).get("url"),
            "estore_energy_vis": result_payload.get("estore_energy_vis") or visualizations.get("E_store_proxy_density", {}).get("url"),
            "log10_vis": result_payload.get("log10_vis") or visualizations.get("E_store_proxy_log10", {}).get("url"),
            "rank_vis": result_payload.get("rank_vis") or visualizations.get("E_store_proxy_norm01", {}).get("url"),
            "hotspot_vis": result_payload.get("hotspot_vis") or visualizations.get("E_store_proxy_raw", {}).get("url"),
            "estore_energy": result_payload.get("estore_energy") or visualizations.get("E_store_proxy_density", {}).get("npy_url"),
            "pred": result_payload.get("pred") or visualizations.get("E_store_proxy_log10", {}).get("npy_url"),
            "pred_low": result_payload.get("pred_low") or visualizations.get("E_store_proxy_norm01", {}).get("npy_url"),
            "pred_res": result_payload.get("pred_res") or visualizations.get("E_store_proxy_raw", {}).get("npy_url"),
            "pred_mean": stats.get("mean"),
            "pred_std": stats.get("std"),
            "pred_min": stats.get("min"),
            "pred_max": stats.get("max"),
            "shape": stats.get("shape") or [],
            "log_tail": result_payload.get("log_tail") or tail_text(log_path),
        })

        tasks[task_id] = result_payload

        update_damask_job(
            task_id,
            status="done",
            stage="done",
            stage_label="DAMASK simulation finished",
            progress=100,
            current_increment=current_increment,
            total_increment=total_increment,
            result_json=safe_json_dumps(result_payload),
            visualizations_json=safe_json_dumps(visualizations),
            log_tail=result_payload.get("log_tail") or tail_text(log_path),
            finished_at="__NOW__",
        )

        save_rve_history(
            task_payload=result_payload,
            username=username,
            source_type="history",
            source_task_id=source_task_id,
            input_mode="history",
            loading_condition="DAMASK",
            strain_rate="config",
            sample_dir=result_payload.get("case_dir") or case_dir,
            output_dir=result_payload.get("output_dir") or output_dir,
            input_zip_path=None,
            solver_mode="damask",
            status="done",
            stage="done",
            stage_label="DAMASK simulation finished",
            progress=100,
            current_increment=current_increment,
            total_increment=total_increment,
            job_dir=result_payload.get("job_dir") or job_dir,
            params=cfg,
            log_tail=result_payload.get("log_tail") or tail_text(log_path),
        )

    except Exception as e:
        err = traceback.format_exc()
        is_cancelled = is_damask_cancel_requested(task_id, job_dir) or "cancelled by user" in str(e).lower()
        final_status = "cancelled" if is_cancelled else "error"
        final_stage = "cancelled" if is_cancelled else "error"
        final_label = "DAMASK job cancelled by user" if is_cancelled else "DAMASK simulation failed"
        user_error = "DAMASK job cancelled by user" if is_cancelled else err

        print("[DAMASK-WORKER-ERROR]", err, flush=True)

        try:
            write_job_log(log_path, "[WORKER EXCEPTION]\n" + err)
            (job_dir / "worker_error.log").write_text(err, encoding="utf-8")
        except Exception:
            pass

        tasks[task_id] = {
            "task_id": task_id,
            "done": True,
            "returncode": 1,
            "solver_mode": "damask",
            "status": final_status,
            "stage": final_stage,
            "stage_label": final_label,
            "error": user_error,
            "log_tail": tail_text(log_path),
        }

        try:
            update_damask_job(
                task_id,
                status=final_status,
                stage=final_stage,
                stage_label=final_label,
                error=user_error,
                log_tail=tail_text(log_path),
                finished_at="__NOW__",
            )

            save_rve_history(
                task_payload={"task_id": task_id, "shape": []},
                username=username,
                source_type="history",
                source_task_id=source_task_id,
                input_mode="history",
                solver_mode="damask",
                status=final_status,
                stage=final_stage,
                stage_label=final_label,
                progress=0,
                current_increment=0,
                total_increment=damask_total_increment(cfg),
                job_dir=job_dir,
                params=cfg,
                log_tail=tail_text(log_path),
                error=user_error,
            )
        except Exception:
            print("[DAMASK-WORKER-ERROR-SAVE-FAILED]", traceback.format_exc(), flush=True)



def clear_damask_visual_fields(task_id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""UPDATE rve_history
                 SET estore_energy_vis=NULL, log10_vis=NULL, rank_vis=NULL, hotspot_vis=NULL,
                     estore_energy_npy=NULL, pred_log10_npy=NULL, rank_npy=NULL, hotspot_npy=NULL,
                     visualizations_json='{}', sample_dir=NULL, output_dir=NULL, log_tail=NULL,
                     updated_at=datetime('now')
                 WHERE task_id=?""", (task_id,))
    conn.commit()
    conn.close()

def cancel_damask_service_task(task_id, job_dir):
    """
    微服务模式下，请求 grain_damask 容器杀掉真正的 DAMASK_grid。
    """
    if SERVICE_MODE != "service":
        return None

    url = DAMASK_SERVICE_URL.rstrip("/") + f"/cancel/{task_id}"

    resp = requests.post(
        url,
        json={
            "task_id": str(task_id),
            "job_dir": str(job_dir),
        },
        timeout=20,
    )

    try:
        data = resp.json()
    except Exception:
        data = {"raw_text": resp.text}

    if not resp.ok:
        raise RuntimeError(
            f"DAMASK service cancel failed: {url}\n"
            f"status={resp.status_code}\n"
            f"response={data}"
        )

    return data

def request_cancel_damask_job(task_id, username=None):
    payload = get_damask_job_payload(task_id, username=username)
    if not payload:
        raise FileNotFoundError("DAMASK 任务不存在或无权限")

    job_dir = Path(payload.get("job_dir") or (DAMASK_WEB_JOBS_ROOT / task_id))
    job_dir.mkdir(parents=True, exist_ok=True)
    damask_cancel_flag_path(task_id, job_dir).write_text(
        f"cancel requested at {datetime.now().isoformat()}\n",
        encoding="utf-8",
    )
    write_job_log(job_dir / "damask_job.log", "[CANCEL] cancel requested by user")

    # Docker 微服务模式：真正的 DAMASK_grid 在 grain_damask 容器中，
    # 所以必须请求 damask service 自己杀掉容器内部进程。
    try:
        service_cancel_result = cancel_damask_service_task(task_id, job_dir)
        write_job_log(
            job_dir / "damask_job.log",
            "[CANCEL] damask service cancel result: " + safe_json_dumps(service_cancel_result),
        )
    except Exception as e:
        write_job_log(
            job_dir / "damask_job.log",
            "[CANCEL] damask service cancel failed: " + str(e),
        )

    proc = DAMASK_PROCESSES.get(task_id)

    if proc is not None:
        terminate_process_tree(proc)
        try:
            proc.wait(timeout=10)
        except Exception:
            pass

    update_damask_job(
        task_id,
        status="cancelled",
        stage="cancelled",
        stage_label="DAMASK job cancelled by user",
        error="DAMASK job cancelled by user",
        log_tail=tail_text(payload.get("log_path")),
        finished_at="__NOW__",
    )
    tasks[task_id] = get_damask_job_payload(task_id, username=username) or {}
    return tasks[task_id]


@app.route("/damask_job/<task_id>/cancel", methods=["POST"])
def cancel_damask_job(task_id):
    data = request.get_json(silent=True) or request.form or {}
    username = data.get("username") or request.args.get("username")
    if not username:
        return jsonify({"error": "缺少用户名"}), 400
    try:
        payload = request_cancel_damask_job(task_id, username=username)
        return jsonify({"returncode": 0, "message": "DAMASK 任务已请求终止", "job": payload}), 200
    except Exception as e:
        return jsonify({"error": "终止 DAMASK 任务失败：" + str(e)}), 500


@app.route("/damask_job/<task_id>/cleanup", methods=["POST"])
def cleanup_damask_job(task_id):
    data = request.get_json(silent=True) or request.form or {}
    username = data.get("username") or request.args.get("username")
    force = bool(data.get("force", False))
    delete_history = bool(data.get("delete_history", False))
    if not username:
        return jsonify({"error": "缺少用户名"}), 400

    payload = get_damask_job_payload(task_id, username=username)
    if not payload:
        return jsonify({"error": "DAMASK 任务不存在或无权限"}), 404

    status = payload.get("status")
    if status not in ("done", "error", "cancelled", "cleaned"):
        if not force:
            return jsonify({"error": "任务仍在运行。请先终止任务，或传 force=true 后再清理。"}), 409
        try:
            request_cancel_damask_job(task_id, username=username)
            time.sleep(2)
        except Exception:
            pass

    removed = []
    errors = []
    paths = []
    if payload.get("job_dir"):
        paths.append(Path(payload["job_dir"]))
    paths.append(Path(SRX_OUTPUT_ROOT) / f"{task_id}_damask")

    for p in paths:
        try:
            if p.exists():
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()
                removed.append(str(p))
        except Exception as e:
            errors.append(f"{p}: {e}")

    try:
        update_damask_job(
            task_id,
            status="cleaned",
            stage="cleaned",
            stage_label="DAMASK files cleaned",
            visualizations_json="{}",
            result_json="{}",
            log_tail="",
            error="; ".join(errors) if errors else None,
            finished_at="__NOW__",
        )
        clear_damask_visual_fields(task_id)
    except Exception as e:
        errors.append("DB update: " + str(e))

    if delete_history:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("DELETE FROM damask_jobs WHERE task_id=? AND username=?", (task_id, username))
        c.execute("DELETE FROM rve_history WHERE task_id=? AND username=?", (task_id, username))
        conn.commit()
        conn.close()
        tasks.pop(task_id, None)
        return jsonify({"returncode": 0, "message": "文件和历史记录已删除", "removed": removed, "errors": errors}), 200

    tasks[task_id] = get_damask_job_payload(task_id, username=username) or {}
    return jsonify({"returncode": 0, "message": "DAMASK 文件已清理，历史记录已保留", "removed": removed, "errors": errors, "job": tasks[task_id]}), 200

@app.route("/damask/material_presets", methods=["GET"])
def damask_material_presets():
    cfg = damask_default_config()
    return jsonify({
        "returncode": 0,
        "materials": [
            {
                "id": "Mo-14Re",
                "name": "Mo-14Re",
                "lattice": cfg["material"]["lattice"],
                "elastic": cfg["material"]["elastic"],
                "plastic_model": cfg["material"]["plastic_model"],
                "plastic": cfg["material"]["plastic"],
            }
        ],
        "default_config": cfg,
    })


@app.route("/inference_damask_from_history", methods=["POST"])
def run_inference_damask_from_history():
    data = request.get_json(silent=True) or request.form
    source_task_id = data.get("source_task_id")
    username = data.get("username")
    cfg_text = data.get("damask_config") or data.get("config")

    if not source_task_id:
        return jsonify({"error": "缺少 source_task_id"}), 400
    if not username:
        return jsonify({"error": "缺少用户名"}), 400

    try:
        user_cfg = json.loads(cfg_text) if isinstance(cfg_text, str) and cfg_text.strip() else (cfg_text if isinstance(cfg_text, dict) else {})
        cfg = normalize_damask_config(user_cfg)
        task_id = str(uuid.uuid4())
        tasks[task_id] = {
            "task_id": task_id,
            "done": False,
            "solver_mode": "damask",
            "status": "queued",
            "stage": "queued",
            "stage_label": "Queued DAMASK job",
            "progress": 0,
            "current_increment": 0,
            "total_increment": damask_total_increment(cfg),
        }
        threading.Thread(
            target=do_inference_damask,
            args=(task_id, username, source_task_id, cfg),
            daemon=True,
        ).start()
        return jsonify({
            "returncode": 0,
            "task_id": task_id,
            "solver_mode": "damask",
            "status": "queued",
            "total_increment": damask_total_increment(cfg),
        }), 200
    except Exception as e:
        return jsonify({"error": "启动 DAMASK 真实模拟失败：" + str(e)}), 500


@app.route("/damask_job/<task_id>", methods=["GET"])
def damask_job_detail(task_id):
    """
    DAMASK job 详情接口。

    Docker 微服务模式下：
    - DAMASK 真正运行在 grain_damask 容器；
    - damask_job.log 写在共享目录 /data/damask/web_jobs/<task_id>/damask_job.log；
    - system 每次被前端轮询时，必须直接读取最新 log 文件；
    - 不依赖 result_json，避免旧 result_json 覆盖实时日志。
    """
    username = request.args.get("username")

    payload = {
        "task_id": task_id,
        "username": username,
        "solver_mode": "damask",
        "source_type": "history",
        "status": "running",
        "stage": "running_damask",
        "stage_label": "Running DAMASK full simulation",
        "progress": 0,
        "current_increment": 0,
        "total_increment": 40,
        "done": False,
        "returncode": None,
    }

    # 1. 先从数据库读取基础信息
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()

        if username:
            c.execute(
                """SELECT task_id, username, source_task_id, status, stage, stage_label,
                          progress, current_increment, total_increment, f_out, f_restart,
                          case_dir, job_dir, pipeline_output_dir, hdf5_path, log_path,
                          params_json, visualizations_json, error,
                          created_at, updated_at, finished_at
                   FROM damask_jobs
                   WHERE task_id=? AND username=?""",
                (task_id, username),
            )
        else:
            c.execute(
                """SELECT task_id, username, source_task_id, status, stage, stage_label,
                          progress, current_increment, total_increment, f_out, f_restart,
                          case_dir, job_dir, pipeline_output_dir, hdf5_path, log_path,
                          params_json, visualizations_json, error,
                          created_at, updated_at, finished_at
                   FROM damask_jobs
                   WHERE task_id=?""",
                (task_id,),
            )

        row = c.fetchone()
        conn.close()

        if row:
            params = safe_json_loads(row[16], {}) or {}
            visualizations = safe_json_loads(row[17], {}) or {}

            payload.update({
                "task_id": row[0],
                "username": row[1],
                "source_task_id": row[2],
                "status": row[3] or "running",
                "stage": row[4] or "running_damask",
                "stage_label": row[5] or "Running DAMASK full simulation",
                "progress": row[6] if row[6] is not None else 0,
                "current_increment": row[7] or 0,
                "total_increment": row[8] or 40,
                "f_out": row[9],
                "f_restart": row[10],
                "case_dir": row[11],
                "job_dir": row[12],
                "pipeline_output_dir": row[13],
                "hdf5_path": row[14],
                "log_path": row[15],
                "params": params,
                "visualizations": visualizations,
                "error": row[18],
                "created_at": row[19],
                "updated_at": row[20],
                "finished_at": row[21],
            })

    except Exception as e:
        print("[WARN] read damask job DB failed:", e, flush=True)

    # 2. 兜底构造 log_path
    log_path = payload.get("log_path")
    if not log_path:
        log_path = str(Path(DAMASK_WEB_JOBS_ROOT) / task_id / "damask_job.log")
        payload["log_path"] = log_path

    # 3. 每次请求都直接读取最新日志
    log_tail = ""
    try:
        p = Path(log_path)
        if p.exists():
            log_tail = tail_text(p, max_lines=260, max_chars=100000)
            payload["log_tail"] = log_tail
        else:
            payload["log_tail"] = ""
    except Exception as e:
        print("[WARN] read live damask log failed:", e, flush=True)
        payload["log_tail"] = ""

    # 4. 从日志里实时解析 Increment N/M
    try:
        if log_tail:
            matches = re.findall(r"Increment\s+(\d+)\s*/\s*(\d+)", log_tail)
            if matches:
                inc, total = matches[-1]
                inc = int(inc)
                total = int(total)

                payload["current_increment"] = inc
                payload["total_increment"] = total

                frac = min(max(inc / max(total, 1), 0.0), 1.0)
                payload["progress"] = round(20 + frac * 75, 2)
                payload["stage"] = "running_damask"
                payload["stage_label"] = "Running DAMASK full simulation"
    except Exception as e:
        print("[WARN] parse damask increment failed:", e, flush=True)

    # 5. 如果日志还没出现 Increment，就根据日志关键字修正阶段
    try:
        if log_tail and not re.search(r"Increment\s+\d+\s*/\s*\d+", log_tail):
            if "Running DAMASK_grid" in log_tail:
                payload["stage"] = "running_damask"
                payload["stage_label"] = "Running DAMASK full simulation"
                payload["progress"] = max(float(payload.get("progress") or 0), 55.0)
            elif "Generating polycrystal.vti" in log_tail:
                payload["stage"] = "preparing_damask_inputs"
                payload["stage_label"] = "Generating polycrystal.vti, material.yaml, load.yaml and numerics.yaml"
                payload["progress"] = max(float(payload.get("progress") or 0), 35.0)
            elif "Building geometry feature maps" in log_tail:
                payload["stage"] = "pipeline_from_labels"
                payload["stage_label"] = "Building geometry feature maps from labels"
                payload["progress"] = max(float(payload.get("progress") or 0), 15.0)
            elif "[DAMASK PREPROCESS]" in log_tail:
                payload["stage"] = "preparing_case"
                payload["stage_label"] = "Preparing DAMASK case"
                payload["progress"] = max(float(payload.get("progress") or 0), 5.0)
    except Exception as e:
        print("[WARN] infer damask stage from log failed:", e, flush=True)

    # 6. 状态收尾
    status = payload.get("status") or "running"
    payload["done"] = status in ("done", "error", "cancelled", "cleaned")
    payload["returncode"] = 0 if status == "done" else (1 if status == "error" else None)

    return jsonify(payload)

@app.route("/damask_job_status/<task_id>", methods=["GET"])
def damask_job_status(task_id):
    """
    DAMASK 轻量实时状态接口。
    只返回上半区需要的信息，不返回大段 log_tail。
    用于 HistoryDetail 页面轮询。
    """
    username = request.args.get("username")

    payload = {
        "task_id": task_id,
        "solver_mode": "damask",
        "source_type": "history",
        "status": "running",
        "stage": "running_damask",
        "stage_label": "Running DAMASK full simulation",
        "progress": 0,
        "current_increment": 0,
        "total_increment": 40,
        "done": False,
        "returncode": None,
    }

    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()

        if username:
            c.execute(
                """SELECT status, stage, stage_label, progress,
                          current_increment, total_increment,
                          pipeline_output_dir, log_path, error,
                          result_json
                   FROM damask_jobs
                   WHERE task_id=? AND username=?""",
                (task_id, username),
            )
        else:
            c.execute(
                """SELECT status, stage, stage_label, progress,
                          current_increment, total_increment,
                          pipeline_output_dir, log_path, error,
                          result_json
                   FROM damask_jobs
                   WHERE task_id=?""",
                (task_id,),
            )

        row = c.fetchone()
        conn.close()

        if row:
            result_json = safe_json_loads(row[9], {}) or {}

            payload.update({
                "status": row[0] or result_json.get("status") or "running",
                "stage": row[1] or result_json.get("stage") or "running_damask",
                "stage_label": row[2] or result_json.get("stage_label") or "Running DAMASK full simulation",
                "progress": row[3] if row[3] is not None else result_json.get("progress", 0),
                "current_increment": row[4] or result_json.get("current_increment") or 0,
                "total_increment": row[5] or result_json.get("total_increment") or 40,
                "pipeline_output_dir": row[6] or result_json.get("pipeline_output_dir"),
                "log_path": row[7] or result_json.get("log_path"),
                "error": row[8] or result_json.get("error"),
            })

    except Exception as e:
        print("[WARN] damask_job_status db read failed:", e, flush=True)

    # 兜底 log_path
    log_path = payload.get("log_path")
    if not log_path:
        log_path = str(Path(DAMASK_WEB_JOBS_ROOT) / task_id / "damask_job.log")
        payload["log_path"] = log_path

    # 只读取少量日志，用来解析 increment；不返回给前端
    log_tail = ""
    try:
        p = Path(log_path)
        if p.exists():
            log_tail = tail_text(p, max_lines=80, max_chars=30000)
    except Exception as e:
        print("[WARN] damask_job_status read log failed:", e, flush=True)

    # 从日志解析 Increment N/M
    try:
        if log_tail:
            matches = re.findall(r"Increment\s+(\d+)\s*/\s*(\d+)", log_tail)

            if matches:
                inc, total = matches[-1]
                inc = int(inc)
                total = int(total)

                payload["current_increment"] = inc
                payload["total_increment"] = total

                frac = min(max(inc / max(total, 1), 0.0), 1.0)
                payload["progress"] = round(20 + frac * 75, 2)
                payload["stage"] = "running_damask"
                payload["stage_label"] = "Running DAMASK full simulation"


            elif "Running DAMASK_grid" in log_tail:

                payload["stage"] = "running_damask"

                payload["stage_label"] = "Running DAMASK full simulation"

                payload["progress"] = max(float(payload.get("progress") or 0), 1.0)

            elif "Generating polycrystal.vti" in log_tail:
                payload["stage"] = "preparing_damask_inputs"
                payload["stage_label"] = "Generating polycrystal.vti, material.yaml, load.yaml and numerics.yaml"
                payload["progress"] = max(float(payload.get("progress") or 0), 35.0)

            elif "Building geometry feature maps" in log_tail:
                payload["stage"] = "pipeline_from_labels"
                payload["stage_label"] = "Building geometry feature maps from labels"
                payload["progress"] = max(float(payload.get("progress") or 0), 15.0)

            elif "[DAMASK PREPROCESS]" in log_tail:
                payload["stage"] = "preparing_case"
                payload["stage_label"] = "Preparing DAMASK case"
                payload["progress"] = max(float(payload.get("progress") or 0), 5.0)

    except Exception as e:
        print("[WARN] parse damask status failed:", e, flush=True)

    status = payload.get("status") or "running"

    if status == "done":
        payload["done"] = True
        payload["returncode"] = 0
        payload["progress"] = 100

    elif status in ("error", "cancelled", "cleaned"):
        payload["done"] = True
        payload["returncode"] = 1 if status == "error" else None

    else:
        payload["done"] = False
        payload["returncode"] = None

    # 写回数据库，让 History 列表也能逐渐更新
    try:
        if status not in ("done", "error", "cancelled", "cleaned"):
            update_damask_job(
                task_id,
                status=payload.get("status"),
                stage=payload.get("stage"),
                stage_label=payload.get("stage_label"),
                progress=payload.get("progress"),
                current_increment=payload.get("current_increment"),
                total_increment=payload.get("total_increment"),
            )
    except Exception as e:
        print("[WARN] update damask realtime status failed:", e, flush=True)

    return jsonify(payload)

@app.route("/damask_jobs", methods=["GET"])
def damask_job_list():
    username = request.args.get("username")
    if not username:
        return jsonify({"error": "缺少用户名"}), 400
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT task_id FROM damask_jobs WHERE username=? ORDER BY created_at DESC""", (username,))
    ids = [r[0] for r in c.fetchall()]
    conn.close()
    return jsonify([get_damask_job_payload(x, username=username) for x in ids])



# =========================================================
# CA / Recrystallization full simulation mode
# =========================================================

def ca_default_config():
    return {
        "thermal": {
            "peak_temperature_c": 950.0,
            "holding_time_min": 60.0,
            "heating_rate_c_min": 10.0,
            "cooling_rate_c_min": 5.0,
        },
        "runtime": {
            "fraction_interval": 0.0025,
            "stop_fraction": 0.9999,
            "result_output_frequency": 5,
            "max_output_steps": 50000,
            "total_time": 10000000000,
            "progress_interval": 30,
            "cleanup_original": True,
            "no_png": False,
        },
        "model": {
            "mode": "ca_surrogate",
            "note": "CA surrogate predicts SRX region and new-boundary overlay from RVE pred_log10 + labels.",
            "target_fractions": [0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.99],
            "temperature": 1300.0,
            "ckpt_rel": "CA/ca_surrogate/checkpoint/best_model.pth",
            "gb_threshold": 0.65,
            "skeleton": True,
            "min_component_size": 0,
            "final_dilate": 1,
            "amp": False,
        },
    }


def normalize_ca_config(user_config=None):
    cfg = ca_default_config()
    cfg = deep_merge_dict(cfg, user_config or {})
    thermal = cfg.setdefault("thermal", {})
    runtime = cfg.setdefault("runtime", {})

    for key, default in {
        "peak_temperature_c": 950.0,
        "holding_time_min": 60.0,
        "heating_rate_c_min": 10.0,
        "cooling_rate_c_min": 5.0,
    }.items():
        try:
            thermal[key] = float(thermal.get(key, default))
        except Exception:
            thermal[key] = float(default)

    for key, default in {
        "fraction_interval": 0.0025,
        "stop_fraction": 0.9999,
        "total_time": 10000000000,
        "progress_interval": 30,
    }.items():
        try:
            runtime[key] = float(runtime.get(key, default))
        except Exception:
            runtime[key] = float(default)

    for key, default in {
        "result_output_frequency": 5,
        "max_output_steps": 50000,
    }.items():
        try:
            runtime[key] = int(float(runtime.get(key, default)))
        except Exception:
            runtime[key] = int(default)

    runtime["cleanup_original"] = bool(runtime.get("cleanup_original", True))
    runtime["no_png"] = bool(runtime.get("no_png", False))

    model_cfg = cfg.setdefault("model", {})
    mode = str(model_cfg.get("mode", "ca_surrogate")).strip() or "ca_surrogate"
    model_cfg["mode"] = mode

    # CA surrogate 默认输出 7 个展示阶段；前端也可以通过 model.target_fractions 覆盖。
    fractions = model_cfg.get("target_fractions", [0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.99])
    if isinstance(fractions, str):
        fractions = [x for x in re.split(r"[,\s]+", fractions.strip()) if x]
    clean_fractions = []
    for x in fractions or []:
        try:
            fx = float(x)
            if 0.0 < fx <= 1.0:
                clean_fractions.append(fx)
        except Exception:
            pass
    model_cfg["target_fractions"] = clean_fractions or [0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.99]

    for key, default in {
        "temperature": 1300.0,
        "gb_threshold": 0.65,
    }.items():
        try:
            model_cfg[key] = float(model_cfg.get(key, default))
        except Exception:
            model_cfg[key] = float(default)

    for key, default in {
        "min_component_size": 0,
        "final_dilate": 1,
    }.items():
        try:
            model_cfg[key] = int(float(model_cfg.get(key, default)))
        except Exception:
            model_cfg[key] = int(default)

    model_cfg["skeleton"] = bool(model_cfg.get("skeleton", True))
    model_cfg["amp"] = bool(model_cfg.get("amp", False))
    model_cfg.setdefault("ckpt_rel", "CA/ca_surrogate/checkpoint/best_model.pth")
    return cfg


def ca_cancel_flag_path(task_id, job_dir=None):
    if job_dir:
        return Path(job_dir) / "cancel.requested"
    return CA_WEB_JOBS_ROOT / str(task_id) / "cancel.requested"


def is_ca_cancel_requested(task_id, job_dir=None):
    return ca_cancel_flag_path(task_id, job_dir).exists()


def ca_url_from_compact_path(path):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None

    try:
        rel = p.resolve().relative_to(CA_COMPACT_ROOT.resolve())
    except Exception:
        return None

    rel_url = str(rel).replace("\\", "/")
    try:
        base = request.host_url.rstrip("/")
        return f"{base}/ca_output/{rel_url}"
    except Exception:
        return f"/ca_output/{rel_url}"


def _resolve_ca_compact_file(compact_run_root, compact_case_dir, row, col, fallback_name=None):
    roots = []
    if compact_run_root:
        roots.append(Path(compact_run_root))
    if compact_case_dir:
        roots.append(Path(compact_case_dir))

    raw = str(row.get(col, "") or "").strip()
    if raw and raw.lower() != "nan":
        p = Path(raw)
        if p.is_absolute():
            return p if p.exists() else p
        for root in roots:
            cand = root / raw
            if cand.exists():
                return cand

    if fallback_name:
        frame_dir_raw = str(row.get("frame_dir", "") or "").strip()
        if frame_dir_raw and frame_dir_raw.lower() != "nan":
            frame_dir = Path(frame_dir_raw)
            if frame_dir.is_absolute():
                cand = frame_dir / fallback_name
                if cand.exists():
                    return cand
            for root in roots:
                cand = root / frame_dir_raw / fallback_name
                if cand.exists():
                    return cand

    return None


def read_csv_dicts(path, limit=None):
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    try:
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(dict(row))
                if limit and len(rows) >= limit:
                    break
    except Exception:
        return []
    return rows


def parse_ca_progress_from_log(log_path):
    text = tail_text(log_path, max_lines=200, max_chars=30000)
    info = {
        "current_fraction": 0.0,
        "target_fraction": None,
        "latest_save_step": None,
        "raw_size_mb": None,
        "log_tail": text,
    }
    for line in text.splitlines():
        if ("[PROGRESS]" in line or "[MESCA DONE]" in line) and "SRX_fraction=" in line:
            m = re.search(r"SRX_fraction=([0-9.eE+-]+)", line)
            if m:
                try: info["current_fraction"] = float(m.group(1))
                except Exception: pass
            m = re.search(r"target=([0-9.eE+-]+)", line)
            if m:
                try: info["target_fraction"] = float(m.group(1))
                except Exception: pass
            m = re.search(r"latest_save_step=0*([0-9]+)", line)
            if m:
                try: info["latest_save_step"] = int(m.group(1))
                except Exception: pass
            m = re.search(r"raw_size=([0-9.eE+-]+)\s*MB", line)
            if m:
                try: info["raw_size_mb"] = float(m.group(1))
                except Exception: pass
        elif "[RUNNING]" in line:
            m = re.search(r"raw_size=([0-9.eE+-]+)\s*MB", line)
            if m:
                try: info["raw_size_mb"] = float(m.group(1))
                except Exception: pass
    return info


def find_latest_ca_compact_root(method):
    if not CA_COMPACT_ROOT.exists():
        return None
    hits = [p for p in CA_COMPACT_ROOT.glob(f"{method}_*") if p.is_dir()]
    if not hits:
        return None
    return max(hits, key=lambda p: p.stat().st_mtime)


def build_ca_result_payload(task_id, compact_run_root=None, compact_case_dir=None):
    compact_run_root = Path(compact_run_root) if compact_run_root else None
    compact_case_dir = Path(compact_case_dir) if compact_case_dir else None

    if compact_run_root is None or not compact_run_root.exists():
        return {"visualizations": {}, "fraction_curve": [], "selected_frames": [], "summary": {}}

    if compact_case_dir is None or not compact_case_dir.exists():
        summaries = list(compact_run_root.rglob("case_summary.json"))
        if summaries:
            compact_case_dir = summaries[0].parent

    if compact_case_dir is None or not compact_case_dir.exists():
        return {
            "task_id": task_id,
            "compact_run_root": str(compact_run_root),
            "visualizations": {},
            "fraction_curve": [],
            "selected_frames": [],
            "summary": {},
        }

    summary = {}
    if (compact_case_dir / "case_summary.json").exists():
        summary = safe_json_loads(
            (compact_case_dir / "case_summary.json").read_text(encoding="utf-8", errors="ignore"),
            {},
        ) or {}

    run_summary = {}
    if (compact_run_root / "run_summary.json").exists():
        run_summary = safe_json_loads(
            (compact_run_root / "run_summary.json").read_text(encoding="utf-8", errors="ignore"),
            {},
        ) or {}

    curve_rows = read_csv_dicts(compact_case_dir / "kinetics" / "fraction_curve.csv", limit=500)
    selected_rows_raw = read_csv_dicts(compact_case_dir / "selected_frames.csv", limit=1000)

    selected_frames = []
    for row in selected_rows_raw:
        frame_dir_path = _resolve_ca_compact_file(compact_run_root, compact_case_dir, row, "frame_dir")

        overlay = _resolve_ca_compact_file(compact_run_root, compact_case_dir, row, "srx_overlay_png", "srx_overlay.png")
        mask_png = _resolve_ca_compact_file(compact_run_root, compact_case_dir, row, "srx_mask_png", "srx_mask.png")
        morph_png = _resolve_ca_compact_file(
            compact_run_root, compact_case_dir, row,
            "recrystallized_grain_morphology_png",
            "recrystallized_grain_morphology.png",
        )
        n_grain_png = _resolve_ca_compact_file(compact_run_root, compact_case_dir, row, "N_GRAIN_label_png", "N_GRAIN_label_map.png")
        n_srx_png = _resolve_ca_compact_file(compact_run_root, compact_case_dir, row, "N_SRX_label_png", "N_SRX_label_map.png")
        frame_state = _resolve_ca_compact_file(compact_run_root, compact_case_dir, row, "frame_state_npz", "frame_state.npz")
        srx_map = _resolve_ca_compact_file(compact_run_root, compact_case_dir, row, "srx_map_path", "srx_map.npy")

        overlay_url = ca_url_from_compact_path(overlay)
        morph_url = ca_url_from_compact_path(morph_png)
        display_url = overlay_url or morph_url

        selected_frames.append({
            "case_id": row.get("case_id", ""),
            "target_fraction": row.get("target_fraction", ""),
            "actual_fraction": row.get("actual_fraction", ""),
            "abs_error": row.get("abs_error", ""),
            "save_step": row.get("save_step", ""),
            "time": row.get("time", ""),
            "temperature": row.get("temperature", ""),
            "frame_dir": str(frame_dir_path) if frame_dir_path else row.get("frame_dir", ""),

            "overlay_url": display_url,
            "srx_overlay_url": overlay_url,
            "mask_png_url": ca_url_from_compact_path(mask_png),
            "recrystallized_grain_morphology_url": morph_url,
            "N_GRAIN_label_png_url": ca_url_from_compact_path(n_grain_png),
            "N_SRX_label_png_url": ca_url_from_compact_path(n_srx_png),

            "frame_state_npz_url": ca_url_from_compact_path(frame_state),
            "srx_map_npy_url": ca_url_from_compact_path(srx_map),

            "srx_overlay_exists": bool(overlay and Path(overlay).exists()),
            "srx_overlay_path": str(overlay) if overlay else "",
        })

    preview = None
    for fr in reversed(selected_frames):
        if fr.get("overlay_url"):
            preview = fr.get("overlay_url")
            break

    visualizations = {}
    if preview:
        visualizations["srx_overlay"] = {
            "label": "SRX overlay",
            "url": preview,
            "png_url": preview,
            "unit": "SRX",
        }

    return {
        "task_id": task_id,
        "compact_run_root": str(compact_run_root),
        "compact_case_dir": str(compact_case_dir),
        "visualizations": visualizations,
        "preview_url": preview,
        "fraction_curve": curve_rows,
        "selected_frames": selected_frames,
        "summary": summary,
        "run_summary": run_summary,
    }


def update_ca_job(task_id, **fields):
    if not fields:
        return
    fields["updated_at"] = "__NOW__"

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    set_parts = []
    values = []
    for k, v in fields.items():
        if k == "updated_at" and v == "__NOW__":
            set_parts.append("updated_at=datetime('now')")
        elif k == "finished_at" and v == "__NOW__":
            set_parts.append("finished_at=datetime('now')")
        else:
            set_parts.append(f"{k}=?")
            values.append(safe_json_dumps(v) if isinstance(v, (dict, list)) else v)
    values.append(task_id)
    c.execute(f"UPDATE ca_jobs SET {', '.join(set_parts)} WHERE task_id=?", values)
    conn.commit()
    conn.close()


def get_ca_job_payload(task_id, username=None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    sql = """SELECT task_id, username, source_rve_task_id, source_reconstruction_task_id,
                    status, stage, stage_label, progress,
                    current_fraction, target_fraction, latest_save_step, raw_size_mb,
                    case_dir, job_dir, raw_out_dir, compact_run_root, compact_case_dir,
                    log_path, log_tail, params_json, result_json, visualizations_json,
                    error, created_at, updated_at, finished_at
             FROM ca_jobs WHERE task_id=?"""
    args = [task_id]
    if username:
        sql += " AND username=?"
        args.append(username)
    c.execute(sql, tuple(args))
    row = c.fetchone()
    conn.close()
    if not row:
        return None

    params = safe_json_loads(row[19], {}) or {}
    result_json = safe_json_loads(row[20], {}) or {}

    # 动态重建 CA 结果载荷，修复旧历史中 overlay_url 为空/失效的问题。
    # 只要 compact_run_root 还存在，就以磁盘上的 selected_frames.csv 为准。
    try:
        if row[15] and Path(row[15]).exists():
            rebuilt = build_ca_result_payload(row[0], row[15], row[16])
            if rebuilt.get("selected_frames"):
                result_json = {**result_json, **rebuilt}
    except Exception:
        result_json = result_json or {}

    visualizations = safe_json_loads(row[21], {}) or result_json.get("visualizations") or {}
    log_tail = tail_text(row[17]) or row[18] or ""

    payload = {
        "task_id": row[0],
        "username": row[1],
        "source_rve_task_id": row[2],
        "source_reconstruction_task_id": row[3],
        "solver_mode": "ca",
        "history_type": "ca",
        "source_type": "damask",
        "status": row[4],
        "stage": row[5],
        "stage_label": row[6],
        "progress": row[7] or 0,
        "current_fraction": row[8] or 0,
        "target_fraction": row[9] or 0,
        "latest_save_step": row[10],
        "raw_size_mb": row[11],
        "case_dir": row[12],
        "job_dir": row[13],
        "raw_out_dir": row[14],
        "compact_run_root": row[15],
        "compact_case_dir": row[16],
        "log_path": row[17],
        "log_tail": log_tail,
        "params": params,
        "visualizations": visualizations,
        "error": row[22],
        "created_at": row[23],
        "updated_at": row[24],
        "finished_at": row[25],
        "done": row[4] in ("done", "error", "cancelled", "cleaned"),
        "returncode": 0 if row[4] == "done" else (1 if row[4] == "error" else None),
    }
    payload.update(result_json)
    return payload


def create_ca_job_record(task_id, username, source_rve_task_id, source_reconstruction_task_id, cfg, case_dir, job_dir, raw_out_dir, log_path):
    target_fraction = float(cfg.get("runtime", {}).get("stop_fraction", 0.99))
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""INSERT OR REPLACE INTO ca_jobs
                 (task_id, username, source_rve_task_id, source_reconstruction_task_id,
                  solver_mode, status, stage, stage_label, progress,
                  current_fraction, target_fraction, latest_save_step, raw_size_mb,
                  case_dir, job_dir, raw_out_dir, log_path, params_json,
                  created_at, updated_at)
                 VALUES (?, ?, ?, ?, 'ca', 'queued', 'queued', 'Queued CA job', 0,
                         0, ?, NULL, NULL, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))""",
              (task_id, username, source_rve_task_id, source_reconstruction_task_id,
               target_fraction, str(case_dir), str(job_dir), str(raw_out_dir), str(log_path), safe_json_dumps(cfg)))
    conn.commit()
    conn.close()


# === CA_UNIFIED_SOURCE_PATCH_START ===

def _ca_patch_to_path(value):
    """Best-effort conversion from local path or /srx_output URL to Path."""
    if value is None:
        return None
    s = str(value).strip()
    if not s or s.lower() in {"none", "null"}:
        return None
    try:
        if s.startswith("http://") or s.startswith("https://"):
            from urllib.parse import urlparse, unquote
            pth = unquote(urlparse(s).path)
            if "/srx_output/" in pth:
                rel = pth.split("/srx_output/", 1)[1]
                return Path(SRX_OUTPUT_ROOT) / rel.replace("/", os.sep)
            if "/output/" in pth:
                rel = pth.split("/output/", 1)[1]
                return Path(OUTPUT_ROOT) / rel.replace("/", os.sep)
            return None
        if s.startswith("/srx_output/"):
            return Path(SRX_OUTPUT_ROOT) / s.split("/srx_output/", 1)[1].replace("/", os.sep)
        if s.startswith("/output/"):
            return Path(OUTPUT_ROOT) / s.split("/output/", 1)[1].replace("/", os.sep)
        return Path(s)
    except Exception:
        return None


def _ca_first_existing(paths):
    for p in paths:
        if not p:
            continue
        p = _ca_patch_to_path(p) if not isinstance(p, Path) else p
        try:
            if p and p.exists():
                return p
        except Exception:
            pass
    return None


def _ca_source_stats_path_str(p):
    return str(p) if p is not None else None


def _ca_case_dir_labels_pixel(case_dir):
    """Find labels.npy and pixel_size.json in a DAMASK case or a normalized CA input case."""
    if not case_dir:
        return None, None
    case_dir = Path(case_dir)
    labels = _ca_first_existing([
        case_dir / "pipeline_output" / "labels.npy",
        case_dir / "input" / "labels.npy",
        case_dir / "damask_input" / "labels.npy",
        case_dir / "labels.npy",
    ])
    pixel = _ca_first_existing([
        case_dir / "pipeline_output" / "pixel_size.json",
        case_dir / "input" / "pixel_size.json",
        case_dir / "damask_input" / "pixel_size.json",
        case_dir / "pixel_size.json",
    ])
    if labels is None:
        try:
            hits = list(case_dir.rglob("labels.npy"))
            labels = hits[0] if hits else None
        except Exception:
            labels = None
    if pixel is None:
        try:
            hits = list(case_dir.rglob("pixel_size.json"))
            pixel = hits[0] if hits else None
        except Exception:
            pixel = None
    return labels, pixel


def _ca_case_dir_estore(case_dir):
    """Find E_store raw/log10 in a DAMASK case or normalized CA input case."""
    if not case_dir:
        return None, None
    case_dir = Path(case_dir)
    raw = _ca_first_existing([
        case_dir / "proxy_targets" / "final_increment" / "E_store_proxy_raw.npy",
        case_dir / "proxy_targets" / "E_store_proxy_raw.npy",
        case_dir / "pipeline_output" / "E_store_proxy_raw.npy",
        case_dir / "E_store_proxy_raw.npy",
        case_dir / "E_store_energy.npy",
    ])
    log10 = _ca_first_existing([
        case_dir / "proxy_targets" / "final_increment" / "E_store_proxy_log10.npy",
        case_dir / "proxy_targets" / "E_store_proxy_log10.npy",
        case_dir / "pipeline_output" / "E_store_proxy_log10.npy",
        case_dir / "E_store_proxy_log10.npy",
        case_dir / "pred_log10.npy",
        case_dir / "pred.npy",
    ])
    return raw, log10


def _ca_output_dir_estore_labels(output_dir, solver_mode=None, db_pred_log10=None, db_estore_raw=None):
    """Find E_store and labels in SRX_OUTPUT_ROOT/<task>_srxnet or <task>_damask."""
    output_dir = Path(output_dir) if output_dir else None
    raw_candidates = []
    log_candidates = []
    label_candidates = []
    pixel_candidates = []

    if db_pred_log10:
        log_candidates.append(_ca_patch_to_path(db_pred_log10))
    if db_estore_raw:
        raw_candidates.append(_ca_patch_to_path(db_estore_raw))

    if output_dir:
        # DAMASK full output usually uses E_store_proxy_*.npy; surrogate output usually uses pred_log10.npy.
        log_candidates += [
            output_dir / "pred_log10.npy",
            output_dir / "pred.npy",
            output_dir / "pred_log10_raw.npy",
            output_dir / "E_store_proxy_log10.npy",
            output_dir / "E_store_proxy_norm01.npy",  # low priority fallback, not preferred
        ]
        raw_candidates += [
            output_dir / "E_store_proxy_raw.npy",
            output_dir / "E_store_energy.npy",
            output_dir / "pred_raw.npy",
        ]
        label_candidates += [
            output_dir / "damask_input" / "labels.npy",
            output_dir / "labels.npy",
        ]
        pixel_candidates += [
            output_dir / "damask_input" / "pixel_size.json",
            output_dir / "pixel_size.json",
        ]

    raw = _ca_first_existing(raw_candidates)
    log10 = _ca_first_existing(log_candidates)
    labels = _ca_first_existing(label_candidates)
    pixel = _ca_first_existing(pixel_candidates)
    return raw, log10, labels, pixel


def _ca_build_source_record(*, task_id, username, solver_mode, source_kind, status="done", created_at=None,
                            source_type=None, source_task_id=None, output_dir=None, case_dir=None,
                            estore_raw=None, estore_log10=None, labels=None, pixel_size=None,
                            estore_energy_vis=None, rank_vis=None, loading_condition=None, strain_rate=None,
                            current_increment=None, total_increment=None):
    usable = bool(labels and (estore_log10 or estore_raw))
    has_raw = bool(estore_raw)
    has_log = bool(estore_log10)
    label = "DAMASK full" if solver_mode == "damask" or source_kind == "damask_full" else "RVE surrogate"
    return {
        "task_id": task_id,
        "username": username,
        "history_type": "rve",
        "source_type": source_type or source_kind,
        "source_kind": source_kind,
        "source_task_id": source_task_id,
        "solver_mode": solver_mode,
        "status": status or "done",
        "created_at": created_at,
        "display_label": label,
        "output_dir": str(output_dir) if output_dir else None,
        "case_dir": str(case_dir) if case_dir else None,
        "usable": usable,
        "usable_for_ca_full": usable,
        "usable_for_ca_surrogate": usable,
        "has_estore_raw": has_raw,
        "has_estore_log10": has_log,
        "has_pred_log10": has_log,
        "has_labels": bool(labels),
        "has_pixel_size": bool(pixel_size),
        "estore_raw_path": _ca_source_stats_path_str(estore_raw),
        "estore_log10_path": _ca_source_stats_path_str(estore_log10),
        "pred_log10_path": _ca_source_stats_path_str(estore_log10),
        "labels_path": _ca_source_stats_path_str(labels),
        "pixel_size_json": _ca_source_stats_path_str(pixel_size),
        "estore_energy_vis": estore_energy_vis,
        "rank_vis": rank_vis,
        "loading_condition": loading_condition,
        "strain_rate": strain_rate,
        "current_increment": current_increment,
        "total_increment": total_increment,
    }


def _ca_source_from_rve_row(username, row):
    task_id = row.get("task_id")
    solver_mode = (row.get("solver_mode") or "surrogate").lower()
    output_dir = Path(str(row.get("output_dir") or (Path(SRX_OUTPUT_ROOT) / (f"{task_id}_damask" if solver_mode == "damask" else f"{task_id}_srxnet"))))

    raw, log10, labels, pixel = _ca_output_dir_estore_labels(
        output_dir,
        solver_mode=solver_mode,
        db_pred_log10=row.get("pred_log10_npy"),
        db_estore_raw=row.get("estore_energy_npy"),
    )

    case_dir = None
    if solver_mode == "damask":
        damask_payload = get_damask_job_payload(task_id, username=username)
        if damask_payload:
            case_dir = damask_payload.get("case_dir")
            c_labels, c_pixel = _ca_case_dir_labels_pixel(case_dir)
            c_raw, c_log = _ca_case_dir_estore(case_dir)
            labels = labels or c_labels
            pixel = pixel or c_pixel
            raw = raw or c_raw
            log10 = log10 or c_log
    source_kind = "damask_full" if solver_mode == "damask" else "rve_surrogate"

    return _ca_build_source_record(
        task_id=task_id,
        username=username,
        solver_mode=solver_mode,
        source_kind=source_kind,
        status=row.get("status") or "done",
        created_at=row.get("created_at"),
        source_type=row.get("source_type"),
        source_task_id=row.get("source_task_id"),
        output_dir=output_dir,
        case_dir=case_dir,
        estore_raw=raw,
        estore_log10=log10,
        labels=labels,
        pixel_size=pixel,
        estore_energy_vis=row.get("estore_energy_vis") or row.get("log10_vis"),
        rank_vis=row.get("rank_vis") or row.get("hotspot_vis"),
        loading_condition=row.get("loading_condition"),
        strain_rate=row.get("strain_rate"),
        current_increment=row.get("current_increment"),
        total_increment=row.get("total_increment"),
    )


def _ca_source_from_damask_job(username, payload):
    task_id = payload.get("task_id")
    case_dir = payload.get("case_dir")
    output_dir = Path(SRX_OUTPUT_ROOT) / f"{task_id}_damask"
    c_labels, c_pixel = _ca_case_dir_labels_pixel(case_dir)
    c_raw, c_log = _ca_case_dir_estore(case_dir)
    o_raw, o_log, o_labels, o_pixel = _ca_output_dir_estore_labels(output_dir, solver_mode="damask")
    return _ca_build_source_record(
        task_id=task_id,
        username=username,
        solver_mode="damask",
        source_kind="damask_full",
        status=payload.get("status") or "done",
        created_at=payload.get("created_at"),
        source_type="damask_job",
        source_task_id=payload.get("source_task_id"),
        output_dir=output_dir if output_dir.exists() else None,
        case_dir=case_dir,
        estore_raw=c_raw or o_raw,
        estore_log10=c_log or o_log,
        labels=c_labels or o_labels,
        pixel_size=c_pixel or o_pixel,
        estore_energy_vis=(payload.get("visualizations") or {}).get("E_store_proxy_density", {}).get("url") if isinstance(payload.get("visualizations"), dict) else None,
        rank_vis=(payload.get("visualizations") or {}).get("E_store_proxy_log10", {}).get("url") if isinstance(payload.get("visualizations"), dict) else None,
        current_increment=payload.get("current_increment"),
        total_increment=payload.get("total_increment"),
    )


def find_done_ca_input_sources(username):
    """Unified second-stage source list for both CA full simulation and CA surrogate."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT task_id, source_type, source_task_id, status, output_dir, sample_dir,
                        solver_mode, estore_energy_vis, log10_vis, rank_vis, hotspot_vis,
                        pred_log10_npy, estore_energy_npy, created_at, loading_condition, strain_rate,
                        current_increment, total_increment
                 FROM rve_history
                 WHERE username=? AND COALESCE(status, 'done')='done'
                 ORDER BY created_at DESC""", (username,))
    rows = c.fetchall()
    conn.close()

    out_by_id = {}
    for r in rows:
        row = {
            "task_id": r[0], "source_type": r[1], "source_task_id": r[2], "status": r[3],
            "output_dir": r[4], "sample_dir": r[5], "solver_mode": r[6],
            "estore_energy_vis": r[7], "log10_vis": r[8], "rank_vis": r[9], "hotspot_vis": r[10],
            "pred_log10_npy": r[11], "estore_energy_npy": r[12], "created_at": r[13],
            "loading_condition": r[14], "strain_rate": r[15],
            "current_increment": r[16], "total_increment": r[17],
        }
        rec = _ca_source_from_rve_row(username, row)
        out_by_id[rec["task_id"]] = rec

    # Some DAMASK jobs may exist even if their rve_history row is incomplete. Add them too.
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT task_id FROM damask_jobs
                 WHERE username=? AND status='done'
                 ORDER BY created_at DESC""", (username,))
    damask_ids = [x[0] for x in c.fetchall()]
    conn.close()
    for tid in damask_ids:
        if tid in out_by_id:
            # Fill missing case-side files from damask_jobs if the RVE row did not contain them.
            if not out_by_id[tid].get("has_labels") or not (out_by_id[tid].get("has_estore_raw") or out_by_id[tid].get("has_estore_log10")):
                payload = get_damask_job_payload(tid, username=username)
                if payload:
                    out_by_id[tid] = _ca_source_from_damask_job(username, payload)
            continue
        payload = get_damask_job_payload(tid, username=username)
        if payload:
            out_by_id[tid] = _ca_source_from_damask_job(username, payload)

    out = list(out_by_id.values())
    out.sort(key=lambda x: x.get("created_at") or "", reverse=True)
    return out


def find_done_damask_sources(username):
    """Backward-compatible endpoint helper. Now returns all usable Step-2 sources, not DAMASK-only."""
    return find_done_ca_input_sources(username)


def find_rve_output_files_for_ca_surrogate(row):
    """Backward-compatible helper for old CA surrogate code."""
    task_id = row.get("task_id") if isinstance(row, dict) else None
    output_dir = Path(str(row.get("output_dir") or Path(SRX_OUTPUT_ROOT) / f"{task_id}_srxnet")) if isinstance(row, dict) else None
    raw, log10, labels, pixel = _ca_output_dir_estore_labels(
        output_dir,
        db_pred_log10=(row or {}).get("pred_log10_npy") if isinstance(row, dict) else None,
        db_estore_raw=(row or {}).get("estore_energy_npy") if isinstance(row, dict) else None,
    )
    return {
        "task_id": task_id,
        "output_dir": output_dir,
        "pred_log10_path": log10,
        "estore_log10_path": log10,
        "estore_raw_path": raw,
        "labels_path": labels,
        "pixel_size_json": pixel,
        "usable": bool(labels and (log10 or raw)),
    }


def find_done_rve_sources_for_ca_surrogate(username):
    """Backward-compatible endpoint helper. Now returns all Step-2 sources."""
    return find_done_ca_input_sources(username)


def resolve_ca_input_source(source_task_id, username, purpose="ca"):
    sources = find_done_ca_input_sources(username)
    for s in sources:
        if str(s.get("task_id")) == str(source_task_id):
            if not s.get("usable"):
                raise FileNotFoundError(
                    "该第二部分结果缺少第三部分需要的输入文件。\n"
                    f"task_id={source_task_id}\n"
                    f"E_store_log10={s.get('estore_log10_path')}\n"
                    f"E_store_raw={s.get('estore_raw_path')}\n"
                    f"labels={s.get('labels_path')}"
                )
            return s
    raise FileNotFoundError(f"找不到可用于第三部分 CA 的第二部分结果: {source_task_id}")


def _ca_save_raw_log_pair(source, target_dir, log_path=None):
    import numpy as np
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    raw_src = _ca_patch_to_path(source.get("estore_raw_path"))
    log_src = _ca_patch_to_path(source.get("estore_log10_path") or source.get("pred_log10_path"))
    raw_dst = target_dir / "E_store_proxy_raw.npy"
    log_dst = target_dir / "E_store_proxy_log10.npy"

    if raw_src and raw_src.exists():
        shutil.copy2(raw_src, raw_dst)
    if log_src and log_src.exists():
        shutil.copy2(log_src, log_dst)

    if not raw_dst.exists() and log_dst.exists():
        arr = np.load(log_dst)
        raw = np.power(10.0, arr.astype(np.float64)).astype(np.float32)
        np.save(raw_dst, raw)
        if log_path:
            write_job_log(log_path, f"[CA INPUT] generated raw E_store from log10: {raw_dst}\n")

    if not log_dst.exists() and raw_dst.exists():
        arr = np.load(raw_dst).astype(np.float64)
        positive = arr[np.isfinite(arr) & (arr > 0)]
        eps = float(np.nanmin(positive)) * 1e-6 if positive.size else 1e-30
        log_arr = np.log10(np.clip(arr, eps, None)).astype(np.float32)
        np.save(log_dst, log_arr)
        if log_path:
            write_job_log(log_path, f"[CA INPUT] generated log10 E_store from raw: {log_dst}\n")

    if not raw_dst.exists() or not log_dst.exists():
        raise FileNotFoundError(
            "无法准备 E_store raw/log10 输入：\n"
            f"source raw={raw_src}\nsource log10={log_src}\n"
            f"target raw={raw_dst}\ntarget log10={log_dst}"
        )
    return raw_dst, log_dst


def prepare_ca_case_from_unified_source(source, job_dir, log_path=None):
    """Create a minimal CA case from any Step-2 source so full MESCA/CA can run."""
    job_dir = Path(job_dir)
    case_dir = job_dir / "ca_input_case"
    pipe_dir = case_dir / "pipeline_output"
    input_dir = case_dir / "input"
    target_dir = case_dir / "proxy_targets" / "final_increment"
    pipe_dir.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    labels_src = _ca_patch_to_path(source.get("labels_path"))
    pixel_src = _ca_patch_to_path(source.get("pixel_size_json"))
    if not labels_src or not labels_src.exists():
        raise FileNotFoundError(f"第三部分输入缺少 labels.npy: {labels_src}")
    shutil.copy2(labels_src, pipe_dir / "labels.npy")
    shutil.copy2(labels_src, input_dir / "labels.npy")
    if pixel_src and pixel_src.exists():
        shutil.copy2(pixel_src, pipe_dir / "pixel_size.json")
        shutil.copy2(pixel_src, input_dir / "pixel_size.json")

    raw_dst, log_dst = _ca_save_raw_log_pair(source, target_dir, log_path=log_path)
    # Also keep convenient copies in pipeline_output for debugging.
    shutil.copy2(raw_dst, pipe_dir / "E_store_proxy_raw.npy")
    shutil.copy2(log_dst, pipe_dir / "E_store_proxy_log10.npy")

    meta = {
        "source_task_id": source.get("task_id"),
        "source_kind": source.get("source_kind"),
        "solver_mode": source.get("solver_mode"),
        "source_output_dir": source.get("output_dir"),
        "source_case_dir": source.get("case_dir"),
        "labels_source": source.get("labels_path"),
        "estore_raw_source": source.get("estore_raw_path"),
        "estore_log10_source": source.get("estore_log10_path") or source.get("pred_log10_path"),
    }
    (case_dir / "ca_input_source_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if log_path:
        write_job_log(log_path, f"[CA INPUT] normalized source -> {case_dir}\n")
    return case_dir


def prepare_ca_surrogate_files_from_unified_source(source, job_dir, log_path=None):
    """Ensure CA surrogate has labels.npy and log10 E_store, even if source only has raw."""
    work_dir = Path(job_dir) / "ca_surrogate_input"
    work_dir.mkdir(parents=True, exist_ok=True)
    labels_src = _ca_patch_to_path(source.get("labels_path"))
    pixel_src = _ca_patch_to_path(source.get("pixel_size_json"))
    if not labels_src or not labels_src.exists():
        raise FileNotFoundError(f"CA surrogate 输入缺少 labels.npy: {labels_src}")
    labels_dst = work_dir / "labels.npy"
    shutil.copy2(labels_src, labels_dst)
    if pixel_src and pixel_src.exists():
        shutil.copy2(pixel_src, work_dir / "pixel_size.json")
    _, log_dst = _ca_save_raw_log_pair(source, work_dir, log_path=log_path)
    return {
        "output_dir": Path(source.get("output_dir") or work_dir),
        "labels_path": labels_dst,
        "pred_log10_path": log_dst,
        "estore_log10_path": log_dst,
        "usable": True,
    }


# === CA_UNIFIED_SOURCE_PATCH_END ===


def ensure_damask_proxy_targets_for_ca(case_dir, task_id=None, log_path=None):
    """
    CA 输入需要 case_dir/proxy_targets/final_increment/E_store_proxy_raw.npy。
    早期 Web DAMASK 版本只把这些 npy/png 输出到了 inference/data/srx_output/<task_id>_damask。
    这里做两层兜底：
      1) 先从 srx_output/<damask_task_id>_damask 复制已有结果到 case_dir/proxy_targets/final_increment；
      2) 如果仍缺失，则调用 D:\code\grain_web\damask\polt_damask_result.py 从 DAMASK hdf5 重新导出。
    """
    case_dir = Path(case_dir)
    target_dir = case_dir / "proxy_targets" / "final_increment"
    target_dir.mkdir(parents=True, exist_ok=True)

    required_raw = target_dir / "E_store_proxy_raw.npy"
    required_log = target_dir / "E_store_proxy_log10.npy"

    if required_raw.exists() and required_log.exists():
        return target_dir

    # 兜底 1：从第二部分 DAMASK 可视化输出目录复制。
    # case_dir 通常是: D:\code\grain_web\damask\web_jobs\<damask_task_id>\case_0001
    damask_task_id = case_dir.parent.name if case_dir.parent else ""
    output_dir = Path(SRX_OUTPUT_ROOT) / f"{damask_task_id}_damask"

    copy_names = [
        "E_store_proxy_raw.npy",
        "E_store_proxy_log10.npy",
        "E_store_proxy_norm01.npy",
        "E_store_proxy_density.npy",
        "E_store_proxy_raw_3d.npy",
        "gamma_abs_sum.npy",
        "xi_sum.npy",
        "Lp_norm.npy",
        "E_store_proxy_raw.png",
        "E_store_proxy_log10.png",
        "E_store_proxy_norm01.png",
        "E_store_proxy_meta.json",
        "gamma_abs_sum.png",
        "xi_sum.png",
    ]

    copied = []
    if output_dir.exists():
        for name in copy_names:
            src = output_dir / name
            dst = target_dir / name
            if src.exists() and not dst.exists():
                try:
                    shutil.copy2(src, dst)
                    copied.append(name)
                except Exception:
                    pass

    if copied and log_path:
        write_job_log(log_path, "[CA INPUT] copied DAMASK proxy files from "
                      f"{output_dir} -> {target_dir}: {copied}\n")

    if required_raw.exists() and required_log.exists():
        return target_dir

    # 兜底 2：重新调用 polt_damask_result.py，从 hdf5 生成 proxy_targets/final_increment。
    cmd = [
        str(DAMASK_PYTHON_EXE),
        str(DAMASK_PLOT_SCRIPT),
        "--case-dir", str(case_dir),
        "--target-subdir", "final_increment",
    ]

    if log_path:
        write_job_log(log_path, "\n[CA INPUT] E_store proxy missing, exporting from DAMASK hdf5...\n"
                      + "[CMD] " + " ".join(cmd) + "\n")

    with open(log_path, "ab") if log_path else open(os.devnull, "ab") as logf:
        proc = subprocess.run(
            cmd,
            cwd=str(DAMASK_PROJECT_ROOT),
            stdout=logf,
            stderr=subprocess.STDOUT,
            text=False,
        )

    if proc.returncode != 0:
        raise RuntimeError(
            "生成 CA 输入 E_store_proxy_raw.npy 失败：polt_damask_result.py 返回非零。"
            f"returncode={proc.returncode}. See log: {log_path}"
        )

    missing = [str(p) for p in [required_raw, required_log] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "polt_damask_result.py 已执行，但仍缺少 CA 输入文件：\n" + "\n".join(missing)
        )

    return target_dir


def request_cancel_ca_job(task_id, username=None):
    payload = get_ca_job_payload(task_id, username=username)
    if not payload:
        raise FileNotFoundError("CA 任务不存在或无权限")

    job_dir = Path(payload.get("job_dir") or (CA_WEB_JOBS_ROOT / task_id))
    job_dir.mkdir(parents=True, exist_ok=True)
    ca_cancel_flag_path(task_id, job_dir).write_text(f"cancel requested at {datetime.now().isoformat()}\n", encoding="utf-8")
    write_job_log(job_dir / "ca_job.log", "[CANCEL] cancel requested by user")

    proc = CA_PROCESSES.get(task_id)
    if proc is not None:
        terminate_process_tree(proc)
        try: proc.wait(timeout=10)
        except Exception: pass

    update_ca_job(
        task_id,
        status="cancelled",
        stage="cancelled",
        stage_label="CA job cancelled by user",
        error="CA job cancelled by user",
        log_tail=tail_text(payload.get("log_path")),
        finished_at="__NOW__",
    )
    tasks[task_id] = get_ca_job_payload(task_id, username=username) or {}
    return tasks[task_id]


def run_ca_process_with_monitor(cmd, task_id, job_dir, log_path, target_fraction, timeout=0):
    update_ca_job(task_id, status="running", stage="running_ca", stage_label="Running CA / Recrystallization simulation", progress=0, log_tail=tail_text(log_path))

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    with open(log_path, "ab") as logf:
        header = (
            f"\n\n========== {datetime.now().isoformat()} | Running CA / MESCA ==========\n"
            f"CMD: {' '.join(map(str, cmd))}\n"
            f"CA_PROJECT_ROOT: {CA_PROJECT_ROOT}\n"
            f"CA_PYTHON_EXE: {CA_PYTHON_EXE}\n"
            f"========================================\n"
        )
        logf.write(header.encode("utf-8", errors="replace"))
        logf.flush()

        proc = subprocess.Popen(
            [str(x) for x in cmd],
            cwd=str(CA_PROJECT_ROOT),
            stdout=logf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            text=False,
        )

        CA_PROCESSES[task_id] = proc
        start_time = time.time()

        try:
            while True:
                ret = proc.poll()
                info = parse_ca_progress_from_log(log_path)
                current_fraction = float(info.get("current_fraction") or 0)
                actual_target = float(info.get("target_fraction") or target_fraction or 0.99)
                frac_ratio = current_fraction / max(actual_target, 1e-12)
                progress = 20 + min(max(frac_ratio, 0), 1) * 75

                update_ca_job(
                    task_id,
                    status="running",
                    stage="running_ca",
                    stage_label="Running CA / Recrystallization simulation",
                    progress=progress,
                    current_fraction=current_fraction,
                    target_fraction=actual_target,
                    latest_save_step=info.get("latest_save_step"),
                    raw_size_mb=info.get("raw_size_mb"),
                    log_tail=info.get("log_tail", ""),
                )
                tasks[task_id] = get_ca_job_payload(task_id) or tasks.get(task_id, {})

                if is_ca_cancel_requested(task_id, job_dir):
                    write_job_log(log_path, f"[CANCEL] User requested cancellation at {datetime.now().isoformat()}")
                    terminate_process_tree(proc)
                    try: proc.wait(timeout=10)
                    except Exception: pass
                    raise RuntimeError("CA job cancelled by user")

                if ret is not None:
                    break

                if timeout and int(timeout) > 0 and (time.time() - start_time) > int(timeout):
                    terminate_process_tree(proc)
                    try: proc.wait(timeout=10)
                    except Exception: pass
                    raise TimeoutError(f"CA run timeout after {timeout}s")

                time.sleep(CA_JOB_POLL_INTERVAL)
        finally:
            CA_PROCESSES.pop(task_id, None)

    if proc.returncode != 0:
        if is_ca_cancel_requested(task_id, job_dir):
            raise RuntimeError("CA job cancelled by user")
        raise RuntimeError(f"CA failed, returncode={proc.returncode}. See log: {log_path}")


def do_inference_ca(task_id, username, source_rve_task_id, cfg):
    job_dir = CA_WEB_JOBS_ROOT / task_id
    log_path = job_dir / "ca_job.log"
    method = f"web_ca_{task_id[:8]}"
    try:
        job_dir.mkdir(parents=True, exist_ok=True)
        CA_RAW_ROOT.mkdir(parents=True, exist_ok=True)
        CA_COMPACT_ROOT.mkdir(parents=True, exist_ok=True)

        source_info = resolve_ca_input_source(source_rve_task_id, username=username, purpose="ca")
        # DAMASK full source can use its original case_dir; RVE surrogate source is converted to a minimal CA case.
        if source_info.get("source_kind") == "damask_full" and source_info.get("case_dir") and Path(source_info.get("case_dir")).exists():
            case_dir = Path(source_info.get("case_dir"))
        else:
            case_dir = prepare_ca_case_from_unified_source(source_info, job_dir, log_path=log_path)
        if not case_dir.exists():
            raise FileNotFoundError(f"CA case_dir 不存在: {case_dir}")

        with open(job_dir / "ca_config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)

        runtime = cfg.get("runtime", {})
        thermal = cfg.get("thermal", {})
        peak_temperature_k = float(thermal.get("peak_temperature_c", 950.0)) + 273.15
        target_fraction = float(runtime.get("stop_fraction", 0.99))

        # 先创建 ca_jobs 记录。这样即使后续准备输入失败，前端 /ca_job/<task_id> 也不会 404。
        create_ca_job_record(
            task_id=task_id,
            username=username,
            source_rve_task_id=source_rve_task_id,
            source_reconstruction_task_id=source_info.get("source_task_id"),
            cfg=cfg,
            case_dir=case_dir,
            job_dir=job_dir,
            raw_out_dir=CA_RAW_ROOT,
            log_path=log_path,
        )
        tasks[task_id] = get_ca_job_payload(task_id) or {"done": False, "solver_mode": "ca"}

        update_ca_job(
            task_id,
            status="running",
            stage="preparing_ca_input",
            stage_label="Preparing DAMASK E_store proxy for CA",
            progress=5,
            target_fraction=target_fraction,
            log_tail=tail_text(log_path),
        )

        # 关键修复：如果 DAMASK History 里只有 srx_output/<task_id>_damask 下的 npy/png，
        # 或者还没有 case_0001/proxy_targets/final_increment/E_store_proxy_raw.npy，
        # 这里会自动复制或重新调用 polt_damask_result.py 生成。
        ensure_damask_proxy_targets_for_ca(case_dir, task_id=task_id, log_path=log_path)

        required_inputs = [
            case_dir / "pipeline_output" / "labels.npy",
            case_dir / "pipeline_output" / "pixel_size.json",
            case_dir / "proxy_targets" / "final_increment" / "E_store_proxy_raw.npy",
        ]
        missing = [str(p) for p in required_inputs if not p.exists()]
        if missing:
            raise FileNotFoundError("CA 输入缺少关键文件：\n" + "\n".join(missing))

        ca_base_config = resolve_ca_base_config_path(log_path=log_path)

        cmd = [
            CA_PYTHON_EXE,
            CA_SCRIPT,
            "--case-dir", case_dir,
            "--mesca-root", CA_MESCA_ROOT,
            "--base-config", ca_base_config,
            "--out-root", CA_RAW_ROOT,
            "--compact-root", CA_COMPACT_ROOT,
            "--method", method,
            "--fraction-interval", float(runtime.get("fraction_interval", 0.0025)),
            "--stop-fraction", target_fraction,
            "--result-output-frequency", int(runtime.get("result_output_frequency", 10)),
            "--max-output-steps", int(runtime.get("max_output_steps", 10000)),
            "--total-time", float(runtime.get("total_time", 10000000000)),
            "--temperature", peak_temperature_k,
            "--python-exe", CA_PYTHON_EXE,
            "--progress-interval", float(runtime.get("progress_interval", 30)),
        ]
        if bool(runtime.get("cleanup_original", True)):
            cmd.append("--cleanup-original")
        if bool(runtime.get("no_png", False)):
            cmd.append("--no-png")

        run_ca_process_with_monitor(cmd=cmd, task_id=task_id, job_dir=job_dir, log_path=log_path, target_fraction=target_fraction, timeout=0)

        update_ca_job(task_id, status="running", stage="packing", stage_label="Packing CA compact result", progress=97, log_tail=tail_text(log_path))

        compact_run_root = find_latest_ca_compact_root(method)
        if not compact_run_root:
            raise RuntimeError(f"CA finished but compact output not found: {CA_COMPACT_ROOT / (method + '_*')}")

        summaries = list(compact_run_root.rglob("case_summary.json"))
        compact_case_dir = summaries[0].parent if summaries else None
        result_payload = build_ca_result_payload(task_id, compact_run_root, compact_case_dir)

        try:
            final_fraction = float(result_payload.get("summary", {}).get("max_fraction", 0.0))
        except Exception:
            final_fraction = 0.0

        tasks[task_id] = {
            **result_payload,
            "done": True,
            "returncode": 0,
            "solver_mode": "ca",
            "status": "done",
            "stage": "done",
            "stage_label": "CA simulation finished",
            "progress": 100,
            "current_fraction": final_fraction,
            "target_fraction": target_fraction,
            "log_tail": tail_text(log_path),
        }

        update_ca_job(
            task_id,
            status="done",
            stage="done",
            stage_label="CA simulation finished",
            progress=100,
            current_fraction=final_fraction,
            target_fraction=target_fraction,
            compact_run_root=str(compact_run_root),
            compact_case_dir=str(compact_case_dir) if compact_case_dir else None,
            result_json=safe_json_dumps(result_payload),
            visualizations_json=safe_json_dumps(result_payload.get("visualizations") or {}),
            log_tail=tail_text(log_path),
            finished_at="__NOW__",
        )
    except Exception as e:
        err = traceback.format_exc()
        is_cancelled = is_ca_cancel_requested(task_id, job_dir) or "cancelled by user" in str(e).lower()
        final_status = "cancelled" if is_cancelled else "error"
        final_stage = "cancelled" if is_cancelled else "error"
        final_label = "CA job cancelled by user" if is_cancelled else "CA simulation failed"
        user_error = "CA job cancelled by user" if is_cancelled else err
        print("[CA-WORKER-ERROR]", err, flush=True)
        try:
            write_job_log(log_path, "[WORKER EXCEPTION]\n" + err)
            (job_dir / "worker_error.log").write_text(err, encoding="utf-8")
        except Exception:
            pass
        tasks[task_id] = {
            "task_id": task_id,
            "done": True,
            "returncode": 1,
            "solver_mode": "ca",
            "status": final_status,
            "stage": final_stage,
            "stage_label": final_label,
            "error": user_error,
            "log_tail": tail_text(log_path),
        }
        try:
            update_ca_job(
                task_id,
                status=final_status,
                stage=final_stage,
                stage_label=final_label,
                error=user_error,
                log_tail=tail_text(log_path),
                finished_at="__NOW__",
            )
        except Exception:
            print("[CA-WORKER-ERROR-SAVE-FAILED]", traceback.format_exc(), flush=True)



# =========================================================
# CA surrogate mode: RVE pred_log10.npy + labels.npy -> SRX/new-boundary overlays
# =========================================================

def srx_output_url_to_local_path(url_or_path):
    """Convert /srx_output URL or local-ish path to a local filesystem path."""
    if not url_or_path:
        return None
    s = str(url_or_path)

    if s.startswith("http://") or s.startswith("https://"):
        parsed = urlparse(s)
        path = unquote(parsed.path)
        marker = "/srx_output/"
        if marker in path:
            rel = path.split(marker, 1)[1]
            return os.path.join(SRX_OUTPUT_ROOT, rel.replace("/", os.sep))
        return None

    p = Path(s)
    return str(p)


def local_srx_path_to_url(path):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        rel = p.relative_to(Path(SRX_OUTPUT_ROOT))
    except Exception:
        try:
            rel = Path(os.path.relpath(str(p), SRX_OUTPUT_ROOT))
        except Exception:
            return None
    return f"http://127.0.0.1:5000/srx_output/{str(rel).replace(os.sep, '/')}"



def resolve_ca_surrogate_ckpt(model_cfg):
    env_ckpt = os.environ.get("CA_SURROGATE_CKPT", "").strip()
    raw = env_ckpt or str(model_cfg.get("ckpt") or model_cfg.get("ckpt_path") or model_cfg.get("ckpt_rel") or "")
    raw = raw.replace("\\", "/")
    p = Path(raw)
    if not raw:
        p = Path("CA/ca_surrogate/checkpoint/best_model.pth")
    if not p.is_absolute():
        p = Path(BASE_DIR) / p
    return p


def create_ca_surrogate_job_record(task_id, username, source_rve_task_id, source_reconstruction_task_id, cfg, rve_output_dir, output_dir, log_path):
    target_fraction = max([float(x) for x in cfg.get("model", {}).get("target_fractions", [0.99])] or [0.99])
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""INSERT OR REPLACE INTO ca_jobs
                 (task_id, username, source_rve_task_id, source_reconstruction_task_id,
                  solver_mode, status, stage, stage_label, progress,
                  current_fraction, target_fraction, latest_save_step, raw_size_mb,
                  case_dir, job_dir, raw_out_dir, compact_run_root, compact_case_dir,
                  log_path, params_json, created_at, updated_at)
                 VALUES (?, ?, ?, ?, 'ca_surrogate', 'queued', 'queued', 'Queued CA surrogate job', 0,
                         0, ?, NULL, NULL, ?, ?, NULL, ?, ?, ?, ?, datetime('now'), datetime('now'))""",
              (task_id, username, source_rve_task_id, source_reconstruction_task_id,
               target_fraction, str(rve_output_dir), str(output_dir), str(output_dir), str(output_dir), str(log_path), safe_json_dumps(cfg)))
    conn.commit()
    conn.close()


def build_ca_surrogate_result_payload(task_id, output_dir):
    output_dir = Path(output_dir)
    result_path = output_dir / "ca_soft_newgb_surrogate_result.json"
    raw_result = safe_json_loads(result_path.read_text(encoding="utf-8"), {}) if result_path.exists() else {}

    frames = []
    fraction_curve = []
    for i, frame in enumerate(raw_result.get("frames") or []):
        frac = float(frame.get("fraction", 0.0))
        overlay = frame.get("overlay_png")
        debug = frame.get("debug_png")
        srx_mask = frame.get("pred_srx_mask")
        newgb = frame.get("pred_newgb_post_mask")
        item = {
            "case_id": task_id,
            "target_fraction": f"{frac:.3f}",
            "actual_fraction": f"{frac:.3f}",
            "abs_error": "0",
            "save_step": i,
            "time": i,
            "temperature": raw_result.get("temperature"),
            "frame_dir": str(Path(overlay).parent) if overlay else str(output_dir),
            "overlay_url": local_srx_path_to_url(overlay),
            "debug_url": local_srx_path_to_url(debug),
            "mask_png_url": None,
            "pred_srx_mask_npy_url": local_srx_path_to_url(srx_mask),
            "pred_newgb_post_mask_npy_url": local_srx_path_to_url(newgb),
        }
        frames.append(item)
        fraction_curve.append({
            "time": i,
            "save_step": i,
            "srx_fraction": frac,
            "mean_srx_fraction": frac,
        })

    preview = frames[-1].get("overlay_url") if frames else None
    visualizations = {}
    if preview:
        visualizations["ca_surrogate_overlay"] = {
            "label": "CA surrogate overlay",
            "url": preview,
            "png_url": preview,
            "unit": "predicted morphology",
        }

    return {
        "task_id": task_id,
        "solver_mode": "ca_surrogate",
        "source_type": "rve",
        "compact_run_root": str(output_dir),
        "compact_case_dir": str(output_dir),
        "visualizations": visualizations,
        "preview_url": preview,
        "fraction_curve": fraction_curve,
        "selected_frames": frames,
        "summary": {
            "mode": "ca_surrogate",
            "n_frames": len(frames),
            "output_dir": str(output_dir),
            "gb_threshold": raw_result.get("gb_threshold"),
            "skeleton": raw_result.get("skeleton"),
            "final_dilate": raw_result.get("final_dilate"),
        },
        "raw_result": raw_result,
    }


def do_inference_ca_surrogate(task_id, username, source_rve_task_id, cfg):
    job_dir = CA_WEB_JOBS_ROOT / task_id
    log_path = job_dir / "ca_surrogate_job.log"
    try:
        job_dir.mkdir(parents=True, exist_ok=True)

        source_info = resolve_ca_input_source(source_rve_task_id, username=username, purpose="ca_surrogate")
        if (source_info.get("status") or "done") != "done":
            raise RuntimeError("CA surrogate 只能从已完成的第二部分结果启动")
        files = prepare_ca_surrogate_files_from_unified_source(source_info, job_dir, log_path=log_path)

        model_cfg = cfg.get("model", {})
        target_fractions = [float(x) for x in model_cfg.get("target_fractions", [0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.99])]
        temperature = float(model_cfg.get("temperature", 1300.0))
        gb_threshold = float(model_cfg.get("gb_threshold", 0.65))
        skeleton = bool(model_cfg.get("skeleton", True))
        min_component_size = int(model_cfg.get("min_component_size", 0))
        final_dilate = int(model_cfg.get("final_dilate", 1))
        amp = bool(model_cfg.get("amp", False))
        ckpt_path = resolve_ca_surrogate_ckpt(model_cfg)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"找不到 CA surrogate 权重: {ckpt_path}")

        rve_output_dir = Path(files["output_dir"])
        output_dir = rve_output_dir / "ca_soft_newgb_surrogate"
        output_dir.mkdir(parents=True, exist_ok=True)

        create_ca_surrogate_job_record(
            task_id=task_id,
            username=username,
            source_rve_task_id=source_rve_task_id,
            source_reconstruction_task_id=source_info.get("source_task_id"),
            cfg=cfg,
            rve_output_dir=rve_output_dir,
            output_dir=output_dir,
            log_path=log_path,
        )

        update_ca_job(
            task_id,
            status="running",
            stage="running_ca_surrogate",
            stage_label="Running CA surrogate morphology prediction",
            progress=10,
            target_fraction=max(target_fractions),
            log_tail=tail_text(log_path),
        )
        write_job_log(log_path, "[CA SURROGATE] start\n")
        write_job_log(log_path, f"pred_log10={files['pred_log10_path']}\nlabels={files['labels_path']}\nckpt={ckpt_path}\n")

        ca_surrogate_dir = CA_PROJECT_ROOT / "ca_surrogate"
        if str(ca_surrogate_dir) not in sys.path:
            sys.path.insert(0, str(ca_surrogate_dir))
        from infer_soft_newgb_with_postprocess import single_inference_soft_newgb  # type: ignore

        result = single_inference_soft_newgb(
            ckpt_path=ckpt_path,
            estore_log10_path=files["pred_log10_path"],
            labels_path=files["labels_path"],
            output_dir=output_dir,
            target_fractions=target_fractions,
            temperature=temperature,
            gb_threshold=gb_threshold,
            skeleton=skeleton,
            min_component_size=min_component_size,
            final_dilate=final_dilate,
            device=CA_PYTHON_EXE and ("cuda" if torch.cuda.is_available() else "cpu"),
            amp=amp,
        )
        write_job_log(log_path, "[CA SURROGATE] inference finished\n")

        update_ca_job(task_id, status="running", stage="packing", stage_label="Packing CA surrogate result", progress=95, log_tail=tail_text(log_path))
        result_payload = build_ca_surrogate_result_payload(task_id, output_dir)
        final_fraction = max(target_fractions) if target_fractions else 0.99

        tasks[task_id] = {
            **result_payload,
            "done": True,
            "returncode": 0,
            "solver_mode": "ca_surrogate",
            "status": "done",
            "stage": "done",
            "stage_label": "CA surrogate inference finished",
            "progress": 100,
            "current_fraction": final_fraction,
            "target_fraction": final_fraction,
            "log_tail": tail_text(log_path),
        }
        update_ca_job(
            task_id,
            status="done",
            stage="done",
            stage_label="CA surrogate inference finished",
            progress=100,
            current_fraction=final_fraction,
            target_fraction=final_fraction,
            compact_run_root=str(output_dir),
            compact_case_dir=str(output_dir),
            result_json=safe_json_dumps(result_payload),
            visualizations_json=safe_json_dumps(result_payload.get("visualizations") or {}),
            log_tail=tail_text(log_path),
            finished_at="__NOW__",
        )
    except Exception as e:
        err = traceback.format_exc()
        print("[CA-SURROGATE-WORKER-ERROR]", err, flush=True)
        try:
            write_job_log(log_path, "[WORKER EXCEPTION]\n" + err)
        except Exception:
            pass
        tasks[task_id] = {
            "task_id": task_id,
            "done": True,
            "returncode": 1,
            "solver_mode": "ca_surrogate",
            "status": "error",
            "stage": "error",
            "stage_label": "CA surrogate inference failed",
            "error": err,
            "log_tail": tail_text(log_path),
        }
        try:
            # 如果记录还没创建，补一个 error 记录，避免前端轮询 404。
            rve_output_dir = Path(SRX_OUTPUT_ROOT) / f"{source_rve_task_id}_srxnet"
            create_ca_surrogate_job_record(task_id, username, source_rve_task_id, None, cfg, rve_output_dir, job_dir, log_path)
            update_ca_job(task_id, status="error", stage="error", stage_label="CA surrogate inference failed", error=err, log_tail=tail_text(log_path), finished_at="__NOW__")
        except Exception:
            pass


@app.route("/ca_surrogate/source_candidates", methods=["GET"])
def ca_surrogate_source_candidates():
    username = request.args.get("username")
    if not username:
        return jsonify({"error": "缺少用户名"}), 400
    sources = find_done_ca_input_sources(username)
    return jsonify({"returncode": 0, "sources": sources, "default_config": ca_default_config()})


@app.route("/inference_ca_surrogate_from_rve", methods=["POST"])
def run_inference_ca_surrogate_from_rve():
    data = request.get_json(silent=True) or request.form
    username = data.get("username")
    source_rve_task_id = data.get("source_rve_task_id") or data.get("source_task_id")
    cfg_text = data.get("ca_config") or data.get("config")

    if not username:
        return jsonify({"error": "缺少用户名"}), 400
    if not source_rve_task_id:
        return jsonify({"error": "缺少 source_rve_task_id"}), 400

    try:
        user_cfg = json.loads(cfg_text) if isinstance(cfg_text, str) and cfg_text.strip() else (cfg_text if isinstance(cfg_text, dict) else {})
        cfg = normalize_ca_config(user_cfg)
        cfg.setdefault("model", {})["mode"] = "ca_surrogate"
        task_id = str(uuid.uuid4())
        tasks[task_id] = {
            "task_id": task_id,
            "done": False,
            "solver_mode": "ca_surrogate",
            "status": "queued",
            "stage": "queued",
            "stage_label": "Queued CA surrogate job",
            "progress": 0,
            "current_fraction": 0,
            "target_fraction": max(cfg.get("model", {}).get("target_fractions", [0.99])),
        }
        threading.Thread(target=do_inference_ca_surrogate, args=(task_id, username, source_rve_task_id, cfg), daemon=True).start()
        return jsonify({"returncode": 0, "task_id": task_id, "solver_mode": "ca_surrogate", "status": "queued"}), 200
    except Exception as e:
        return jsonify({"error": "启动 CA surrogate 失败：" + str(e)}), 500

@app.route("/ca/source_candidates", methods=["GET"])
def ca_source_candidates():
    username = request.args.get("username")
    if not username:
        return jsonify({"error": "缺少用户名"}), 400
    return jsonify({"returncode": 0, "sources": find_done_ca_input_sources(username), "default_config": ca_default_config()})


@app.route("/inference_ca_from_damask", methods=["POST"])
def run_inference_ca_from_damask():
    data = request.get_json(silent=True) or request.form
    username = data.get("username")
    source_rve_task_id = data.get("source_rve_task_id")
    cfg_text = data.get("ca_config") or data.get("config")

    if not username:
        return jsonify({"error": "缺少用户名"}), 400
    if not source_rve_task_id:
        return jsonify({"error": "缺少 source_rve_task_id"}), 400

    try:
        user_cfg = json.loads(cfg_text) if isinstance(cfg_text, str) and cfg_text.strip() else (cfg_text if isinstance(cfg_text, dict) else {})
        cfg = normalize_ca_config(user_cfg)
        task_id = str(uuid.uuid4())
        tasks[task_id] = {
            "task_id": task_id,
            "done": False,
            "solver_mode": "ca",
            "status": "queued",
            "stage": "queued",
            "stage_label": "Queued CA job",
            "progress": 0,
            "current_fraction": 0,
            "target_fraction": cfg["runtime"]["stop_fraction"],
        }
        threading.Thread(target=do_inference_ca, args=(task_id, username, source_rve_task_id, cfg), daemon=True).start()
        return jsonify({"returncode": 0, "task_id": task_id, "solver_mode": "ca", "status": "queued"}), 200
    except Exception as e:
        return jsonify({"error": "启动 CA 模拟失败：" + str(e)}), 500


@app.route("/ca_job/<task_id>", methods=["GET"])
def ca_job_detail(task_id):
    username = request.args.get("username")
    payload = get_ca_job_payload(task_id, username=username)
    if not payload:
        return jsonify({"error": "CA 任务不存在或无权限"}), 404
    return jsonify(payload)


@app.route("/ca_jobs", methods=["GET"])
def ca_job_list():
    username = request.args.get("username")
    if not username:
        return jsonify({"error": "缺少用户名"}), 400
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT task_id FROM ca_jobs WHERE username=? ORDER BY created_at DESC""", (username,))
    ids = [r[0] for r in c.fetchall()]
    conn.close()
    return jsonify([get_ca_job_payload(x, username=username) for x in ids])


@app.route("/ca_job/<task_id>/cancel", methods=["POST"])
def cancel_ca_job(task_id):
    data = request.get_json(silent=True) or request.form or {}
    username = data.get("username") or request.args.get("username")
    if not username:
        return jsonify({"error": "缺少用户名"}), 400
    try:
        payload = request_cancel_ca_job(task_id, username=username)
        return jsonify({"returncode": 0, "message": "CA 任务已请求终止", "job": payload}), 200
    except Exception as e:
        return jsonify({"error": "终止 CA 任务失败：" + str(e)}), 500


@app.route("/ca_job/<task_id>/cleanup", methods=["POST"])
def cleanup_ca_job(task_id):
    data = request.get_json(silent=True) or request.form or {}
    username = data.get("username") or request.args.get("username")
    force = bool(data.get("force", False))
    delete_history = bool(data.get("delete_history", False))
    if not username:
        return jsonify({"error": "缺少用户名"}), 400

    payload = get_ca_job_payload(task_id, username=username)
    if not payload:
        return jsonify({"error": "CA 任务不存在或无权限"}), 404

    status = payload.get("status")
    if status not in ("done", "error", "cancelled", "cleaned"):
        if not force:
            return jsonify({"error": "任务仍在运行。请先终止任务，或传 force=true 后再清理。"}), 409
        try:
            request_cancel_ca_job(task_id, username=username)
        except Exception:
            pass

    removed, errors = [], []
    for p in [payload.get("job_dir"), payload.get("raw_out_dir"), payload.get("compact_run_root")]:
        if not p:
            continue
        path = Path(p)
        try:
            if path.exists():
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
                removed.append(str(path))
        except Exception as e:
            errors.append(f"{path}: {e}")

    try:
        update_ca_job(
            task_id,
            status="cleaned",
            stage="cleaned",
            stage_label="CA files cleaned",
            result_json="{}",
            visualizations_json="{}",
            log_tail="",
            error="; ".join(errors) if errors else None,
            finished_at="__NOW__",
        )
    except Exception as e:
        errors.append("DB update: " + str(e))

    if delete_history:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("DELETE FROM ca_jobs WHERE task_id=? AND username=?", (task_id, username))
        conn.commit()
        conn.close()
        tasks.pop(task_id, None)
        return jsonify({"returncode": 0, "message": "文件和历史记录已删除", "removed": removed, "errors": errors}), 200

    tasks[task_id] = get_ca_job_payload(task_id, username=username) or {}
    return jsonify({"returncode": 0, "message": "CA 文件已清理，历史记录已保留", "removed": removed, "errors": errors, "job": tasks[task_id]}), 200


# =========================================================
# CA-Shape surrogate Web integration
# =========================================================

CA_SHAPE_INFER_SCRIPT = Path(os.environ.get(
    "CA_SHAPE_INFER_SCRIPT",
    str(CA_PROJECT_ROOT / "ca_surrogate" / "infer_ca_shape_surrogate_web.py")
))
CA_SHAPE_CKPT = os.environ.get("CA_SHAPE_CKPT", r"D:\code\grain_web\CA\ca_surrogate\checkpoint\best_model.pth").strip()


def _ca_shape_now_sql():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _ca_shape_write_text(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", errors="replace") as f:
        f.write(str(text))
        if not str(text).endswith("\n"):
            f.write("\n")


def _ca_shape_tail(path, max_chars=20000):
    try:
        p = Path(path)
        if not p.exists():
            return ""
        s = p.read_text(encoding="utf-8", errors="replace")
        return s[-max_chars:]
    except Exception:
        return ""


def _ca_shape_json_dumps(obj):
    return json.dumps(obj, ensure_ascii=False, default=str)


def _ca_shape_json_loads(text, fallback=None):
    if not text:
        return fallback
    try:
        return json.loads(text)
    except Exception:
        return fallback


def _ca_shape_first_existing(paths):
    for p in paths:
        if not p:
            continue
        try:
            p = Path(p)
            if p.exists() and p.is_file():
                return p.resolve()
        except Exception:
            pass
    return None


def _ca_shape_url_from_srx_path(path):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        rel = p.resolve().relative_to(Path(SRX_OUTPUT_ROOT).resolve())
        rel_url = str(rel).replace(os.sep, "/")
        try:
            base = request.host_url.rstrip("/")
            return f"{base}/srx_output/{rel_url}"
        except Exception:
            return f"/srx_output/{rel_url}"
    except Exception:
        return None


def _ca_shape_find_labels(source_dir=None, case_dir=None):
    candidates = []
    if source_dir:
        sd = Path(source_dir)
        candidates += [
            sd / "damask_input" / "labels.npy",
            sd / "pipeline_output" / "labels.npy",
            sd / "input" / "labels.npy",
            sd / "labels.npy",
        ]
    if case_dir:
        cd = Path(case_dir)
        candidates += [
            cd / "pipeline_output" / "labels.npy",
            cd / "damask_input" / "labels.npy",
            cd / "input" / "labels.npy",
            cd / "labels.npy",
        ]
    p = _ca_shape_first_existing(candidates)
    if p:
        return p
    for root in [source_dir, case_dir]:
        if root:
            try:
                hits = sorted(Path(root).rglob("labels.npy"))
                if hits:
                    return hits[0].resolve()
            except Exception:
                pass
    return None


def _ca_shape_find_estore_log10(source_dir=None, case_dir=None, explicit=None):
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p.resolve(), "explicit"
    candidates = []
    if source_dir:
        sd = Path(source_dir)
        candidates += [
            (sd / "pred_log10.npy", "pred_log10.npy"),
            (sd / "damask_input" / "pred_log10.npy", "pred_log10.npy"),
            (sd / "pred.npy", "pred.npy"),
            (sd / "E_store_proxy_log10.npy", "E_store_proxy_log10.npy"),
            (sd / "damask_input" / "E_store_proxy_log10.npy", "E_store_proxy_log10.npy"),
            (sd / "pipeline_output" / "E_store_proxy_log10.npy", "E_store_proxy_log10.npy"),
        ]
    if case_dir:
        cd = Path(case_dir)
        candidates += [
            (cd / "proxy_targets" / "final_increment" / "E_store_proxy_log10.npy", "E_store_proxy_log10.npy"),
            (cd / "proxy_targets" / "E_store_proxy_log10.npy", "E_store_proxy_log10.npy"),
            (cd / "pipeline_output" / "E_store_proxy_log10.npy", "E_store_proxy_log10.npy"),
            (cd / "E_store_proxy_log10.npy", "E_store_proxy_log10.npy"),
        ]
    for p, kind in candidates:
        try:
            if p.exists() and p.is_file():
                return p.resolve(), kind
        except Exception:
            pass
    for root, names in [
        (source_dir, ["pred_log10.npy", "E_store_proxy_log10.npy"]),
        (case_dir, ["E_store_proxy_log10.npy", "pred_log10.npy"]),
    ]:
        if not root:
            continue
        for name in names:
            try:
                hits = sorted(Path(root).rglob(name))
                if hits:
                    return hits[0].resolve(), name
            except Exception:
                pass
    return None, None


def _ca_shape_find_ckpt(user_ckpt=None):
    candidates = []
    if user_ckpt:
        candidates.append(Path(user_ckpt))
    if CA_SHAPE_CKPT:
        candidates.append(Path(CA_SHAPE_CKPT))
    candidates += [
        CA_PROJECT_ROOT / "ca_surrogate" / "checkpoint" / "best_model.pth",
        CA_PROJECT_ROOT / "runs" / "ca_surrogate" / "ca_shape_v4_ratio_b32_e120" / "best_model.pth",
        CA_PROJECT_ROOT / "runs" / "ca_surrogate" / "ca_shape_v4_ratio" / "best_model.pth",
        CA_PROJECT_ROOT / "runs" / "ca_surrogate" / "ca_shape_v2_combined_b32_e120" / "best_model.pth",
        CA_PROJECT_ROOT / "runs" / "ca_surrogate" / "ca_shape_v1_b32_e120" / "best_model.pth",
    ]
    p = _ca_shape_first_existing(candidates)
    if p:
        return p
    root = CA_PROJECT_ROOT / "runs" / "ca_surrogate"
    if root.exists():
        hits = sorted(root.glob("ca_shape*/best_model.pth"), key=lambda x: x.stat().st_mtime, reverse=True)
        if hits:
            return hits[0].resolve()
    raise FileNotFoundError(
        "找不到 CA shape surrogate best_model.pth。可在启动后端前设置 CA_SHAPE_CKPT，"
        "或在 ca_config.model.ckpt 中传入 ckpt 路径。"
    )


def _ca_shape_source_record_from_rve_row(row):
    task_id = row[0]
    username = row[1]
    solver_mode = (row[2] or "surrogate").lower()
    status = row[3] or "done"
    output_dir = row[4] or str(Path(SRX_OUTPUT_ROOT) / (f"{task_id}_damask" if solver_mode == "damask" else f"{task_id}_srxnet"))
    pred_log10_npy = row[5]
    estore_energy_vis = row[6]
    rank_vis = row[7]
    source_type = row[8]
    source_task_id = row[9]
    loading_condition = row[10]
    strain_rate = row[11]
    created_at = row[12]
    current_increment = row[13]
    total_increment = row[14]

    case_dir = None
    if solver_mode == "damask":
        try:
            payload = get_damask_job_payload(task_id, username=username)
            case_dir = payload.get("case_dir") if payload else None
        except Exception:
            case_dir = None

    labels = _ca_shape_find_labels(output_dir, case_dir)
    log10, log10_kind = _ca_shape_find_estore_log10(output_dir, case_dir, pred_log10_npy)
    source_kind = "damask_full" if solver_mode == "damask" else "rve_surrogate"
    return {
        "task_id": task_id,
        "username": username,
        "history_type": "rve",
        "source_kind": source_kind,
        "source_type": source_type or source_kind,
        "source_task_id": source_task_id,
        "solver_mode": solver_mode,
        "status": status,
        "created_at": created_at,
        "display_label": "DAMASK full" if source_kind == "damask_full" else "RVE surrogate",
        "output_dir": str(output_dir) if output_dir else None,
        "case_dir": str(case_dir) if case_dir else None,
        "labels_path": str(labels) if labels else None,
        "estore_log10_path": str(log10) if log10 else None,
        "log10_file": log10_kind,
        "usable": bool(labels and log10 and status == "done"),
        "usable_for_ca_surrogate": bool(labels and log10 and status == "done"),
        "has_labels": bool(labels),
        "has_estore_log10": bool(log10),
        "has_pred_log10": bool(log10_kind == "pred_log10.npy"),
        "has_damask_log10": bool(log10_kind == "E_store_proxy_log10.npy"),
        "estore_energy_vis": estore_energy_vis,
        "rank_vis": rank_vis,
        "loading_condition": loading_condition,
        "strain_rate": strain_rate,
        "current_increment": current_increment,
        "total_increment": total_increment,
    }


def _ca_shape_source_record_from_damask_row(row):
    task_id = row[0]
    username = row[1]
    source_task_id = row[2]
    status = row[3] or "done"
    case_dir = row[4]
    created_at = row[5]
    current_increment = row[6]
    total_increment = row[7]
    output_dir = Path(SRX_OUTPUT_ROOT) / f"{task_id}_damask"
    labels = _ca_shape_find_labels(output_dir, case_dir)
    log10, log10_kind = _ca_shape_find_estore_log10(output_dir, case_dir, None)
    return {
        "task_id": task_id,
        "username": username,
        "history_type": "damask",
        "source_kind": "damask_full",
        "source_type": "damask_full",
        "source_task_id": source_task_id,
        "solver_mode": "damask",
        "status": status,
        "created_at": created_at,
        "display_label": "DAMASK full",
        "output_dir": str(output_dir) if output_dir.exists() else None,
        "case_dir": str(case_dir) if case_dir else None,
        "labels_path": str(labels) if labels else None,
        "estore_log10_path": str(log10) if log10 else None,
        "log10_file": log10_kind,
        "usable": bool(labels and log10 and status == "done"),
        "usable_for_ca_surrogate": bool(labels and log10 and status == "done"),
        "has_labels": bool(labels),
        "has_estore_log10": bool(log10),
        "has_pred_log10": bool(log10_kind == "pred_log10.npy"),
        "has_damask_log10": bool(log10_kind == "E_store_proxy_log10.npy"),
        "current_increment": current_increment,
        "total_increment": total_increment,
    }


def find_ca_shape_sources(username):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    out = []
    try:
        c.execute("""SELECT task_id, username, solver_mode, status, output_dir, pred_log10_npy,
                            estore_energy_vis, rank_vis, source_type, source_task_id,
                            loading_condition, strain_rate, created_at, current_increment, total_increment
                     FROM rve_history
                     WHERE username=? AND status='done'
                     ORDER BY created_at DESC""", (username,))
        for row in c.fetchall():
            out.append(_ca_shape_source_record_from_rve_row(row))
    except Exception:
        pass
    try:
        c.execute("""SELECT task_id, username, source_task_id, status, case_dir, created_at,
                            current_increment, total_increment
                     FROM damask_jobs
                     WHERE username=? AND status='done'
                     ORDER BY created_at DESC""", (username,))
        seen = {x.get("task_id") for x in out}
        for row in c.fetchall():
            if row[0] not in seen:
                out.append(_ca_shape_source_record_from_damask_row(row))
    except Exception:
        pass
    conn.close()
    out.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
    return out


def resolve_ca_shape_source(task_id, username):
    for src in find_ca_shape_sources(username):
        if src.get("task_id") == task_id:
            return src
    return None


def _ca_shape_insert_job(task_id, username, source_task_id, cfg, source, out_dir, log_path):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    target_fraction = 0.99
    try:
        frs = cfg.get("model", {}).get("target_fractions") or cfg.get("target_fractions") or []
        if frs:
            target_fraction = float(frs[-1])
    except Exception:
        pass
    c.execute("""INSERT OR REPLACE INTO ca_jobs
                 (task_id, username, source_rve_task_id, source_reconstruction_task_id,
                  solver_mode, status, stage, stage_label, progress,
                  current_fraction, target_fraction, latest_save_step, raw_size_mb,
                  case_dir, job_dir, raw_out_dir, compact_run_root, compact_case_dir,
                  log_path, params_json, created_at, updated_at)
                 VALUES (?, ?, ?, ?, 'ca_shape_surrogate', 'queued', 'queued', 'Queued CA shape surrogate', 0,
                         0, ?, NULL, NULL, ?, ?, NULL, ?, ?, ?, ?, datetime('now'), datetime('now'))""",
              (task_id, username, source_task_id, source.get("source_task_id"), target_fraction,
               source.get("case_dir"), str(out_dir), str(out_dir), str(out_dir), str(log_path), _ca_shape_json_dumps(cfg)))
    conn.commit()
    conn.close()


def _ca_shape_update_job(task_id, **fields):
    if not fields:
        return
    fields = dict(fields)
    if fields.pop("finished_at", None) == "__NOW__":
        fields["finished_at"] = _ca_shape_now_sql()
    fields["updated_at"] = _ca_shape_now_sql()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    keys = list(fields.keys())
    vals = [fields[k] for k in keys]
    sql = "UPDATE ca_jobs SET " + ", ".join([f"{k}=?" for k in keys]) + " WHERE task_id=?"
    c.execute(sql, vals + [task_id])
    conn.commit()
    conn.close()


def _ca_shape_result_urls(result):
    result = dict(result or {})
    frames = []
    for fr in result.get("frames") or result.get("selected_frames") or []:
        fr = dict(fr)
        fr["overlay_url"] = _ca_shape_url_from_srx_path(fr.get("overlay_path"))
        fr["debug_url"] = _ca_shape_url_from_srx_path(fr.get("debug_path"))
        fr["pred_N_GRAIN_url"] = _ca_shape_url_from_srx_path(fr.get("pred_N_GRAIN_path"))
        fr["pred_post_gb_prob_url"] = _ca_shape_url_from_srx_path(fr.get("pred_post_gb_prob_path"))
        fr["pred_srx_prob_url"] = _ca_shape_url_from_srx_path(fr.get("pred_srx_prob_path"))
        frames.append(fr)
    result["frames"] = frames
    result["selected_frames"] = frames
    result["preview_url"] = frames[0].get("overlay_url") if frames else None
    return result


def get_ca_shape_job_payload(task_id, username=None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    if username:
        c.execute("""SELECT task_id, username, source_rve_task_id, status, stage, stage_label, progress,
                            current_fraction, target_fraction, latest_save_step, case_dir, job_dir,
                            compact_run_root, compact_case_dir, log_path, params_json, result_json,
                            visualizations_json, error, created_at, updated_at, finished_at
                     FROM ca_jobs WHERE task_id=? AND username=?""", (task_id, username))
    else:
        c.execute("""SELECT task_id, username, source_rve_task_id, status, stage, stage_label, progress,
                            current_fraction, target_fraction, latest_save_step, case_dir, job_dir,
                            compact_run_root, compact_case_dir, log_path, params_json, result_json,
                            visualizations_json, error, created_at, updated_at, finished_at
                     FROM ca_jobs WHERE task_id=?""", (task_id,))
    row = c.fetchone()
    conn.close()
    if not row:
        return tasks.get(task_id)
    result = _ca_shape_result_urls(_ca_shape_json_loads(row[16], {}) or {})
    payload = {
        "returncode": 0 if (row[3] == "done") else (1 if row[3] in ("error", "cancelled") else None),
        "done": row[3] in ("done", "error", "cancelled", "cleaned"),
        "task_id": row[0],
        "username": row[1],
        "source_rve_task_id": row[2],
        "solver_mode": "ca_shape_surrogate",
        "status": row[3],
        "stage": row[4],
        "stage_label": row[5],
        "progress": row[6],
        "current_fraction": row[7],
        "target_fraction": row[8],
        "latest_save_step": row[9],
        "case_dir": row[10],
        "job_dir": row[11],
        "compact_run_root": row[12],
        "compact_case_dir": row[13],
        "log_path": row[14],
        "params": _ca_shape_json_loads(row[15], {}) or {},
        "result": result,
        "selected_frames": result.get("selected_frames", []),
        "frames": result.get("frames", []),
        "fraction_curve": result.get("fraction_curve", []),
        "preview_url": result.get("preview_url"),
        "log_tail": _ca_shape_tail(row[14]),
        "error": row[18],
        "created_at": row[19],
        "updated_at": row[20],
        "finished_at": row[21],
    }
    return payload


def do_inference_ca_shape_surrogate(task_id, username, source_task_id, cfg):
    log_path = CA_WEB_JOBS_ROOT / task_id / "ca_shape_surrogate.log"
    try:
        source = resolve_ca_shape_source(source_task_id, username)
        if not source:
            raise FileNotFoundError(f"找不到第二部分来源：{source_task_id}")
        if not source.get("usable_for_ca_surrogate"):
            raise FileNotFoundError(
                "该第二部分结果不能用于 CA surrogate。需要 labels.npy 和 log10 npy。\n"
                f"labels={source.get('labels_path')}\nlog10={source.get('estore_log10_path')}"
            )

        model_cfg = (cfg or {}).get("model", {}) if isinstance(cfg, dict) else {}
        thermal_cfg = (cfg or {}).get("thermal", {}) if isinstance(cfg, dict) else {}
        fractions = model_cfg.get("target_fractions") or (cfg or {}).get("target_fractions") or [0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.99]
        fractions = [float(x) for x in fractions]
        temperature = float(model_cfg.get("temperature", thermal_cfg.get("peak_temperature_c", 1300.0)))
        gb_threshold = float(model_cfg.get("gb_threshold", 0.55))
        min_area = int(float(model_cfg.get("min_area", 8)))
        device = str(model_cfg.get("device", "cuda"))
        target_size = int(float(model_cfg.get("target_size", 256)))
        ckpt = _ca_shape_find_ckpt(model_cfg.get("ckpt"))

        src_output_dir = source.get("output_dir") or source.get("case_dir")
        base_out = Path(src_output_dir) if src_output_dir else (Path(SRX_OUTPUT_ROOT) / f"{source_task_id}_ca_shape")
        out_dir = base_out / f"ca_shape_surrogate_{task_id[:8]}"
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        _ca_shape_insert_job(task_id, username, source_task_id, cfg, source, out_dir, log_path)
        _ca_shape_update_job(task_id, status="running", stage="running", stage_label="Running CA shape surrogate", progress=5, log_tail="")

        cmd = [
            CA_PYTHON_EXE,
            str(CA_SHAPE_INFER_SCRIPT),
            "--ckpt", str(ckpt),
            "--source-dir", str(src_output_dir),
            "--labels", str(source.get("labels_path")),
            "--estore-log10", str(source.get("estore_log10_path")),
            "--out-dir", str(out_dir),
            "--target-fractions", *[str(x) for x in fractions],
            "--temperature", str(temperature),
            "--target-size", str(target_size),
            "--gb-threshold", str(gb_threshold),
            "--min-area", str(min_area),
            "--device", device,
        ]
        _ca_shape_write_text(log_path, "[COMMAND] " + " ".join(cmd))
        p = subprocess.run(cmd, cwd=str(CA_PROJECT_ROOT), text=True, encoding="utf-8", errors="replace", capture_output=True)
        _ca_shape_write_text(log_path, "[STDOUT]\n" + (p.stdout or ""))
        _ca_shape_write_text(log_path, "[STDERR]\n" + (p.stderr or ""))
        if p.returncode != 0:
            raise RuntimeError(f"CA shape surrogate failed, returncode={p.returncode}. See log: {log_path}")

        result_path = out_dir / "ca_shape_surrogate_web_result.json"
        result = _ca_shape_json_loads(result_path.read_text(encoding="utf-8"), {}) if result_path.exists() else {}
        result = _ca_shape_result_urls(result)
        result["source"] = source

        _ca_shape_update_job(
            task_id,
            status="done",
            stage="done",
            stage_label="CA shape surrogate done",
            progress=100,
            current_fraction=float(fractions[-1]) if fractions else 0.99,
            target_fraction=float(fractions[-1]) if fractions else 0.99,
            latest_save_step=len(fractions) - 1,
            result_json=_ca_shape_json_dumps(result),
            visualizations_json=_ca_shape_json_dumps({"frames": result.get("frames", [])}),
            log_tail=_ca_shape_tail(log_path),
            finished_at="__NOW__",
        )
        payload = get_ca_shape_job_payload(task_id, username=username)
        tasks[task_id] = payload
    except Exception as e:
        err = traceback.format_exc()
        try:
            _ca_shape_write_text(log_path, "[ERROR]\n" + err)
        except Exception:
            pass
        _ca_shape_update_job(
            task_id,
            status="error",
            stage="error",
            stage_label="CA shape surrogate failed",
            progress=100,
            error=str(e),
            log_tail=_ca_shape_tail(log_path),
            finished_at="__NOW__",
        )
        tasks[task_id] = {
            "returncode": 1,
            "done": True,
            "task_id": task_id,
            "solver_mode": "ca_shape_surrogate",
            "status": "error",
            "error": str(e),
            "log_tail": _ca_shape_tail(log_path),
        }


@app.route("/ca_shape/source_candidates", methods=["GET"])
def ca_shape_source_candidates():
    username = request.args.get("username")
    if not username:
        return jsonify({"error": "缺少用户名"}), 400
    return jsonify({"returncode": 0, "sources": find_ca_shape_sources(username)})


@app.route("/inference_ca_shape_surrogate", methods=["POST"])
def run_inference_ca_shape_surrogate():
    data = request.get_json(silent=True) or request.form or {}
    username = data.get("username")
    source_task_id = data.get("source_rve_task_id") or data.get("source_task_id")
    cfg_text = data.get("ca_config") or data.get("config") or {}
    if not username:
        return jsonify({"error": "缺少用户名"}), 400
    if not source_task_id:
        return jsonify({"error": "缺少 source_rve_task_id/source_task_id"}), 400
    try:
        cfg = json.loads(cfg_text) if isinstance(cfg_text, str) and cfg_text.strip() else (cfg_text if isinstance(cfg_text, dict) else {})
        task_id = str(uuid.uuid4())
        tasks[task_id] = {
            "returncode": None,
            "done": False,
            "task_id": task_id,
            "solver_mode": "ca_shape_surrogate",
            "status": "queued",
            "stage": "queued",
            "stage_label": "Queued CA shape surrogate",
            "progress": 0,
        }
        threading.Thread(target=do_inference_ca_shape_surrogate, args=(task_id, username, source_task_id, cfg), daemon=True).start()
        return jsonify(tasks[task_id]), 200
    except Exception as e:
        return jsonify({"error": "启动 CA shape surrogate 失败：" + str(e)}), 500


@app.route("/ca_shape_job/<task_id>", methods=["GET"])
def ca_shape_job_detail(task_id):
    username = request.args.get("username")
    payload = get_ca_shape_job_payload(task_id, username=username)
    if not payload:
        return jsonify({"error": "CA shape surrogate 任务不存在或无权限"}), 404
    return jsonify(payload)

@app.route("/ca_output/<path:filename>")
def serve_ca_output(filename):
    return send_from_directory(CA_COMPACT_ROOT, filename)


@app.route("/srx_output/<path:filename>")
def serve_srx_output(filename):
    return send_from_directory(SRX_OUTPUT_ROOT, filename)

@app.route("/packages/<path:filename>")
def serve_packages(filename):
    return send_from_directory(PACKAGE_OUTPUT_ROOT, filename, as_attachment=True)


@app.route("/srx_input/<path:filename>")
def serve_srx_input(filename):
    return send_from_directory(SRX_INPUT_DIR, filename)

if __name__ == "__main__":
    init_db()
    app.run(host="0.0.0.0", port=5000, threaded=True)
