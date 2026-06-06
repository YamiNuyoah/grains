import os
import sys
import time
import re
import subprocess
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
from flask import send_file
from datetime import datetime

try:
    import h5py
    HAS_H5PY = True
except Exception:
    h5py = None
    HAS_H5PY = False

OUTPUT_ROOT = "inference/data/output"
INPUT_DIR = "inference/data/input"
PACKAGE_OUTPUT_ROOT = "inference/data/packages"
SRX_INPUT_DIR = "inference/data/srx_input"
SRX_OUTPUT_ROOT = "inference/data/srx_output"
ESTORE_PACKAGE_ROOT = "inference/data/estore_packages"

# ---------------- DAMASK full simulation integration ----------------
DAMASK_PROJECT_ROOT = Path(os.environ.get("DAMASK_PROJECT_ROOT", str(Path(BASE_DIR) / "damask")))
DAMASK_WEB_JOBS_ROOT = Path(os.environ.get("DAMASK_WEB_JOBS_ROOT", str(DAMASK_PROJECT_ROOT / "web_jobs")))
DAMASK_PYTHON_EXE = os.environ.get("DAMASK_PYTHON_EXE", sys.executable)
DAMASK_PIPELINE_SCRIPT = Path(os.environ.get("DAMASK_PIPELINE_SCRIPT", str(DAMASK_PROJECT_ROOT / "pipeline_from_labels.py")))
DAMASK_PREPARE_SCRIPT = Path(os.environ.get("DAMASK_PREPARE_SCRIPT", str(DAMASK_PROJECT_ROOT / "auto_prepare_damask_inputs_web.py")))
DAMASK_RUN_SCRIPT = Path(os.environ.get("DAMASK_RUN_SCRIPT", str(DAMASK_PROJECT_ROOT / "auto_run_damask.py")))
DAMASK_PLOT_SCRIPT = Path(os.environ.get("DAMASK_PLOT_SCRIPT", str(DAMASK_PROJECT_ROOT / "polt_damask_result.py")))
DAMASK_JOB_POLL_INTERVAL = int(os.environ.get("DAMASK_JOB_POLL_INTERVAL", "5"))


tasks = {}

app = Flask(__name__, static_url_path='/output', static_folder=OUTPUT_ROOT)
CORS(app)

from flask import send_from_directory

BASE_DIR = os.path.dirname(__file__)  # grain_web
DB_PATH = os.path.join(BASE_DIR, "web", "backend", "users.db")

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

        if history_type == "all":
            rows = get_reconstruction_history_rows(username) + get_rve_history_rows(username)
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
    log_tail = tail_text(row[15])
    payload = {
        "task_id": row[0],
        "username": row[1],
        "source_task_id": row[2],
        "solver_mode": "damask",
        "source_type": "history",
        "status": row[3],
        "stage": row[4],
        "stage_label": row[5],
        "progress": row[6] or 0,
        "current_increment": row[7] or 0,
        "total_increment": row[8] or 0,
        "f_out": row[9],
        "f_restart": row[10],
        "case_dir": row[11],
        "job_dir": row[12],
        "pipeline_output_dir": row[13],
        "hdf5_path": row[14],
        "log_path": row[15],
        "params": params,
        "visualizations": visualizations,
        "log_tail": log_tail,
        "error": row[19],
        "created_at": row[20],
        "updated_at": row[21],
        "finished_at": row[22],
        "done": row[3] in ("done", "error", "cancelled"),
        "returncode": 0 if row[3] == "done" else (1 if row[3] == "error" else None),
    }
    payload.update(result_json)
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


def run_damask_process_with_monitor(cmd, task_id, pipeline_output_dir, total_increment, log_path, timeout=0):
    update_damask_job(
        task_id,
        status="running",
        stage="running_damask",
        stage_label="Running DAMASK full simulation",
        progress=55,
        current_increment=0,
        total_increment=total_increment,
        log_tail=tail_text(log_path),
    )

    with open(log_path, "ab") as logf:
        header = f"\n\n========== {datetime.now().isoformat()} | Running DAMASK ==========\nCMD: {' '.join(map(str, cmd))}\n"
        logf.write(header.encode("utf-8", errors="replace"))
        logf.flush()
        proc = subprocess.Popen([str(x) for x in cmd], stdout=logf, stderr=subprocess.STDOUT)

        start = time.time()
        while True:
            ret = proc.poll()
            current_increment, h5_path = read_damask_progress_from_files(pipeline_output_dir)
            if total_increment > 0:
                # DAMASK 阶段占 55%~90%，避免后处理还没完成时显示 100%
                frac = min(max(current_increment / total_increment, 0.0), 1.0)
                progress = 55 + frac * 35
            else:
                progress = 55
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

            if ret is not None:
                break
            if timeout and int(timeout) > 0 and (time.time() - start) > int(timeout):
                proc.terminate()
                proc.wait()
                raise TimeoutError(f"DAMASK run timeout after {timeout}s")
            time.sleep(DAMASK_JOB_POLL_INTERVAL)

    if proc.returncode != 0:
        raise RuntimeError(f"DAMASK failed, returncode={proc.returncode}. See log: {log_path}")


def build_damask_visualizations(output_dir):
    out = Path(output_dir)
    items = {
        "E_store_proxy_density": ("DAMASK E_store Proxy Density", "E_store_proxy_density.npy", "E_store_proxy_density.png", "proxy density"),
        "E_store_proxy_log10": ("log10(DAMASK E_store Proxy)", "E_store_proxy_log10.npy", "E_store_proxy_log10.png", "log10(proxy)"),
        "E_store_proxy_norm01": ("DAMASK E_store Proxy Norm01", "E_store_proxy_norm01.npy", "E_store_proxy_norm01.png", "0-1"),
        "E_store_proxy_hotspot": ("DAMASK Hotspot Probability", "E_store_proxy_hotspot.npy", "E_store_proxy_hotspot.png", "probability"),
        "hotspot": ("DAMASK Hotspot Probability", "E_store_proxy_hotspot.npy", "E_store_proxy_hotspot.png", "probability"),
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

        create_damask_job_record(task_id, username, source_task_id, cfg, case_dir, job_dir, pipeline_output_dir, log_path)
        tasks[task_id] = get_damask_job_payload(task_id) or {"done": False, "solver_mode": "damask"}

        update_damask_job(task_id, status="running", stage="preparing_case", stage_label="Copying labels and pixel size", progress=5)
        recon_files = find_reconstruction_files(source_task_id, username)
        shutil.copy2(recon_files["labels_path"], damask_input_dir / "labels.npy")
        shutil.copy2(recon_files["pixel_size_json"], damask_input_dir / "pixel_size.json")
        with open(job_dir / "damask_config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)

        pixel_size_um = read_pixel_size_json(recon_files["pixel_size_json"])
        pipeline_cfg = cfg.get("pipeline", {})
        run_logged_command(
            [
                DAMASK_PYTHON_EXE,
                DAMASK_PIPELINE_SCRIPT,
                "--labels", damask_input_dir / "labels.npy",
                "--out", pipeline_output_dir,
                "--min-area", int(pipeline_cfg.get("min_area", 20)),
                "--patch-um", float(pipeline_cfg.get("patch_um", 0.213)),
                "--seed", int(pipeline_cfg.get("seed", 42)),
                "--um-per-px", float(pixel_size_um),
                "--zero-mode", pipeline_cfg.get("zero_mode", "fill"),
                "--save-patches",
            ],
            task_id=task_id,
            stage="pipeline_from_labels",
            stage_label="Building geometry feature maps from labels",
            progress=15,
            log_path=log_path,
        )

        run_logged_command(
            [
                DAMASK_PYTHON_EXE,
                DAMASK_PREPARE_SCRIPT,
                "--root", job_dir,
                "--config-json", job_dir / "damask_config.json",
                "--zero-mode", "auto",
            ],
            task_id=task_id,
            stage="preparing_damask_inputs",
            stage_label="Generating polycrystal.vti, material.yaml, load.yaml and numerics.yaml",
            progress=35,
            log_path=log_path,
        )

        run_cfg = cfg.get("run", {})
        total_increment = damask_total_increment(cfg)
        run_damask_process_with_monitor(
            [
                DAMASK_PYTHON_EXE,
                DAMASK_RUN_SCRIPT,
                "--root", job_dir,
                "--parallel", int(run_cfg.get("parallel", 1)),
                "--restart", str(run_cfg.get("restart", "none")),
                "--timeout", int(run_cfg.get("timeout", 0)),
            ],
            task_id=task_id,
            pipeline_output_dir=pipeline_output_dir,
            total_increment=total_increment,
            log_path=log_path,
            timeout=int(run_cfg.get("timeout", 0)),
        )

        update_damask_job(task_id, status="running", stage="postprocessing", stage_label="Exporting DAMASK stored-energy proxy fields", progress=93, log_tail=tail_text(log_path))
        run_logged_command(
            [
                DAMASK_PYTHON_EXE,
                DAMASK_PLOT_SCRIPT,
                "--case-dir", case_dir,
                "--out-dir", output_dir,
            ],
            task_id=task_id,
            stage="postprocessing",
            stage_label="Exporting DAMASK stored-energy proxy fields",
            progress=95,
            log_path=log_path,
        )

        visualizations = build_damask_visualizations(output_dir)
        stats = calc_npy_stats(output_dir / "E_store_proxy_density.npy")
        result_payload = {
            "task_id": task_id,
            "done": True,
            "returncode": 0,
            "solver_mode": "damask",
            "source_type": "history",
            "source_task_id": source_task_id,
            "status": "done",
            "stage": "done",
            "stage_label": "DAMASK simulation finished",
            "progress": 100,
            "current_increment": total_increment,
            "total_increment": total_increment,
            "visualizations": visualizations,
            "vis": visualizations.get("E_store_proxy_density", {}).get("url"),
            "estore_energy_vis": visualizations.get("E_store_proxy_density", {}).get("url"),
            "log10_vis": visualizations.get("E_store_proxy_log10", {}).get("url"),
            "rank_vis": visualizations.get("E_store_proxy_norm01", {}).get("url"),
            "hotspot_vis": visualizations.get("hotspot", {}).get("url") or visualizations.get("E_store_proxy_hotspot", {}).get("url") or visualizations.get("E_store_proxy_raw", {}).get("url"),
            "estore_energy": visualizations.get("E_store_proxy_density", {}).get("npy_url"),
            "pred": visualizations.get("E_store_proxy_log10", {}).get("npy_url"),
            "pred_low": visualizations.get("E_store_proxy_norm01", {}).get("npy_url"),
            "pred_res": visualizations.get("hotspot", {}).get("npy_url") or visualizations.get("E_store_proxy_hotspot", {}).get("npy_url") or visualizations.get("E_store_proxy_raw", {}).get("npy_url"),
            "pred_mean": stats.get("mean"),
            "pred_std": stats.get("std"),
            "pred_min": stats.get("min"),
            "pred_max": stats.get("max"),
            "shape": stats.get("shape") or [],
            "log_tail": tail_text(log_path),
        }

        tasks[task_id] = result_payload
        update_damask_job(
            task_id,
            status="done",
            stage="done",
            stage_label="DAMASK simulation finished",
            progress=100,
            current_increment=total_increment,
            total_increment=total_increment,
            result_json=safe_json_dumps(result_payload),
            visualizations_json=safe_json_dumps(visualizations),
            log_tail=tail_text(log_path),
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
            sample_dir=case_dir,
            output_dir=output_dir,
            input_zip_path=None,
            solver_mode="damask",
            status="done",
            stage="done",
            stage_label="DAMASK simulation finished",
            progress=100,
            current_increment=total_increment,
            total_increment=total_increment,
            job_dir=job_dir,
            params=cfg,
            log_tail=tail_text(log_path),
        )

    except Exception as e:
        err = str(e)
        tasks[task_id] = {
            "task_id": task_id,
            "done": True,
            "returncode": 1,
            "solver_mode": "damask",
            "status": "error",
            "stage": "error",
            "stage_label": "DAMASK simulation failed",
            "error": err,
            "log_tail": tail_text(log_path),
        }
        try:
            update_damask_job(
                task_id,
                status="error",
                stage="error",
                stage_label="DAMASK simulation failed",
                error=err,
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
                status="error",
                stage="error",
                stage_label="DAMASK simulation failed",
                progress=0,
                current_increment=0,
                total_increment=damask_total_increment(cfg),
                job_dir=job_dir,
                params=cfg,
                log_tail=tail_text(log_path),
                error=err,
            )
        except Exception:
            pass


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
    username = request.args.get("username")
    payload = get_damask_job_payload(task_id, username=username)
    if not payload:
        return jsonify({"error": "DAMASK 任务不存在或无权限"}), 404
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
    app.run(host="127.0.0.1", port=5000, threaded=True)
