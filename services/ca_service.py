import os
import subprocess
from pathlib import Path
from flask import Flask, request, jsonify

app = Flask(__name__)

CA_PROJECT_ROOT = Path(os.environ.get("CA_PROJECT_ROOT", "/app/CA"))
CA_SCRIPT = Path(os.environ.get("CA_SCRIPT", str(CA_PROJECT_ROOT / "single_case_hdf5_to_ca_master.py")))
CA_MESCA_ROOT = Path(os.environ.get("CA_MESCA_ROOT", str(CA_PROJECT_ROOT / "mesca-main")))
CA_BASE_CONFIG = Path(os.environ.get("CA_BASE_CONFIG", str(CA_MESCA_ROOT / "configs" / "calculation.json")))
CA_RAW_ROOT = Path(os.environ.get("CA_RAW_ROOT", "/data/CA/web_raw"))
CA_COMPACT_ROOT = Path(os.environ.get("CA_COMPACT_ROOT", "/data/CA/web_compact"))
CA_PYTHON_EXE = os.environ.get("CA_PYTHON_EXE", "python")


def run_cmd(cmd):
    cmd = [str(x) for x in cmd]
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stdout)
    return proc.stdout


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"ok": True, "service": "ca"})


@app.route("/run", methods=["POST"])
def run_ca():
    data = request.get_json()

    task_id = data["task_id"]
    case_dir = Path(data["case_dir"])
    method = data.get("method", f"web_ca_{task_id[:8]}")
    cfg = data.get("ca_config") or {}
    runtime = cfg.get("runtime", {})
    thermal = cfg.get("thermal", {})

    peak_temperature_c = float(thermal.get("peak_temperature_c", 950.0))
    peak_temperature_k = peak_temperature_c + 273.15

    cmd = [
        CA_PYTHON_EXE,
        CA_SCRIPT,
        "--case-dir", case_dir,
        "--mesca-root", CA_MESCA_ROOT,
        "--base-config", CA_BASE_CONFIG,
        "--out-root", CA_RAW_ROOT,
        "--compact-root", CA_COMPACT_ROOT,
        "--method", method,
        "--fraction-interval", runtime.get("fraction_interval", 0.0025),
        "--stop-fraction", runtime.get("stop_fraction", 0.99),
        "--result-output-frequency", runtime.get("result_output_frequency", 10),
        "--max-output-steps", runtime.get("max_output_steps", 10000),
        "--total-time", runtime.get("total_time", 10000000000),
        "--temperature", peak_temperature_k,
        "--python-exe", CA_PYTHON_EXE,
        "--progress-interval", runtime.get("progress_interval", 30),
    ]

    if bool(runtime.get("cleanup_original", True)):
        cmd.append("--cleanup-original")

    log = run_cmd(cmd)

    return jsonify({
        "returncode": 0,
        "task_id": task_id,
        "method": method,
        "log_tail": log[-4000:],
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8003)