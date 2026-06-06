import os
import sqlite3

BASE_DIR = os.path.dirname(__file__)  # 当前就是 web/backend
DB_PATH = os.path.join(BASE_DIR, "users.db")


def init_db():
    os.makedirs(os.path.join(BASE_DIR, "web", "backend"), exist_ok=True)  # 确保目录存在
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # 用户表
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL UNIQUE,
        email TEXT,
        password_hash TEXT NOT NULL
    );""")

    # 推理历史表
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
    );""")

    conn.commit()
    conn.close()

def save_inference(task_id, username, input_image, label_image, prob_image,
                   grain_count, mean_diameter, pixel_size):
    try:
        print("Saving inference to DB_PATH =", DB_PATH)  # 确认路径
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("""INSERT INTO inference_history 
                     (task_id, username, input_image, label_image, prob_image, grain_count, mean_diameter, pixel_size, created_at) 
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))""",
                  (task_id, username, input_image, label_image, prob_image,
                   grain_count, mean_diameter, pixel_size))
        conn.commit()
        conn.close()
    except Exception as e:
        print("Error saving inference:", e)
        raise

def get_history_list(username):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT task_id, created_at, grain_count, mean_diameter, pixel_size,
                        label_image, prob_image, input_image
                 FROM inference_history
                 WHERE username=? ORDER BY created_at DESC""", (username,))
    rows = c.fetchall()
    conn.close()
    return [dict(zip(
        ["task_id","created_at","grain_count","mean_diameter","pixel_size",
         "label_image","prob_image","input_image"], row)) for row in rows]

def get_history_detail(task_id, username):
    """获取某个推理任务的详细信息（按用户过滤）"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""SELECT task_id, username, input_image, label_image, prob_image,
                        grain_count, mean_diameter, pixel_size, created_at 
                 FROM inference_history 
                 WHERE task_id=? AND username=?""", (task_id, username))
    row = c.fetchone()
    conn.close()
    if not row:
        return None
    return {
        "task_id": row[0],
        "username": row[1],
        "input_image": row[2],
        "label_image": row[3],
        "prob_image": row[4],
        "grain_count": row[5],
        "mean_diameter_um": row[6],
        "pixel_size_um": row[7],
        "created_at": row[8]
    }

