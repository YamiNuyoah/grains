import sqlite3
from pathlib import Path

DB_PATH = Path(r"D:\code\grain_web\web\backend\users.db")

if not DB_PATH.exists():
    raise FileNotFoundError(f"数据库不存在: {DB_PATH}")

conn = sqlite3.connect(DB_PATH)
c = conn.cursor()

# 查看当前有哪些表
c.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = {row[0] for row in c.fetchall()}

print("当前数据库表：", tables)

# 只清空推理历史，不删除用户账号
if "inference_history" in tables:
    c.execute("DELETE FROM inference_history")
    print("已清空 inference_history")
else:
    print("没有找到 inference_history 表，跳过")

# 重置自增 ID
if "sqlite_sequence" in tables:
    c.execute("DELETE FROM sqlite_sequence WHERE name=?", ("inference_history",))
    print("已重置 inference_history 自增序号")

conn.commit()
conn.close()

print("数据库历史记录清理完成")