import sqlite3

# 清空 users.db 的 users 表
conn = sqlite3.connect("C:/Users/Yamiv/Desktop/grain_web/web/backend/users.db")
c = conn.cursor()
c.execute("DELETE FROM users;")
conn.commit()
conn.close()

# 清空 users_history.db 的 inference_history 表
conn = sqlite3.connect("C:/Users/Yamiv/Desktop/grain_web/web/backend/users_history.db")
c = conn.cursor()
c.execute("DELETE FROM inference_history;")
conn.commit()
conn.close()
