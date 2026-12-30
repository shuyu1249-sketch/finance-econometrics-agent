"""测试辅助：插入一条 queued 状态任务，模拟“重启前没跑完”的任务。"""

import datetime
import sqlite3

DB = r"D:\大三\金融计量学\金融计量学多模型Agent\houduan\data\app.db"
con = sqlite3.connect(DB)
now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
con.execute(
    "insert or replace into experiments "
    "(experiment_id, owner_user_id, status, question_text, models_json, options_json, error, created_at, event_seq) "
    "values (?, ?, ?, ?, ?, ?, ?, ?, ?)",
    ("EXP20261219-9001", 1, "queued", "重启中断测试", "[]", "{}", "", now, 0),
)
con.commit()
print("inserted EXP20261219-9001 as queued")
