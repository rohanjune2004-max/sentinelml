"""SQLite persistence for points, logs and incidents."""
import json
import sqlite3

KEEP = 20_000  # newest rows kept per stream table


class Store:
    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        for table in ("points", "logs", "incidents"):
            self.db.execute(f"CREATE TABLE IF NOT EXISTS {table}(id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
        self.db.commit()

    def add(self, table, body):
        with self.db:
            row_id = self.db.execute(f"INSERT INTO {table}(body) VALUES (?)", (json.dumps(body),)).lastrowid
            if table != "incidents":
                self.db.execute(f"DELETE FROM {table} WHERE id <= ?", (row_id - KEEP,))
        return row_id

    def save_incident(self, incident):
        with self.db:
            self.db.execute("UPDATE incidents SET body = ? WHERE id = ?",
                            (json.dumps(incident), incident["id"]))

    def recent(self, table, limit):
        rows = self.db.execute(f"SELECT body FROM {table} ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [json.loads(r[0]) for r in reversed(rows)]

    def incident(self, incident_id):
        row = self.db.execute("SELECT body FROM incidents WHERE id = ?", (incident_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def points_between(self, start_ts, end_ts, limit=600):
        rows = self.db.execute(
            "SELECT body FROM points WHERE json_extract(body, '$.ts') BETWEEN ? AND ? ORDER BY id LIMIT ?",
            (start_ts, end_ts, limit)).fetchall()
        return [json.loads(r[0]) for r in rows]
