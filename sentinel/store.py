"""SQLite persistence for points, logs, incidents and flagged commands, through SQLAlchemy Core.

The schema matches the earlier sqlite3 version (id INTEGER PRIMARY KEY, body TEXT),
so existing database files keep working.
"""
import json
from pathlib import Path

from sqlalchemy import Column, Integer, MetaData, Table, Text, create_engine, delete, func, insert, select, update
from sqlalchemy.pool import StaticPool

KEEP = 20_000  # newest rows kept per stream table

metadata = MetaData()
TABLES = {
    name: Table(name, metadata, Column("id", Integer, primary_key=True), Column("body", Text, nullable=False))
    for name in ("points", "logs", "incidents", "commands")
}


class Store:
    def __init__(self, path):
        if str(path) == ":memory:":
            # One shared connection, or each checkout would see a fresh empty database.
            self.engine = create_engine("sqlite://", poolclass=StaticPool,
                                        connect_args={"check_same_thread": False})
        else:
            self.engine = create_engine(f"sqlite:///{Path(path)}", connect_args={"check_same_thread": False})
        metadata.create_all(self.engine)

    def close(self):
        self.engine.dispose()

    def add(self, table, body):
        t = TABLES[table]
        with self.engine.begin() as conn:
            row_id = conn.execute(insert(t).values(body=json.dumps(body))).inserted_primary_key[0]
            if table != "incidents":
                conn.execute(delete(t).where(t.c.id <= row_id - KEEP))
        return row_id

    def save(self, table, body):
        """Overwrite the row whose id is body["id"]."""
        t = TABLES[table]
        with self.engine.begin() as conn:
            conn.execute(update(t).where(t.c.id == body["id"]).values(body=json.dumps(body)))

    def save_incident(self, incident):
        self.save("incidents", incident)

    def recent(self, table, limit):
        t = TABLES[table]
        with self.engine.connect() as conn:
            rows = conn.execute(select(t.c.body).order_by(t.c.id.desc()).limit(limit)).scalars().all()
        return [json.loads(r) for r in reversed(rows)]

    def incident(self, incident_id):
        t = TABLES["incidents"]
        with self.engine.connect() as conn:
            body = conn.execute(select(t.c.body).where(t.c.id == incident_id)).scalar_one_or_none()
        return json.loads(body) if body else None

    def points_between(self, start_ts, end_ts, limit=600):
        t = TABLES["points"]
        ts = func.json_extract(t.c.body, "$.ts")
        with self.engine.connect() as conn:
            rows = conn.execute(select(t.c.body).where(ts.between(start_ts, end_ts))
                                .order_by(t.c.id).limit(limit)).scalars().all()
        return [json.loads(r) for r in rows]
