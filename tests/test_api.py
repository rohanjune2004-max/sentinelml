import time

import pytest
from sentinel.app import create_app
from sentinel.pipeline import Pipeline
from sentinel.store import Store
from sentinel.ml.simulator import SCENARIOS, Simulator


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_fault_opens_diagnosed_incident_and_it_resolves(tmp_path, scenario):
    store, events = Store(tmp_path / "t.db"), []
    pipe, sim = Pipeline(store, events.append), Simulator(seed=7)

    def run(n):
        for _ in range(n):
            step = sim.step()
            pipe.add_logs(step["logs"])
            pipe.add_metrics(step["metrics"])

    run(150)
    start = time.time()
    sim.start(scenario)
    run(80)
    found = [i for i in store.recent("incidents", 50) if i["started_at"] >= start]
    assert found and any(i["matches"] and i["clusters"] for i in found)
    sim.start("normal")
    run(300)
    assert all(i["status"] == "resolved" for i in store.recent("incidents", 50) if i["started_at"] >= start)


def test_api_validation_and_simulator_rules(tmp_path, monkeypatch):
    """Drive the ASGI app directly, so no HTTP client library is needed."""
    import asyncio
    import json

    async def call(app, path, body=b"", headers=()):
        sent = []
        scope = {"type": "http", "method": "POST", "path": path, "query_string": b"", "root_path": "",
                 "headers": [(b"host", b"localhost"), *headers]}

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            sent.append(message)

        await app(scope, receive, send)
        return sent[0]["status"]

    async def main():
        app = create_app(db_path=tmp_path / "a.db", simulate=False, api_key="")
        async with app.router.lifespan_context(app):
            kind = [(b"content-type", b"application/json")]
            good = {"cpu": 40, "memory": 50, "latency_ms": 100, "error_rate": 1, "rps": 200}
            assert await call(app, "/ingest/metrics", json.dumps(good).encode(), kind) == 202
            for bad in ({**good, "cpu": 101}, {**good, "cpu": True}, {**good, "cpu": "40"}):
                assert await call(app, "/ingest/metrics", json.dumps(bad).encode(), kind) == 422
            assert await call(app, "/api/simulate/db_lockup", headers=[(b"x-sentinel", b"1")]) == 409

    asyncio.run(main())
