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


def test_routes_and_error_codes(tmp_path):
    import asyncio
    import json

    async def call(app, method, path, body=b"", headers=()):
        sent = []
        scope = {"type": "http", "method": method, "path": path, "query_string": b"", "root_path": "",
                 "headers": [(b"host", b"localhost"), *headers]}

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            sent.append(message)

        await app(scope, receive, send)
        payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        return sent[0]["status"], payload

    async def main():
        app = create_app(db_path=tmp_path / "b.db", simulate=False, api_key="k")
        async with app.router.lifespan_context(app):
            kind = (b"content-type", b"application/json")
            key = (b"x-api-key", b"k")
            assert (await call(app, "POST", "/ingest/logs", b"{}", [kind]))[0] == 401
            assert (await call(app, "POST", "/ingest/logs", b"{}", [key]))[0] == 415
            assert (await call(app, "POST", "/ingest/logs", b"{bad", [kind, key]))[0] == 400
            assert (await call(app, "POST", "/ingest/logs", b" " * 600_000, [kind, key]))[0] == 413
            logs = {"logs": [{"level": "ERROR", "service": "db", "message": "timeout"}]}
            assert (await call(app, "POST", "/ingest/logs", json.dumps(logs).encode(), [kind, key]))[0] == 202
            assert (await call(app, "POST", "/api/simulate/nope", headers=[key, (b"x-sentinel", b"1")]))[0] == 404
            assert (await call(app, "POST", "/api/simulate/normal", headers=[key]))[0] == 403
            status, body = await call(app, "GET", "/api/state")
            assert status == 200 and set(json.loads(body)) == {"points", "incidents", "clusters", "commands", "command_stats"}
            assert (await call(app, "GET", "/api/incidents/999/replay"))[0] == 404
            # A Host header outside SENTINEL_HOSTS is refused.
            sent = []
            scope = {"type": "http", "method": "GET", "path": "/api/state", "query_string": b"",
                     "root_path": "", "headers": [(b"host", b"evil.example")]}

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(message):
                sent.append(message)

            await app(scope, receive, send)
            assert sent[0]["status"] == 400

    asyncio.run(main())


def test_store_round_trip_and_trim(tmp_path, monkeypatch):
    import sentinel.store as store_mod
    monkeypatch.setattr(store_mod, "KEEP", 3)
    for path in (tmp_path / "s.db", ":memory:"):
        s = Store(path)
        for i in range(5):
            s.add("points", {"ts": float(i)})
        assert [p["ts"] for p in s.recent("points", 10)] == [2.0, 3.0, 4.0]
        assert [p["ts"] for p in s.points_between(3, 4)] == [3.0, 4.0]
        iid = s.add("incidents", {"status": "open"})
        s.save_incident({"id": iid, "status": "resolved"})
        assert s.incident(iid)["status"] == "resolved" and s.incident(iid + 1) is None
        s.close()
