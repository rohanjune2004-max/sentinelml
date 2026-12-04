"""/ingest/commands: validation, auth, dashboard state, and commands are never executed."""
import asyncio
import json
import os
import subprocess

import pytest

from sentinel.app import create_app
from sentinel.ml import command_corpus as corpus
from sentinel.pipeline import Pipeline
from sentinel.store import Store

KIND = (b"content-type", b"application/json")
KEY = (b"x-api-key", b"k")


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


def post(app, body, headers=(KIND, KEY)):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    return call(app, "POST", "/ingest/commands", data, headers)


async def wait_for(app, predicate, timeout=30):
    for _ in range(int(timeout / 0.1)):
        state = json.loads((await call(app, "GET", "/api/state"))[1])
        if predicate(state):
            return state
        await asyncio.sleep(0.1)
    raise AssertionError("condition not reached")


def test_validation_and_auth(tmp_path):
    async def main():
        app = create_app(db_path=tmp_path / "c.db", simulate=False, api_key="k")
        async with app.router.lifespan_context(app):
            good = {"commands": [{"command": "ls -la", "host": "web01", "user": "dev"}]}
            assert (await post(app, good, headers=(KIND,)))[0] == 401
            assert (await post(app, good, headers=(KIND, (b"x-api-key", b"wrong"))))[0] == 401
            assert (await post(app, good, headers=(KEY,)))[0] == 415
            assert (await post(app, b"{bad"))[0] == 400
            assert (await post(app, b" " * 600_000))[0] == 413
            for bad in ({}, {"commands": []}, {"commands": "ls"}, {"commands": [{"command": ""}]},
                        {"commands": [{"command": 5}]}, {"commands": [{"command": "x" * 4001}]},
                        {"commands": [{"command": "ls", "host": 3}]}, {"commands": ["ls"]},
                        {"commands": [{"command": "ls"}] * 501}):
                assert (await post(app, bad))[0] == 422, bad
            assert (await post(app, good))[0] == 202
    asyncio.run(main())


def test_flagged_commands_reach_dashboard_state(tmp_path):
    hidden = corpus.obfuscated(5, 11, "hex_printf", test_payloads=True)
    ordinary = ["ls -la /var/log", "git status", "systemctl restart nginx"]

    async def main():
        app = create_app(db_path=tmp_path / "d.db", simulate=False, api_key="")
        async with app.router.lifespan_context(app):
            entries = [{"command": c, "host": "web01"} for c in ordinary + hidden]
            assert (await post(app, {"commands": entries}, headers=(KIND,)))[0] == 202
            state = await wait_for(app, lambda s: s["command_stats"]["checked"] == 8)
            flagged = [c["command"] for c in state["commands"]]
            assert state["command_stats"]["flagged"] == len(flagged)
            assert set(flagged) <= set(hidden) and len(flagged) >= 4
            first = state["commands"][0]
            assert {"id", "ts", "command", "host", "user", "score", "is_anomaly", "votes", "reasons"} <= set(first)
    asyncio.run(main())


def test_submitted_commands_are_never_executed(tmp_path, monkeypatch):
    marker = tmp_path / "executed"

    def refuse(*args, **kwargs):
        raise AssertionError("a submitted command was executed")

    for name in ("system", "popen", "execv", "execvp", "execl", "spawnv", "posix_spawn"):
        if hasattr(os, name):
            monkeypatch.setattr(os, name, refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    commands = [f"touch {marker}", f"$(touch {marker})", f"`touch {marker}`", f"echo x > {marker}; sh -c 'touch {marker}'"]
    store = Store(tmp_path / "e.db")
    from sentinel.ml.commands import CommandAnomalyDetector
    pipe = Pipeline(store, lambda e: None, command_detector=CommandAnomalyDetector.train(seed=0))
    pipe.add_commands([{"command": c, "host": "", "user": ""} for c in commands])
    assert pipe.command_stats["checked"] == len(commands)
    assert not marker.exists()
    store.close()
