"""HTTP API, background stream processor, SSE and static dashboard."""
import asyncio
import contextlib
import json
import math
import os
import secrets
from pathlib import Path

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .ml import evaluate
from .ml.simulator import METRICS, SCENARIOS, Simulator
from .pipeline import Pipeline
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "web/dist"
MAX_BODY = 512 * 1024
LEVELS = {"INFO", "WARN", "ERROR"}
LIMITS = {"cpu": 100, "memory": 100, "error_rate": 100}


def create_app(db_path=None, simulate=True, interval=1.0, api_key=None):
    api_key = api_key if api_key is not None else os.environ.get("SENTINEL_API_KEY", "")
    db_path = db_path or os.environ.get("SENTINEL_DB", "sentinel.db")
    hosts = os.environ.get("SENTINEL_HOSTS", "127.0.0.1,localhost").split(",")
    listeners = set()
    state = {}

    def publish(event):
        data = json.dumps(event)
        for queue in listeners:
            if queue.full():
                queue.get_nowait()  # slow client: drop its oldest event
            queue.put_nowait(data)

    def authorise(request):
        if api_key and not secrets.compare_digest(
                request.headers.get("x-api-key", "").encode(), api_key.encode()):
            raise HTTPException(401, "missing or wrong x-api-key")

    async def read_json(request):
        if not request.headers.get("content-type", "").startswith("application/json"):
            raise HTTPException(415, "send application/json")
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY:
                raise HTTPException(413, "body too large")
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            raise HTTPException(400, "invalid JSON")
        if not isinstance(data, dict):
            raise HTTPException(422, "expected a JSON object")
        return data

    def enqueue(kind, payload):
        try:
            state["inbox"].put_nowait((kind, payload, "api"))
        except asyncio.QueueFull:
            raise HTTPException(503, "ingest queue full, retry later")
        return JSONResponse({"queued": True}, 202)

    def pause_simulator():
        # Real and simulated data must not share one detector history.
        if not state["external"]:
            state["external"] = True
            # Drop queued simulator items; visit each item exactly once.
            for _ in range(state["inbox"].qsize()):
                kind, payload, source = state["inbox"].get_nowait()
                if source != "sim":
                    state["inbox"].put_nowait((kind, payload, source))
            state["pipeline"].detector.reset()

    async def ingest_metrics(request):
        authorise(request)
        data = await read_json(request)
        try:
            if any(type(data[m]) not in (int, float) for m in METRICS):
                raise ValueError
            row = {m: float(data[m]) for m in METRICS}
            if not all(math.isfinite(v) and 0 <= v <= LIMITS.get(m, 1e9) for m, v in row.items()):
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            raise HTTPException(422, f"need numbers in range (percentages 0-100): {', '.join(METRICS)}")
        response = enqueue("metrics", row)
        pause_simulator()
        return response

    async def ingest_logs(request):
        authorise(request)
        logs = (await read_json(request)).get("logs")
        if not isinstance(logs, list) or not 0 < len(logs) <= 500:
            raise HTTPException(422, "logs must be a list of 1 to 500 entries")
        clean = []
        for item in logs:
            if not (isinstance(item, dict) and item.get("level") in LEVELS
                    and isinstance(item.get("service"), str) and isinstance(item.get("message"), str)):
                raise HTTPException(422, "each log needs level (INFO|WARN|ERROR), service, message")
            clean.append({"level": item["level"], "service": item["service"][:80],
                          "message": item["message"][:2000]})
        response = enqueue("logs", clean)
        pause_simulator()
        return response

    async def simulate_scenario(request):
        authorise(request)
        # Custom header: browsers cannot send it cross-site without a CORS preflight.
        if request.headers.get("x-sentinel") != "1":
            raise HTTPException(403, "missing x-sentinel header")
        name = request.path_params["name"]
        if name != "normal" and name not in SCENARIOS:
            raise HTTPException(404, "unknown scenario")
        if not simulate:
            raise HTTPException(409, "simulator is disabled (SENTINEL_SIMULATE=0)")
        if state["external"]:  # switch back from external data
            state["external"] = False
            state["pipeline"].detector.reset()
        state["sim"].start(name)
        return JSONResponse({"scenario": name})

    async def current(request):
        return JSONResponse({"points": state["store"].recent("points", 300),
                             "incidents": state["store"].recent("incidents", 50)[::-1],
                             "clusters": state["pipeline"].clusters})

    async def replay(request):
        incident = state["store"].incident(request.path_params["incident_id"])
        if not incident:
            raise HTTPException(404, "no such incident")
        end = incident["ended_at"] or float("inf")
        points = state["store"].points_between(incident["started_at"] - 20, min(end, 1e12))
        return JSONResponse({"incident": incident, "points": points})

    async def evaluation(request):
        task = state.get("evaluation")
        if task is None or (task.done() and task.exception()):
            task = state["evaluation"] = asyncio.create_task(asyncio.to_thread(evaluate.run))
        if not task.done():
            return JSONResponse({"status": "running"}, 202)
        return JSONResponse(task.result())

    async def stream(request):
        if len(listeners) >= 50:
            raise HTTPException(503, "too many stream clients")
        queue = asyncio.Queue(maxsize=200)
        listeners.add(queue)

        async def events():
            try:
                yield ": connected\n\n"
                while True:
                    try:
                        yield f"data: {await asyncio.wait_for(queue.get(), 15)}\n\n"
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                listeners.discard(queue)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"cache-control": "no-cache"})

    async def process():
        while True:
            kind, payload, _ = await state["inbox"].get()
            try:
                if kind == "metrics":
                    state["pipeline"].add_metrics(payload)
                else:
                    state["pipeline"].add_logs(payload)
            except Exception:  # one bad batch must not stop the stream
                import logging
                logging.getLogger("sentinel").exception("failed to process %s", kind)
            await asyncio.sleep(0)

    async def feed():
        while True:
            if not state["external"]:
                step = state["sim"].step()
                for kind in ("logs", "metrics"):
                    if not state["inbox"].full():
                        state["inbox"].put_nowait((kind, step[kind], "sim"))
            await asyncio.sleep(interval)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        state["store"] = Store(db_path)
        state["pipeline"] = Pipeline(state["store"], publish)
        state["sim"] = Simulator(seed=1234)
        state["inbox"] = asyncio.Queue(maxsize=1000)
        state["external"] = False
        tasks = [asyncio.create_task(process())]
        if simulate:
            tasks.append(asyncio.create_task(feed()))
        yield
        for task in tasks:
            task.cancel()
        state["store"].db.close()

    routes = [
        Route("/ingest/metrics", ingest_metrics, methods=["POST"]),
        Route("/ingest/logs", ingest_logs, methods=["POST"]),
        Route("/api/simulate/{name}", simulate_scenario, methods=["POST"]),
        Route("/api/state", current),
        Route("/api/stream", stream),
        Route("/api/evaluation", evaluation),
        Route("/api/incidents/{incident_id:int}/replay", replay),
    ]
    if DIST.is_dir():
        routes.append(Mount("/", StaticFiles(directory=DIST, html=True)))
    else:
        routes.append(Route("/", lambda r: PlainTextResponse("Build the dashboard: cd web && npm run build")))
    return Starlette(routes=routes, lifespan=lifespan,
                     middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=hosts)])


def main():
    import uvicorn
    host = os.environ.get("SENTINEL_BIND", "127.0.0.1")
    uvicorn.run(create_app(simulate=os.environ.get("SENTINEL_SIMULATE", "1") == "1"),
                host=host, port=int(os.environ.get("PORT", "8000")), timeout_graceful_shutdown=2)


if __name__ == "__main__":
    main()
