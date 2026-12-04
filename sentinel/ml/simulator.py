"""Synthetic service telemetry: metrics plus logs, with injectable faults.

One step is one second of a small web service. Each fault changes the metrics
in its own way and emits its own log lines, so faults are distinguishable
("contrastive"). Some vocabulary overlaps on purpose (e.g. "timeout" shows up
in both db_lockup and latency_spike), and the background noise contains benign
WARN/ERROR lines, so neither detection nor retrieval is trivially easy.
"""
import math

import numpy as np

METRICS = ("cpu", "memory", "latency_ms", "error_rate", "rps")
SCENARIOS = ("memory_leak", "db_lockup", "traffic_spike", "latency_spike", "cascading_500")

SERVICES = ("web", "api", "orders", "payments", "inventory")

# Background lines: mostly INFO, a few benign WARN/ERROR that happen in healthy systems.
BACKGROUND = [
    ("INFO", "GET /api/orders/{id} 200 {ms}ms"),
    ("INFO", "POST /api/cart/{id}/items 201 {ms}ms"),
    ("INFO", "user {id} logged in from {ip}"),
    ("INFO", "cache hit ratio {ratio}"),
    ("INFO", "health check ok"),
    ("INFO", "scheduled job cleanup_sessions finished in {ms}ms"),
    ("WARN", "deprecated config key 'timeout_ms' used, prefer 'timeout'"),
    ("WARN", "slow request {big}ms GET /api/reports/export"),
    ("ERROR", "client {ip} disconnected before response was sent"),
    ("ERROR", "failed to send metrics to statsd at {ip}:8125: connection refused"),
]
BACKGROUND_WEIGHTS = np.array([30, 15, 10, 6, 10, 3, 2, 2, 1.5, 1.0])
BACKGROUND_WEIGHTS = BACKGROUND_WEIGHTS / BACKGROUND_WEIGHTS.sum()

FAULT_LOGS = {
    "memory_leak": [
        ("WARN", "orders", "GC pause {big}ms in old generation, heap {pct}% used"),
        ("WARN", "orders", "heap usage {pct}% exceeds 85% of max heap"),
        ("ERROR", "orders", "java.lang.OutOfMemoryError: Java heap space in worker {id}"),
        ("INFO", "orders", "allocated {id} new session objects, cache size growing"),
    ],
    "db_lockup": [
        ("ERROR", "orders", "lock wait timeout exceeded; try restarting transaction (txn {id})"),
        ("WARN", "api", "database connection pool exhausted (50/50 active), waiting {ms}ms"),
        ("WARN", "orders", "slow query {big}ms: UPDATE orders SET status = ? WHERE id = ?"),
        ("ERROR", "orders", "deadlock detected on table orders, rolling back txn {id}"),
    ],
    "traffic_spike": [
        ("WARN", "web", "rate limiter rejecting requests from {ip}"),
        ("INFO", "web", "autoscaler scaling web from {n} to {n2} replicas"),
        ("WARN", "web", "request queue depth {big} exceeds high watermark"),
        ("INFO", "web", "incoming connections {big} per second, above forecast"),
    ],
    "latency_spike": [
        ("WARN", "payments", "upstream payments-gateway responded in {big}ms (timeout 2000ms)"),
        ("WARN", "payments", "retrying request to payments-gateway attempt {n}/3"),
        ("WARN", "api", "DNS resolution for payments-gateway.internal took {big}ms"),
        ("ERROR", "payments", "request to payments-gateway timed out after 2000ms"),
    ],
    "cascading_500": [
        ("ERROR", "api", "HTTP 500 from inventory-service: upstream connect error or disconnect"),
        ("ERROR", "api", "circuit breaker OPEN for inventory-service after {n} consecutive failures"),
        ("WARN", "web", "retry storm: {n} retries per request to api"),
        ("ERROR", "inventory", "inventory-service worker {id} crashed: NullPointerException in StockHandler"),
    ],
}


class Simulator:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.fault = None
        self.fault_t = 0  # steps since the fault started

    def start(self, name):
        """Start a fault by name, or pass "normal" to stop the current fault."""
        if name == "normal":
            self.fault = None
        elif name in SCENARIOS:
            self.fault = name
        else:
            raise ValueError(f"unknown scenario {name!r}")
        self.fault_t = 0

    def _fill(self, text):
        r = self.rng
        return text.format(
            id=int(r.integers(1000, 99999)),
            ms=int(r.integers(5, 300)),
            big=int(r.integers(800, 9000)),
            ip=f"10.{r.integers(0, 255)}.{r.integers(0, 255)}.{r.integers(1, 255)}",
            ratio=f"{r.uniform(0.85, 0.97):.2f}",
            pct=int(r.integers(85, 99)),
            n=int(r.integers(2, 6)),
            n2=int(r.integers(6, 12)),
        )

    def step(self):
        r = self.rng
        t = self.t
        # Healthy baseline with a slow traffic cycle and noise.
        rps = 200 + 30 * math.sin(2 * math.pi * t / 600) + r.normal(0, 8)
        cpu = 15 + 0.1 * rps + r.normal(0, 2.5)
        memory = 50 + 2 * math.sin(2 * math.pi * t / 900) + r.normal(0, 0.8)
        latency = 110 * math.exp(r.normal(0, 0.08)) + 0.05 * (rps - 200)
        error_rate = max(0.0, 0.5 + r.normal(0, 0.15))

        f, ft = self.fault, self.fault_t
        ramp = min(1.0, (ft + 1) / 5)  # most faults ramp in over ~5 s
        if f == "memory_leak":
            memory = min(97.0, memory + 0.35 * ft)
            if memory > 80:
                cpu += (memory - 80) * 0.8  # GC pressure
                latency *= 1 + (memory - 80) / 40
        elif f == "db_lockup":
            latency *= 1 + 4 * ramp
            error_rate += 6 * ramp + r.normal(0, 1)
            cpu -= 6 * ramp  # threads blocked waiting on locks
            rps *= 1 - 0.15 * ramp
        elif f == "traffic_spike":
            rps *= 1 + 1.8 * ramp
            cpu = min(98.0, 15 + 0.1 * rps * 1.5 + r.normal(0, 3))
            latency *= 1 + 0.6 * ramp
            error_rate += 1.0 * ramp
        elif f == "latency_spike":
            latency *= 1 + 3 * ramp
            error_rate += 0.8 * ramp
        elif f == "cascading_500":
            error_rate += 25 * ramp + r.normal(0, 3)
            latency *= 1 + 1.0 * ramp
            rps *= 1 + 0.3 * ramp  # client retries
            cpu += 8 * ramp

        metrics = {
            "cpu": float(np.clip(cpu, 0, 100)),
            "memory": float(np.clip(memory, 0, 100)),
            "latency_ms": float(max(1.0, latency)),
            "error_rate": float(np.clip(error_rate, 0, 100)),
            "rps": float(max(0.0, rps)),
        }

        logs = []
        for _ in range(int(r.integers(1, 4))):
            level, text = BACKGROUND[r.choice(len(BACKGROUND), p=BACKGROUND_WEIGHTS)]
            logs.append({"level": level, "service": str(r.choice(SERVICES)), "message": self._fill(text)})
        if f is not None and r.random() < 0.7:
            level, service, text = FAULT_LOGS[f][int(r.integers(len(FAULT_LOGS[f])))]
            logs.append({"level": level, "service": service, "message": self._fill(text)})

        self.t += 1
        if f is not None:
            self.fault_t += 1
        return {"metrics": metrics, "logs": logs, "label": f}
