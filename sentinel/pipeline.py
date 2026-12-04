"""Turns a stream of metrics and logs into points, clusters and incidents."""
import time
from collections import deque

from .ml.commands import CommandAnomalyDetector
from .ml.detector import AnomalyDetector
from .ml.retrieval import Retriever, load_postmortems
from .ml.templates import cluster_logs

QUIET_POINTS_TO_RESOLVE = 30  # chosen after seeing fragmentation on the test episodes
REFRESH_EVERY = 5        # points between cluster/runbook updates
LOG_CONTEXT = 200        # newest log lines considered


class Pipeline:
    def __init__(self, store, publish, detector=None, clock=time.time, command_detector=None):
        self.store, self.publish, self.clock = store, publish, clock
        self.command_detector = command_detector  # trained on first use if not given
        self.command_stats = {"checked": 0, "flagged": 0}  # since this process started
        self.detector = detector or AnomalyDetector.train(seed=0)
        self.retriever = Retriever(load_postmortems())
        self.logs = deque(maxlen=LOG_CONTEXT)
        self.clusters = []
        self.incident = None
        self.quiet = 0
        self.count = 0
        # An incident left open by a previous run can no longer be tracked.
        for old in store.recent("incidents", 50):
            if old["status"] == "open":
                old.update(status="resolved", ended_at=old["started_at"])
                store.save_incident(old)

    def add_logs(self, logs):
        for log in logs:
            entry = {**log, "ts": self.clock()}
            self.logs.append(entry)
            self.store.add("logs", entry)

    def add_commands(self, entries):
        """Score command lines with the obfuscation detector. Commands are text only and are never
        executed. Only flagged commands are stored and published; the rest are counted."""
        if self.command_detector is None:
            self.command_detector = CommandAnomalyDetector.train(seed=0)
        verdicts = self.command_detector.check_many([e["command"] for e in entries])
        now = self.clock()
        flagged = []
        for entry, verdict in zip(entries, verdicts):
            if verdict["is_anomaly"]:
                record = {**entry, "ts": now, **verdict}
                record["id"] = self.store.add("commands", record)
                self.store.save("commands", record)
                flagged.append(record)
        self.command_stats["checked"] += len(entries)
        self.command_stats["flagged"] += len(flagged)
        self.publish({"type": "commands", "commands": flagged, "stats": dict(self.command_stats)})
        return flagged

    def add_metrics(self, metrics):
        verdict = self.detector.update(metrics)
        point = {"ts": self.clock(), "metrics": metrics,
                 **{k: verdict[k] for k in ("score", "is_anomaly", "votes", "bands")}}
        self.store.add("points", point)
        self.publish({"type": "point", "point": point})
        self.count += 1
        if self.count % REFRESH_EVERY == 0:
            cutoff = point["ts"] - 60
            self.clusters = cluster_logs([l for l in self.logs if l["ts"] >= cutoff])
            self.publish({"type": "clusters", "clusters": self.clusters})
        self._track(point, verdict)
        return point

    def _track(self, point, verdict):
        if verdict["is_anomaly"]:
            self.quiet = 0
            if self.incident is None:
                self.incident = {"started_at": point["ts"], "ended_at": None, "status": "open",
                                 "peak_score": verdict["score"], "contributions": verdict["contributions"],
                                 "clusters": [], "matches": [], "age": 0}
                self.incident["id"] = self.store.add("incidents", self.incident)
                self.store.save_incident(self.incident)
                self._diagnose()
                return
        elif self.incident is not None:
            self.quiet += 1
        if self.incident is None:
            return
        self.incident["age"] += 1
        if verdict["is_anomaly"] and verdict["score"] >= self.incident["peak_score"]:
            self.incident.update(peak_score=verdict["score"], contributions=verdict["contributions"])
        if self.quiet >= QUIET_POINTS_TO_RESOLVE:
            self.incident.update(status="resolved", ended_at=point["ts"])
            self.store.save_incident(self.incident)
            self.publish({"type": "incident", "incident": self.incident})
            self.incident = None
        elif verdict["is_anomaly"] and self.incident["age"] % REFRESH_EVERY == 0:
            # Only refresh while anomalous, so recovery logs do not rewrite the diagnosis.
            self._diagnose()

    def _diagnose(self):
        since = self.incident["started_at"] - 10
        bad = [l for l in self.logs if l["ts"] >= since and l["level"] != "INFO"]
        clusters = cluster_logs(bad) if bad else []
        words = [f'{c["metric"].replace("_", " ")} {"high" if c["z"] > 0 else "low"}'
                 for c in self.incident["contributions"] if abs(c["z"]) >= 3]
        # Repeat templates in proportion to frequency, capped so one line cannot dominate.
        for c in clusters[:6]:
            words += [c["template"]] * min(c["count"], 3)
        self.incident["clusters"] = clusters[:8]
        self.incident["matches"] = self.retriever.search(" ".join(words), k=3) if words else []
        self.store.save_incident(self.incident)
        self.publish({"type": "incident", "incident": self.incident})
