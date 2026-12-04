import { useState } from "react";
import { simulate } from "./api";
import { ClusterTable, VoteList } from "./common";
import { errorText, num, title } from "./format";
import { ChartLegend, MetricChart } from "./MetricChart";
import { METRICS, SCENARIOS, type Cluster, type Point, type Scenario } from "./types";

function SimulatorControls() {
  const [busy, setBusy] = useState<string | null>(null);
  const [status, setStatus] = useState<{ text: string; failed: boolean } | null>(null);

  const run = async (name: Scenario | "normal") => {
    setBusy(name);
    setStatus(null);
    try {
      await simulate(name);
      setStatus({ text: name === "normal" ? "Returned to normal traffic." : `Started ${title(name).toLowerCase()}.`, failed: false });
    } catch (e) {
      setStatus({ text: errorText(e), failed: true });
    } finally {
      setBusy(null);
    }
  };

  return (
    <section className="card">
      <h2>Simulator</h2>
      <div className="buttons">
        {(["normal", ...SCENARIOS] as const).map((name) => (
          <button key={name} disabled={busy !== null} onClick={() => void run(name)}>
            {title(name)}
          </button>
        ))}
      </div>
      <p className={status?.failed ? "small error-text" : "small muted"} role="status">
        {busy ? "Sending…" : status?.text}
      </p>
    </section>
  );
}

export function LiveView({ points, clusters, loaded }: { points: Point[]; clusters: Cluster[]; loaded: boolean }) {
  const latest = points[points.length - 1];
  return (
    <>
      <SimulatorControls />
      <section className="card">
        <h2>Ensemble votes</h2>
        <p className={latest?.is_anomaly ? "verdict verdict-bad" : "verdict"}>
          {!latest ? "No data yet" : latest.is_anomaly ? "Anomaly detected" : "Normal"}
          <span className="muted small"> score {num(latest?.score, 3)}</span>
        </p>
        <VoteList point={latest} />
      </section>
      {points.length === 0 ? (
        <p className="card empty">{loaded ? "No telemetry yet. Points appear here as they arrive." : "Loading telemetry…"}</p>
      ) : (
        <section aria-label="Metric charts">
          <ChartLegend />
          <div className="chart-grid">
            {METRICS.map((m) => <MetricChart key={m} metric={m} points={points} />)}
          </div>
        </section>
      )}
      <section className="card">
        <h2>Log clusters</h2>
        <ClusterTable clusters={clusters} empty="No log clusters yet." />
      </section>
    </>
  );
}
