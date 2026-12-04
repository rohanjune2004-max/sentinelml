import { useState } from "react";
import { ClusterTable } from "./common";
import { dateTime, METRIC_INFO, num, pct, title } from "./format";
import { ReplayPanel } from "./ReplayPanel";
import type { Contribution, Incident, Match, Metric } from "./types";

const duration = (i: Incident) =>
  i.ended_at === null ? "ongoing" : `${Math.max(0, Math.round(i.ended_at - i.started_at))} s`;

function Contributions({ items }: { items: Contribution[] }) {
  if (!items.length) return <p className="empty">No contributing metrics recorded.</p>;
  const max = Math.max(...items.map((c) => Math.abs(c.z)), 1e-9);
  return (
    <ul className="bars">
      {[...items].sort((a, b) => Math.abs(b.z) - Math.abs(a.z)).map((c) => (
        <li key={c.metric}>
          <span>{METRIC_INFO[c.metric as Metric]?.label ?? c.metric}</span>
          <svg viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">
            <rect className="bar" width={(Math.abs(c.z) / max) * 100} height={10} />
          </svg>
          <span className="num">z {c.z > 0 ? "+" : ""}{num(c.z)}</span>
        </li>
      ))}
    </ul>
  );
}

function Matches({ matches }: { matches: Match[] }) {
  if (!matches.length) return <p className="empty">No runbook matches yet.</p>;
  return (
    <ol className="matches">
      {matches.map((m) => (
        <li key={m.id}>
          <div className="match-head">
            <strong>{m.title}</strong>
            <span className="tag">{m.id}</span>
            <span className="tag">Heuristic confidence {pct(m.confidence)}</span>
          </div>
          <p><span className="muted">Cause:</span> {m.cause}</p>
          <p className="muted">Remediation</p>
          <ul>{m.remediation.map((step, i) => <li key={i}>{step}</li>)}</ul>
          <p className="muted small">
            Retrieval score {num(m.score, 3)} · BM25 rank {m.bm25_rank} · dense rank {m.dense_rank}
          </p>
        </li>
      ))}
    </ol>
  );
}

function Detail({ incident }: { incident: Incident }) {
  return (
    <>
      <section className="card">
        <h2>Incident #{incident.id}</h2>
        <dl className="facts">
          <div><dt>Status</dt><dd>{title(incident.status)}</dd></div>
          <div><dt>Started</dt><dd>{dateTime(incident.started_at)}</dd></div>
          <div><dt>Ended</dt><dd>{incident.ended_at === null ? "–" : dateTime(incident.ended_at)}</dd></div>
          <div><dt>Duration</dt><dd>{duration(incident)}</dd></div>
          <div><dt>Peak score</dt><dd>{num(incident.peak_score, 3)}</dd></div>
        </dl>
        <h3>Contributing metrics</h3>
        <Contributions items={incident.contributions} />
      </section>
      <section className="card">
        <h3>Log clusters</h3>
        <ClusterTable clusters={incident.clusters} empty="No log clusters recorded." />
      </section>
      <section className="card">
        <h3>Ranked runbook matches</h3>
        <p className="muted small">Confidence is a heuristic, not a calibrated probability. Verify before acting.</p>
        <Matches matches={incident.matches} />
      </section>
      <ReplayPanel incidentId={incident.id} />
    </>
  );
}

export function IncidentsView({ incidents, loaded }: { incidents: Incident[]; loaded: boolean }) {
  const [selected, setSelected] = useState<number | null>(null);
  const sorted = [...incidents].sort((a, b) => b.started_at - a.started_at);
  const current = sorted.find((i) => i.id === selected) ?? sorted[0];

  if (!current) {
    return (
      <p className="card empty">
        {loaded ? "No incidents yet. Start a scenario from Live telemetry." : "Loading incidents…"}
      </p>
    );
  }

  // Once something is shown, keep it selected when newer incidents arrive.
  if (selected !== current.id) setSelected(current.id);

  return (
    <div className="split">
      <nav className="card incident-list" aria-label="Incidents">
        <ul>
          {sorted.map((i) => (
            <li key={i.id}>
              <button aria-current={i.id === current.id} onClick={() => setSelected(i.id)}>
                <span>
                  <strong>#{i.id}</strong>{" "}
                  <span className={`tag status-${i.status}`}>{i.status}</span>
                </span>
                <span className="small muted">{dateTime(i.started_at)}</span>
                <span className="small muted">{duration(i)} · peak {num(i.peak_score)}</span>
              </button>
            </li>
          ))}
        </ul>
      </nav>
      <div className="stack">
        <Detail key={current.id} incident={current} />
      </div>
    </div>
  );
}
