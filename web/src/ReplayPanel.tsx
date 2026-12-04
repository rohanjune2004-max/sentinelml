import { useEffect, useRef, useState } from "react";
import { getJSON } from "./api";
import { VoteList } from "./common";
import { errorText, num, time } from "./format";
import { ChartLegend, MetricChart } from "./MetricChart";
import { METRICS, type Replay } from "./types";

const FRAME_MS = 100;

export function ReplayPanel({ incidentId }: { incidentId: number }) {
  const [points, setPoints] = useState<Replay["points"] | null>(null);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => () => abort.current?.abort(), []);

  const total = points?.length ?? 0;

  useEffect(() => {
    if (!playing) return;
    if (frame >= total - 1) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setFrame((f) => f + 1), FRAME_MS);
    return () => window.clearTimeout(timer);
  }, [playing, frame, total]);

  const load = async () => {
    abort.current = new AbortController();
    setLoading(true);
    setError(null);
    try {
      const replay = await getJSON<Replay>(`/api/incidents/${incidentId}/replay`, abort.current.signal);
      setPoints(replay.points);
      setFrame(0);
      setPlaying(replay.points.length > 1);
    } catch (e) {
      if (!abort.current.signal.aborted) setError(errorText(e));
    } finally {
      setLoading(false);
    }
  };

  const toggle = () => {
    if (!playing && frame >= total - 1) setFrame(0);
    setPlaying(!playing);
  };

  const current = points?.[frame];

  return (
    <section className="card">
      <h3>Replay</h3>
      <div className="buttons">
        <button onClick={() => void load()} disabled={loading}>
          {loading ? "Loading…" : points ? "Reload replay" : "Replay incident"}
        </button>
        {total > 1 && <button onClick={toggle}>{playing ? "Pause" : "Play"}</button>}
      </div>
      {error && <p className="error-text" role="alert">{error}</p>}
      {points && total === 0 && <p className="empty">No telemetry was recorded for this incident.</p>}
      {points && current && (
        <>
          <label className="scrubber">
            <input
              type="range"
              min={0}
              max={total - 1}
              value={frame}
              onChange={(e) => {
                setPlaying(false);
                setFrame(Number(e.target.value));
              }}
              aria-label="Replay position"
            />
            <span className="small muted">
              {frame + 1} / {total} · {time(current.ts)} · score {num(current.score, 3)}
              {current.is_anomaly ? " · anomaly" : ""}
            </span>
          </label>
          <VoteList point={current} />
          <ChartLegend />
          <div className="chart-grid">
            {METRICS.map((m) => (
              <MetricChart key={m} metric={m} points={points.slice(0, frame + 1)} domain={points} />
            ))}
          </div>
        </>
      )}
    </section>
  );
}
