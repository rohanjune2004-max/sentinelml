import { useEffect, useState } from "react";
import { request } from "./api";
import { errorText, num, pct, title } from "./format";
import { MODELS, type Evaluation, type ModelScores } from "./types";

const POLL_MS = 2000;
const MODEL_LABEL = { zscore: "Z-score", ewma: "EWMA", iforest: "Isolation forest", ensemble: "Ensemble" };

function useEvaluation() {
  const [data, setData] = useState<Evaluation | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const abort = new AbortController();
    let timer: number | undefined;
    const poll = async () => {
      try {
        const res = await request("/api/evaluation", { signal: abort.signal });
        if (res.status === 202) {
          timer = window.setTimeout(() => void poll(), POLL_MS);
          return;
        }
        setData((await res.json()) as Evaluation);
      } catch (e) {
        if (!abort.signal.aborted) setError(errorText(e));
      }
    };
    setError(null);
    void poll();
    return () => {
      abort.abort();
      window.clearTimeout(timer);
    };
  }, [attempt]);

  return { data, error, retry: () => setAttempt((a) => a + 1) };
}

function Confusion({ name, c }: { name: string; c: ModelScores["confusion"] }) {
  const max = Math.max(c.tp, c.fp, c.fn, c.tn, 1);
  const cell = (label: string, value: number, good: boolean) => (
    <td className="num">
      <span
        className={good ? "heat heat-good" : "heat heat-bad"}
        style={{ ["--weight" as string]: `${Math.round((value / max) * 45) + 5}%` }}
      >
        <strong>{value}</strong>
        <span className="small muted">{label}</span>
      </span>
    </td>
  );
  return (
    <table className="confusion">
      <caption>{name}</caption>
      <thead>
        <tr><td /><th scope="col">Predicted anomaly</th><th scope="col">Predicted normal</th></tr>
      </thead>
      <tbody>
        <tr><th scope="row">Actual anomaly</th>{cell("TP", c.tp, true)}{cell("FN", c.fn, false)}</tr>
        <tr><th scope="row">Actual normal</th>{cell("FP", c.fp, false)}{cell("TN", c.tn, true)}</tr>
      </tbody>
    </table>
  );
}

function Results({ data }: { data: Evaluation }) {
  const models = MODELS.flatMap((key) => {
    const scores = data.models[key];
    return scores ? [{ key, scores }] : [];
  });
  const features = [...data.feature_importance].sort((a, b) => b.importance - a.importance);
  const maxImportance = Math.max(...features.map((f) => Math.abs(f.importance)), 1e-9);
  const scenarios = Object.entries(data.by_scenario);

  return (
    <>
      <section className="card">
        <h2>Models</h2>
        {models.length === 0 ? <p className="empty">No model results.</p> : (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Model</th><th className="num">Precision</th><th className="num">Recall</th>
                  <th className="num">F1</th><th className="num">False positive rate</th><th className="num">MTTD</th>
                </tr>
              </thead>
              <tbody>
                {models.map(({ key, scores }) => (
                  <tr key={key}>
                    <th scope="row">{MODEL_LABEL[key]}</th>
                    <td className="num">{pct(scores.precision)}</td>
                    <td className="num">{pct(scores.recall)}</td>
                    <td className="num">{pct(scores.f1)}</td>
                    <td className="num">{pct(scores.false_positive_rate)}</td>
                    <td className="num">{num(scores.mttd, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
      <section className="card">
        <h2>Confusion matrices</h2>
        <div className="matrix-grid">
          {models.map(({ key, scores }) => (
            <div className="scroll" key={key}><Confusion name={MODEL_LABEL[key]} c={scores.confusion} /></div>
          ))}
        </div>
      </section>
      <section className="card">
        <h2>Detection by scenario</h2>
        {scenarios.length === 0 ? <p className="empty">No scenario results.</p> : (
          <div className="scroll">
            <table>
              <thead>
                <tr><th>Scenario</th><th className="num">Detected</th><th className="num">Rate</th><th className="num">MTTD</th></tr>
              </thead>
              <tbody>
                {scenarios.map(([name, s]) => (
                  <tr key={name}>
                    <th scope="row">{title(name)}</th>
                    <td className="num">{s.detected} / {s.total}</td>
                    <td className="num">{pct(s.total ? s.detected / s.total : null)}</td>
                    <td className="num">{num(s.mttd, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
      <section className="card">
        <h2>Feature importance</h2>
        {features.length === 0 ? <p className="empty">No feature importance reported.</p> : (
          <ul className="bars">
            {features.map((f) => (
              <li key={f.feature}>
                <span>{f.feature}</span>
                <svg viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">
                  <rect
                    className={f.importance < 0 ? "bar bar-negative" : "bar"}
                    width={(Math.abs(f.importance) / maxImportance) * 100}
                    height={10}
                  />
                </svg>
                <span className="num">{num(f.importance, 3)}</span>
              </li>
            ))}
          </ul>
        )}
      </section>
      <section className="card">
        <h2>Retrieval</h2>
        <dl className="facts">
          <div><dt>Top-1 accuracy</dt><dd>{pct(data.retrieval.top1)}</dd></div>
          <div><dt>Top-3 accuracy</dt><dd>{pct(data.retrieval.top3)}</dd></div>
          <div><dt>Queries</dt><dd>{data.retrieval.queries}</dd></div>
        </dl>
      </section>
      <section className="card">
        <h2>Notes</h2>
        {data.notes.length === 0 ? <p className="empty">No notes.</p> : (
          <ul>{data.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
        )}
      </section>
    </>
  );
}

export function EvaluationView() {
  const { data, error, retry } = useEvaluation();
  if (error) {
    return (
      <div className="banner" role="alert">
        {error} <button onClick={retry}>Retry</button>
      </div>
    );
  }
  if (!data) return <p className="card empty" role="status">Running evaluation… this can take a while.</p>;
  return <Results data={data} />;
}
