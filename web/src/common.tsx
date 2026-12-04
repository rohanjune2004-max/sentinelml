import { Component, type ReactNode } from "react";
import type { Cluster, Point } from "./types";

export function ClusterTable({ clusters, empty }: { clusters: Cluster[]; empty: string }) {
  if (!clusters.length) return <p className="empty">{empty}</p>;
  return (
    <div className="scroll">
      <table>
        <thead>
          <tr><th>Level</th><th>Template</th><th>Services</th><th className="num">Count</th></tr>
        </thead>
        <tbody>
          {clusters.map((c) => (
            <tr key={c.cluster}>
              <td><span className={`tag level-${c.level.toLowerCase()}`}>{c.level}</span></td>
              <td>
                <code>{c.template}</code>
                <div className="muted small">e.g. {c.example}</div>
              </td>
              <td>{c.services.join(", ")}</td>
              <td className="num">{c.count}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function VoteList({ point }: { point: Point | undefined }) {
  const names = [["zscore", "Z-score"], ["ewma", "EWMA"], ["iforest", "Isolation forest"]] as const;
  return (
    <ul className="votes">
      {names.map(([key, label]) => {
        const vote = point?.votes[key];
        return (
          <li key={key} className={vote ? "vote vote-yes" : "vote"}>
            <span>{label}</span>
            <strong>{vote === undefined ? "–" : vote ? "Anomaly" : "Normal"}</strong>
          </li>
        );
      })}
    </ul>
  );
}

/** Keeps one broken view (e.g. unexpected data shape) from blanking the app. */
export class ErrorBoundary extends Component<{ children: ReactNode }, { message: string | null }> {
  override state: { message: string | null } = { message: null };

  static getDerivedStateFromError(error: unknown) {
    return { message: error instanceof Error ? error.message : String(error) };
  }

  override render() {
    if (this.state.message === null) return this.props.children;
    return (
      <div className="banner" role="alert">
        This view failed to render: {this.state.message}{" "}
        <button onClick={() => this.setState({ message: null })}>Retry</button>
      </div>
    );
  }
}
