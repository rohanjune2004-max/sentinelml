import { dateTime, num } from "./format";
import type { CommandStats, FlaggedCommand } from "./types";

const FEATURE_LABELS: Record<string, string> = {
  log_length: "length", entropy: "character entropy", alpha: "share of letters", digit: "share of digits",
  upper: "share of capitals", space: "share of spaces", non_ascii: "non-ASCII characters", tokens: "token count",
  max_token: "longest token", mean_token: "mean token length", unknown_words: "unfamiliar words",
};

const featureLabel = (f: string): string =>
  f.startsWith("punct:") ? `"${f.slice(6)}" characters` : FEATURE_LABELS[f] ?? f;

interface Props { commands: FlaggedCommand[]; stats: CommandStats; loaded: boolean }

export function CommandsView({ commands, stats, loaded }: Props) {
  const newest = [...commands].sort((a, b) => b.id - a.id);
  return (
    <div className="stack">
      <section className="card">
        <h2>Command obfuscation detector</h2>
        <p>
          Flags shell command lines that look <strong>obfuscated</strong> (encoded, escaped or split up).
          It is <strong>not a malware detector</strong>: plain malicious commands pass unflagged, and
          obfuscation can be harmless.
        </p>
        <p className="muted small">
          Trained and tested on synthetic data only. On held-out obfuscation types it flagged 35% on average,
          and some types never (see the README). Commands are shown as text and never executed.
          Send them to <code>POST /ingest/commands</code>.
        </p>
        <dl className="facts">
          <div><dt>Checked since server start</dt><dd>{stats.checked}</dd></div>
          <div><dt>Flagged since server start</dt><dd>{stats.flagged}</dd></div>
        </dl>
      </section>
      <section className="card">
        <h3>Flagged commands</h3>
        {!newest.length ? (
          <p className="empty">{loaded ? "No flagged commands." : "Loading…"}</p>
        ) : (
          <div className="scroll">
            <table>
              <thead>
                <tr><th>Time</th><th>Host / user</th><th>Command (text only)</th><th>Unusual features</th><th className="num">Score</th></tr>
              </thead>
              <tbody>
                {newest.map((c) => (
                  <tr key={c.id}>
                    <td className="small">{dateTime(c.ts)}</td>
                    <td className="small">{c.host || "–"}{c.user ? ` / ${c.user}` : ""}</td>
                    <td><code className="command-text">{c.command}</code></td>
                    <td className="small">
                      {c.reasons.length
                        ? c.reasons.map((r) => `${featureLabel(r.feature)} (z ${num(r.z, 1)})`).join(", ")
                        : "–"}
                    </td>
                    <td className="num">{num(c.score)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
