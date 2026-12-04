import { useEffect, useState } from "react";
import { CommandsView } from "./CommandsView";
import { ErrorBoundary } from "./common";
import { EvaluationView } from "./EvaluationView";
import { IncidentsView } from "./IncidentsView";
import { LiveView } from "./LiveView";
import { useLive } from "./useLive";

const TABS = [
  { id: "live", label: "Live telemetry" },
  { id: "incidents", label: "Incidents" },
  { id: "commands", label: "Command obfuscation" },
  { id: "evaluation", label: "Evaluation lab" },
] as const;

type TabId = (typeof TABS)[number]["id"];

const tabFromHash = (): TabId => TABS.find((t) => `#${t.id}` === window.location.hash)?.id ?? "live";

export function App() {
  const [tab, setTab] = useState<TabId>(tabFromHash);
  const live = useLive();
  const open = live.incidents.filter((i) => i.status === "open").length;

  useEffect(() => {
    const onHash = () => setTab(tabFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  return (
    <>
      <header>
        <h1>SentinelML</h1>
        <span className={`connection connection-${live.connection}`} role="status">
          {live.connection === "live" ? "Live" : live.connection === "connecting" ? "Connecting…" : "Reconnecting…"}
        </span>
        <nav aria-label="Views">
          {TABS.map((t) => (
            <a key={t.id} href={`#${t.id}`} aria-current={tab === t.id ? "page" : undefined}>
              {t.label}
              {t.id === "incidents" && open > 0 && <span className="badge">{open} open</span>}
              {t.id === "commands" && live.command_stats.flagged > 0 && (
                <span className="badge">{live.command_stats.flagged} flagged</span>
              )}
            </a>
          ))}
        </nav>
      </header>
      <main>
        {live.error && <div className="banner" role="alert">{live.error}</div>}
        <ErrorBoundary key={tab}>
          {tab === "live" && <LiveView points={live.points} clusters={live.clusters} loaded={live.loaded} />}
          {tab === "incidents" && <IncidentsView incidents={live.incidents} loaded={live.loaded} />}
          {tab === "commands" && (
            <CommandsView commands={live.commands} stats={live.command_stats} loaded={live.loaded} />
          )}
          {tab === "evaluation" && <EvaluationView />}
        </ErrorBoundary>
      </main>
    </>
  );
}
