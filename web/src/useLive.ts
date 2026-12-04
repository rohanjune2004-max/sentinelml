import { useEffect, useState } from "react";
import { getJSON } from "./api";
import { errorText } from "./format";
import type { Incident, LiveState, Point, StreamEvent } from "./types";

export const MAX_POINTS = 300;
export const MAX_COMMANDS = 100;
const RETRY_MS = 3000;

export type Connection = "connecting" | "live" | "reconnecting";

const mergePoints = (a: Point[], b: Point[]): Point[] => {
  const byTs = new Map<number, Point>();
  for (const p of a) byTs.set(p.ts, p);
  for (const p of b) byTs.set(p.ts, p);
  return [...byTs.values()].sort((x, y) => x.ts - y.ts).slice(-MAX_POINTS);
};

const upsert = (list: Incident[], next: Incident): Incident[] =>
  list.some((i) => i.id === next.id) ? list.map((i) => (i.id === next.id ? next : i)) : [...list, next];

function apply(state: LiveState, ev: StreamEvent): LiveState {
  switch (ev.type) {
    case "point": {
      const last = state.points[state.points.length - 1];
      const points =
        !last || ev.point.ts > last.ts
          ? [...state.points, ev.point].slice(-MAX_POINTS)
          : mergePoints(state.points, [ev.point]);
      return { ...state, points };
    }
    case "incident":
      return { ...state, incidents: upsert(state.incidents, ev.incident) };
    case "clusters":
      return { ...state, clusters: ev.clusters };
    case "commands": {
      const seen = new Set(state.commands.map((c) => c.id));
      const added = ev.commands.filter((c) => !seen.has(c.id));
      return { ...state, commands: [...state.commands, ...added].slice(-MAX_COMMANDS), command_stats: ev.stats };
    }
    default:
      return state;
  }
}

/** Initial /api/state snapshot plus SSE updates; re-syncs after every (re)connect. */
export function useLive() {
  const [state, setState] = useState<LiveState>({
    points: [], incidents: [], clusters: [], commands: [], command_stats: { checked: 0, flagged: 0 },
  });
  const [connection, setConnection] = useState<Connection>("connecting");
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const abort = new AbortController();
    let source: EventSource | null = null;
    let retry: number | undefined;
    let syncRetry: number | undefined;
    let generation = 0;
    // Events arriving while a snapshot is in flight are replayed on top of it.
    let pending: StreamEvent[] | null = null;

    const sync = async () => {
      const mine = ++generation;
      window.clearTimeout(syncRetry);
      pending = [];
      try {
        const snap = await getJSON<LiveState>("/api/state", abort.signal);
        if (mine !== generation) return;
        // The snapshot replaces local state, so a restarted server leaves nothing stale.
        const base: LiveState = {
          points: mergePoints([], snap.points ?? []),
          incidents: snap.incidents ?? [],
          clusters: snap.clusters ?? [],
          commands: (snap.commands ?? []).slice(-MAX_COMMANDS),
          command_stats: snap.command_stats ?? { checked: 0, flagged: 0 },
        };
        const queued = pending ?? [];
        pending = null;
        setState(queued.reduce(apply, base));
        setError(null);
        setLoaded(true);
      } catch (e) {
        if (abort.signal.aborted || mine !== generation) return;
        const queued = pending ?? [];
        pending = null;
        setState((s) => queued.reduce(apply, s));
        setError(errorText(e));
        setLoaded(true);
        syncRetry = window.setTimeout(() => void sync(), RETRY_MS);
      }
    };

    const connect = () => {
      source = new EventSource("/api/stream");
      source.onopen = () => {
        setConnection("live");
        void sync();
      };
      source.onmessage = (msg: MessageEvent<string>) => {
        let ev: StreamEvent;
        try {
          ev = JSON.parse(msg.data) as StreamEvent;
        } catch {
          setError("Received a malformed stream message");
          return;
        }
        if (pending) pending.push(ev);
        else setState((s) => apply(s, ev));
      };
      source.onerror = () => {
        setConnection("reconnecting");
        // EventSource retries by itself unless the server rejected the request.
        if (source?.readyState === EventSource.CLOSED) {
          window.clearTimeout(retry);
          retry = window.setTimeout(connect, RETRY_MS);
        }
      };
    };

    void sync();
    connect();
    return () => {
      abort.abort();
      source?.close();
      window.clearTimeout(retry);
      window.clearTimeout(syncRetry);
    };
  }, []);

  return { ...state, connection, loaded, error };
}
