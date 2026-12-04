import type { Metric } from "./types";

export const METRIC_INFO: Record<Metric, { label: string; unit: string }> = {
  cpu: { label: "CPU", unit: "%" },
  memory: { label: "Memory", unit: "%" },
  latency_ms: { label: "Latency", unit: " ms" },
  error_rate: { label: "Error rate", unit: "%" },
  rps: { label: "Requests", unit: " req/s" },
};

export const num = (v: number | null | undefined, digits = 2): string =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "–";

export const pct = (v: number | null | undefined): string =>
  typeof v === "number" && Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : "–";

export const time = (ts: number): string => new Date(ts * 1000).toLocaleTimeString();

export const dateTime = (ts: number): string => new Date(ts * 1000).toLocaleString();

export const title = (id: string): string => {
  const s = id.replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
};

export const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e));
