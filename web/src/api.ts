import type { Scenario } from "./types";

export async function request(url: string, init?: RequestInit): Promise<Response> {
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(`${init?.method ?? "GET"} ${url} failed (HTTP ${res.status})`);
  return res;
}

export async function getJSON<T>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await request(url, { signal });
  return (await res.json()) as T;
}

export async function simulate(name: Scenario | "normal"): Promise<void> {
  await request(`/api/simulate/${name}`, { method: "POST", headers: { "x-sentinel": "1" } });
}
