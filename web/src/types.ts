export const METRICS = ["cpu", "memory", "latency_ms", "error_rate", "rps"] as const;
export type Metric = (typeof METRICS)[number];

export const SCENARIOS = ["memory_leak", "db_lockup", "traffic_spike", "latency_spike", "cascading_500"] as const;
export type Scenario = (typeof SCENARIOS)[number];

export const MODELS = ["zscore", "ewma", "iforest", "ensemble"] as const;
export type Model = (typeof MODELS)[number];

export interface Votes { zscore: boolean; ewma: boolean; iforest: boolean }

export interface Point {
  ts: number;
  metrics: Record<Metric, number>;
  score: number;
  is_anomaly: boolean;
  votes: Votes;
  bands: Partial<Record<Metric, [number, number]>>;
}

export interface Cluster {
  cluster: number;
  template: string;
  count: number;
  level: string;
  services: string[];
  example: string;
}

export interface Match {
  id: string;
  title: string;
  cause: string;
  remediation: string[];
  score: number;
  bm25_rank: number;
  dense_rank: number;
  confidence: number;
}

export interface Contribution { metric: string; z: number }

export interface Incident {
  id: number;
  started_at: number;
  ended_at: number | null;
  status: "open" | "resolved";
  peak_score: number;
  contributions: Contribution[];
  clusters: Cluster[];
  matches: Match[];
}

export interface LiveState { points: Point[]; incidents: Incident[]; clusters: Cluster[] }

export type StreamEvent =
  | { type: "point"; point: Point }
  | { type: "incident"; incident: Incident }
  | { type: "clusters"; clusters: Cluster[] };

export interface Replay { incident: Incident; points: Point[] }

export interface ModelScores {
  precision: number;
  recall: number;
  f1: number;
  false_positive_rate: number;
  mttd: number | null;
  confusion: { tp: number; fp: number; fn: number; tn: number };
}

export interface Evaluation {
  models: Partial<Record<Model, ModelScores>>;
  by_scenario: Record<string, { detected: number; total: number; mttd: number | null }>;
  feature_importance: { feature: string; importance: number }[];
  retrieval: { top1: number; top3: number; queries: number };
  notes: string[];
}
