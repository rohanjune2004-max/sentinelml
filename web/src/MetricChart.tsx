import { useEffect, useRef, useState, type PointerEvent } from "react";
import { METRIC_INFO, num, time } from "./format";
import type { Metric, Point } from "./types";

const HEIGHT = 170;
const PAD = { top: 10, right: 12, bottom: 22, left: 46 };

interface Props {
  metric: Metric;
  points: Point[];
  /** Points used to fix the axes (replay), so they do not move while animating. */
  domain?: Point[];
}

function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(480);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry && entry.contentRect.width > 0) setWidth(entry.contentRect.width);
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

export function MetricChart({ metric, points, domain = points }: Props) {
  const [ref, width] = useWidth();
  const [hover, setHover] = useState<number | null>(null);
  const { label, unit } = METRIC_INFO[metric];

  const values: number[] = [];
  for (const p of domain) {
    for (const v of [p.metrics[metric], ...(p.bands[metric] ?? [])]) {
      if (Number.isFinite(v)) values.push(v);
    }
  }
  let lo = values.length ? Math.min(...values) : 0;
  let hi = values.length ? Math.max(...values) : 1;
  const margin = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 1;
  // Metrics are non-negative, so do not pad the axis below zero.
  lo = lo >= 0 ? Math.max(0, lo - margin) : lo - margin;
  hi += margin;

  const t0 = domain[0]?.ts ?? 0;
  const t1 = domain[domain.length - 1]?.ts ?? t0;
  const innerW = Math.max(1, width - PAD.left - PAD.right);
  const innerH = HEIGHT - PAD.top - PAD.bottom;
  const x = (ts: number) => PAD.left + (t1 > t0 ? ((ts - t0) / (t1 - t0)) * innerW : innerW / 2);
  const y = (v: number) => PAD.top + (1 - (v - lo) / (hi - lo)) * innerH;

  const line = points
    .filter((p) => Number.isFinite(p.metrics[metric]))
    .map((p, i) => `${i ? "L" : "M"}${x(p.ts).toFixed(1)},${y(p.metrics[metric]).toFixed(1)}`)
    .join("");

  // One polygon per contiguous run of points that have a band (none during warm-up).
  const bands: string[] = [];
  let run: { ts: number; lo: number; hi: number }[] = [];
  const flush = () => {
    if (run.length > 1) {
      const top = run.map((r) => `${x(r.ts).toFixed(1)},${y(r.hi).toFixed(1)}`);
      const bottom = run.map((r) => `${x(r.ts).toFixed(1)},${y(r.lo).toFixed(1)}`).reverse();
      bands.push([...top, ...bottom].join(" "));
    }
    run = [];
  };
  for (const p of points) {
    const b = p.bands[metric];
    if (b && Number.isFinite(b[0]) && Number.isFinite(b[1])) run.push({ ts: p.ts, lo: b[0], hi: b[1] });
    else flush();
  }
  flush();

  const outside = (p: Point) => {
    const b = p.bands[metric];
    return !!b && (p.metrics[metric] < b[0] || p.metrics[metric] > b[1]);
  };

  const onMove = (e: PointerEvent<SVGSVGElement>) => {
    const px = e.clientX - e.currentTarget.getBoundingClientRect().left;
    let best: number | null = null;  // timestamp, stable as the buffer slides
    let distance = Infinity;
    points.forEach((p) => {
      const d = Math.abs(x(p.ts) - px);
      if (d < distance) {
        distance = d;
        best = p.ts;
      }
    });
    setHover(best);
  };

  const latest = points[points.length - 1];
  const shown = (hover !== null ? points.find((p) => p.ts === hover) : undefined) ?? latest;
  const shownBand = shown?.bands[metric];
  const digits = hi - lo < 5 ? 2 : hi - lo < 50 ? 1 : 0;

  return (
    <figure className="card chart">
      <figcaption>
        <strong>{label}</strong>
        <span className="chart-value">{shown ? `${num(shown.metrics[metric], 1)}${unit}` : "–"}</span>
        <span className="muted small">
          {shown ? time(shown.ts) : ""}
          {shownBand ? ` · band ${num(shownBand[0], 1)}–${num(shownBand[1], 1)}` : ""}
        </span>
      </figcaption>
      <div ref={ref}>
        <svg
          width={width}
          height={HEIGHT}
          role="img"
          aria-label={`${label} over time, latest ${latest ? num(latest.metrics[metric], 1) + unit : "no data"}`}
          onPointerMove={onMove}
          onPointerLeave={() => setHover(null)}
        >
          {[0, 0.5, 1].map((f) => {
            const v = lo + (hi - lo) * f;
            return (
              <g key={f}>
                <line className="grid" x1={PAD.left} x2={width - PAD.right} y1={y(v)} y2={y(v)} />
                <text className="tick" x={PAD.left - 6} y={y(v) + 4} textAnchor="end">{num(v, digits)}</text>
              </g>
            );
          })}
          {domain.length > 0 && (
            <>
              <text className="tick" x={PAD.left} y={HEIGHT - 6}>{time(t0)}</text>
              <text className="tick" x={width - PAD.right} y={HEIGHT - 6} textAnchor="end">{time(t1)}</text>
            </>
          )}
          {bands.map((pts, i) => <polygon key={i} className="band" points={pts} />)}
          <path className="series" d={line} />
          {points.filter((p) => p.is_anomaly).map((p) => (
            <circle
              key={p.ts}
              className={outside(p) ? "marker marker-out" : "marker"}
              cx={x(p.ts)}
              cy={y(p.metrics[metric])}
              r={outside(p) ? 3.5 : 2.5}
            />
          ))}
          {hover !== null && shown && (
            <>
              <line className="crosshair" x1={x(shown.ts)} x2={x(shown.ts)} y1={PAD.top} y2={PAD.top + innerH} />
              <circle className="cursor" cx={x(shown.ts)} cy={y(shown.metrics[metric])} r={4} />
            </>
          )}
        </svg>
      </div>
    </figure>
  );
}

export function ChartLegend() {
  return (
    <ul className="legend small muted">
      <li><span className="swatch swatch-line" /> value</li>
      <li><span className="swatch swatch-band" /> threshold band</li>
      <li><span className="swatch swatch-out" /> anomaly, this metric outside band</li>
      <li><span className="swatch swatch-ring" /> anomaly, this metric inside band</li>
    </ul>
  );
}
