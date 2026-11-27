import { useMemo } from "react";
import { pct } from "./format.js";

export function MatchBar({ low, point, high, height = 14, plain = false }) {
  return (
    <svg className="matchbar" viewBox="0 0 100 14" preserveAspectRatio="none" height={height} role="img"
      aria-label={`Match ${pct(point)}, likely between ${pct(low)} and ${pct(high)}`}>
      <rect x="0" y="4" width="100" height="6" rx="3" className="mb-track" />
      <rect x="0" y="4" width={point * 100} height="6" rx="3" className="mb-fill" />
      {!plain && <rect x={low * 100} y="1" width={Math.max(0.8, (high - low) * 100)} height="12" rx="1.5" className="mb-range" />}
    </svg>
  );
}

export function Curve({ points, ready = 0.8 }) {
  const W = 560, H = 220, m = { l: 44, r: 16, t: 14, b: 34 };
  const maxX = Math.max(1, ...points.map((p) => p.effort));
  const lo = Math.min(...points.map((p) => p.match));
  const yMin = Math.max(0, Math.floor((lo - 0.02) * 10) / 10);
  const yMax = Math.min(1, Math.max(ready, ...points.map((p) => p.match)) + 0.05);
  const x = (v) => m.l + (v / maxX) * (W - m.l - m.r);
  const y = (v) => H - m.b - ((v - yMin) / (yMax - yMin)) * (H - m.t - m.b);
  const path = points.map((p, i) => `${i ? "L" : "M"}${x(p.effort).toFixed(1)},${y(p.match).toFixed(1)}`).join(" ");
  const ticks = [];
  for (let v = Math.ceil(yMin * 10) / 10; v <= yMax + 1e-9; v += 0.1) ticks.push(v);
  const last = points[points.length - 1];
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img"
      aria-label={`Readiness rises from ${pct(points[0].match)} to ${pct(last.match)} over ${last.effort.toFixed(1)} effort points`}>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} className="grid" />
          <text x={m.l - 8} y={y(t) + 4} textAnchor="end" className="axis">{pct(t)}</text>
        </g>
      ))}
      {ready <= yMax && (
        <g>
          <line x1={m.l} x2={W - m.r} y1={y(ready)} y2={y(ready)} className="ready-line" />
          <text x={W - m.r} y={y(ready) - 5} textAnchor="end" className="axis strong">ready (80%)</text>
        </g>
      )}
      <path d={path} className="curve" />
      {points.map((p, i) => <circle key={i} cx={x(p.effort)} cy={y(p.match)} r={i === 0 || i === points.length - 1 ? 4 : 2.4} className="curve-dot" />)}
      <text x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle" className="axis">effort points spent</text>
    </svg>
  );
}

export function JobMap({ jobs, routes = [], start = null, targetCode = null, startCode = null, ambient = false }) {
  const box = useMemo(() => {
    const xs = jobs.map((j) => j.x), ys = jobs.map((j) => j.y);
    return { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
  }, [jobs]);
  const W = 800, H = 520, pad = 28;
  const sx = (v) => pad + ((v - box.x0) / (box.x1 - box.x0)) * (W - 2 * pad);
  const sy = (v) => H - pad - ((v - box.y0) / (box.y1 - box.y0)) * (H - 2 * pad);
  const target = jobs.find((j) => j.code === targetCode);
  const origin = jobs.find((j) => j.code === startCode);
  const active = routes.find((r) => r.active) ?? routes[0];
  const startPt = start ? [sx(start[0]), sy(start[1])] : origin ? [sx(origin.x), sy(origin.y)] : null;
  const toPath = (r) => [startPt, ...r.hops.map((h) => [sx(h.x), sy(h.y)])].filter(Boolean).map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
  return (
    <svg className={`map${ambient ? " ambient" : ""}`} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Map of occupations. Jobs that need similar skills sit close together.">
      <g className="dots">{jobs.map((j) => <circle key={j.code} cx={sx(j.x)} cy={sy(j.y)} r="2.4" />)}</g>
      {routes.filter((r) => r !== active).map((r, i) => <path key={i} d={toPath(r)} className="route alt" />)}
      {active && <path d={toPath(active)} className="route main" />}
      {active && active.hops.slice(0, -1).map((h, i) => (
        <g key={h.title + i} className="stop">
          <circle cx={sx(h.x)} cy={sy(h.y)} r="6" />
          <text x={sx(h.x)} y={sy(h.y) - 11} textAnchor="middle">{h.title}</text>
        </g>
      ))}
      {startPt && <g className="start"><circle cx={startPt[0]} cy={startPt[1]} r="7" /><text x={startPt[0]} y={startPt[1] + 22} textAnchor="middle">You</text></g>}
      {target && (
        <g className="target">
          <circle cx={sx(target.x)} cy={sy(target.y)} r="9" className="pulse" />
          <circle cx={sx(target.x)} cy={sy(target.y)} r="6.5" />
          {!ambient && <text x={sx(target.x)} y={sy(target.y) - 14} textAnchor="middle">{target.title}</text>}
        </g>
      )}
    </svg>
  );
}
