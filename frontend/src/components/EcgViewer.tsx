import { memo } from "react";
import { type Explanation, LEADS } from "../api";

const WIDTH = 1000;
const ROW = 46;
const LEFT = 40;
const SCALE = 5; // pixels per standard deviation
const BIN = 5; // samples averaged for each overlay cell

const average = (values: number[], start: number) =>
  values.slice(start, start + BIN).reduce((sum, value) => sum + value, 0) / BIN;

function Overlay({ explanation }: { explanation: Explanation }) {
  const starts = Array.from({ length: WIDTH / BIN }, (_, i) => i * BIN);
  const cell = (x: number, y: number, height: number, color: string, opacity: number, key: string) =>
    opacity < 0.04 ? null : (
      <rect key={key} x={LEFT + x} y={y} width={BIN} height={height} fill={color} opacity={opacity} />
    );
  if (!explanation.values) {
    return starts.map((x) =>
      cell(x, 0, ROW * LEADS.length, "var(--heat)", 0.6 * average(explanation.relevance, x), `${x}`),
    );
  }
  const cells = explanation.values.map((lead) => starts.map((x) => average(lead, x)));
  const sorted = cells.flat().map(Math.abs).sort((a, b) => a - b);
  const top = sorted[Math.floor(sorted.length * 0.995)] || 1; // a few extremes would hide the rest
  return cells.flatMap((row, lead) =>
    row.map((value, i) =>
      cell(
        starts[i], lead * ROW + 1, ROW - 2, value > 0 ? "var(--positive)" : "var(--negative)",
        0.75 * Math.min(1, Math.abs(value) / top), `${lead}-${i}`,
      ),
    ),
  );
}

export const EcgViewer = memo(function EcgViewer({ signal, explanation }: {
  signal: number[][]; explanation?: Explanation;
}) {
  const height = ROW * LEADS.length;
  return (
    <div className="ecg">
      <svg viewBox={`0 0 ${LEFT + WIDTH} ${height + 22}`} role="img"
        aria-label={`Twelve-lead ECG, ten seconds${explanation ? `, with ${explanation.method} relevance for ${explanation.target}` : ""}`}>
        {Array.from({ length: 51 }, (_, i) => (
          <line key={i} x1={LEFT + i * 20} x2={LEFT + i * 20} y1={0} y2={height}
            stroke={i % 5 ? "var(--paper)" : "var(--paper-strong)"} />
        ))}
        {explanation && <Overlay explanation={explanation} />}
        {signal.map((lead, i) => (
          <g key={LEADS[i]}>
            <text x={4} y={i * ROW + ROW / 2 + 4}>{LEADS[i]}</text>
            <polyline fill="none" stroke="var(--trace)" strokeWidth={1.1} strokeLinejoin="round"
              points={lead
                .map((v, x) => `${LEFT + x},${(i * ROW + ROW / 2 - Math.max(-4.4, Math.min(4.4, v)) * SCALE).toFixed(1)}`)
                .join(" ")} />
          </g>
        ))}
        {Array.from({ length: 11 }, (_, i) => (
          <text key={i} x={LEFT + i * 100} y={height + 16} textAnchor={i === 10 ? "end" : "middle"}>{i} s</text>
        ))}
      </svg>
    </div>
  );
});
