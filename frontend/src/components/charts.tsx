import {
  CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import type { Bin, Group } from "../api";
import { modelName, spread } from "../format";

export interface Series { key: string; name: string; color: string }

const AXIS = { stroke: "var(--axis)", tick: { fill: "var(--text-2)", fontSize: 12 }, tickLine: false };
const TOOLTIP = {
  contentStyle: {
    background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 6, fontSize: 13,
  },
  labelStyle: { color: "var(--text)" },
  itemStyle: { color: "var(--text)" },
};

export function Trend({ data, series, domain, label }: {
  data: Record<string, number>[]; series: Series[]; domain?: [number | "auto", number]; label: string;
}) {
  return (
    <div className="chart" role="img" aria-label={label}>
      <ResponsiveContainer width="100%" height={240}>
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 4, left: -12 }}>
          <CartesianGrid stroke="var(--grid)" vertical={false} />
          <XAxis dataKey="round" {...AXIS} />
          <YAxis {...AXIS} axisLine={false} domain={domain ?? ["auto", "auto"]} />
          <Tooltip {...TOOLTIP} labelFormatter={(round) => `Round ${round}`}
            formatter={(value, name) => [Number(value).toFixed(3), name]} />
          {series.length > 1 && (
            <Legend iconType="plainline" itemSorter={null} formatter={(name) => <span className="legend">{name}</span>} />
          )}
          {series.map((line) => (
            <Line key={line.key} dataKey={line.key} name={line.name} stroke={line.color} strokeWidth={2}
              dot={data.length === 1} activeDot={{ r: 4 }} isAnimationActive={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function Reliability({ before, after }: { before: Bin[]; after: Bin[] }) {
  const data = after.map((bin, i) => ({
    confidence: (bin.lower + bin.upper) / 2,
    before: before[i].accuracy,
    after: bin.accuracy,
    countBefore: before[i].count,
    countAfter: bin.count,
  }));
  return (
    <div className="chart" role="img" aria-label="Accuracy against confidence, before and after calibration">
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 20, left: -8 }}>
          <CartesianGrid stroke="var(--grid)" />
          <XAxis dataKey="confidence" type="number" domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} {...AXIS}
            label={{ value: "Confidence", position: "insideBottom", offset: -12, fill: "var(--text-2)", fontSize: 12 }} />
          <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} {...AXIS} axisLine={false} />
          <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--text-2)"
            strokeDasharray="6 4" strokeWidth={1.5} />
          <Tooltip {...TOOLTIP} labelFormatter={(x) => `Confidence near ${Number(x).toFixed(2)}`}
            formatter={(value, name, item) => [
              `${Number(value).toFixed(3)} accuracy, ${item.payload[name === "Calibrated" ? "countAfter" : "countBefore"]} ECGs`,
              name,
            ]} />
          <Legend verticalAlign="top" iconType="plainline"
            formatter={(name) => <span className="legend">{name}</span>} />
          <Line dataKey="before" name="Uncalibrated" stroke="var(--series-2)" strokeWidth={2} connectNulls
            dot={{ r: 4 }} isAnimationActive={false} />
          <Line dataKey="after" name="Calibrated" stroke="var(--series-1)" strokeWidth={2} connectNulls
            dot={{ r: 4 }} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

/** Mean macro F1 for each configuration, with one standard deviation over seeds. */
export function DotRange({ groups }: { groups: Group[] }) {
  const rows = groups.map((group) => ({ group, f1: group.metrics.macro_f1! }));
  const low = Math.max(0, Math.floor(Math.min(...rows.map((r) => r.f1.mean - (r.f1.std ?? 0))) * 10) / 10);
  const x = (value: number) => `${((Math.min(Math.max(value, low), 1) - low) / (1 - low)) * 100}%`;
  return (
    <div className="dots">
      {rows.map(({ group, f1 }) => (
        <div className="dot-row" key={group.label + group.model + group.cohort}
          title={`${group.label}, ${modelName(group.model)}: ${spread(f1)} over ${group.seeds.length} seed(s)`}>
          <span>{group.label} <small>{modelName(group.model)}</small></span>
          <div className="track">
            {f1.std != null && (
              <i className="range" style={{ left: x(f1.mean - f1.std), right: `calc(100% - ${x(f1.mean + f1.std)})` }} />
            )}
            <i className="dot" style={{ left: x(f1.mean) }} />
          </div>
          <b>{f1.mean.toFixed(3)}</b>
        </div>
      ))}
      <div className="dot-row axis"><span /><div><span>{low.toFixed(1)}</span><span>1.0</span></div><b /></div>
    </div>
  );
}
