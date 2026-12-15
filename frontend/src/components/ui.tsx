import type { ReactNode } from "react";
import type { RunSummary } from "../api";
import { modelName } from "../format";

export function Card({ title, note, children, className = "" }: {
  title?: string; note?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={`card ${className}`}>
      {title && <h2>{title}</h2>}
      {note && <p className="note">{note}</p>}
      {children}
    </section>
  );
}

export function Stat({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className="stat-value">{value}</span>
      {detail && <span className="stat-detail">{detail}</span>}
    </div>
  );
}

export function Message({ error, empty }: { error?: string; empty?: string }) {
  if (error) return <p className="message error" role="alert">{error}</p>;
  return <p className="message">{empty ?? "Loading…"}</p>;
}

const STATUS = { completed: ["✓", "Completed"], running: ["●", "Running"], failed: ["✕", "Failed"] };

export function Status({ value }: { value: RunSummary["status"] }) {
  const [icon, text] = STATUS[value];
  return <span className={`status ${value}`}><span aria-hidden>{icon}</span> {text}</span>;
}

export function Field({ label, children }: { label: string; children: ReactNode }) {
  return <label className="field"><span>{label}</span>{children}</label>;
}

export const runName = (run: Pick<RunSummary, "label" | "config">) =>
  `${run.label}, ${modelName(run.config.model)}, seed ${run.config.seed}`;

export function RunPicker({ runs, value, onChange }: {
  runs: RunSummary[]; value: string; onChange: (id: string) => void;
}) {
  const cohorts = [...new Set(runs.map((run) => run.config.cohort))];
  return (
    <Field label="Experiment">
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {cohorts.map((cohort) => (
          <optgroup key={cohort} label={cohort}>
            {runs.filter((run) => run.config.cohort === cohort).map((run) => (
              <option key={run.id} value={run.id}>{runName(run)}</option>
            ))}
          </optgroup>
        ))}
      </select>
    </Field>
  );
}

/** The run to open first: plain FedAvg with the CNN if there is one, never picked by score. */
export function defaultRun(runs: RunSummary[]): RunSummary | undefined {
  const done = runs.filter((run) => run.status === "completed");
  const plain = done.filter(
    ({ config: c }) => c.mode === "federated" && c.strategy === "fedavg" && c.model === "cnn" && !c.clip_norm,
  );
  return (
    plain.find((run) => run.config.cohort === "ptbxl-site" && run.config.seed === 42) ?? plain[0] ?? done[0]
  );
}
