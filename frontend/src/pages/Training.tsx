import { type FormEvent, useState } from "react";
import type { PageProps } from "../App";
import { HOSPITALS, hospitalName, post, type RunDetail } from "../api";
import { Trend } from "../components/charts";
import { Card, defaultRun, Field, Message, RunPicker, Stat, Status } from "../components/ui";
import { cohortName, megabytes, percent, score } from "../format";
import { useApi } from "../hooks";

const FEDERATED = HOSPITALS.map((id, i) => ({
  key: id, name: hospitalName(id), color: `var(--series-${i + 1})`,
}));

export function Training({ health, runs }: PageProps) {
  const [chosen, setChosen] = useState<string>();
  const run = runs.find((r) => r.id === (chosen ?? runs.find((x) => x.status === "running")?.id)) ?? defaultRun(runs);
  const detail = useApi<RunDetail>(run ? `/runs/${run.id}` : null, run?.status === "running" ? 2000 : undefined);
  return (
    <>
      {run && <RunPicker runs={runs} value={run.id} onChange={setChosen} />}
      {detail.data ? <Progress run={detail.data} /> : run && <Message error={detail.error} />}
      {!run && <Message empty="No experiments yet. Start the first one below." />}
      <StartRun cohorts={health.cohorts} busy={health.training} allowed={health.training_allowed} onStart={setChosen} />
    </>
  );
}

function Progress({ run }: { run: RunDetail }) {
  const last = run.rounds.at(-1);
  if (run.status === "failed") return <Message error={`This run failed. ${run.error}`} />;
  if (!last) return <Message empty="The run is starting…" />;
  const best = run.rounds.reduce((a, b) => (b.macro_f1 > a.macro_f1 ? b : a));
  const pick = (key: "macro_f1" | "train_loss" | "update_norm") =>
    run.rounds.map((r) => ({
      round: r.round,
      ...Object.fromEntries(HOSPITALS.map((id) => [id, r.hospitals?.[id][key] ?? 0])),
    }));
  return (
    <>
      <div className="stats">
        <Stat label="Progress" value={`${last.round} / ${run.config.rounds}`} detail="rounds" />
        <Stat label="Best validation macro F1" value={score(best.macro_f1)} detail={`round ${best.round}, used for testing`} />
        <Stat label="Training loss" value={score(last.train_loss)} detail="weighted mean, latest round" />
        {last.bytes_up != null && (
          <Stat label="Weights exchanged" value={megabytes(last.bytes_up + last.bytes_down!)}
            detail={`${megabytes(last.bytes_up)} up, ${megabytes(last.bytes_down!)} down`} />
        )}
        <div className="stat"><span className="stat-label">Status</span><Status value={run.status} /></div>
      </div>
      <div className="grid">
        <Card title="Global validation macro F1">
          <Trend domain={["auto", 1]} label="Global validation macro F1 by round" data={run.rounds.map(({ round, macro_f1 }) => ({ round, macro_f1 }))}
            series={[{ key: "macro_f1", name: "Macro F1", color: "var(--series-1)" }]} />
        </Card>
        {last.hospitals ? (
          <>
            <Card title="Validation macro F1 in each hospital"><Trend label="Validation macro F1 by hospital" data={pick("macro_f1")} domain={["auto", 1]} series={FEDERATED} /></Card>
            <Card title="Local training loss"><Trend label="Training loss by hospital" data={pick("train_loss")} series={FEDERATED} /></Card>
            <Card title="Distance moved from the global model" note="L2 norm of each hospital's update, before any clipping.">
              <Trend label="Update norm by hospital" data={pick("update_norm")} series={FEDERATED} />
            </Card>
          </>
        ) : (
          <Card title="Training loss">
            <Trend label="Training loss by round" data={run.rounds.map(({ round, train_loss }) => ({ round, train_loss }))}
              series={[{ key: "train_loss", name: "Training loss", color: "var(--series-1)" }]} />
          </Card>
        )}
      </div>
      {last.hospitals && (
        <Card title={`Round ${last.round} in numbers`}>
          <div className="scroll">
            <table>
              <thead><tr><th>Hospital</th><th className="num">Averaging weight</th><th className="num">Training loss</th><th className="num">Update norm</th><th className="num">Validation macro F1</th></tr></thead>
              <tbody>
                {HOSPITALS.map((id) => {
                  const h = last.hospitals![id];
                  return (
                    <tr key={id}>
                      <td>{hospitalName(id)}</td><td className="num">{percent(h.weight)}</td><td className="num">{score(h.train_loss)}</td>
                      <td className="num">{h.update_norm.toFixed(2)}</td><td className="num">{score(h.macro_f1)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  );
}

function StartRun({ cohorts, busy, allowed, onStart }: {
  cohorts: string[]; busy: boolean; allowed: boolean; onStart: (id: string) => void;
}) {
  const [error, setError] = useState<string>();
  const [method, setMethod] = useState("fedavg");
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const federated = method !== "centralized";
    try {
      const { run_id } = await post<{ run_id: string }>("/runs", {
        cohort: form.get("cohort"),
        model: form.get("model"),
        mode: federated ? "federated" : "centralized",
        strategy: federated ? method : "fedavg",
        rounds: Number(form.get("rounds")),
        ...(method === "fedprox" && { proximal_mu: Number(form.get("mu")) }),
      });
      setError(undefined);
      onStart(run_id);
    } catch (problem) {
      setError((problem as Error).message);
    }
  }
  return (
    <Card title="Start a run" note="Training happens on the machine that hosts the API, one run at a time.">
      <form className="controls" onSubmit={submit}>
        <Field label="Data"><select name="cohort">{cohorts.map((c) => <option key={c} value={c}>{cohortName(c)}</option>)}</select></Field>
        <Field label="Model"><select name="model"><option value="cnn">1D CNN</option><option value="transformer">Transformer</option></select></Field>
        <Field label="Method">
          <select value={method} onChange={(e) => setMethod(e.target.value)}>
            <option value="fedavg">FedAvg</option><option value="fedprox">FedProx</option><option value="centralized">Centralised</option>
          </select>
        </Field>
        {method === "fedprox" && <Field label="Proximal mu"><input name="mu" type="number" defaultValue={0.01} min={0} max={10} step="any" /></Field>}
        <Field label="Rounds"><input name="rounds" type="number" defaultValue={10} min={1} max={100} /></Field>
        <button disabled={busy || !allowed || !cohorts.length}>{busy ? "A run is in progress" : "Start training"}</button>
      </form>
      {!allowed && <p className="note">Starting runs is switched off on this server.</p>}
      {error && <Message error={error} />}
    </Card>
  );
}
