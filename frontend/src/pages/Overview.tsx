import type { PageProps } from "../App";
import type { Cohort, Group, RunDetail } from "../api";
import { DotRange } from "../components/charts";
import { Card, defaultRun, Message, RunPicker, Stat, Status } from "../components/ui";
import { cohortName, modelName, number, percent, score } from "../format";
import { useApi } from "../hooks";
import { useState } from "react";

export function Overview({ runs }: PageProps) {
  const [chosen, setChosen] = useState<string>();
  const run = runs.find((r) => r.id === chosen) ?? defaultRun(runs);
  const detail = useApi<RunDetail>(run ? `/runs/${run.id}` : null);
  const cohort = useApi<Cohort>(run ? `/cohorts/${run.config.cohort}` : null);
  const groups = useApi<Group[]>("/comparison");
  if (!run) return <Message empty="No completed experiments yet. Start one on the Federated training page." />;
  if (!detail.data?.evaluation || !cohort.data || !groups.data)
    return <Message error={detail.error ?? cohort.error ?? groups.error} />;

  const { evaluation } = detail.data;
  const splits = Object.values(cohort.data.hospitals).flatMap((h) => Object.values(h.splits));
  const main = groups.data.filter(
    (g) => g.cohort === run.config.cohort && g.mode !== "local" && g.epsilon == null && !g.label.includes("clipping"),
  );
  return (
    <>
      <p className="lead">
        Four simulated hospitals train one ECG rhythm classifier. Each keeps its recordings and shares only model
        weights and summary counts.
      </p>
      <RunPicker runs={runs.filter((r) => r.status === "completed")} value={run.id} onChange={setChosen} />
      {evaluation && cohort.data.source === "synthetic" && (
        <p className="message">This run used synthetic ECGs. Its scores say nothing about real ECGs.</p>
      )}
      <div className="stats">
        <Stat label="Test macro F1" value={score(evaluation.test.macro_f1)}
          detail={`95% interval ${evaluation.macro_f1_interval.map(score).join(" to ")}`} />
        <Stat label="Test accuracy" value={percent(evaluation.test.accuracy)}
          detail={`${number(evaluation.test.records)} held-out ECGs`} />
        <Stat label="ROC-AUC" value={score(evaluation.test.roc_auc)} detail="one versus rest, macro" />
        <Stat label="Calibration error" value={score(evaluation.test.ece)}
          detail={`${score(evaluation.uncalibrated.ece)} before calibration`} />
        <Stat label="ECGs in the network" value={number(splits.reduce((n, s) => n + s.records, 0))}
          detail={`${number(splits.reduce((n, s) => n + s.patients, 0))} patients`} />
      </div>
      <Card title="Centralised and federated training"
        note={`Test macro F1 on ${cohortName(run.config.cohort)}. The band is one standard deviation over seeds.`}>
        {main.length ? <DotRange groups={main} /> : <Message empty="Nothing to compare yet." />}
      </Card>
      <Card title="Latest experiments">
        <div className="scroll">
          <table>
            <thead><tr><th>Experiment</th><th>Model</th><th>Data</th><th>Status</th><th className="num">Macro F1</th></tr></thead>
            <tbody>
              {runs.slice(0, 8).map((r) => (
                <tr key={r.id}>
                  <td>{r.label}</td><td>{modelName(r.config.model)}</td><td>{cohortName(r.config.cohort)}</td>
                  <td><Status value={r.status} /></td><td className="num">{score(r.test?.macro_f1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
