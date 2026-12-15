import { useState } from "react";
import type { PageProps } from "../App";
import { type Group, HOSPITALS, hospitalName, RHYTHMS, type RunDetail } from "../api";
import { DotRange, Reliability } from "../components/charts";
import { Card, defaultRun, Field, Message, RunPicker } from "../components/ui";
import { cohortName, modelName, number, percent, score, spread } from "../format";
import { useApi } from "../hooks";

export function Evaluation({ health, runs }: PageProps) {
  const groups = useApi<Group[]>("/comparison");
  const completed = runs.filter((r) => r.status === "completed");
  const [chosen, setChosen] = useState<string>();
  const [cohort, setCohort] = useState<string>();
  const run = completed.find((r) => r.id === chosen) ?? defaultRun(runs);
  const detail = useApi<RunDetail>(run ? `/runs/${run.id}` : null);
  if (!run) return <Message empty="No completed experiments yet." />;
  if (!groups.data || !detail.data?.evaluation) return <Message error={groups.error ?? detail.error} />;

  const { test, uncalibrated, hospitals, temperature } = detail.data.evaluation;
  const cohorts = [...new Set(groups.data.map((g) => g.cohort))];
  const shown = cohort ?? run.config.cohort;
  const rows = groups.data.filter((g) => g.cohort === shown);
  const metrics = ["accuracy", "precision", "sensitivity", "specificity", "macro_f1", "roc_auc", "brier", "ece"];
  const names = ["Accuracy", "Precision", "Recall (sensitivity)", "Specificity", "Macro F1", "ROC-AUC", "Brier", "ECE"];
  return (
    <>
      <Card title="All experiments" note="Test scores as mean ± standard deviation over seeds. For Brier and ECE, lower is better.">
        <Field label="Data">
          <select value={shown} onChange={(e) => setCohort(e.target.value)}>
            {cohorts.map((c) => <option key={c} value={c}>{cohortName(c)}</option>)}
          </select>
        </Field>
        <DotRange groups={rows} />
        <details>
          <summary>Show every metric</summary>
          <div className="scroll">
            <table>
              <thead><tr><th>Experiment</th><th>Model</th><th className="num">Seeds</th>{names.map((n) => <th key={n} className="num">{n}</th>)}</tr></thead>
              <tbody>
                {rows.map((g) => (
                  <tr key={g.label + g.model}>
                    <td>{g.label}</td><td>{modelName(g.model)}</td><td className="num">{g.seeds.length}</td>
                    {metrics.map((m) => <td key={m} className="num">{spread(g.metrics[m])}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </Card>
      <h2 className="section">One experiment in detail</h2>
      <RunPicker runs={completed} value={run.id} onChange={setChosen} />
      <div className="grid">
        <Card title="Confusion matrix" note="Rows are dataset labels, columns are predictions. Shading shows the share of each row.">
          <div className="scroll">
            <table className="heat">
              <thead><tr><th />{RHYTHMS.map((r) => <th key={r} className="num">{r}</th>)}</tr></thead>
              <tbody>
                {test.confusion.map((row, i) => {
                  const total = row.reduce((a, b) => a + b, 0);
                  return (
                    <tr key={RHYTHMS[i]}>
                      <th scope="row" title={health.classes[RHYTHMS[i]]}>{RHYTHMS[i]}</th>
                      {row.map((count, j) => (
                        <td key={j} className="num" title={`${percent(total ? count / total : 0)} of ${RHYTHMS[i]}`}
                          style={{ background: `color-mix(in srgb, var(--series-1) ${total ? (count / total) * 45 : 0}%, transparent)` }}>
                          {number(count)}
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
        <Card title="Calibration"
          note={`Temperature ${temperature.toFixed(2)} changes the calibration error from ${score(uncalibrated.ece)} to ${score(test.ece)} and the Brier score from ${score(uncalibrated.brier)} to ${score(test.brier)}. The dashed line is perfect calibration.`}>
          <Reliability before={uncalibrated.reliability} after={test.reliability} />
        </Card>
        <Card title="Scores for each rhythm">
          <div className="scroll">
            <table>
              <thead><tr><th>Rhythm</th><th className="num">ECGs</th><th className="num">Precision</th><th className="num">Sensitivity</th><th className="num">Specificity</th><th className="num">F1</th></tr></thead>
              <tbody>
                {test.per_class.map((c) => (
                  <tr key={c.class}>
                    <td>{health.classes[c.class]}</td><td className="num">{number(c.support)}</td><td className="num">{score(c.precision)}</td>
                    <td className="num">{score(c.sensitivity)}</td><td className="num">{score(c.specificity)}</td><td className="num">{score(c.f1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <Card title="Scores in each hospital" note="Small hospitals have few arrhythmia ECGs in the test set, so their macro F1 is uncertain.">
          <div className="scroll">
            <table>
              <thead><tr><th>Hospital</th><th className="num">ECGs</th><th className="num">Accuracy</th><th className="num">Macro F1</th><th className="num">ECE</th></tr></thead>
              <tbody>
                {HOSPITALS.map((id) => (
                  <tr key={id}>
                    <td>{hospitalName(id)}</td><td className="num">{number(hospitals[id].records)}</td><td className="num">{score(hospitals[id].accuracy)}</td>
                    <td className="num">{score(hospitals[id].macro_f1)}</td><td className="num">{score(hospitals[id].ece)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
    </>
  );
}
