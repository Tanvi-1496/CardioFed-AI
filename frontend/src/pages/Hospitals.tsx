import { useState } from "react";
import type { PageProps } from "../App";
import { type Cohort, HOSPITALS, RHYTHMS } from "../api";
import { Card, Field, Message } from "../components/ui";
import { cohortName, number, percent } from "../format";
import { useApi } from "../hooks";

const PARTITIONS: Record<string, string> = {
  site: "Patients follow the recording site stored in the dataset. The three largest sites are Alpha, Beta and Gamma, and all the others form Delta.",
  dirichlet: "Each rhythm is split between hospitals by a Dirichlet draw, which creates strong label skew.",
  iid: "Patients are spread evenly at random, so all hospitals look alike.",
};

export function Hospitals({ health }: PageProps) {
  const [chosen, setChosen] = useState<string>();
  const name = chosen ?? (health.cohorts.includes("ptbxl-site") ? "ptbxl-site" : health.cohorts[0]);
  const { data, error } = useApi<Cohort>(name ? `/cohorts/${name}` : null);
  if (!name) return <Message empty="No cohort has been prepared. Run: python -m cardiofed prepare" />;
  if (!data) return <Message error={error} />;

  const train = HOSPITALS.map((id) => data.hospitals[id].splits.train);
  const total = train.reduce((sum, split) => sum + split.records, 0);
  const share = (hospital: number, rhythm: (typeof RHYTHMS)[number]) =>
    train[hospital].class_counts[rhythm] / train[hospital].records;
  return (
    <>
      <Field label="Partition">
        <select value={name} onChange={(event) => setChosen(event.target.value)}>
          {health.cohorts.map((cohort) => <option key={cohort} value={cohort}>{cohortName(cohort)}</option>)}
        </select>
      </Field>
      <p className="lead">{PARTITIONS[data.strategy]}</p>
      <div className="network">
        <div className="server">
          <strong>Federated server</strong>
          <span>Averages model weights. Never receives ECGs, labels or patient pseudonyms.</span>
        </div>
        <div className="links" aria-hidden>
          {HOSPITALS.map((id) => <span key={id}>↑ weights and counts<br />↓ global model</span>)}
        </div>
        <div className="hospitals">
          {HOSPITALS.map((id, i) => (
            <article key={id} className="hospital" style={{ borderTopColor: `var(--series-${i + 1})` }}>
              <h3>{data.hospitals[id].name}</h3>
              <dl>
                <dt>Training ECGs</dt><dd>{number(train[i].records)}</dd>
                <dt>Patients</dt><dd>{number(train[i].patients)}</dd>
                <dt>Averaging weight</dt><dd>{percent(train[i].records / total)}</dd>
                <dt>Validation ECGs</dt><dd>{number(data.hospitals[id].splits.val.records)}</dd>
                <dt>Test ECGs</dt><dd>{number(data.hospitals[id].splits.test.records)}</dd>
              </dl>
            </article>
          ))}
        </div>
      </div>
      <Card title="Rhythm mix in each hospital"
        note="Share of the hospital's training ECGs, with the count below. Within a row, darker cells hold a larger share.">
        <div className="scroll">
          <table className="heat">
            <thead><tr><th>Rhythm</th>{HOSPITALS.map((id) => <th key={id} className="num">{data.hospitals[id].name}</th>)}</tr></thead>
            <tbody>
              {RHYTHMS.map((rhythm) => {
                const shares = HOSPITALS.map((_, i) => share(i, rhythm));
                const top = Math.max(...shares);
                return (
                  <tr key={rhythm}>
                    <td>{health.classes[rhythm]} <small>{rhythm}</small></td>
                    {shares.map((value, i) => (
                      <td key={i} className="num"
                        style={{ background: `color-mix(in srgb, var(--series-1) ${top ? (value / top) ** 2 * 35 : 0}%, transparent)` }}>
                        {percent(value)}<br /><small>{number(train[i].class_counts[rhythm])}</small>
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
    </>
  );
}
