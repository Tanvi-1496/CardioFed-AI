import { useState } from "react";
import type { PageProps } from "../App";
import { type Group, type RunDetail } from "../api";
import { Card, defaultRun, Message, RunPicker, Stat } from "../components/ui";
import { megabytes, modelName, number, spread } from "../format";
import { useApi } from "../hooks";

const CROSSES = [
  ["Model weights", "Every round", "Averaged into the global model"],
  ["Number of training ECGs", "Every round", "Weight in the average"],
  ["Mean training loss and update size", "Every round", "Progress monitoring"],
  ["Validation confusion matrix (25 counts)", "Every round", "Choosing the best round"],
  ["Validation loss at 101 temperatures", "Every round", "Calibration without pooling data"],
];

export function Privacy({ runs }: PageProps) {
  const federated = runs.filter((r) => r.status === "completed" && r.config.mode === "federated");
  const [chosen, setChosen] = useState<string>();
  const run = federated.find((r) => r.id === chosen) ?? defaultRun(federated);
  const detail = useApi<RunDetail>(run ? `/runs/${run.id}` : null);
  const groups = useApi<Group[]>("/comparison");
  const noisy = groups.data?.filter(
    (g) => g.mode === "federated" && g.model === "cnn" && g.cohort === "ptbxl-site" && !g.label.startsWith("FedProx"),
  );
  return (
    <>
      <p className="lead">
        Federated learning keeps recordings inside each hospital. That lowers the exposure of patient data, but it is not a
        privacy guarantee on its own: model weights can still leak information about the data they were trained on.
      </p>
      <div className="grid">
        <Card title="Stays in the hospital">
          <ul>
            <li>ECG signals</li><li>Rhythm labels of individual ECGs</li>
            <li>Patient pseudonyms. The key that made them is discarded.</li><li>Predictions for individual validation ECGs</li>
          </ul>
        </Card>
        <Card title="Leaves the hospital">
          <div className="scroll">
            <table>
              <thead><tr><th>What</th><th>When</th><th>Why</th></tr></thead>
              <tbody>{CROSSES.map((row) => <tr key={row[0]}>{row.map((cell) => <td key={cell}>{cell}</td>)}</tr>)}</tbody>
            </table>
          </div>
        </Card>
      </div>
      {run ? (
        <Card title="Protection used in one experiment">
          <RunPicker runs={federated} value={run.id} onChange={setChosen} />
          {detail.data?.evaluation ? <Protection run={detail.data} /> : <Message error={detail.error} />}
        </Card>
      ) : <Message empty="No completed federated experiment yet." />}
      {!!noisy?.length && (
        <Card title="What protection costs"
          note="FedAvg with the 1D CNN on PTB-XL by recording site. Epsilon covers a hospital's whole contribution over all rounds, at delta 0.00001. Values above about 10 give no meaningful guarantee.">
          <div className="scroll">
            <table>
              <thead><tr><th>Experiment</th><th>Model</th><th className="num">Test macro F1</th><th className="num">Epsilon</th></tr></thead>
              <tbody>
                {noisy.map((g) => (
                  <tr key={g.label}>
                    <td>{g.label}</td><td>{modelName(g.model)}</td><td className="num">{spread(g.metrics.macro_f1)}</td>
                    <td className="num">{g.epsilon == null ? "no guarantee" : number(Math.round(g.epsilon))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
      <Card title="Not implemented">
        <ul>
          <li>Secure aggregation. The server sees each hospital's weights separately.</li>
          <li>Network encryption and authentication. All hospitals run in one process on one machine.</li>
          <li>Noise on the validation counts and losses.</li>
        </ul>
      </Card>
    </>
  );
}

function Protection({ run }: { run: RunDetail }) {
  const { clip_norm, noise_multiplier } = run.config;
  const last = run.rounds.at(-1)!;
  const epsilon = run.evaluation!.epsilon;
  return (
    <div className="stats">
      <Stat label="Update clipping" value={clip_norm ? `norm ≤ ${clip_norm}` : "Off"} />
      <Stat label="Noise multiplier" value={noise_multiplier ? String(noise_multiplier) : "Off"} />
      <Stat label="Epsilon" value={epsilon == null ? "None" : number(Math.round(epsilon))}
        detail={epsilon == null ? "no formal guarantee" : "for one hospital's contribution"} />
      <Stat label="Weights sent by hospitals" value={megabytes(last.bytes_up!)} detail={`over ${last.round} rounds`} />
    </div>
  );
}
