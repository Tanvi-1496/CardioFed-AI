import { useEffect, useState } from "react";
import type { PageProps } from "../App";
import {
  type EcgSource, type Explanation, HOSPITALS, type HospitalId, hospitalName, LEADS, parseUpload, post,
  type Prediction, type Rhythm, RHYTHMS,
} from "../api";
import { EcgViewer } from "../components/EcgViewer";
import { Card, defaultRun, Field, Message, RunPicker } from "../components/ui";
import { percent } from "../format";
import { useApi } from "../hooks";

type Method = Explanation["method"];

export function Analysis({ health, runs }: PageProps) {
  const completed = runs.filter((run) => run.status === "completed");
  const [chosen, setChosen] = useState<string>();
  const run = completed.find((r) => r.id === chosen) ?? defaultRun(runs);
  const [hospital, setHospital] = useState<HospitalId>("alpha");
  const [rhythm, setRhythm] = useState<Rhythm | "">("AF");
  const [record, setRecord] = useState<string>();
  const [upload, setUpload] = useState<{ name: string; signal: number[][] }>();
  const [rate, setRate] = useState(500);
  const [uploadError, setUploadError] = useState<string>();

  const filter = new URLSearchParams({ hospital, ...(rhythm && { rhythm }) });
  const records = useApi<{ id: string; label: Rhythm }[]>(run ? `/cohorts/${run.config.cohort}/records?${filter}` : null);
  if (!run) return <Message empty="Train a model first, on the Federated training page." />;
  const selected = records.data?.find((r) => r.id === record)?.id ?? records.data?.[0]?.id;

  async function readFile(file?: File) {
    if (!file) return;
    try {
      setUpload({ name: file.name, ...(await parseUpload(file, rate)) });
      setUploadError(undefined);
    } catch (problem) {
      setUpload(undefined);
      setUploadError((problem as Error).message);
    }
  }
  return (
    <>
      <div className="controls">
        <RunPicker runs={completed} value={run.id} onChange={setChosen} />
        <Field label="Hospital">
          <select value={hospital} disabled={!!upload} onChange={(e) => setHospital(e.target.value as HospitalId)}>
            {HOSPITALS.map((id) => <option key={id} value={id}>{hospitalName(id)}</option>)}
          </select>
        </Field>
        <Field label="True rhythm">
          <select value={rhythm} disabled={!!upload} onChange={(e) => setRhythm(e.target.value as Rhythm | "")}>
            <option value="">Any</option>
            {RHYTHMS.map((id) => <option key={id} value={id}>{health.classes[id]}</option>)}
          </select>
        </Field>
        <Field label="Held-out ECG">
          <select value={selected ?? ""} disabled={!!upload || !selected} onChange={(e) => setRecord(e.target.value)}>
            {records.data?.map((r) => <option key={r.id} value={r.id}>{r.id} ({r.label})</option>)}
          </select>
        </Field>
      </div>
      <details className="upload">
        <summary>Analyse your own CSV</summary>
        <p className="note">
          One column per lead, in the order {LEADS.join(", ")} or with those names as a header. At least ten seconds. The
          file is processed in memory and is not stored.
        </p>
        <div className="controls">
          <Field label="Sampling rate (Hz)"><input type="number" min={50} max={2000} value={rate} onChange={(e) => setRate(Number(e.target.value))} /></Field>
          <Field label="CSV file"><input type="file" accept=".csv,text/csv" onChange={(e) => readFile(e.target.files?.[0])} /></Field>
          {upload && <button type="button" className="secondary" onClick={() => setUpload(undefined)}>Close {upload.name}</button>}
        </div>
        {uploadError && <Message error={uploadError} />}
      </details>
      {records.error && !upload && <Message error={records.error} />}
      {records.data && !selected && !upload && <Message empty="This hospital has no held-out ECG with that rhythm." />}
      {upload
        ? <Result key={`${run.id}${upload.name}`} runId={run.id} source={{ signal: upload.signal }} classes={health.classes} />
        : selected && <Result key={run.id + selected} runId={run.id} source={{ record_id: selected }} classes={health.classes} />}
    </>
  );
}

function Result({ runId, source, classes }: { runId: string; source: EcgSource; classes: Record<Rhythm, string> }) {
  const [prediction, setPrediction] = useState<Prediction>();
  const [explanation, setExplanation] = useState<Explanation>();
  const [method, setMethod] = useState<Method | "none">("gradcam");
  const [target, setTarget] = useState<Rhythm>();
  const [error, setError] = useState<string>();

  // The parent remounts this component for every new ECG or model, so both effects run per ECG.
  useEffect(() => {
    let active = true;
    post<Prediction>("/predict", { run_id: runId, ...source }).then(
      (result) => active && setPrediction(result),
      (problem: Error) => active && setError(problem.message),
    );
    return () => { active = false; };
  }, []);

  const explained = target ?? prediction?.predicted;
  useEffect(() => {
    setExplanation(undefined);
    if (!explained || method === "none") return;
    let active = true;
    post<Explanation>("/explain", { run_id: runId, ...source, method, target: explained }).then(
      (result) => active && setExplanation(result),
      (problem: Error) => active && setError(problem.message),
    );
    return () => { active = false; };
  }, [explained, method]);

  if (error) return <Message error={error} />;
  if (!prediction || !explained) return <Message />;
  const { label, predicted } = prediction;
  return (
    <div className="analysis">
      <Card title="Prediction">
        <p className="verdict">{classes[predicted]}</p>
        <p className="note">{percent(prediction.confidence)} calibrated confidence</p>
        {label && (
          <p className={`status ${label === predicted ? "completed" : "failed"}`}>
            <span aria-hidden>{label === predicted ? "✓" : "✕"}</span>{" "}
            {label === predicted ? "Matches the dataset label" : `Dataset label: ${classes[label]}`}
          </p>
        )}
        <div className="bars">
          {RHYTHMS.map((rhythm) => (
            <button type="button" key={rhythm} className="bar-row" aria-pressed={rhythm === explained}
              title={`Explain the score for ${classes[rhythm]}`} onClick={() => setTarget(rhythm)}>
              <span>{classes[rhythm]}</span><b>{percent(prediction.probabilities[rhythm])}</b>
              <i><i style={{ width: percent(prediction.probabilities[rhythm]) }} /></i>
            </button>
          ))}
        </div>
        <p className="note">Select a rhythm to see what supports it.</p>
      </Card>
      <Card title={method === "none" ? "ECG" : `What drives the score for ${classes[explained].toLowerCase()}`}>
        <div className="segmented" role="group" aria-label="Explanation method">
          {(["none", "gradcam", "shap"] as const).map((value) => (
            <button type="button" key={value} aria-pressed={method === value} onClick={() => setMethod(value)}>
              {{ none: "ECG only", gradcam: "Grad-CAM", shap: "SHAP" }[value]}
            </button>
          ))}
        </div>
        <Key method={method} loading={method !== "none" && !explanation} />
        <EcgViewer signal={prediction.signal} explanation={explanation} />
        {explanation && <Findings explanation={explanation} />}
      </Card>
    </div>
  );
}

function Key({ method, loading }: { method: Method | "none"; loading: boolean }) {
  if (loading) return <p className="note">Computing…</p>;
  if (method === "gradcam")
    return <p className="note key"><i className="swatch heat-swatch" /> Stronger colour means more relevant. The map covers time only, so all leads share it.</p>;
  if (method === "shap")
    return (
      <p className="note key">
        <i className="swatch" style={{ background: "var(--positive)" }} /> supports this rhythm
        <i className="swatch" style={{ background: "var(--negative)" }} /> counts against it
      </p>
    );
  return <p className="note">Filtered to 0.5–40 Hz and scaled for each lead, exactly as the model sees it.</p>;
}

function Findings({ explanation }: { explanation: Explanation }) {
  const leads = explanation.leads
    ?.map((share, i) => ({ lead: LEADS[i], share })).sort((a, b) => b.share - a.share).slice(0, 3);
  if (!explanation.regions.length)
    return <p className="note">No part of this ECG raises the score for this rhythm.</p>;
  return (
    <div className="findings">
      <div>
        <h3>Most relevant time windows</h3>
        <ul>
          {explanation.regions.map((r) => (
            <li key={r.start}>{r.start.toFixed(2)}–{r.end.toFixed(2)} s <small>{percent(r.share, 0)} of relevance</small></li>
          ))}
        </ul>
      </div>
      {leads && (
        <div>
          <h3>Most relevant leads</h3>
          <ul>{leads.map(({ lead, share }) => <li key={lead}>{lead} <small>{percent(share, 0)} of attribution</small></li>)}</ul>
        </div>
      )}
      {explanation.residual != null && (
        <div>
          <h3>Additivity check</h3>
          <p>
            Score {explanation.logit!.toFixed(2)}, background {explanation.baseline!.toFixed(2)}, unexplained by sampling{" "}
            {explanation.residual.toFixed(2)}
          </p>
        </div>
      )}
    </div>
  );
}
