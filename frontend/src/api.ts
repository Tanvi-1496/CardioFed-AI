export type HospitalId = "alpha" | "beta" | "gamma" | "delta";
export type Rhythm = "NSR" | "AF" | "TACHY" | "BRADY" | "SARRH";

export const HOSPITALS: HospitalId[] = ["alpha", "beta", "gamma", "delta"];
export const RHYTHMS: Rhythm[] = ["NSR", "AF", "TACHY", "BRADY", "SARRH"];
export const LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"];
export const hospitalName = (id: string) => `Hospital ${id[0].toUpperCase()}${id.slice(1)}`;

export interface Health {
  version: string;
  device: string;
  cohorts: string[];
  training: boolean;
  training_allowed: boolean;
  classes: Record<Rhythm, string>;
}

export interface Split {
  records: number;
  patients: number;
  class_counts: Record<Rhythm, number>;
}

export interface Cohort {
  name: string;
  source: "ptbxl" | "synthetic";
  strategy: string;
  hospitals: Record<HospitalId, { name: string; splits: Record<"train" | "val" | "test", Split> }>;
}

export interface RunConfig {
  cohort: string;
  mode: "federated" | "centralized" | "local";
  model: "cnn" | "transformer";
  strategy: "fedavg" | "fedprox";
  proximal_mu: number;
  hospital: HospitalId | null;
  rounds: number;
  local_epochs: number;
  clip_norm: number;
  noise_multiplier: number;
  seed: number;
}

export interface RunSummary {
  id: string;
  label: string;
  status: "running" | "completed" | "failed";
  error: string | null;
  created_at: string;
  config: RunConfig;
  source: string | null;
  test: Record<"accuracy" | "macro_f1" | "roc_auc" | "brier" | "ece", number> | null;
}

export interface Round {
  round: number;
  train_loss: number;
  accuracy: number;
  macro_f1: number;
  bytes_up?: number;
  bytes_down?: number;
  hospitals?: Record<
    HospitalId,
    { train_loss: number; update_norm: number; weight: number; macro_f1: number; accuracy: number }
  >;
}

export interface Bin {
  lower: number;
  upper: number;
  count: number;
  confidence: number | null;
  accuracy: number | null;
}

export interface Scores {
  records: number;
  accuracy: number;
  precision: number;
  sensitivity: number;
  specificity: number;
  macro_f1: number;
  roc_auc: number | null;
  brier: number;
  ece: number;
  confusion: number[][];
  reliability: Bin[];
  per_class: {
    class: Rhythm;
    support: number;
    precision: number;
    sensitivity: number;
    specificity: number;
    f1: number;
  }[];
}

export interface RunDetail extends Omit<RunSummary, "test"> {
  rounds: Round[];
  evaluation:
    | null
    | {
        test: Scores;
        uncalibrated: Pick<Scores, "brier" | "ece" | "reliability">;
        hospitals: Record<HospitalId, Scores>;
        macro_f1_interval: [number, number];
        best_round: number;
        temperature: number;
        training_seconds: number;
        parameters: number;
        epsilon: number | null;
      };
}

export interface Spread {
  mean: number;
  std: number | null;
}

export interface Group {
  label: string;
  model: string;
  mode: string;
  cohort: string;
  rounds: number;
  source: string;
  epsilon: number | null;
  seeds: number[];
  metrics: Record<string, Spread | null>;
  uncalibrated_ece: Spread;
  hospital_macro_f1: Record<HospitalId, Spread>;
}

export interface Prediction {
  predicted: Rhythm;
  confidence: number;
  probabilities: Record<Rhythm, number>;
  temperature: number;
  label: Rhythm | null;
  signal: number[][];
}

export interface Explanation {
  method: "gradcam" | "shap";
  target: Rhythm;
  relevance: number[];
  values: number[][] | null;
  leads: number[] | null;
  regions: { start: number; end: number; share: number }[];
  residual?: number;
  logit?: number;
  baseline?: number;
}

export type EcgSource = { record_id: string } | { signal: number[][] };

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, init).catch(() => {
    throw new Error("The API is not reachable. Is the backend running on port 8000?");
  });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = body?.detail;
    throw new Error(
      typeof detail === "string"
        ? detail
        : (detail?.[0]?.msg ?? `The API answered with status ${response.status}.`),
    );
  }
  return response.json();
}

export const get = <T>(path: string) => request<T>(path);
export const post = <T>(path: string, body: unknown) =>
  request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

export function parseUpload(file: File, samplingRate: number) {
  const form = new FormData();
  form.set("file", file);
  form.set("sampling_rate", String(samplingRate));
  return request<{ signal: number[][] }>("/ecg/parse", { method: "POST", body: form });
}
