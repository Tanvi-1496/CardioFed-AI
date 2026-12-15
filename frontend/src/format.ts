import type { Spread } from "./api";

export const number = (value: number) => value.toLocaleString("en-GB");
export const score = (value: number | null | undefined) => (value == null ? "–" : value.toFixed(3));
export const percent = (value: number, digits = 1) => `${(value * 100).toFixed(digits)}%`;
export const spread = (value: Spread | null) =>
  value == null ? "–" : `${value.mean.toFixed(3)}${value.std == null ? "" : ` ± ${value.std.toFixed(3)}`}`;
export const megabytes = (bytes: number) => `${(bytes / 1e6).toFixed(bytes < 1e7 ? 1 : 0)} MB`;
export const modelName = (model: string) => (model === "cnn" ? "1D CNN" : "Transformer");
export const cohortName = (cohort: string) => {
  const [source, partition] = cohort.split("-");
  const names: Record<string, string> = { site: "recording site", dirichlet: "Dirichlet skew", iid: "IID" };
  return `${source === "ptbxl" ? "PTB-XL" : "Synthetic"}, ${names[partition] ?? partition}`;
};
