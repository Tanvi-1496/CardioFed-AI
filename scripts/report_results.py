"""Export the tracked experiments to docs/results: one JSON file, one table file, one figure.

Every number in docs/EXPERIMENTS.md comes from these files, so rerunning the suite and this
script (``python -m scripts.report_results``) is enough to check or refresh them.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cardiofed import tracking
from cardiofed.constants import CLASSES, HOSPITALS
from cardiofed.data.cohort import read_manifest
from cardiofed.reporting import METRICS, group_runs

OUT = Path(__file__).resolve().parent.parent / "docs" / "results"
MODEL_NAMES = {"cnn": "1D CNN", "transformer": "Transformer"}
HEADERS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "macro_f1": "Macro F1",
    "roc_auc": "ROC-AUC",
    "brier": "Brier",
    "ece": "ECE",
}


def cell(value: dict | None) -> str:
    if value is None:
        return "–"
    return f"{value['mean']:.3f}" + ("" if value["std"] is None else f" ± {value['std']:.3f}")


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def name(group: dict) -> list[str]:
    return [group["label"], MODEL_NAMES[group["model"]]]


def write_tables(groups: list[dict]) -> str:
    parts = []
    for cohort in dict.fromkeys(g["cohort"] for g in groups):
        members = [g for g in groups if g["cohort"] == cohort]
        rows = [
            [*name(g), str(len(g["seeds"])), *(cell(g["metrics"][m]) for m in METRICS)]
            for g in members
        ]
        headers = ["Training", "Model", "Seeds", *(HEADERS[m] for m in METRICS)]
        parts.append(f"### Test scores: {cohort}\n\n{table(headers, rows)}")

        rows = [[*name(g), *(cell(g["class_f1"][c]) for c in CLASSES)] for g in members]
        parts.append(
            f"### F1 for each rhythm: {cohort}\n\n{table(['Training', 'Model', *CLASSES], rows)}"
        )

        rows = [[*name(g), *(cell(g["hospital_macro_f1"][h]) for h in HOSPITALS)] for g in members]
        headers = ["Training", "Model", *(h.title() for h in HOSPITALS)]
        parts.append(f"### Macro F1 in each hospital: {cohort}\n\n{table(headers, rows)}")

        rows = [[*name(g), cell(g["uncalibrated_ece"]), cell(g["metrics"]["ece"])] for g in members]
        headers = ["Training", "Model", "ECE before", "ECE after"]
        parts.append(f"### Effect of temperature scaling: {cohort}\n\n{table(headers, rows)}")

        manifest = read_manifest(cohort)["hospitals"]
        rows = [
            [
                manifest[h]["name"],
                *(f"{s['records']:,} / {s['patients']:,}" for s in manifest[h]["splits"].values()),
                *(f"{manifest[h]['splits']['train']['class_counts'][c]:,}" for c in CLASSES),
            ]
            for h in HOSPITALS
        ]
        headers = ["Hospital", "Train", "Validation", "Test", *(f"{c} (train)" for c in CLASSES)]
        parts.append(f"### ECGs / patients: {cohort}\n\n{table(headers, rows)}")
    return "\n\n".join(parts) + "\n"


def write_figure(groups: list[dict], path: Path) -> None:
    """Macro F1 by recording site, without the privacy runs: mean and deviation over seeds."""
    rows = [g for g in groups if g["cohort"] == "ptbxl-site" and "clipping" not in g["label"]][::-1]
    figure, axis = plt.subplots(figsize=(8, 0.36 * len(rows) + 1), layout="constrained")
    for y, group in enumerate(rows):
        f1 = group["metrics"]["macro_f1"]
        axis.plot(
            [f1["mean"] - (f1["std"] or 0), f1["mean"] + (f1["std"] or 0)],
            [y, y],
            color="#9dc8f7",
            linewidth=6,
            solid_capstyle="round",
        )
        axis.plot(f1["mean"], y, "o", color="#257de0", markersize=8, markeredgecolor="white")
    axis.set_yticks(range(len(rows)), [", ".join(name(g)) for g in rows])
    axis.set_xlabel("Test macro F1 (mean ± one standard deviation over seeds)")
    axis.grid(axis="x", color="#e9ecf0")
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    figure.savefig(path, dpi=160)


def main() -> None:
    groups = [g for g in group_runs(tracking.list_runs()) if g["source"] == "ptbxl"]
    if not groups:
        raise SystemExit("no completed PTB-XL runs to report")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ptbxl.json").write_text(json.dumps(groups, indent=1) + "\n", encoding="utf-8")
    (OUT / "TABLES.md").write_text(
        "# Generated result tables\n\nWritten by `scripts/report_results.py`. Do not edit.\n\n"
        + write_tables(groups),
        encoding="utf-8",
    )
    write_figure(groups, OUT / "macro-f1.png")
    print(f"wrote {len(groups)} configurations to {OUT}")


if __name__ == "__main__":
    main()
