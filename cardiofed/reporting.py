"""Combine repeated runs (same settings, different seeds) into mean and standard deviation."""

import statistics

METRICS = (
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "macro_f1",
    "roc_auc",
    "brier",
    "ece",
)


def group_runs(runs: list[dict]) -> list[dict]:
    """Group completed runs whose settings differ only by seed, in the order they were first run."""
    groups: dict[tuple, list[dict]] = {}
    for run in reversed(runs):  # list_runs() returns the newest first
        if run["status"] == "completed":
            key = tuple(sorted((k, str(v)) for k, v in run["config"].items() if k != "seed"))
            groups.setdefault(key, []).append(run)
    return [_summarise(members) for members in groups.values()]


def _spread(values: list[float]) -> dict:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else None,
    }


def _summarise(members: list[dict]) -> dict:
    first = members[0]
    evaluations = [m["evaluation"] for m in members]
    metrics = {}
    for name in METRICS:
        values = [e["test"][name] for e in evaluations]
        metrics[name] = None if None in values else _spread(values)
    return {
        "label": first["label"],
        "model": first["config"]["model"],
        "mode": first["config"]["mode"],
        "cohort": first["config"]["cohort"],
        "rounds": first["config"]["rounds"],
        "source": evaluations[0]["source"],
        "epsilon": evaluations[0]["epsilon"],
        "seeds": [m["config"]["seed"] for m in members],
        "run_ids": [m["id"] for m in members],
        "metrics": metrics,
        "uncalibrated_ece": _spread([e["uncalibrated"]["ece"] for e in evaluations]),
        "hospital_macro_f1": {
            hospital: _spread([e["hospitals"][hospital]["macro_f1"] for e in evaluations])
            for hospital in evaluations[0]["hospitals"]
        },
        "class_f1": {
            entry["class"]: _spread([e["test"]["per_class"][i]["f1"] for e in evaluations])
            for i, entry in enumerate(evaluations[0]["test"]["per_class"])
        },
        "training_seconds": _spread([e["training_seconds"] for e in evaluations]),
    }
