"""Command line: ``python -m cardiofed prepare | train | suite | runs``."""

import argparse
import dataclasses
import logging
from pathlib import Path

import yaml

from cardiofed import paths, tracking
from cardiofed.config import RunConfig
from cardiofed.data.cohort import build_cohort
from cardiofed.data.partition import STRATEGIES


def prepare(args: argparse.Namespace) -> None:
    if args.source == "ptbxl":
        from cardiofed.data.ptbxl import load_ptbxl

        records = load_ptbxl(paths.raw_ptbxl_dir())
    else:
        from cardiofed.data.synthetic import synthetic_records

        records = synthetic_records(seed=args.seed)
    for strategy in args.partition:
        name = f"{args.source}-{strategy}"
        manifest = build_cohort(records, name, strategy, args.alpha, args.seed)
        print(f"{name}:")
        for hospital in manifest["hospitals"].values():
            sizes = {split: values["records"] for split, values in hospital["splits"].items()}
            print(f"  {hospital['name']:<16} {sizes}")


def train(args: argparse.Namespace) -> None:
    from cardiofed.runner import execute

    names = {field.name for field in dataclasses.fields(RunConfig)}
    values = {k: v for k, v in vars(args).items() if k in names and v is not None}
    execute(RunConfig.from_dict(values), args.run_id)


def suite(args: argparse.Namespace) -> None:
    """Run every experiment in a YAML file, skipping those already completed."""
    from cardiofed.runner import execute

    plan = yaml.safe_load(args.file.read_text(encoding="utf-8"))
    finished = [r["config"] for r in tracking.list_runs() if r["status"] == "completed"]
    for seed in plan.get("seeds", [42]):
        for entry in plan["runs"]:
            config = RunConfig.from_dict({**plan.get("defaults", {}), "seed": seed, **entry})
            if config.to_dict() not in finished:
                execute(config)


def runs(_: argparse.Namespace) -> None:
    for run in tracking.list_runs():
        score = run["evaluation"]["test"]["macro_f1"] if run["evaluation"] else float("nan")
        print(f"{run['id']:<34} {run['status']:<10} {run['label']:<24} macro F1 {score:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="cardiofed", description=__doc__)
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("prepare", help="build hospital cohorts from a dataset")
    command.add_argument("--source", choices=("ptbxl", "synthetic"), default="ptbxl")
    command.add_argument("--partition", nargs="+", choices=STRATEGIES, default=["site"])
    command.add_argument("--alpha", type=float, default=0.5, help="Dirichlet concentration")
    command.add_argument("--seed", type=int, default=42)
    command.set_defaults(run=prepare)

    command = commands.add_parser("train", help="run one experiment")
    for field in dataclasses.fields(RunConfig):
        kind = field.type if field.type in (int, float) else str
        command.add_argument(f"--{field.name.replace('_', '-')}", type=kind)
    command.add_argument("--run-id")
    command.set_defaults(run=train)

    command = commands.add_parser("suite", help="run every experiment in a YAML file")
    command.add_argument("file", type=Path)
    command.set_defaults(run=suite)

    command = commands.add_parser("runs", help="list recorded experiments")
    command.set_defaults(run=runs)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        args.run(args)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
