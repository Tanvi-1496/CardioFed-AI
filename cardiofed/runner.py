"""Run one experiment from start to finish: train, select, calibrate, test and record."""

import logging
import time
import uuid

import numpy as np
import torch

from cardiofed import paths, tracking
from cardiofed.config import RunConfig
from cardiofed.constants import HOSPITALS
from cardiofed.data.cohort import load_split, read_manifest
from cardiofed.evaluation.calibration import (
    best_temperature,
    calibrated_probabilities,
    temperature_losses,
)
from cardiofed.evaluation.metrics import (
    bootstrap_macro_f1,
    confusion_matrix,
    confusion_metrics,
    evaluate_probabilities,
)
from cardiofed.federated.privacy import hospital_level_epsilon
from cardiofed.federated.server import FederatedServer, RoundCallback
from cardiofed.models import build_model, count_parameters
from cardiofed.training import Batchable, make_optimizer, pick_device, predict_logits, train_round

log = logging.getLogger("cardiofed")


def new_run_id(config: RunConfig) -> str:
    kind = config.strategy if config.mode == "federated" else config.mode
    return f"{kind}-{config.model}-{uuid.uuid4().hex[:8]}"


def train_pooled(config: RunConfig, hospitals: tuple[str, ...], on_round: RoundCallback) -> dict:
    """Train on the pooled records of ``hospitals``: all four for the baseline, or just one.

    One "round" is ``local_epochs`` passes over the data, so a pooled run sees every record as
    often as a federated run with the same settings.
    """
    device = pick_device()
    torch.manual_seed(config.seed)
    model = build_model(config.model).to(device)
    data = Batchable.from_splits([load_split(config.cohort, h, "train") for h in hospitals], device)
    validation = [load_split(config.cohort, h, "val") for h in hospitals]
    optimizer = make_optimizer(model, config)
    generator = torch.Generator().manual_seed(config.seed)
    best: dict = {"round": 0, "macro_f1": -1.0}
    for number in range(1, config.rounds + 1):
        loss = train_round(model, data, config, number, generator, optimizer=optimizer)
        scored = [(predict_logits(model, split.signals), split.labels) for split in validation]
        metrics = confusion_metrics(
            np.sum([confusion_matrix(labels, z.argmax(1)) for z, labels in scored], axis=0)
        )
        if metrics["macro_f1"] > best["macro_f1"]:
            best = {
                "round": number,
                "macro_f1": metrics["macro_f1"],
                "temperature": best_temperature([temperature_losses(*pair) for pair in scored]),
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
        on_round(
            number,
            {
                "train_loss": loss,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
            },
        )
    return best


def evaluate_on_test(config: RunConfig, state: dict, temperature: float) -> dict:
    """Score a finished model on the held-out test records of all four hospitals.

    This step pools predictions for research reporting. A real deployment would keep them in
    the hospitals and combine confusion matrices, as the validation step does.
    """
    model = build_model(config.model)
    model.load_state_dict(state)
    model.to(pick_device())
    logits, labels, patients = [], [], []
    for hospital in HOSPITALS:
        split = load_split(config.cohort, hospital, "test")
        logits.append(predict_logits(model, split.signals))
        labels.append(split.labels)
        patients.append(np.load(paths.cohort_dir(config.cohort) / hospital / "test_patients.npy"))
    everything, truth = np.concatenate(logits), np.concatenate(labels)
    uncalibrated = evaluate_probabilities(calibrated_probabilities(everything, 1.0), truth)
    return {
        "test": evaluate_probabilities(calibrated_probabilities(everything, temperature), truth),
        "uncalibrated": {k: uncalibrated[k] for k in ("brier", "ece", "reliability")},
        "macro_f1_interval": bootstrap_macro_f1(
            truth, everything.argmax(1), np.concatenate(patients)
        ),
        "hospitals": {
            hospital: evaluate_probabilities(calibrated_probabilities(z, temperature), y)
            for hospital, z, y in zip(HOSPITALS, logits, labels, strict=True)
        },
    }


def execute(config: RunConfig, run_id: str | None = None) -> str:
    """Run an experiment and return its id. Failures are recorded before they propagate."""
    source = read_manifest(config.cohort)["source"]
    run_id = run_id or new_run_id(config)
    folder = paths.run_dir(run_id)
    tracking.create_run(run_id, config.to_dict(), config.label)
    started = time.time()

    def on_round(number: int, metrics: dict) -> None:
        tracking.record_round(run_id, number, metrics)
        log.info(
            "%s round %d/%d: loss %.3f, validation macro F1 %.3f",
            *(run_id, number, config.rounds, metrics["train_loss"], metrics["macro_f1"]),
        )

    try:
        if config.mode == "federated":
            best = FederatedServer(config, on_round).run()
        else:
            hospitals = HOSPITALS if config.mode == "centralized" else (config.hospital,)
            best = train_pooled(config, hospitals, on_round)
        if "state" not in best:
            raise RuntimeError("training finished without a usable model")
        seconds = time.time() - started
        evaluation = evaluate_on_test(config, best["state"], best["temperature"])
        evaluation.update(
            source=source,
            best_round=best["round"],
            temperature=best["temperature"],
            training_seconds=round(seconds, 1),
            parameters=count_parameters(build_model(config.model)),
            epsilon=hospital_level_epsilon(config.noise_multiplier, config.rounds),
            device=str(pick_device()),
        )
        folder.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "state": best["state"],
            "temperature": best["temperature"],
            "config": config.to_dict(),
            "source": source,
        }
        torch.save(checkpoint, folder / "model.pt")
        tracking.complete_run(run_id, evaluation)
    except BaseException as error:
        tracking.fail_run(run_id, f"{type(error).__name__}: {error}")
        raise
    log.info("%s finished: test macro F1 %.3f", run_id, evaluation["test"]["macro_f1"])
    return run_id
