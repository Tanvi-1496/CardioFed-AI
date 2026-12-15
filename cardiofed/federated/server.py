"""The federated server: Flower's FedAvg or FedProx plus metric aggregation and model selection."""

import logging
import random
from collections.abc import Callable

import numpy as np
import torch
from flwr.app import ArrayRecord, MetricRecord, RecordDict
from flwr.serverapp.strategy import FedAvg, FedProx

from cardiofed.config import RunConfig
from cardiofed.constants import HOSPITALS, NUM_CLASSES
from cardiofed.evaluation.calibration import best_temperature
from cardiofed.evaluation.metrics import confusion_metrics
from cardiofed.federated.client import clear_cache, client_app
from cardiofed.federated.grid import InProcessGrid
from cardiofed.models import build_model

logging.getLogger("flwr").setLevel(logging.WARNING)  # progress is reported by on_round

RoundCallback = Callable[[int, dict], None]


def _summary(confusion: np.ndarray) -> dict:
    metrics = confusion_metrics(confusion)
    return {"accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]}


def _all_metrics(contents: list[RecordDict], task: str) -> list[MetricRecord]:
    if len(contents) < len(HOSPITALS):
        raise RuntimeError(f"a hospital failed to {task}; its error is in the log")
    return [content["metrics"] for content in contents]


class FederatedServer:
    """Runs one federated experiment and keeps the round with the best validation macro F1."""

    def __init__(self, config: RunConfig, on_round: RoundCallback | None = None):
        self.config = config
        self.on_round = on_round or (lambda *_: None)
        self.best: dict = {"round": 0, "macro_f1": -1.0}
        self._round: dict = {}
        # Flower configurations cannot hold None, so unset values are left to their defaults.
        run_config = {k: v for k, v in config.to_dict().items() if v is not None}
        self.grid = InProcessGrid(client_app, [{"hospital": h} for h in HOSPITALS], run_config)

    def _aggregate_train(self, contents: list[RecordDict], weight_key: str) -> MetricRecord:
        records = _all_metrics(contents, "train")
        sizes = np.array([r[weight_key] for r in records], dtype=float)
        loss = float(np.average([r["train-loss"] for r in records], weights=sizes))
        self._round = {
            "train_loss": loss,
            "hospitals": {
                HOSPITALS[r["hospital"]]: {
                    "train_loss": r["train-loss"],
                    "update_norm": r["update-norm"],
                    "weight": float(r[weight_key] / sizes.sum()),
                }
                for r in records
            },
        }
        return MetricRecord({"train-loss": loss})

    def _aggregate_evaluate(self, contents: list[RecordDict], _: str) -> MetricRecord:
        records = _all_metrics(contents, "evaluate")
        matrices = [np.reshape(r["confusion"], (NUM_CLASSES, NUM_CLASSES)) for r in records]
        for record, matrix in zip(records, matrices, strict=True):
            self._round["hospitals"][HOSPITALS[record["hospital"]]].update(_summary(matrix))
        self._round.update(_summary(np.sum(matrices, axis=0)))
        self._round["temperature"] = best_temperature(
            [np.array(r["temperature-losses"]) for r in records]
        )
        return MetricRecord({"macro-f1": self._round["macro_f1"]})

    def _after_round(self, round_number: int, arrays: ArrayRecord) -> None:
        if round_number == 0:
            return
        # Flower skips aggregation, without raising, when no hospital sends a usable reply.
        if "macro_f1" not in self._round:
            raise RuntimeError(f"round {round_number} was not aggregated; see the log")
        if self._round["macro_f1"] > self.best["macro_f1"]:
            self.best = {
                "round": round_number,
                "macro_f1": self._round["macro_f1"],
                "temperature": self._round["temperature"],
                "state": arrays.to_torch_state_dict(),
            }
        self._round["bytes_down"] = self.grid.bytes_down
        self._round["bytes_up"] = self.grid.bytes_up
        self.on_round(round_number, self._round)
        self._round = {}

    def run(self) -> dict:
        torch.manual_seed(self.config.seed)
        random.seed(self.config.seed)  # Flower samples nodes with the random module
        options = {
            "min_train_nodes": len(HOSPITALS),
            "min_evaluate_nodes": len(HOSPITALS),
            "min_available_nodes": len(HOSPITALS),
            "train_metrics_aggr_fn": self._aggregate_train,
            "evaluate_metrics_aggr_fn": self._aggregate_evaluate,
        }
        if self.config.strategy == "fedprox":
            strategy = FedProx(proximal_mu=self.config.proximal_mu, **options)
        else:
            strategy = FedAvg(**options)
        try:
            strategy.start(
                grid=self.grid,
                initial_arrays=ArrayRecord(build_model(self.config.model).state_dict()),
                num_rounds=self.config.rounds,
                timeout=24 * 3600,
                evaluate_fn=self._after_round,
            )
        finally:
            clear_cache()
        return self.best
