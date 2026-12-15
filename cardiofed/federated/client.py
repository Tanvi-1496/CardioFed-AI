"""The Flower ClientApp that runs inside each hospital.

It opens only the folder of the hospital named in its own node configuration. Its replies hold
model weights and the aggregate numbers listed here, and never signals, labels or patients.
"""

import zlib

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from cardiofed.config import RunConfig
from cardiofed.constants import HOSPITALS
from cardiofed.data.cohort import load_split
from cardiofed.evaluation.calibration import temperature_losses
from cardiofed.evaluation.metrics import confusion_matrix
from cardiofed.federated.privacy import privatise_update, update_norm
from cardiofed.models import build_model
from cardiofed.training import Batchable, pick_device, predict_logits, train_round

_cache: dict[tuple[str, str], Batchable] = {}


def clear_cache() -> None:
    _cache.clear()


def _training_data(cohort: str, hospital: str) -> Batchable:
    """Keep each hospital's tensors on the device between rounds."""
    if (cohort, hospital) not in _cache:
        split = load_split(cohort, hospital, "train")
        _cache[cohort, hospital] = Batchable.from_splits([split], pick_device())
    return _cache[cohort, hospital]


def _setup(message: Message, context: Context):
    config = RunConfig.from_dict(dict(context.run_config))
    model = build_model(config.model)
    received = message.content["arrays"].to_torch_state_dict()
    model.load_state_dict(received)
    return config, str(context.node_config["hospital"]), model.to(pick_device()), received


client_app = ClientApp()


@client_app.train()
def train(message: Message, context: Context) -> Message:
    config, hospital, model, received = _setup(message, context)
    instructions = message.content["config"]
    round_number = int(instructions["server-round"])
    seed = zlib.crc32(f"{config.seed}/{hospital}/{round_number}".encode())
    torch.manual_seed(seed)
    data = _training_data(config.cohort, hospital)
    loss = train_round(
        model,
        data,
        config,
        round_number,
        torch.Generator().manual_seed(seed),
        proximal_mu=float(instructions.get("proximal-mu", 0.0)),
    )
    trained = {key: value.cpu() for key, value in model.state_dict().items()}
    norm = update_norm(received, trained)
    if config.clip_norm:
        # Fresh entropy on purpose: anyone who can reproduce the noise can subtract it.
        noise = torch.Generator()
        noise.seed()
        trained = privatise_update(
            received, trained, config.clip_norm, config.noise_multiplier, noise
        )
    metrics = MetricRecord(
        {
            "num-examples": len(data),
            "hospital": HOSPITALS.index(hospital),
            "train-loss": loss,
            "update-norm": norm,
        }
    )
    content = RecordDict({"arrays": ArrayRecord(trained), "metrics": metrics})
    return Message(content=content, reply_to=message)


@client_app.evaluate()
def evaluate(message: Message, context: Context) -> Message:
    """Score the global model on this hospital's validation records."""
    config, hospital, model, _ = _setup(message, context)
    split = load_split(config.cohort, hospital, "val")
    logits = predict_logits(model, split.signals)
    metrics = MetricRecord(
        {
            "num-examples": len(split),
            "hospital": HOSPITALS.index(hospital),
            "confusion": confusion_matrix(split.labels, logits.argmax(1)).ravel().tolist(),
            "temperature-losses": temperature_losses(logits, split.labels).tolist(),
        }
    )
    return Message(content=RecordDict({"metrics": metrics}), reply_to=message)
