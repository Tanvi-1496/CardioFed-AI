"""The settings of one training run."""

from dataclasses import asdict, dataclass, fields

from cardiofed.constants import HOSPITALS
from cardiofed.models import MODELS

MODES = ("federated", "centralized", "local")
STRATEGIES = ("fedavg", "fedprox")


@dataclass(frozen=True)
class RunConfig:
    cohort: str = "ptbxl-site"
    mode: str = "federated"
    model: str = "cnn"
    strategy: str = "fedavg"  # federated runs only
    proximal_mu: float = 0.01  # FedProx only
    hospital: str | None = None  # local runs only
    rounds: int = 30
    local_epochs: int = 1
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    clip_norm: float = 0.0  # L2 bound on each hospital's update; 0 switches privacy off
    noise_multiplier: float = 0.0  # Gaussian noise relative to clip_norm
    seed: int = 42

    def __post_init__(self):
        checks = {
            "mode": self.mode in MODES,
            "model": self.model in MODELS,
            "strategy": self.strategy in STRATEGIES,
            "rounds": 1 <= self.rounds <= 500,
            "local_epochs": 1 <= self.local_epochs <= 50,
            "batch_size": 1 <= self.batch_size <= 4096,
            "learning_rate": 0 < self.learning_rate <= 1,
            "weight_decay": self.weight_decay >= 0,
            "proximal_mu": self.proximal_mu >= 0,
            "clip_norm": self.clip_norm >= 0,
            "noise_multiplier": self.noise_multiplier >= 0,
            "hospital": (self.hospital in HOSPITALS)
            if self.mode == "local"
            else self.hospital is None,
        }
        wrong = [name for name, valid in checks.items() if not valid]
        if wrong:
            raise ValueError(f"invalid run settings: {', '.join(wrong)}")
        if self.noise_multiplier and not self.clip_norm:
            raise ValueError("noise_multiplier needs a clip_norm to scale the noise")

    @property
    def label(self) -> str:
        if self.mode == "centralized":
            return "Centralised"
        if self.mode == "local":
            return f"Local only ({self.hospital.title()})"
        name = "FedAvg" if self.strategy == "fedavg" else f"FedProx (mu={self.proximal_mu:g})"
        if self.noise_multiplier:
            return f"{name} + clipping + noise ({self.noise_multiplier:g})"
        return f"{name} + clipping" if self.clip_norm else name

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "RunConfig":
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown run settings: {', '.join(sorted(unknown))}")
        return cls(**values)
