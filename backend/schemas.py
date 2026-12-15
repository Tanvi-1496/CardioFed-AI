"""Request bodies. Responses are plain JSON built from the tracking database."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Hospital = Literal["alpha", "beta", "gamma", "delta"]
Rhythm = Literal["NSR", "AF", "TACHY", "BRADY", "SARRH"]


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cohort: str = Field(examples=["ptbxl-site"])
    mode: Literal["federated", "centralized", "local"] = "federated"
    model: Literal["cnn", "transformer"] = "cnn"
    strategy: Literal["fedavg", "fedprox"] = "fedavg"
    proximal_mu: float = Field(0.01, ge=0, le=10)
    hospital: Hospital | None = None
    rounds: int = Field(10, ge=1, le=100)
    local_epochs: int = Field(1, ge=1, le=10)
    clip_norm: float = Field(0, ge=0, le=100)
    noise_multiplier: float = Field(0, ge=0, le=10)
    seed: int = Field(42, ge=0, le=2**31 - 1)


class EcgRequest(BaseModel):
    """Either a held-out record or an uploaded signal in raw units, 12 leads by 1000 samples."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    record_id: str | None = Field(None, examples=["alpha-3"])
    signal: list[list[float]] | None = Field(None, min_length=12, max_length=12)

    @model_validator(mode="after")
    def exactly_one_source(self):
        if (self.record_id is None) == (self.signal is None):
            raise ValueError("give either record_id or signal")
        return self


class ExplainRequest(EcgRequest):
    method: Literal["gradcam", "shap"] = "gradcam"
    target: Rhythm
    background_hospital: Hospital = "alpha"
