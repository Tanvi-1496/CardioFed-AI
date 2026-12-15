import numpy as np
import pytest
import torch
from flwr.app import ArrayRecord, ConfigRecord, RecordDict

from cardiofed import paths, tracking
from cardiofed.config import RunConfig
from cardiofed.constants import HOSPITALS
from cardiofed.data.cohort import load_split, read_manifest
from cardiofed.federated import client
from cardiofed.federated.grid import InProcessGrid
from cardiofed.federated.privacy import hospital_level_epsilon, privatise_update, update_norm
from cardiofed.federated.server import FederatedServer
from cardiofed.models import build_model
from cardiofed.runner import execute


@pytest.fixture
def config(cohort):
    return RunConfig(cohort=cohort, rounds=2, batch_size=32)


def changed(config, **changes):
    return RunConfig(**{**config.to_dict(), **changes})


@pytest.fixture
def traffic(monkeypatch):
    """Every reply that crosses the hospital boundary, with its message type."""
    seen = []
    original = InProcessGrid.pull_messages

    def pull(self, *args, **options):
        replies = original(self, *args, **options)
        seen.extend((r.metadata.message_type, r.content) for r in replies)
        return replies

    monkeypatch.setattr(InProcessGrid, "pull_messages", pull)
    return seen


def test_fedavg_is_the_size_weighted_mean_of_hospital_models(config, traffic):
    best = FederatedServer(changed(config, rounds=1)).run()
    replies = [content for kind, content in traffic if kind == "train"]
    assert len(replies) == len(HOSPITALS)
    states = [r["arrays"].to_torch_state_dict() for r in replies]
    sizes = np.array([r["metrics"]["num-examples"] for r in replies], dtype=float)
    for key, value in best["state"].items():
        expected = sum(s[key] * w for s, w in zip(states, sizes / sizes.sum(), strict=True))
        assert torch.allclose(value, expected.float(), atol=1e-6)


def test_replies_hold_only_weights_and_aggregates(config, traffic):
    FederatedServer(config).run()
    shapes = {k: tuple(v.shape) for k, v in build_model("cnn").state_dict().items()}
    allowed = {
        "train": {"num-examples", "hospital", "train-loss", "update-norm"},
        "evaluate": {"num-examples", "hospital", "confusion", "temperature-losses"},
    }
    assert len(traffic) == 2 * config.rounds * len(HOSPITALS)
    for kind, content in traffic:
        assert set(content["metrics"]) == allowed[kind]
        if kind == "train":
            assert set(content) == {"arrays", "metrics"}
            state = content["arrays"].to_torch_state_dict()
            assert {k: tuple(v.shape) for k, v in state.items()} == shapes
        else:
            assert set(content) == {"metrics"}


def test_a_client_opens_only_its_own_folder(config, monkeypatch):
    opened = []

    def watch(cohort, hospital, split):
        opened.append((hospital, split))
        return load_split(cohort, hospital, split)

    monkeypatch.setattr(client, "load_split", watch)
    client.clear_cache()
    settings = {k: v for k, v in config.to_dict().items() if v is not None}
    grid = InProcessGrid(client.client_app, [{"hospital": "beta"}], settings)
    content = RecordDict(
        {
            "arrays": ArrayRecord(build_model("cnn").state_dict()),
            "config": ConfigRecord({"server-round": 1}),
        }
    )
    for kind in ("train", "evaluate"):
        (reply,) = grid.send_and_receive([grid.create_message(content, kind, 1, "")])
        assert not reply.has_error(), reply.error.reason
    client.clear_cache()
    assert opened == [("beta", "train"), ("beta", "val")]


def test_a_failing_hospital_stops_the_run_and_is_recorded(config, monkeypatch):
    def broken(cohort, hospital, split):
        if hospital == "gamma":
            raise OSError("disk failure")
        return load_split(cohort, hospital, split)

    monkeypatch.setattr(client, "load_split", broken)
    with pytest.raises(RuntimeError, match="failed to train"):
        execute(config, "broken-run")
    assert tracking.get_run("broken-run")["status"] == "failed"


def test_a_round_without_any_usable_reply_is_an_error(config, monkeypatch):
    def broken(*_):
        raise OSError("disk failure")

    monkeypatch.setattr(client, "load_split", broken)
    with pytest.raises(RuntimeError, match="not aggregated"):
        FederatedServer(config).run()


def test_fedprox_stays_closer_to_the_global_model_than_fedavg(config):
    def drift(**changes):
        norms = []
        settings = changed(config, rounds=1, local_epochs=4, **changes)
        FederatedServer(
            settings, lambda _, m: norms.extend(h["update_norm"] for h in m["hospitals"].values())
        ).run()
        return np.mean(norms)

    assert drift(strategy="fedprox", proximal_mu=5.0) < 0.8 * drift()


def test_update_clipping_and_noise():
    before = {"w": torch.zeros(20_000)}
    after = {"w": torch.ones(20_000)}
    clipped = privatise_update(before, after, clip_norm=2.0, noise_multiplier=0)
    assert update_norm(before, clipped) == pytest.approx(2.0, rel=1e-5)
    small = {"w": torch.full((20_000,), 1e-4)}
    assert torch.allclose(privatise_update(before, small, 2.0, 0)["w"], small["w"])
    noisy = privatise_update(before, before, 2.0, 0.5, torch.Generator().manual_seed(0))
    assert noisy["w"].std().item() == pytest.approx(1.0, rel=0.03)


def test_epsilon_grows_with_rounds_and_falls_with_noise():
    assert hospital_level_epsilon(0, 10) is None
    # rho = 1 * 2 / 2^2 = 0.5, so epsilon = 0.5 + 2 * sqrt(0.5 * ln(1e5))
    assert hospital_level_epsilon(2.0, 1) == pytest.approx(0.5 + 2 * (0.5 * 11.512925) ** 0.5)
    assert hospital_level_epsilon(2.0, 10) > hospital_level_epsilon(2.0, 5)
    assert hospital_level_epsilon(4.0, 10) < hospital_level_epsilon(2.0, 10)


@pytest.mark.parametrize(
    "changes",
    [
        {"strategy": "fedavg"},
        {"strategy": "fedprox", "model": "transformer"},
        {"clip_norm": 1.0, "noise_multiplier": 0.001},
        {"mode": "centralized"},
        {"mode": "local", "hospital": "delta"},
    ],
    ids=["fedavg", "fedprox-transformer", "noisy", "centralized", "local"],
)
def test_every_mode_runs_end_to_end(config, changes):
    run_id = execute(changed(config, **changes))
    run = tracking.get_run(run_id)
    assert run["status"] == "completed"
    assert [r["round"] for r in run["rounds"]] == [1, 2]
    evaluation = run["evaluation"]
    hospitals = read_manifest(config.cohort)["hospitals"].values()
    expected = sum(h["splits"]["test"]["records"] for h in hospitals)
    assert evaluation["test"]["records"] == expected
    assert evaluation["source"] == "synthetic"
    checkpoint = torch.load(paths.run_dir(run_id) / "model.pt", weights_only=True)
    build_model(checkpoint["config"]["model"]).load_state_dict(checkpoint["state"])
    if changes == {"strategy": "fedavg"}:
        size = 4 * sum(p.numel() for p in build_model("cnn").parameters())
        hospitals_times_rounds = len(HOSPITALS) * 2
        assert run["rounds"][-1]["bytes_up"] == pytest.approx(hospitals_times_rounds * size, 0.02)


def test_runs_are_repeatable(config):
    first, second = (tracking.get_run(execute(config)) for _ in range(2))
    losses = [[r["train_loss"] for r in run["rounds"]] for run in (first, second)]
    assert losses[0] == pytest.approx(losses[1], rel=1e-2)
