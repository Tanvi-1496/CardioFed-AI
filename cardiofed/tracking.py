"""Experiment tracking in a small SQLite database. It stores settings and metrics, never ECGs."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from cardiofed import paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    config TEXT NOT NULL,
    label TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
    created_at TEXT NOT NULL,
    finished_at TEXT,
    error TEXT,
    evaluation TEXT
);
CREATE TABLE IF NOT EXISTS rounds (
    run_id TEXT NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    round INTEGER NOT NULL,
    metrics TEXT NOT NULL,
    PRIMARY KEY (run_id, round)
);
"""


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    path = paths.database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA)
        with connection:
            yield connection
    finally:
        connection.close()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def create_run(run_id: str, config: dict, label: str) -> None:
    with connect() as db:
        db.execute(
            "INSERT INTO runs (id, config, label, status, created_at) VALUES (?, ?, ?, ?, ?)",
            (run_id, json.dumps(config), label, "running", _now()),
        )


def record_round(run_id: str, round_number: int, metrics: dict) -> None:
    with connect() as db:
        db.execute(
            "INSERT INTO rounds VALUES (?, ?, ?)", (run_id, round_number, json.dumps(metrics))
        )


def complete_run(run_id: str, evaluation: dict) -> None:
    with connect() as db:
        db.execute(
            "UPDATE runs SET status = 'completed', finished_at = ?, evaluation = ? WHERE id = ?",
            (_now(), json.dumps(evaluation), run_id),
        )


def fail_run(run_id: str, error: str) -> None:
    with connect() as db:
        db.execute(
            "UPDATE runs SET status = 'failed', finished_at = ?, error = ? "
            "WHERE id = ? AND status = 'running'",
            (_now(), error, run_id),
        )


def _decode(row: sqlite3.Row) -> dict:
    run = dict(row)
    run["config"] = json.loads(run["config"])
    run["evaluation"] = json.loads(run["evaluation"]) if run["evaluation"] else None
    return run


def list_runs() -> list[dict]:
    with connect() as db:
        rows = db.execute("SELECT * FROM runs ORDER BY created_at DESC, rowid DESC").fetchall()
    return [_decode(row) for row in rows]


def get_run(run_id: str) -> dict | None:
    with connect() as db:
        row = db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        rounds = db.execute(
            "SELECT round, metrics FROM rounds WHERE run_id = ? ORDER BY round", (run_id,)
        ).fetchall()
    run = _decode(row)
    run["rounds"] = [{"round": r["round"], **json.loads(r["metrics"])} for r in rounds]
    return run
