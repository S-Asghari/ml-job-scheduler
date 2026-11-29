from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

JOB_STATUSES = frozenset(
    {"QUEUED", "RUNNING", "SUCCEEDED", "FAILED", "TIMED_OUT", "CANCELLED"}
)


def _database_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    return Path(os.environ.get("JOB_SCHEDULER_DB_PATH", "scheduler.db"))


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = _database_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=5)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


def initialize_database(db_path: str | Path | None = None) -> None:
    with closing(_connect(db_path)) as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS teams (
                team_id TEXT PRIMARY KEY NOT NULL,
                max_cpu_slots INTEGER NOT NULL CHECK (max_cpu_slots > 0),
                active_slots INTEGER NOT NULL DEFAULT 0
                    CHECK (active_slots >= 0 AND active_slots <= max_cpu_slots)
            );

            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY NOT NULL,
                team_id TEXT NOT NULL REFERENCES teams(team_id),
                priority INTEGER NOT NULL,
                cpu_required INTEGER NOT NULL CHECK (cpu_required > 0),
                status TEXT NOT NULL CHECK (
                    status IN (
                        'QUEUED', 'RUNNING', 'SUCCEEDED',
                        'FAILED', 'TIMED_OUT', 'CANCELLED'
                    )
                ),
                retry_count INTEGER NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
                max_retries INTEGER NOT NULL DEFAULT 3
                    CHECK (max_retries >= 0 AND max_retries <= 30),
                timeout_seconds INTEGER NOT NULL DEFAULT 300
                    CHECK (timeout_seconds > 0),
                next_run_at TEXT,
                peak_rss_bytes INTEGER NOT NULL DEFAULT 0 CHECK (peak_rss_bytes >= 0),
                cpu_time_seconds REAL NOT NULL DEFAULT 0 CHECK (cpu_time_seconds >= 0),
                exit_code INTEGER,
                last_error TEXT,
                created_at TEXT NOT NULL DEFAULT (
                    strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                ),
                payload_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS jobs_team_status_priority
                ON jobs(team_id, status, priority, created_at);
            """
        )
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(jobs)")
        }
        migrations = {
            "max_retries": (
                "INTEGER NOT NULL DEFAULT 3 "
                "CHECK (max_retries >= 0 AND max_retries <= 30)"
            ),
            "timeout_seconds": "INTEGER NOT NULL DEFAULT 300 CHECK (timeout_seconds > 0)",
            "next_run_at": "TEXT",
            "peak_rss_bytes": "INTEGER NOT NULL DEFAULT 0 CHECK (peak_rss_bytes >= 0)",
            "cpu_time_seconds": "REAL NOT NULL DEFAULT 0 CHECK (cpu_time_seconds >= 0)",
            "exit_code": "INTEGER",
            "last_error": "TEXT",
        }
        for column, definition in migrations.items():
            if column not in columns:
                connection.execute(f"ALTER TABLE jobs ADD COLUMN {column} {definition}")


def create_team(
    team_id: str, max_cpu_slots: int, db_path: str | Path | None = None
) -> dict[str, Any]:
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            "INSERT INTO teams (team_id, max_cpu_slots) VALUES (?, ?)",
            (team_id, max_cpu_slots),
        )
        row = connection.execute(
            "SELECT team_id, max_cpu_slots, active_slots FROM teams WHERE team_id = ?",
            (team_id,),
        ).fetchone()
    return dict(row)


def get_team(team_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            "SELECT team_id, max_cpu_slots, active_slots FROM teams WHERE team_id = ?",
            (team_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def create_job(
    team_id: str,
    priority: int,
    cpu_required: int,
    payload: dict[str, Any],
    db_path: str | Path | None = None,
    max_retries: int = 3,
    timeout_seconds: int = 300,
) -> dict[str, Any]:
    job_id = str(uuid.uuid4())
    payload_json = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    with closing(_connect(db_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO jobs (
                job_id, team_id, priority, cpu_required, status, payload_json,
                max_retries, timeout_seconds
            ) VALUES (?, ?, ?, ?, 'QUEUED', ?, ?, ?)
            """,
            (
                job_id,
                team_id,
                priority,
                cpu_required,
                payload_json,
                max_retries,
                timeout_seconds,
            ),
        )
        row = connection.execute(
            "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
    return dict(row)


def get_job(job_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    with closing(_connect(db_path)) as connection:
        row = connection.execute(
            "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def finish_job(
    job_id: str,
    status: str,
    db_path: str | Path | None = None,
    exit_code: int | None = None,
    last_error: str | None = None,
    peak_rss_bytes: int = 0,
    cpu_time_seconds: float = 0.0,
) -> dict[str, Any] | None:
    if status not in {"SUCCEEDED", "FAILED", "TIMED_OUT"}:
        raise ValueError(f"Unsupported finish status: {status}")
    with closing(_connect(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        current = connection.execute(
            "SELECT team_id, cpu_required, status FROM jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        if current is None:
            return None

        if current["status"] == "RUNNING":
            released = connection.execute(
                """
                UPDATE teams
                SET active_slots = active_slots - ?
                WHERE team_id = ? AND active_slots >= ?
                """,
                (current["cpu_required"], current["team_id"], current["cpu_required"]),
            )
            if released.rowcount != 1:
                raise RuntimeError("Unable to release the job's reserved CPU slots")
            connection.execute(
                """
                UPDATE jobs
                SET status = ?,
                    exit_code = ?,
                    last_error = ?,
                    next_run_at = NULL,
                    peak_rss_bytes = MAX(peak_rss_bytes, ?),
                    cpu_time_seconds = cpu_time_seconds + ?
                WHERE job_id = ? AND status = 'RUNNING'
                """,
                (
                    status,
                    exit_code,
                    last_error,
                    peak_rss_bytes,
                    cpu_time_seconds,
                    job_id,
                ),
            )
        row = connection.execute(
            "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def requeue_job(
    job_id: str,
    next_run_at: datetime,
    db_path: str | Path | None = None,
    exit_code: int | None = None,
    last_error: str | None = None,
    peak_rss_bytes: int = 0,
    cpu_time_seconds: float = 0.0,
) -> dict[str, Any] | None:
    if next_run_at.tzinfo is None:
        raise ValueError("next_run_at must be timezone-aware")
    retry_at = next_run_at.astimezone(timezone.utc).isoformat(
        timespec="milliseconds"
    ).replace("+00:00", "Z")
    with closing(_connect(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        current = connection.execute(
            """
            SELECT team_id, cpu_required, status, retry_count, max_retries
            FROM jobs WHERE job_id = ?
            """,
            (job_id,),
        ).fetchone()
        if current is None:
            return None

        if current["status"] == "RUNNING":
            if current["retry_count"] >= current["max_retries"]:
                raise ValueError("Job has no retries remaining")
            released = connection.execute(
                """
                UPDATE teams
                SET active_slots = active_slots - ?
                WHERE team_id = ? AND active_slots >= ?
                """,
                (current["cpu_required"], current["team_id"], current["cpu_required"]),
            )
            if released.rowcount != 1:
                raise RuntimeError("Unable to release the job's reserved CPU slots")
            connection.execute(
                """
                UPDATE jobs
                SET status = 'QUEUED',
                    retry_count = retry_count + 1,
                    next_run_at = ?,
                    exit_code = ?,
                    last_error = ?,
                    peak_rss_bytes = MAX(peak_rss_bytes, ?),
                    cpu_time_seconds = cpu_time_seconds + ?
                WHERE job_id = ? AND status = 'RUNNING'
                """,
                (
                    retry_at,
                    exit_code,
                    last_error,
                    peak_rss_bytes,
                    cpu_time_seconds,
                    job_id,
                ),
            )
        row = connection.execute(
            "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def update_job_status(
    job_id: str,
    status: str,
    db_path: str | Path | None = None,
    max_cluster_slots: int = 4,
) -> dict[str, Any] | None:
    if status not in JOB_STATUSES:
        raise ValueError(f"Unsupported job status: {status}")
    with closing(_connect(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        current = connection.execute(
            "SELECT team_id, cpu_required, status FROM jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        if current is None:
            return None

        if current["status"] != "RUNNING" and status == "RUNNING":
            if max_cluster_slots <= 0:
                raise ValueError("max_cluster_slots must be greater than zero")
            active_slots = connection.execute(
                "SELECT COALESCE(SUM(active_slots), 0) FROM teams"
            ).fetchone()[0]
            if active_slots + current["cpu_required"] > max_cluster_slots:
                raise ValueError("The cluster has insufficient available CPU slots")
            updated_team = connection.execute(
                """
                UPDATE teams
                SET active_slots = active_slots + ?
                WHERE team_id = ? AND active_slots + ? <= max_cpu_slots
                """,
                (current["cpu_required"], current["team_id"], current["cpu_required"]),
            )
            if updated_team.rowcount != 1:
                raise ValueError("The team has insufficient available CPU slots")
        elif current["status"] == "RUNNING" and status != "RUNNING":
            updated_team = connection.execute(
                """
                UPDATE teams
                SET active_slots = active_slots - ?
                WHERE team_id = ? AND active_slots >= ?
                """,
                (current["cpu_required"], current["team_id"], current["cpu_required"]),
            )
            if updated_team.rowcount != 1:
                raise RuntimeError("Unable to release the job's reserved CPU slots")

        connection.execute(
            "UPDATE jobs SET status = ? WHERE job_id = ?", (status, job_id)
        )
        row = connection.execute(
            "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def cancel_job(
    job_id: str,
    db_path: str | Path | None = None,
    exit_code: int | None = None,
    last_error: str | None = None,
    peak_rss_bytes: int = 0,
    cpu_time_seconds: float = 0.0,
) -> dict[str, Any] | None:
    with closing(_connect(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        current = connection.execute(
            "SELECT team_id, cpu_required, status FROM jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        if current is None:
            return None

        if current["status"] == "RUNNING":
            updated_team = connection.execute(
                """
                UPDATE teams
                SET active_slots = active_slots - ?
                WHERE team_id = ? AND active_slots >= ?
                """,
                (current["cpu_required"], current["team_id"], current["cpu_required"]),
            )
            if updated_team.rowcount != 1:
                raise RuntimeError("Unable to release the job's reserved CPU slots")

        connection.execute(
            """
            UPDATE jobs
            SET status = 'CANCELLED',
                next_run_at = NULL,
                exit_code = COALESCE(?, exit_code),
                last_error = COALESCE(?, last_error),
                peak_rss_bytes = MAX(peak_rss_bytes, ?),
                cpu_time_seconds = cpu_time_seconds + ?
            WHERE job_id = ? AND status IN ('QUEUED', 'RUNNING')
            """,
            (exit_code, last_error, peak_rss_bytes, cpu_time_seconds, job_id),
        )
        row = connection.execute(
            "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
    return dict(row) if row is not None else None