import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.db import (
    create_job,
    create_team,
    get_job,
    get_team,
    initialize_database,
    requeue_job,
    update_job_status,
)


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "scheduler.db"
        initialize_database(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    # Tests WAL mode and persistence of a job's status and payload.
    def test_database_uses_wal_and_persists_job_payload(self) -> None:
        create_team("team-a", 4, self.db_path)
        job = create_job(
            team_id="team-a",
            priority=1,
            cpu_required=1,
            payload={"task_type": "batch_inference", "dataset_size": 10000},
            db_path=self.db_path,
        )

        with closing(sqlite3.connect(self.db_path)) as connection, connection:
            journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]

        self.assertEqual(journal_mode.lower(), "wal")
        persisted = get_job(job["job_id"], self.db_path)
        self.assertIsNotNone(persisted)
        self.assertEqual(persisted["status"], "QUEUED")
        self.assertEqual(
            persisted["payload_json"],
            '{"dataset_size":10000,"task_type":"batch_inference"}',
        )

    # Tests that a job cannot reference a nonexistent team.
    def test_job_requires_an_existing_team(self) -> None:
        with self.assertRaises(sqlite3.IntegrityError):
            create_job(
                team_id="missing",
                priority=1,
                cpu_required=1,
                payload={},
                db_path=self.db_path,
            )

    def test_running_job_retry_releases_slots_and_accumulates_metrics(self) -> None:
        create_team("team-a", 2, self.db_path)
        job = create_job("team-a", 1, 1, {}, self.db_path, max_retries=2)
        update_job_status(job["job_id"], "RUNNING", self.db_path)

        retry_at = datetime.now(timezone.utc) + timedelta(seconds=2)
        retried = requeue_job(
            job["job_id"],
            retry_at,
            self.db_path,
            exit_code=7,
            last_error="temporary failure",
            peak_rss_bytes=1024,
            cpu_time_seconds=0.5,
        )

        self.assertEqual(retried["status"], "QUEUED")
        self.assertEqual(retried["retry_count"], 1)
        self.assertEqual(retried["exit_code"], 7)
        self.assertEqual(retried["peak_rss_bytes"], 1024)
        self.assertAlmostEqual(retried["cpu_time_seconds"], 0.5)
        self.assertEqual(get_team("team-a", self.db_path)["active_slots"], 0)

    def test_initialize_migrates_existing_jobs_table(self) -> None:
        old_database = Path(self.temp_dir.name) / "old.db"
        with closing(sqlite3.connect(old_database)) as connection, connection:
            connection.executescript(
                """
                CREATE TABLE teams (
                    team_id TEXT PRIMARY KEY NOT NULL,
                    max_cpu_slots INTEGER NOT NULL,
                    active_slots INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE jobs (
                    job_id TEXT PRIMARY KEY NOT NULL,
                    team_id TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    cpu_required INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                INSERT INTO teams VALUES ('team-a', 2, 0);
                INSERT INTO jobs VALUES (
                    'existing-job', 'team-a', 1, 1, 'QUEUED', 0,
                    '2024-01-01T00:00:00.000Z', '{}'
                );
                """
            )

        initialize_database(old_database)

        migrated = get_job("existing-job", old_database)
        self.assertEqual(migrated["max_retries"], 3)
        self.assertEqual(migrated["timeout_seconds"], 300)
        self.assertEqual(migrated["peak_rss_bytes"], 0)
