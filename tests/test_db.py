import sqlite3
import tempfile
import unittest
from pathlib import Path

from app.db import create_job, create_team, get_job, initialize_database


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

        with sqlite3.connect(self.db_path) as connection:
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
