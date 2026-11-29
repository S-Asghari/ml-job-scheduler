import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.db import (
    create_job,
    create_team,
    get_team,
    initialize_database,
    requeue_job,
    update_job_status,
)
from app.scheduler import claim_next_job


class SchedulerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "scheduler.db"
        initialize_database(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def create_job(
        self, team_id: str, priority: int = 1, cpu_required: int = 1
    ) -> dict[str, object]:
        return create_job(
            team_id=team_id,
            priority=priority,
            cpu_required=cpu_required,
            payload={},
            db_path=self.db_path,
        )

    # Verifies that a team with no usage is selected before a heavily used team.
    def test_zero_usage_team_precedes_team_using_eighty_percent(self) -> None:
        create_team("team-a", 5, self.db_path)
        create_team("team-b", 5, self.db_path)
        for _ in range(4):
            running = self.create_job("team-a", priority=1)
            update_job_status(
                running["job_id"], "RUNNING", self.db_path, max_cluster_slots=5
            )
        self.assertEqual(get_team("team-a", self.db_path)["active_slots"], 4)
        self.create_job("team-a", priority=100)
        team_b_job = self.create_job("team-b", priority=1)

        first = claim_next_job(self.db_path, max_cluster_slots=5)

        self.assertEqual(first["job_id"], team_b_job["job_id"])

    # Verifies priority and creation time order jobs for teams with equal ratios.
    def test_priority_then_creation_time_orders_jobs_for_equal_team_ratio(self) -> None:
        create_team("team-a", 4, self.db_path)
        earlier = self.create_job("team-a", priority=5)
        later = self.create_job("team-a", priority=5)
        lower_priority = self.create_job("team-a", priority=2)

        with closing(sqlite3.connect(self.db_path)) as connection, connection:
            connection.execute(
                "UPDATE jobs SET created_at = ? WHERE job_id = ?",
                ("2024-01-01T00:00:00.000Z", earlier["job_id"]),
            )
            connection.execute(
                "UPDATE jobs SET created_at = ? WHERE job_id = ?",
                ("2024-01-02T00:00:00.000Z", later["job_id"]),
            )

        claimed = [
            claim_next_job(self.db_path, max_cluster_slots=4) for _ in range(3)
        ]

        self.assertEqual(
            [job["job_id"] for job in claimed],
            [earlier["job_id"], later["job_id"], lower_priority["job_id"]],
        )

    # Verifies team and cluster capacity are enforced and slots are released.
    def test_team_and_cluster_capacity_are_enforced_and_released(self) -> None:
        create_team("team-a", 4, self.db_path)
        first = self.create_job("team-a", priority=2, cpu_required=2)
        second = self.create_job("team-a", priority=1, cpu_required=1)

        claimed = claim_next_job(self.db_path, max_cluster_slots=2)

        self.assertEqual(claimed["job_id"], first["job_id"])
        self.assertEqual(get_team("team-a", self.db_path)["active_slots"], 2)
        self.assertIsNone(claim_next_job(self.db_path, max_cluster_slots=2))

        update_job_status(first["job_id"], "SUCCEEDED", self.db_path)
        self.assertEqual(get_team("team-a", self.db_path)["active_slots"], 0)
        claimed_second = claim_next_job(self.db_path, max_cluster_slots=2)

        self.assertEqual(claimed_second["job_id"], second["job_id"])
        self.assertEqual(get_team("team-a", self.db_path)["active_slots"], 1)

    # Verifies concurrent claims allow only one worker to claim the same job.
    def test_competing_claims_cannot_claim_the_same_job(self) -> None:
        create_team("team-a", 2, self.db_path)
        queued = self.create_job("team-a")

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(
                executor.map(
                    lambda _: claim_next_job(self.db_path, max_cluster_slots=2),
                    range(2),
                )
            )

        claimed = [job for job in results if job is not None]
        self.assertEqual(len(claimed), 1)
        self.assertEqual(claimed[0]["job_id"], queued["job_id"])
        self.assertEqual(get_team("team-a", self.db_path)["active_slots"], 1)

    # Verifies cluster capacity must be positive.
    def test_claim_rejects_nonpositive_cluster_cap(self) -> None:
        with self.assertRaises(ValueError):
            claim_next_job(self.db_path, max_cluster_slots=0)

    def test_retry_is_not_claimed_before_its_backoff_deadline(self) -> None:
        create_team("team-a", 2, self.db_path)
        job = self.create_job("team-a")
        update_job_status(job["job_id"], "RUNNING", self.db_path)
        requeue_job(
            job["job_id"],
            datetime.now(timezone.utc) + timedelta(seconds=30),
            self.db_path,
        )

        self.assertIsNone(claim_next_job(self.db_path, max_cluster_slots=2))
