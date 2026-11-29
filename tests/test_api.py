import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.db import (
    create_job,
    create_team,
    get_team,
    initialize_database,
    update_job_status,
)
from app.main import create_app
from app.worker import ProcessMetrics


class JobApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "scheduler.db"
        initialize_database(self.db_path)
        create_team("team-a", 4, self.db_path)
        self.client = TestClient(create_app(self.db_path))
        self.client.__enter__()

    def tearDown(self) -> None:
        self.client.__exit__(None, None, None)
        self.temp_dir.cleanup()

    def submit_job(self, **overrides: object) -> dict[str, object]:
        payload: dict[str, object] = {
            "team_id": "team-a",
            "priority": 1,
            "task_type": "batch_inference",
            "dataset_size": 10000,
        }
        payload.update(overrides)
        response = self.client.post("/jobs", json=payload)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    # Verifies submission defaults, persistence, and polling payload consistency.
    def test_submit_and_poll_persists_payload_and_defaults_cpu(self) -> None:
        submitted = self.submit_job()

        self.assertEqual(submitted["status"], "QUEUED")
        self.assertEqual(submitted["cpu_required"], 1)
        self.assertEqual(submitted["max_retries"], 3)
        self.assertEqual(submitted["timeout_seconds"], 300)
        self.assertEqual(submitted["payload"]["dataset_size"], 10000)

        polled = self.client.get(f"/jobs/{submitted['job_id']}")
        self.assertEqual(polled.status_code, 200)
        self.assertEqual(polled.json()["payload"], submitted["payload"])

    # Verifies deletion cancels both queued and running jobs.
    def test_delete_cancels_queued_and_running_jobs(self) -> None:
        queued = self.submit_job()
        queued_result = self.client.delete(f"/jobs/{queued['job_id']}")
        self.assertEqual(queued_result.status_code, 200)
        self.assertEqual(queued_result.json()["status"], "CANCELLED")

        running = self.submit_job()
        update_job_status(running["job_id"], "RUNNING", self.db_path)
        running_result = self.client.delete(f"/jobs/{running['job_id']}")
        self.assertEqual(running_result.status_code, 200)
        self.assertEqual(running_result.json()["status"], "CANCELLED")
        self.assertEqual(get_team("team-a", self.db_path)["active_slots"], 0)

    # Verifies deletion preserves jobs in terminal states.
    def test_delete_preserves_terminal_status(self) -> None:
        succeeded = self.submit_job()
        update_job_status(succeeded["job_id"], "SUCCEEDED", self.db_path)

        response = self.client.delete(f"/jobs/{succeeded['job_id']}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "SUCCEEDED")

    def test_delete_terminates_active_child_before_cancelling_running_job(self) -> None:
        worker = self.client.app.state.worker
        worker._stop_event.set()
        running = create_job("team-a", 1, 1, {}, self.db_path)
        update_job_status(running["job_id"], "RUNNING", self.db_path)

        with patch.object(
            worker,
            "terminate_job",
            new=AsyncMock(return_value=ProcessMetrics(-15, 1024, 0.5)),
        ) as terminate:
            response = self.client.delete(f"/jobs/{running['job_id']}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "CANCELLED")
        self.assertEqual(response.json()["exit_code"], -15)
        self.assertEqual(response.json()["peak_rss_bytes"], 1024)
        self.assertAlmostEqual(response.json()["cpu_time_seconds"], 0.5)
        self.assertEqual(response.json()["retry_count"], 0)
        self.assertIsNone(response.json()["next_run_at"])
        terminate.assert_awaited_once_with(running["job_id"])
        self.assertEqual(get_team("team-a", self.db_path)["active_slots"], 0)

    # Verifies missing teams and oversized CPU requests are rejected.
    def test_submission_rejects_missing_team_and_impossible_cpu_request(self) -> None:
        missing_team = self.client.post(
            "/jobs", json={"team_id": "unknown", "priority": 1}
        )
        oversized_job = self.client.post(
            "/jobs",
            json={"team_id": "team-a", "priority": 1, "cpu_required": 5},
        )

        self.assertEqual(missing_team.status_code, 404)
        self.assertEqual(oversized_job.status_code, 422)

    # Verifies jobs exceeding the configured cluster capacity are rejected.
    def test_submission_rejects_job_larger_than_configured_cluster_cap(self) -> None:
        with TestClient(create_app(self.db_path, max_cluster_slots=2)) as client:
            response = client.post(
                "/jobs",
                json={"team_id": "team-a", "priority": 1, "cpu_required": 3},
            )

        self.assertEqual(response.status_code, 422)
        self.assertIn("cluster", response.json()["detail"])

    # Verifies unknown job IDs return 404 for polling and deletion.
    def test_poll_and_delete_return_not_found_for_unknown_job(self) -> None:
        self.assertEqual(self.client.get("/jobs/unknown").status_code, 404)
        self.assertEqual(self.client.delete("/jobs/unknown").status_code, 404)
