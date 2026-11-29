import asyncio
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

from app.db import create_job, create_team, get_job, get_team, initialize_database
from app.scheduler import claim_next_job
from app.worker import Worker, _ActiveProcess, _ExecutionResult


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "scheduler.db"
        initialize_database(self.db_path)
        create_team("team-a", 2, self.db_path)
        self.worker = Worker(self.db_path, max_cluster_slots=2, poll_interval=0.02)

    async def asyncTearDown(self) -> None:
        await self.worker.stop()
        self.temp_dir.cleanup()

    def create_job(self, payload: dict[str, object], **kwargs: object) -> dict:
        return create_job(
            team_id="team-a",
            priority=1,
            cpu_required=1,
            payload=payload,
            db_path=self.db_path,
            **kwargs,
        )

    async def wait_for_terminal(self, job_id: str) -> dict:
        deadline = asyncio.get_running_loop().time() + 15
        while asyncio.get_running_loop().time() < deadline:
            job = get_job(job_id, self.db_path)
            if job["status"] in {"SUCCEEDED", "FAILED", "TIMED_OUT", "CANCELLED"}:
                return job
            await asyncio.sleep(0.02)
        self.fail(f"Job {job_id} did not reach a terminal state")

    async def test_runs_task_in_child_process_and_persists_metrics(self) -> None:
        job = self.create_job({"task_type": "batch_inference", "dataset_size": 100})
        worker_task = asyncio.create_task(self.worker.run())

        try:
            result = await self.wait_for_terminal(job["job_id"])
        finally:
            await self.worker.stop()
            await worker_task

        self.assertEqual(result["status"], "SUCCEEDED")
        self.assertEqual(result["exit_code"], 0)
        self.assertGreaterEqual(result["peak_rss_bytes"], 0)
        self.assertGreaterEqual(result["cpu_time_seconds"], 0)
        self.assertEqual(get_team("team-a", self.db_path)["active_slots"], 0)

    async def test_nonzero_child_exit_fails_without_exceeding_retry_limit(self) -> None:
        job = self.create_job(
            {"task_type": "unsupported"}, max_retries=0, timeout_seconds=10
        )
        worker_task = asyncio.create_task(self.worker.run())

        try:
            result = await self.wait_for_terminal(job["job_id"])
        finally:
            await self.worker.stop()
            await worker_task

        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["retry_count"], 0)
        self.assertNotEqual(result["exit_code"], 0)
        self.assertIn("Unsupported task_type", result["last_error"])

    async def test_isolation_forest_task_trains_in_child_process(self) -> None:
        job = self.create_job(
            {"task_type": "isolation_forest", "sample_count": 64},
            max_retries=0,
            timeout_seconds=30,
        )
        worker_task = asyncio.create_task(self.worker.run())

        try:
            result = await self.wait_for_terminal(job["job_id"])
        finally:
            await self.worker.stop()
            await worker_task

        self.assertEqual(result["status"], "SUCCEEDED")
        self.assertEqual(result["exit_code"], 0)

    async def test_transient_exit_is_requeued_with_exponential_backoff(self) -> None:
        job = self.create_job(
            {"task_type": "batch_inference"}, max_retries=2, timeout_seconds=10
        )
        claimed = claim_next_job(self.db_path, max_cluster_slots=2)
        result = _ExecutionResult(7, False, False, 2048, 0.25, "transient")

        with patch.object(self.worker, "_execute", new=AsyncMock(return_value=result)):
            await self.worker._run_job(claimed)

        retried = get_job(job["job_id"], self.db_path)
        retry_time = datetime.fromisoformat(retried["next_run_at"].replace("Z", "+00:00"))
        seconds_until_retry = (retry_time - datetime.now(timezone.utc)).total_seconds()
        self.assertEqual(retried["status"], "QUEUED")
        self.assertEqual(retried["retry_count"], 1)
        self.assertGreater(seconds_until_retry, 1)
        self.assertLessEqual(seconds_until_retry, 2)
        self.assertEqual(retried["peak_rss_bytes"], 2048)
        self.assertEqual(get_team("team-a", self.db_path)["active_slots"], 0)

    async def test_timeout_is_terminal_and_does_not_retry(self) -> None:
        job = self.create_job(
            {"task_type": "batch_inference"}, max_retries=2, timeout_seconds=1
        )
        claimed = claim_next_job(self.db_path, max_cluster_slots=2)
        result = _ExecutionResult(-15, True, False, 2048, 0.25, "")

        with patch.object(self.worker, "_execute", new=AsyncMock(return_value=result)):
            await self.worker._run_job(claimed)

        timed_out = get_job(job["job_id"], self.db_path)
        self.assertEqual(timed_out["status"], "TIMED_OUT")
        self.assertEqual(timed_out["retry_count"], 0)
        self.assertIsNone(timed_out["next_run_at"])
        self.assertEqual(get_team("team-a", self.db_path)["active_slots"], 0)

    async def test_termination_escalates_when_process_ignores_sigterm(self) -> None:
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(30)",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            self.assertEqual(process.stdout.readline().strip(), "ready")
            active = _ActiveProcess(process)
            self.worker._active["job-id"] = active

            await self.worker.terminate_job("job-id")

            self.assertTrue(active.cancel_requested)
            self.assertIsNotNone(process.poll())
        finally:
            self.worker._active.pop("job-id", None)
            if process.poll() is None:
                process.kill()
                process.wait()
            if process.stdout is not None:
                process.stdout.close()
