from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import psutil

from app import db
from app.scheduler import claim_next_job

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_TAIL_BYTES = 4096


@dataclass
class _ActiveProcess:
    process: subprocess.Popen[bytes]
    cancel_requested: bool = False
    termination_task: asyncio.Task[None] | None = None
    peak_rss_bytes: int = 0
    cpu_time_seconds: float = 0.0


@dataclass(frozen=True)
class ProcessMetrics:
    exit_code: int | None
    peak_rss_bytes: int
    cpu_time_seconds: float


@dataclass
class _ExecutionResult:
    return_code: int
    timed_out: bool
    cancelled: bool
    peak_rss_bytes: int
    cpu_time_seconds: float
    output: str


class Worker:
    def __init__(
        self,
        db_path: str | Path | None = None,
        max_cluster_slots: int = 4,
        poll_interval: float = 0.1,
    ) -> None:
        """Configure the worker's database, concurrency limit, and polling interval."""
        if max_cluster_slots <= 0:
            raise ValueError("max_cluster_slots must be greater than zero")
        if poll_interval <= 0:
            raise ValueError("poll_interval must be greater than zero")
        self.db_path = db_path
        self.max_cluster_slots = max_cluster_slots
        self.poll_interval = poll_interval
        self._stop_event = asyncio.Event()
        self._active: dict[str, _ActiveProcess] = {}

    async def run(self) -> None:
        """Run worker loops that claim and execute eligible jobs."""
        await asyncio.gather(
            *(self._worker_loop() for _ in range(self.max_cluster_slots))
        )

    async def stop(self) -> None:
        """Stop claiming jobs and terminate any active child processes."""
        self._stop_event.set()
        await asyncio.gather(
            *(self._terminate_active(active) for active in tuple(self._active.values()))
        )

    async def terminate_job(self, job_id: str) -> ProcessMetrics | None:
        """Cancel an active job and return its final process metrics."""
        active = self._active.get(job_id)
        if active is None:
            return None
        active.cancel_requested = True
        await self._terminate_active(active)
        return ProcessMetrics(
            exit_code=active.process.returncode,
            peak_rss_bytes=active.peak_rss_bytes,
            cpu_time_seconds=active.cpu_time_seconds,
        )

    async def _terminate_active(self, active: _ActiveProcess) -> None:
        """Share one termination attempt among callers for the same process."""
        if active.termination_task is None:
            active.termination_task = asyncio.create_task(
                self._terminate(active.process)
            )
        await active.termination_task

    async def _worker_loop(self) -> None:
        """Claim jobs until shutdown, retrying after database claim errors."""
        while not self._stop_event.is_set():
            try:
                job = claim_next_job(self.db_path, self.max_cluster_slots)
            except sqlite3.Error:
                LOGGER.exception("Unable to claim a scheduled job")
                await asyncio.sleep(self.poll_interval)
                continue
            if job is None:
                await asyncio.sleep(self.poll_interval)
                continue
            await self._run_job(job)

    async def _run_job(self, job: dict[str, Any]) -> None:
        """Execute a claimed job and persist its result or retry schedule."""
        try:
            result = await self._execute(job)
        except OSError as error:
            self._record_nonzero_exit(job, None, str(error), 0, 0.0)
            return

        LOGGER.info(
            "Job process resource usage",
            extra={
                "job_id": job["job_id"],
                "exit_code": result.return_code,
                "peak_rss_bytes": result.peak_rss_bytes,
                "cpu_time_seconds": result.cpu_time_seconds,
                "timed_out": result.timed_out,
                "cancelled": result.cancelled,
            },
        )
        if result.cancelled:
            return
        if result.timed_out:
            db.finish_job(
                job["job_id"],
                "TIMED_OUT",
                db_path=self.db_path,
                exit_code=result.return_code,
                last_error=f"Job exceeded timeout of {job['timeout_seconds']} seconds",
                peak_rss_bytes=result.peak_rss_bytes,
                cpu_time_seconds=result.cpu_time_seconds,
            )
        elif result.return_code == 0:
            db.finish_job(
                job["job_id"],
                "SUCCEEDED",
                db_path=self.db_path,
                exit_code=0,
                peak_rss_bytes=result.peak_rss_bytes,
                cpu_time_seconds=result.cpu_time_seconds,
            )
        else:
            error = result.output or f"Process exited with code {result.return_code}"
            self._record_nonzero_exit(
                job,
                result.return_code,
                error,
                result.peak_rss_bytes,
                result.cpu_time_seconds,
            )

    def _record_nonzero_exit(
        self,
        job: dict[str, Any],
        return_code: int | None,
        error: str,
        peak_rss_bytes: int,
        cpu_time_seconds: float,
    ) -> None:
        """Retry a failed process with backoff or mark it permanently failed."""
        retry_count = job["retry_count"]
        if retry_count < job["max_retries"]:
            next_retry_count = retry_count + 1
            retry_at = datetime.now(timezone.utc) + timedelta(
                seconds=2**next_retry_count
            )
            db.requeue_job(
                job["job_id"],
                retry_at,
                db_path=self.db_path,
                exit_code=return_code,
                last_error=error,
                peak_rss_bytes=peak_rss_bytes,
                cpu_time_seconds=cpu_time_seconds,
            )
            LOGGER.warning(
                "Job process failed; queued retry",
                extra={
                    "job_id": job["job_id"],
                    "retry_count": next_retry_count,
                    "next_run_at": retry_at.isoformat(),
                    "exit_code": return_code,
                },
            )
        else:
            db.finish_job(
                job["job_id"],
                "FAILED",
                db_path=self.db_path,
                exit_code=return_code,
                last_error=error,
                peak_rss_bytes=peak_rss_bytes,
                cpu_time_seconds=cpu_time_seconds,
            )

    async def _execute(self, job: dict[str, Any]) -> _ExecutionResult:
        """Launch a job subprocess and monitor its timeout and resource usage."""
        payload = json.loads(job["payload_json"])
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as input_file:
            json.dump(payload, input_file)
            input_file.seek(0)
            with tempfile.TemporaryFile(mode="w+b") as output_file:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "app.ml_tasks",
                        "--job-id",
                        job["job_id"],
                    ],
                    cwd=PROJECT_ROOT,
                    stdin=input_file,
                    stdout=output_file,
                    stderr=subprocess.STDOUT,
                )
                active = _ActiveProcess(process)
                self._active[job["job_id"]] = active
                try:
                    started_at = time.monotonic()
                    peak_rss_bytes = 0
                    cpu_time_seconds = 0.0
                    timed_out = False
                    try:
                        process_info = psutil.Process(process.pid)
                    except psutil.NoSuchProcess:
                        process_info = None
                    except psutil.AccessDenied:
                        LOGGER.warning(
                            "Unable to inspect resources for job %s",
                            job["job_id"],
                        )
                        process_info = None
                    while process.poll() is None:
                        if process_info is not None:
                            try:
                                memory = process_info.memory_info().rss
                                cpu = process_info.cpu_times()
                                peak_rss_bytes = max(peak_rss_bytes, memory)
                                cpu_time_seconds = max(
                                    cpu_time_seconds, cpu.user + cpu.system
                                )
                                active.peak_rss_bytes = peak_rss_bytes
                                active.cpu_time_seconds = cpu_time_seconds
                            except psutil.NoSuchProcess:
                                process_info = None
                            except psutil.AccessDenied:
                                LOGGER.warning(
                                    "Unable to sample resources for job %s",
                                    job["job_id"],
                                )
                                process_info = None
                        if active.cancel_requested:
                            await asyncio.sleep(self.poll_interval)
                            continue
                        if time.monotonic() - started_at >= job["timeout_seconds"]:
                            timed_out = True
                            await self._terminate_active(active)
                            break
                        await asyncio.sleep(self.poll_interval)
                    return_code = process.poll()
                    if return_code is None:
                        await self._terminate_active(active)
                        return_code = process.returncode
                    output_file.seek(0, os.SEEK_END)
                    output_size = output_file.tell()
                    output_file.seek(max(0, output_size - OUTPUT_TAIL_BYTES))
                    output = output_file.read().decode("utf-8", errors="replace")
                    return _ExecutionResult(
                        return_code=return_code if return_code is not None else -1,
                        timed_out=timed_out,
                        cancelled=active.cancel_requested,
                        peak_rss_bytes=peak_rss_bytes,
                        cpu_time_seconds=cpu_time_seconds,
                        output=output.strip(),
                    )
                finally:
                    self._active.pop(job["job_id"], None)
                    if process.poll() is None:
                        await self._terminate_active(active)

    @staticmethod
    async def _terminate(process: subprocess.Popen[bytes]) -> None:
        """Send SIGTERM, then force-kill the process if it ignores the grace period."""
        if process.poll() is not None:
            return
        try:
            process.terminate()
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(asyncio.to_thread(process.wait), timeout=3)
        except asyncio.TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await asyncio.to_thread(process.wait)
