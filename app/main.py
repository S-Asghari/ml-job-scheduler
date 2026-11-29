from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from http import HTTPStatus
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from app import db
from app.worker import Worker


class JobSubmission(BaseModel):
    model_config = ConfigDict(extra="allow")

    team_id: str = Field(min_length=1)
    priority: int
    cpu_required: int = Field(default=1, gt=0)
    max_retries: int = Field(default=3, ge=0, le=30)
    timeout_seconds: int = Field(default=300, gt=0)


def _job_response(job: dict[str, Any]) -> dict[str, Any]:
    response = {key: value for key, value in job.items() if key != "payload_json"}
    response["payload"] = json.loads(job["payload_json"])
    return response


def create_app(
    db_path: str | Path | None = None, max_cluster_slots: int = 4
) -> FastAPI:
    if max_cluster_slots <= 0:
        raise ValueError("max_cluster_slots must be greater than zero")

    worker = Worker(db_path=db_path, max_cluster_slots=max_cluster_slots)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        db.initialize_database(db_path)
        worker_task = asyncio.create_task(worker.run())
        application.state.worker = worker
        try:
            yield
        finally:
            await worker.stop()
            await worker_task

    app = FastAPI(title="ML Job Scheduler", lifespan=lifespan)

    @app.post("/jobs", status_code=status.HTTP_201_CREATED)
    def submit_job(submission: JobSubmission) -> dict[str, Any]:
        team = db.get_team(submission.team_id, db_path)
        if team is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Team '{submission.team_id}' does not exist",
            )
        if submission.cpu_required > team["max_cpu_slots"]:
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                detail="cpu_required exceeds the team's max_cpu_slots",
            )
        if submission.cpu_required > max_cluster_slots:
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                detail="cpu_required exceeds the cluster's max_cluster_slots",
            )

        job = db.create_job(
            team_id=submission.team_id,
            priority=submission.priority,
            cpu_required=submission.cpu_required,
            payload=submission.model_dump(mode="json"),
            db_path=db_path,
            max_retries=submission.max_retries,
            timeout_seconds=submission.timeout_seconds,
        )
        return _job_response(job)

    @app.get("/jobs/{job_id}")
    def poll_job(job_id: str) -> dict[str, Any]:
        job = db.get_job(job_id, db_path)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job '{job_id}' does not exist",
            )
        return _job_response(job)

    @app.delete("/jobs/{job_id}")
    async def cancel_job(job_id: str) -> dict[str, Any]:
        existing = db.get_job(job_id, db_path)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job '{job_id}' does not exist",
            )
        metrics = await worker.terminate_job(job_id)
        job = db.cancel_job(
            job_id,
            db_path,
            exit_code=metrics.exit_code if metrics is not None else None,
            last_error="Cancelled by user",
            peak_rss_bytes=metrics.peak_rss_bytes if metrics is not None else 0,
            cpu_time_seconds=metrics.cpu_time_seconds if metrics is not None else 0.0,
        )
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Job '{job_id}' does not exist",
            )
        return _job_response(job)

    return app


app = create_app()