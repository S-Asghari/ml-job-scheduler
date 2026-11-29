from __future__ import annotations

import heapq
from contextlib import closing
from pathlib import Path
from typing import Any

from app import db


def claim_next_job(
    db_path: str | Path | None = None, max_cluster_slots: int = 4
) -> dict[str, Any] | None:
    """Claim the fairest eligible queued job and reserve its CPU slots."""
    if max_cluster_slots <= 0:
        raise ValueError("max_cluster_slots must be greater than zero")

    with closing(db._connect(db_path)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        teams = connection.execute(
            "SELECT team_id, max_cpu_slots, active_slots FROM teams"
        ).fetchall()
        active_by_team = {team["team_id"]: team["active_slots"] for team in teams}
        team_limits = {team["team_id"]: team["max_cpu_slots"] for team in teams}
        cluster_active_slots = sum(active_by_team.values())

        if cluster_active_slots >= max_cluster_slots:
            return None

        queued_jobs = connection.execute(
            """
            SELECT job.*
            FROM jobs AS job
            JOIN teams AS team ON team.team_id = job.team_id
            WHERE job.status = 'QUEUED'
              AND (
                  job.next_run_at IS NULL
                  OR job.next_run_at <= strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
              )
            """
        ).fetchall()

        queue: list[tuple[float, int, str, str, Any]] = []
        for job in queued_jobs:
            team_active_slots = active_by_team[job["team_id"]]
            team_max_slots = team_limits[job["team_id"]]
            if team_active_slots + job["cpu_required"] > team_max_slots:
                continue
            if cluster_active_slots + job["cpu_required"] > max_cluster_slots:
                continue
            heapq.heappush(
                queue,
                (
                    team_active_slots / team_max_slots,
                    -job["priority"],
                    job["created_at"],
                    job["job_id"],
                    job,
                ),
            )

        if not queue:
            return None

        _, _, _, _, job = heapq.heappop(queue)
        updated_team = connection.execute(
            """
            UPDATE teams
            SET active_slots = active_slots + ?
            WHERE team_id = ? AND active_slots + ? <= max_cpu_slots
            """,
            (job["cpu_required"], job["team_id"], job["cpu_required"]),
        )
        if updated_team.rowcount != 1:
            raise RuntimeError("Unable to reserve the team's CPU slots")

        updated_job = connection.execute(
            "UPDATE jobs SET status = 'RUNNING' WHERE job_id = ? AND status = 'QUEUED'",
            (job["job_id"],),
        )
        if updated_job.rowcount != 1:
            raise RuntimeError("Unable to claim the queued job")

        claimed = connection.execute(
            "SELECT * FROM jobs WHERE job_id = ?", (job["job_id"],)
        ).fetchone()
        return dict(claimed)
