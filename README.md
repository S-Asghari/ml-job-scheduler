# a Multi-Tenant ML Job Scheduler & Log Anomaly Pipeline in Python

## Core Concept

A lightweight distributed job scheduler (built with FastAPI, Redis or SQLite, and Python multiprocessing/subprocess) that accepts ML training or batch inference jobs from multiple "teams" and executes them across a constrained worker pool.

## Key Features to Build

- **Fair-Share & Priority Queuing:** Use a priority queue (heapq) with resource quotas (e.g., max CPU/memory tokens per team) so one team's massive batch job cannot starve smaller jobs from another team.
- **Process Isolation & Lifecycle Management:** Spawn jobs as isolated Linux subprocesses with timeout enforcement, automatic retries with exponential backoff, and graceful cancellation (SIGTERM/SIGKILL).
- **Observability & Structured Logging:** Emit JSON logs (job latency, queue wait time, exit codes) and expose a /metrics endpoint so a monitoring tool can ingest the telemetry.
- **Automated QA Suite:** Include pytest unit and integration tests covering race conditions, worker crashes, and quota enforcement.

## System Architecture & Folder Structure

```text
ml-job-scheduler/
├── app/
│ ├── main.py # FastAPI endpoints (/jobs, /teams, /metrics)
│ ├── db.py # SQLite connection, schema, atomic state transitions
│ ├── scheduler.py # Fair-share / priority queue + resource quota logic
│ ├── worker.py # Subprocess runner, timeout, SIGTERM/SIGKILL, psutil metrics
│ └── ml_tasks.py # Sample workloads (batch scoring, dummy model training)
├── tests/
│ ├── test_scheduler.py # Unit tests for fair-share & quota enforcement
│ └── test_worker.py # Integration tests for timeouts, crashes, and retries
├── Dockerfile # Optional containerization for Linux environment parity
└── README.md # Architecture diagram, design trade-offs, benchmarks
```

## Milestone 1: Persistent State & REST API

The initial API stores teams and jobs in SQLite using WAL mode. Install the runtime
dependencies and start the service:

```bash
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

The database defaults to `scheduler.db` in the current directory. Set
`JOB_SCHEDULER_DB_PATH` to use another file. Teams must be provisioned before
submitting jobs; for example, initialize the database and create a team with:

```bash
python -c "from app.db import create_team, initialize_database; initialize_database(); create_team('team-a', 4)"
```

`POST /jobs` requires `team_id` and `priority`. `cpu_required` defaults to `1`;
requests larger than the team's `max_cpu_slots` are rejected. Additional task
fields are retained in the job's JSON payload.

```json
{
  "team_id": "team-a",
  "task_type": "batch_inference",
  "dataset_size": 10000,
  "priority": 1
}
```

`GET /jobs/{job_id}` returns the job and its current status:
`QUEUED`, `RUNNING`, `SUCCEEDED`, `FAILED`, `TIMED_OUT`, or `CANCELLED`.
`DELETE /jobs/{job_id}` atomically changes queued or running jobs to `CANCELLED`;
terminal jobs keep their existing status. Process termination will be connected
when the worker lifecycle is implemented.

## Milestone 2: Fair-Share & Priority Scheduler

`app.scheduler.claim_next_job(db_path, max_cluster_slots=4)` atomically claims
the next eligible queued job. It uses SQLite `BEGIN IMMEDIATE` so concurrent
claims cannot claim the same job or exceed slot limits. Eligible jobs are ranked
by the team's active-slot ratio, then descending numeric priority, then
creation time. A job must fit both its team's remaining slots and the remaining
cluster-wide slots.

Claiming a job reserves its `cpu_required` team slots. `update_job_status`
releases those slots when a running job leaves `RUNNING`; cancelling a running
job also releases them. Pass the global slot cap as `max_cluster_slots` to
`create_app` and `claim_next_job`; both default to 4. Job submissions larger
than either their team's limit or the cluster cap are rejected.

## Milestone 3: Process-Isolated Worker

The FastAPI application starts a worker pool during its lifespan. Each claimed
job runs in a separate Python process via `subprocess.Popen`; the scheduler
process remains available if a task fails. Install the runtime dependencies
with `python -m pip install -r requirements.txt`.

Jobs accept optional `timeout_seconds` (default `300`) and `max_retries`
(default `3`, maximum `30`) fields. The sample `isolation_forest` task trains a
scikit-learn Isolation Forest on synthetic data; `batch_inference` is a
lightweight placeholder task. For example:

```json
{
  "team_id": "team-a",
  "task_type": "isolation_forest",
  "sample_count": 512,
  "priority": 1,
  "timeout_seconds": 60,
  "max_retries": 2
}
```

The worker samples peak RSS and CPU time and persists the totals on each job.
Timed-out jobs receive SIGTERM and up to three seconds to exit before SIGKILL;
they are not retried. Deleting a running job follows the same termination
sequence and marks it `CANCELLED`. Other non-zero exits are retried up to the
configured limit after 2, 4, and 8 seconds (then doubling for further retries).
`GET /jobs/{job_id}` includes retry count, next retry time, process metrics,
exit code, and the most recent error.

Run the focused tests with:

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```
