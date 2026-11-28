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

Run the focused tests with:

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```
