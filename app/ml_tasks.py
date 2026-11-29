from __future__ import annotations

import argparse
import json
import random
import sys
from typing import Any


def _run_isolation_forest(payload: dict[str, Any]) -> dict[str, int]:
    from sklearn.ensemble import IsolationForest

    sample_count = payload.get("sample_count", 512)
    if not isinstance(sample_count, int) or not 64 <= sample_count <= 10_000:
        raise ValueError("sample_count must be an integer between 64 and 10000")
    random_state = payload.get("random_state", 42)
    if not isinstance(random_state, int):
        raise ValueError("random_state must be an integer")

    random_source = random.Random(random_state)
    samples = [
        [random_source.gauss(0, 1), random_source.gauss(0, 1)]
        for _ in range(sample_count)
    ]
    samples.extend(
        [
            [random_source.uniform(6, 10), random_source.uniform(6, 10)]
            for _ in range(max(1, sample_count // 20))
        ]
    )
    model = IsolationForest(
        n_estimators=100, random_state=random_state, contamination="auto"
    )
    predictions = model.fit_predict(samples)
    return {
        "samples": len(samples),
        "anomalies": int((predictions == -1).sum()),
    }


def run_task(payload: dict[str, Any]) -> dict[str, int]:
    task_type = payload.get("task_type", "batch_inference")
    if task_type == "isolation_forest":
        return _run_isolation_forest(payload)
    if task_type == "batch_inference":
        dataset_size = payload.get("dataset_size", 10_000)
        if not isinstance(dataset_size, int) or dataset_size < 0:
            raise ValueError("dataset_size must be a non-negative integer")
        return {"processed": dataset_size}
    raise ValueError(f"Unsupported task_type: {task_type}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    parser.parse_args()
    payload = json.load(sys.stdin)
    result = run_task(payload)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
