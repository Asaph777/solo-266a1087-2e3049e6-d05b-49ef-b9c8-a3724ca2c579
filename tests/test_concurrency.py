"""Concurrency: many clients posting shards at the same time."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import TaskConfig
from app.main import create_app


@pytest.fixture()
def client() -> TestClient:
    config = TaskConfig(
        num_cards=4,
        shard_size=2,
        learning_rate=0.1,
        initial_weights=np.zeros(4, dtype=np.float64),
    )
    return TestClient(create_app(config))


def test_concurrent_submissions_with_retransmissions(client: TestClient) -> None:
    # Every card sends every shard twice, concurrently from 16 threads.
    # Retransmissions carry the identical payload a real retry would.
    def post(card: int, shard: int, duplicate: bool):
        return client.post(
            "/submit",
            json={
                "step": 0,
                "card_id": card,
                "shard_id": shard,
                "sample_count": (card + 1) * 10,
                "gradient": [float(card + 1), float(card + 1)],
            },
        )

    jobs = [
        (card, shard, duplicate)
        for card in range(4)
        for shard in range(2)
        for duplicate in (False, True)
    ]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=16) as pool:
        responses = list(pool.map(lambda args: post(*args), jobs))

    # Unique shards are all accepted before the step can finish; duplicates
    # either land in time (200 duplicate) or after the update (409 stale),
    # both of which are valid outcomes for a retransmission.
    assert all(r.status_code in (200, 409) for r in responses)
    updated = [r.json() for r in responses if r.status_code == 200
               and r.json()["status"] == "updated"]
    assert len(updated) == 1  # exactly one SGD update
    assert updated[0]["weights_version"] == 1

    status = client.get("/status").json()
    assert status["current_step"] == 1
    assert status["received_shards"] == 0

    # Weighted mean = sum((c+1) * (c+1)*10) / 100 = 3.0; retransmission ignored.
    weights = np.array(client.get("/weights").json()["weights"])
    np.testing.assert_allclose(weights, np.full(4, -0.3))


def test_concurrent_overflows_skip_once(client: TestClient) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def overflow(card: int):
        return client.post(
            "/submit",
            json={"step": 0, "card_id": card, "shard_id": 0, "overflow": True},
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(overflow, range(4)))

    assert all(r.status_code == 200 for r in responses)
    skipped = [r for r in responses if r.json()["status"] == "skipped"]
    # Only the first overflow skips; the rest are duplicates of the same step
    # or, if scheduled after advancement, stale retransmissions — either way
    # the step advances exactly once and weights never change.
    assert len(skipped) == 1
    status = client.get("/status").json()
    assert status["current_step"] == 1
    assert status["last_result"]["skipped"] is True
    assert client.get("/weights").json()["weights_version"] == 0
