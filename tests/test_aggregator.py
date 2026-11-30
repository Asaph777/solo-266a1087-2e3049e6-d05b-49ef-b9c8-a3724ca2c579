"""End-to-end tests for the gradient aggregation API."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import TaskConfig
from app.main import create_app


@pytest.fixture()
def client() -> TestClient:
    # 3 cards x 2 shards of size 2 -> weight size 4.
    config = TaskConfig(
        num_cards=3,
        shard_size=2,
        learning_rate=0.1,
        initial_weights=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
    )
    return TestClient(create_app(config))


def _shard(card: int, shard: int, grad: list[float], count: int, step: int = 0):
    return {
        "step": step,
        "card_id": card,
        "shard_id": shard,
        "sample_count": count,
        "gradient": grad,
    }


def _all_shards(step: int, gradients: dict[int, list[float]], counts: dict[int, int]):
    """Build the 6 submissions for a 3-card x 2-shard step."""
    out = []
    for card in range(3):
        for shard in range(2):
            start = shard * 2
            out.append(
                _shard(
                    card,
                    shard,
                    gradients[card][start : start + 2],
                    counts[card],
                    step,
                )
            )
    return out


def test_health_and_initial_weights(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["current_step"] == 0
    assert body["weights_version"] == 0
    assert body["expected_shards"] == 6
    assert body["last_result"] is None

    resp = client.get("/weights")
    assert resp.status_code == 200
    assert resp.json()["weights"] == [1.0, 2.0, 3.0, 4.0]
    assert resp.json()["weights_version"] == 0


def test_full_step_weighted_update(client: TestClient) -> None:
    gradients = {
        0: [1.0, 1.0, 1.0, 1.0],  # card 0: 10 samples
        1: [2.0, 2.0, 2.0, 2.0],  # card 1: 20 samples
        2: [3.0, 3.0, 3.0, 3.0],  # card 2: 30 samples
    }
    counts = {0: 10, 1: 20, 2: 30}

    responses = []
    for sub in _all_shards(0, gradients, counts)[:-1]:
        responses.append(client.post("/submit", json=sub))
    assert all(r.status_code == 200 for r in responses)
    assert all(r.json()["status"] == "accepted" for r in responses)

    # Final shard triggers the single weighted SGD update.
    final = client.post(
        "/submit", json=_all_shards(0, gradients, counts)[-1]
    )
    assert final.status_code == 200
    body = final.json()
    assert body["status"] == "updated"
    assert body["step"] == 1
    assert body["weights_version"] == 1

    # Weighted average gradient = (1*10 + 2*20 + 3*30) / 60 = 14/6.
    expected = np.array([1.0, 2.0, 3.0, 4.0]) - 0.1 * (14.0 / 6.0)
    weights = np.array(client.get("/weights").json()["weights"])
    np.testing.assert_allclose(weights, expected)

    status = client.get("/status").json()
    assert status["current_step"] == 1
    assert status["received_shards"] == 0  # buffer dropped after the step
    last = status["last_result"]
    assert last == {
        "step": 0,
        "skipped": False,
        "num_cards": 3,
        "total_samples": 60,
        "old_version": 0,
        "new_version": 1,
    }


def test_out_of_order_submissions(client: TestClient) -> None:
    gradients = {
        0: [0.5, 0.5, 0.5, 0.5],
        1: [1.5, 1.5, 1.5, 1.5],
        2: [2.5, 2.5, 2.5, 2.5],
    }
    counts = {0: 1, 1: 1, 2: 1}
    submissions = _all_shards(0, gradients, counts)
    order = [5, 0, 3, 1, 4, 2]  # deliberately shuffled

    for index in order[:-1]:
        body = client.post("/submit", json=submissions[index]).json()
        assert body["status"] == "accepted"
    final = client.post("/submit", json=submissions[order[-1]]).json()
    assert final["status"] == "updated"

    # Mean of the three card gradients is 1.5 everywhere.
    expected = np.array([1.0, 2.0, 3.0, 4.0]) - 0.1 * 1.5
    weights = np.array(client.get("/weights").json()["weights"])
    np.testing.assert_allclose(weights, expected)


def test_retransmission_is_idempotent_first_wins(client: TestClient) -> None:
    first = _shard(0, 0, [1.0, 1.0], 10)
    assert client.post("/submit", json=first).json()["status"] == "accepted"

    # Same shard re-sent with different payload: acknowledged, not overwritten.
    retry = _shard(0, 0, [9.0, 9.0], 99)
    body = client.post("/submit", json=retry).json()
    assert body["duplicate"] is True
    assert body["status"] == "duplicate"

    # Fill the rest using the original values; update must reflect the first
    # submission (gradient 1.0, 10 samples), not the retransmitted one.
    for card in range(3):
        for shard in range(2):
            if (card, shard) == (0, 0):
                continue
            client.post(
                "/submit", json=_shard(card, shard, [1.0, 1.0], 10)
            )
    weights = np.array(client.get("/weights").json()["weights"])
    np.testing.assert_allclose(
        weights, np.array([1.0, 2.0, 3.0, 4.0]) - 0.1
    )


def test_overflow_skips_step_on_all_cards(client: TestClient) -> None:
    # One normal shard already buffered.
    client.post("/submit", json=_shard(0, 0, [1.0, 1.0], 10))
    assert client.get("/status").json()["received_shards"] == 1

    # Card 2 reports overflow mid-step.
    resp = client.post(
        "/submit",
        json={"step": 0, "card_id": 2, "shard_id": 0, "overflow": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "skipped"
    assert body["step"] == 1
    assert body["weights_version"] == 0  # weights untouched

    weights = client.get("/weights").json()
    assert weights["weights"] == [1.0, 2.0, 3.0, 4.0]
    assert weights["weights_version"] == 0

    status = client.get("/status").json()
    assert status["current_step"] == 1
    assert status["received_shards"] == 0  # buffered shards dropped
    assert status["last_result"]["skipped"] is True
    assert status["last_result"]["step"] == 0


def test_late_reports_for_skipped_step_are_invalid(client: TestClient) -> None:
    client.post(
        "/submit",
        json={"step": 0, "card_id": 1, "shard_id": 1, "overflow": True},
    )
    # A normal gradient shard for the skipped step arrives late.
    resp = client.post("/submit", json=_shard(0, 0, [1.0, 1.0], 10, step=0))
    assert resp.status_code == 409
    assert resp.json()["error"] == "stale_step"

    # Retransmission of the same overflow notice stays idempotent.
    retry = client.post(
        "/submit",
        json={"step": 0, "card_id": 1, "shard_id": 1, "overflow": True},
    )
    assert retry.status_code == 200
    assert retry.json()["duplicate"] is True


def test_future_step_rejected(client: TestClient) -> None:
    resp = client.post("/submit", json=_shard(0, 0, [1.0, 1.0], 10, step=3))
    assert resp.status_code == 409
    assert resp.json()["error"] == "future_step"
    assert client.get("/status").json()["received_shards"] == 0


def test_validation_errors(client: TestClient) -> None:
    bad_card = client.post(
        "/submit", json=_shard(99, 0, [1.0, 1.0], 10)
    )
    assert bad_card.status_code == 422

    bad_shard = client.post(
        "/submit", json=_shard(0, 99, [1.0, 1.0], 10)
    )
    assert bad_shard.status_code == 422

    bad_length = client.post(
        "/submit", json=_shard(0, 0, [1.0], 10)
    )
    assert bad_length.status_code == 422
    assert bad_length.json()["error"] == "bad_gradient_length"

    bad_count = client.post(
        "/submit", json=_shard(0, 0, [1.0, 1.0], 0)
    )
    assert bad_count.status_code == 422

    # Raw body: NaN/Infinity are accepted by Python's JSON parser so the
    # server-side finite-value guard gets exercised.
    non_finite = client.post(
        "/submit",
        content=(
            '{"step": 0, "card_id": 0, "shard_id": 0, '
            '"sample_count": 10, "gradient": [NaN, 1.0]}'
        ),
        headers={"Content-Type": "application/json"},
    )
    assert non_finite.status_code == 422
    assert non_finite.json()["error"] == "non_finite_gradient"

    infinite = client.post(
        "/submit",
        content=(
            '{"step": 0, "card_id": 0, "shard_id": 0, '
            '"sample_count": 10, "gradient": [1.0, Infinity]}'
        ),
        headers={"Content-Type": "application/json"},
    )
    assert infinite.status_code == 422
    assert infinite.json()["error"] == "non_finite_gradient"


def test_snapshot_isolation_during_download(client: TestClient) -> None:
    # Capture a response object without releasing it; TestClient builds the
    # full response, but the snapshot semantics mean its payload is the
    # version that was newest when the request started.
    first = client.get("/weights").json()
    assert first["weights_version"] == 0

    gradients = {i: [1.0, 1.0, 1.0, 1.0] for i in range(3)}
    counts = {i: 10 for i in range(3)}
    for sub in _all_shards(0, gradients, counts):
        client.post("/submit", json=sub)

    second = client.get("/weights").json()
    assert second["weights_version"] == 1
    # The earlier snapshot is immutable content, unaffected by the update.
    assert first["weights"] == [1.0, 2.0, 3.0, 4.0]
    np.testing.assert_allclose(
        np.array(second["weights"]),
        np.array([1.0, 2.0, 3.0, 4.0]) - 0.1,
    )


def test_npy_download(client: TestClient) -> None:
    resp = client.get("/weights.npy")
    assert resp.status_code == 200
    assert resp.headers["X-Weights-Version"] == "0"
    arr = np.load(__import__("io").BytesIO(resp.content))
    np.testing.assert_allclose(arr, [1.0, 2.0, 3.0, 4.0])


def test_overflow_then_normal_step(client: TestClient) -> None:
    # Step 0 overflows.
    client.post(
        "/submit",
        json={"step": 0, "card_id": 0, "shard_id": 0, "overflow": True},
    )
    # Step 1 completes normally and must produce weight version 1.
    gradients = {i: [2.0, 2.0, 2.0, 2.0] for i in range(3)}
    counts = {i: 5 for i in range(3)}
    last = None
    for sub in _all_shards(1, gradients, counts):
        last = client.post("/submit", json=sub).json()
    assert last["status"] == "updated"
    assert last["step"] == 2
    assert last["weights_version"] == 1

    status = client.get("/status").json()
    assert status["last_result"]["step"] == 1
    assert status["last_result"]["skipped"] is False

    weights = np.array(client.get("/weights").json()["weights"])
    np.testing.assert_allclose(
        weights, np.array([1.0, 2.0, 3.0, 4.0]) - 0.2
    )


def test_buffer_does_not_keep_old_shards(client: TestClient) -> None:
    # Complete step 0.
    gradients = {i: [1.0, 1.0, 1.0, 1.0] for i in range(3)}
    counts = {i: 10 for i in range(3)}
    for sub in _all_shards(0, gradients, counts):
        client.post("/submit", json=sub)

    # Step 1 starts fresh: a re-send of any step-0 shard is now stale.
    resp = client.post(
        "/submit", json=_shard(0, 0, [1.0, 1.0], 10, step=0)
    )
    assert resp.status_code == 409
    assert resp.json()["error"] == "stale_step"

    status = client.get("/status").json()
    assert status["current_step"] == 1
    assert status["received_shards"] == 0
