"""Overflow handling when every submitted gradient is finite.

The bug these tests pin down: finite per-card gradients can still make the
sample-weighted update overflow float64. The old code then published ``inf``
weights: ``/submit`` said ``updated``, ``/weights`` returned 500 (JSON cannot
serialise infinity) while ``/weights.npy`` happily served ``inf``.

Required semantics:

* If the *true* final weight is representable in float64, publish it normally,
  preserving what remains after large opposite-sign gradients cancel.
* If any shard's true final weight is outside the float64 range, skip the whole
  step: both ``/submit`` and ``/status`` report it as skipped, the step number
  advances exactly once, and both download routes keep serving the last valid
  weights and version.
* The next step resumes from that last valid version.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import TaskConfig
from app.main import create_app

MAX = float(np.finfo(np.float64).max)


def _client(
    *,
    num_cards: int = 2,
    shard_size: int = 2,
    learning_rate: float = 0.1,
    initial_weights: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0),
) -> TestClient:
    config = TaskConfig(
        num_cards=num_cards,
        shard_size=shard_size,
        learning_rate=learning_rate,
        initial_weights=np.array(initial_weights, dtype=np.float64),
    )
    return TestClient(create_app(config), raise_server_exceptions=False)


def _submit_step(
    client: TestClient,
    gradients: dict[int, list[float]],
    counts: dict[int, int],
    *,
    step: int = 0,
    num_cards: int = 2,
    num_shards: int = 2,
    shard_size: int = 2,
):
    """Post every (card, shard) for one step; return the last response."""
    last = None
    for card in range(num_cards):
        for shard in range(num_shards):
            start = shard * shard_size
            last = client.post(
                "/submit",
                json={
                    "step": step,
                    "card_id": card,
                    "shard_id": shard,
                    "sample_count": counts[card],
                    "gradient": gradients[card][start : start + shard_size],
                },
            )
    return last


def _download_npy(client: TestClient) -> tuple[np.ndarray, int]:
    resp = client.get("/weights.npy")
    assert resp.status_code == 200
    version = int(resp.headers["X-Weights-Version"])
    return np.load(io.BytesIO(resp.content), allow_pickle=False), version


# --------------------------------------------------------------- normal update
def test_finite_weights_published_when_intermediate_overflows() -> None:
    # Both per-card gradients are MAX (finite) and the weighted *sum* overflows
    # float64, yet the published weight (1 - 0.1 * MAX) is still finite. The
    # step must update normally, not skip.
    client = _client()
    last = _submit_step(
        client,
        {0: [MAX] * 4, 1: [MAX] * 4},
        {0: 10, 1: 10},
    )
    assert last.status_code == 200
    body = last.json()
    assert body["status"] == "updated"
    assert body["weights_version"] == 1

    weights = client.get("/weights")
    assert weights.status_code == 200
    values = np.array(weights.json()["weights"])
    assert np.all(np.isfinite(values))
    np.testing.assert_allclose(values, np.full(4, 1.0) - 0.1 * MAX)

    status = client.get("/status").json()
    assert status["last_result"]["skipped"] is False
    assert status["last_result"]["total_samples"] == 20

    downloaded, version = _download_npy(client)
    assert version == 1
    assert np.all(np.isfinite(downloaded))
    np.testing.assert_allclose(downloaded, values)


def test_cancellation_preserves_remaining_amount() -> None:
    # +MAX with 20 samples and -MAX with 10 samples cancel to MAX/3, even
    # though the intermediate product 20 * MAX overflows.
    client = _client()
    last = _submit_step(
        client,
        {0: [MAX] * 4, 1: [-MAX] * 4},
        {0: 20, 1: 10},
    )
    assert last.json()["status"] == "updated"

    values = np.array(client.get("/weights").json()["weights"])
    assert np.all(np.isfinite(values))
    # (20 * MAX - 10 * MAX) / 30 = MAX / 3, computed without overflow here.
    expected = 1.0 - 0.1 * (MAX / 3.0)
    np.testing.assert_allclose(values, np.full(4, expected))


def test_full_cancellation_leaves_weights_unchanged() -> None:
    client = _client()
    last = _submit_step(
        client,
        {0: [MAX, -MAX, MAX, -MAX], 1: [-MAX, MAX, -MAX, MAX]},
        {0: 10, 1: 10},
    )
    assert last.json()["status"] == "updated"
    assert client.get("/weights").json()["weights"] == [1.0, 2.0, 3.0, 4.0]
    assert client.get("/weights").json()["weights_version"] == 1


def test_huge_sample_counts_are_exact() -> None:
    # Counts beyond 2**53 cannot be represented exactly in float64; the exact
    # fallback must still produce the right weighted mean.
    client = _client()
    huge = 10**400
    last = _submit_step(
        client,
        {0: [1.0] * 4, 1: [0.0] * 4},
        {0: huge, 1: 1},
    )
    assert last.json()["status"] == "updated"
    values = np.array(client.get("/weights").json()["weights"])
    np.testing.assert_allclose(values, [0.9, 1.9, 2.9, 3.9])


# ------------------------------------------------------------------ skip step
@pytest.mark.parametrize("shard_size", [2])
def test_true_overflow_skips_step_and_keeps_downloads(shard_size: int) -> None:
    # learning_rate=2 and average gradient=MAX -> true weight -2*MAX is outside
    # float64. The whole step is skipped.
    client = _client(learning_rate=2.0, shard_size=shard_size)
    last = _submit_step(
        client,
        {0: [MAX] * 4, 1: [MAX] * 4},
        {0: 10, 1: 10},
    )
    body = last.json()
    assert body["status"] == "skipped"
    assert body["step"] == 1  # advanced exactly once
    assert body["weights_version"] == 0

    status = client.get("/status").json()
    assert status["current_step"] == 1
    assert status["received_shards"] == 0
    assert status["last_result"]["skipped"] is True
    assert status["last_result"]["step"] == 0
    assert status["last_result"]["old_version"] is None
    assert status["last_result"]["new_version"] is None

    # Both routes keep serving the previous valid version.
    weights = client.get("/weights")
    assert weights.status_code == 200
    assert weights.json()["weights_version"] == 0
    assert weights.json()["weights"] == [1.0, 2.0, 3.0, 4.0]
    assert weights.json()["step"] == 1

    downloaded, version = _download_npy(client)
    assert version == 0
    np.testing.assert_array_equal(downloaded, [1.0, 2.0, 3.0, 4.0])


def test_single_out_of_range_shard_skips_entire_step() -> None:
    client = _client(learning_rate=2.0)
    # Only the first two weight positions overflow; the rest would be fine.
    last = _submit_step(
        client,
        {0: [MAX, MAX, 0.0, 0.0], 1: [MAX, MAX, 0.0, 0.0]},
        {0: 10, 1: 10},
    )
    assert last.json()["status"] == "skipped"
    assert client.get("/weights").json()["weights"] == [1.0, 2.0, 3.0, 4.0]
    assert client.get("/status").json()["last_result"]["skipped"] is True


def test_mixed_lanes_within_one_shard_skip_whole_step() -> None:
    # Lane 0 cancels to a finite value; lane 1 overflows. A single bad lane is
    # enough to skip the step, and the partially computed result is discarded.
    config = TaskConfig(
        num_cards=2,
        shard_size=4,
        learning_rate=2.0,
        initial_weights=np.zeros(4, dtype=np.float64),
    )
    client = TestClient(create_app(config), raise_server_exceptions=False)
    last = _submit_step(
        client,
        {0: [MAX, MAX, 0.0, 0.0], 1: [-MAX, MAX, 0.0, 0.0]},
        {0: 1, 1: 1},
        num_shards=1,
        shard_size=4,
    )
    assert last.json()["status"] == "skipped"
    assert client.get("/weights").json()["weights"] == [0.0, 0.0, 0.0, 0.0]
    assert client.get("/weights").json()["weights_version"] == 0


def test_exact_path_handles_huge_counts_and_cancellation() -> None:
    # Counts beyond 2**53 force the exact path; the +MAX / -MAX gradients then
    # cancel almost completely (only the one-sample imbalance remains).
    client = _client()
    huge = 10**400
    last = _submit_step(
        client,
        {0: [MAX] * 4, 1: [-MAX] * 4},
        {0: huge, 1: huge - 1},
    )
    assert last.json()["status"] == "updated"
    values = np.array(client.get("/weights").json()["weights"])
    assert np.all(np.isfinite(values))
    # weighted sum = MAX over a denominator > 1e400, so the average (~1e-92)
    # is far below float64 resolution next to the O(1) weights: they stay put.
    np.testing.assert_allclose(values, [1.0, 2.0, 3.0, 4.0])


def test_skip_advances_step_once_and_next_step_resumes() -> None:
    client = _client(learning_rate=2.0)
    _submit_step(client, {0: [MAX] * 4, 1: [MAX] * 4}, {0: 10, 1: 10})
    assert client.get("/status").json()["current_step"] == 1

    # Step 1 runs normally from the still-valid initial weights.
    last = _submit_step(
        client,
        {0: [2.0] * 4, 1: [2.0] * 4},
        {0: 1, 1: 1},
        step=1,
    )
    body = last.json()
    assert body["status"] == "updated"
    assert body["step"] == 2
    assert body["weights_version"] == 1

    values = np.array(client.get("/weights").json()["weights"])
    # w = initial - learning_rate * 2.0 = initial - 4.0
    np.testing.assert_allclose(values, [-3.0, -2.0, -1.0, 0.0])


def test_late_shards_for_overflow_skipped_step_rejected() -> None:
    client = _client(learning_rate=2.0)
    _submit_step(client, {0: [MAX] * 4, 1: [MAX] * 4}, {0: 10, 1: 10})

    # A normal shard for the skipped step is stale.
    late = client.post(
        "/submit",
        json={
            "step": 0,
            "card_id": 0,
            "shard_id": 0,
            "sample_count": 1,
            "gradient": [1.0, 1.0],
        },
    )
    assert late.status_code == 409
    assert late.json()["error"] == "stale_step"

    # An explicit overflow notice for the same step stays idempotent.
    retry = client.post(
        "/submit",
        json={"step": 0, "card_id": 1, "shard_id": 1, "overflow": True},
    )
    assert retry.status_code == 200
    assert retry.json()["status"] == "duplicate"


def test_no_download_ever_returns_non_finite() -> None:
    # Drive a mixture of overflow/cancellation steps and check every download.
    client = _client(learning_rate=2.0)
    cases = [
        ({0: [MAX] * 4, 1: [-MAX] * 4}, {0: 10, 1: 10}, False),  # cancels
        ({0: [MAX] * 4, 1: [MAX] * 4}, {0: 10, 1: 10}, True),  # out of range
        ({0: [MAX] * 4, 1: [-MAX] * 4}, {0: 10, 1: 10}, False),  # cancels
    ]
    for step, (gradients, counts, expect_skip) in enumerate(cases):
        _submit_step(client, gradients, counts, step=step)
        assert client.get("/status").json()["last_result"]["skipped"] is expect_skip
        weights = client.get("/weights").json()
        assert np.all(np.isfinite(np.array(weights["weights"])))
        downloaded, _ = _download_npy(client)
        assert np.all(np.isfinite(downloaded))


def test_update_overflow_skip_reports_and_races_like_explicit_overflow() -> None:
    from concurrent.futures import ThreadPoolExecutor

    client = _client(learning_rate=2.0)

    # Concurrent overflow notices racing with the shards that trigger the
    # update-overflow skip. Exactly one step advance must happen.
    def overflow(card: int):
        return client.post(
            "/submit",
            json={"step": 0, "card_id": card, "shard_id": 0, "overflow": True},
        )

    def shards():
        return _submit_step(
            client, {0: [MAX] * 4, 1: [MAX] * 4}, {0: 10, 1: 10}
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(overflow, card) for card in range(2)]
        futures.append(pool.submit(shards))
        responses = [f.result() for f in futures]

    assert all(r.status_code in (200, 409) for r in responses)
    assert client.get("/status").json()["current_step"] == 1
    assert client.get("/status").json()["last_result"]["skipped"] is True

    # The skipped step's overflow notices stay idempotent afterwards.
    late = client.post(
        "/submit",
        json={"step": 0, "card_id": 1, "shard_id": 1, "overflow": True},
    )
    assert late.status_code == 200
    assert late.json()["status"] == "duplicate"
