"""Stateful gradient aggregation core.

Concurrency model: FastAPI runs the event loop single-threaded and every
public method holds ``asyncio.Lock`` while touching shared state, so the
in-memory state needs no other synchronisation.

Memory bound: only the shards of the *current* step are retained
(``num_cards * num_shards`` entries at most). Advancing a step drops every
reference to the old buffers. Weight snapshots handed to in-flight downloads
are separate ``ndarray`` copies that live until the response finishes
serialising them.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import TaskConfig
from .schemas import SubmissionRequest


class SubmissionError(Exception):
    """A report was structurally valid but unacceptable for the current step."""

    def __init__(self, code: str, message: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class StepResult:
    """Outcome of the most recently finished step."""

    step: int
    skipped: bool
    num_cards: int
    # Fields below are None for skipped (overflow) steps.
    total_samples: int | None = None
    old_version: int | None = None
    new_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "skipped": self.skipped,
            "num_cards": self.num_cards,
            "total_samples": self.total_samples,
            "old_version": self.old_version,
            "new_version": self.new_version,
        }


# Entry stored per accepted shard: (gradient shard, card's sample count).
_ShardEntry = tuple[np.ndarray, int]


class GradientAggregator:
    def __init__(self, config: TaskConfig) -> None:
        self._config = config
        self._lock = asyncio.Lock()

        self._current_step = 0
        # (card_id, shard_id) -> entry; sized at most num_cards * num_shards.
        self._buffer: dict[tuple[int, int], _ShardEntry] = {}
        self._overflow_cards: set[int] = set()

        # Weight version 0 == initial weights. Each SGD update publishes a new
        # immutable version; skipped steps do not publish anything.
        self._weights_version = 0
        self._published_weights = config.initial_weights.copy()

        self._last_result: StepResult | None = None
        # Remember the most recently overflow-skipped step so overflow
        # notices racing in after the skip stay idempotent. Only one step is
        # ever retained (older steps remain plain stale reports).
        self._last_overflow_step: int | None = None

    # ------------------------------------------------------------------ views
    async def snapshot_state(self) -> dict[str, Any]:
        """Current step progress plus the last finished step."""
        async with self._lock:
            return {
                "current_step": self._current_step,
                "received_shards": len(self._buffer),
                "expected_shards": self._config.expected_shards,
                "overflow_cards": sorted(self._overflow_cards),
                "weights_version": self._weights_version,
                "num_cards": self._config.num_cards,
                "num_shards": self._config.num_shards,
                "last_result": (
                    self._last_result.to_dict() if self._last_result else None
                ),
            }

    async def published_weights(self) -> tuple[np.ndarray, int, int]:
        """Return a private copy of the newest fully-published weights.

        The copy is taken under the lock; serialisation happens after the lock
        is released, so the next update can publish immediately without
        waiting for an in-flight download to finish. Also returns the weight
        version and the current step captured in the same critical section.
        """
        async with self._lock:
            return (
                self._published_weights.copy(),
                self._weights_version,
                self._current_step,
            )

    # ------------------------------------------------------------- submissions
    async def submit(self, req: SubmissionRequest) -> dict[str, Any]:
        async with self._lock:
            self._validate_identifiers(req)

            if req.step < self._current_step:
                return self._handle_stale(req)

            if req.step > self._current_step:
                raise SubmissionError(
                    "future_step",
                    f"report for step {req.step} while current step is "
                    f"{self._current_step}",
                )

            key = (req.card_id, req.shard_id)
            if req.overflow:
                return self._handle_overflow(req)

            if req.gradient is None:
                raise SubmissionError(
                    "missing_gradient",
                    "gradient is required when overflow is false",
                    status_code=422,
                )
            if len(req.gradient) != self._config.shard_size:
                raise SubmissionError(
                    "bad_gradient_length",
                    f"gradient shard must have length {self._config.shard_size}, "
                    f"got {len(req.gradient)}",
                    status_code=422,
                )
            if req.sample_count <= 0:
                raise SubmissionError(
                    "bad_sample_count",
                    "sample_count must be a positive integer",
                    status_code=422,
                )

            if key in self._buffer:
                # First-wins: a retransmission is acknowledged but never
                # overwrites the already-counted shard.
                return self._accepted_response(duplicate=True)

            gradient = np.asarray(req.gradient, dtype=np.float64)
            if not np.all(np.isfinite(gradient)):
                raise SubmissionError(
                    "non_finite_gradient",
                    "gradient contains NaN or infinite values",
                    status_code=422,
                )

            self._buffer[key] = (gradient, req.sample_count)
            return self._maybe_advance()

    def _validate_identifiers(self, req: SubmissionRequest) -> None:
        if not 0 <= req.card_id < self._config.num_cards:
            raise SubmissionError(
                "bad_card_id",
                f"card_id must be in [0, {self._config.num_cards - 1}]",
                status_code=422,
            )
        if not 0 <= req.shard_id < self._config.num_shards:
            raise SubmissionError(
                "bad_shard_id",
                f"shard_id must be in [0, {self._config.num_shards - 1}]",
                status_code=422,
            )

    def _handle_stale(self, req: SubmissionRequest) -> dict[str, Any]:
        # Overflow notices for the just-skipped step stay idempotent: every
        # card is expected to report the overflow, and racing notices may
        # arrive after the first one already advanced the step.
        if req.overflow and req.step == self._last_overflow_step:
            return {
                "status": "duplicate",
                "step": self._current_step,
                "reported_step": req.step,
                "duplicate": True,
                "received_shards": len(self._buffer),
                "expected_shards": self._config.expected_shards,
                "weights_version": self._weights_version,
            }
        # Any other late report belonging to an old step is invalid.
        raise SubmissionError(
            "stale_step",
            f"step {req.step} is already finished; current step is "
            f"{self._current_step}",
        )

    def _handle_overflow(self, req: SubmissionRequest) -> dict[str]:
        if req.card_id in self._overflow_cards:
            return self._accepted_response(duplicate=True)

        skipped_step = self._current_step
        self._overflow_cards.add(req.card_id)
        self._last_overflow_step = skipped_step

        # Any card overflowing skips the whole step on every card: weights are
        # untouched, every buffered shard is dropped, and the world moves on.
        self._buffer.clear()
        self._overflow_cards.clear()
        self._current_step += 1
        self._last_result = StepResult(
            step=skipped_step,
            skipped=True,
            num_cards=self._config.num_cards,
        )
        return {
            "status": "skipped",
            "step": self._current_step,
            "reported_step": skipped_step,
            "duplicate": False,
            "received_shards": 0,
            "expected_shards": self._config.expected_shards,
            "weights_version": self._weights_version,
        }

    def _maybe_advance(self) -> dict[str, Any]:
        if len(self._buffer) < self._config.expected_shards:
            return self._accepted_response(duplicate=False)

        # All cards reported every shard -> one sample-weighted SGD update.
        cfg = self._config
        # One representative shard per card; every shard from a card carries
        # that card's sample count.
        total_samples = sum(
            self._buffer[(card, 0)][1] for card in range(cfg.num_cards)
        )

        aggregated = np.empty_like(self._published_weights)
        for shard in range(cfg.num_shards):
            start = shard * cfg.shard_size
            stop = start + cfg.shard_size
            weighted = np.zeros(cfg.shard_size, dtype=np.float64)
            for card in range(cfg.num_cards):
                grad, count = self._buffer[(card, shard)]
                weighted += grad * count
            aggregated[start:stop] = weighted / total_samples

        old_version = self._weights_version
        # Build the new version immutably, then publish atomically.
        new_weights = self._published_weights - cfg.learning_rate * aggregated
        self._published_weights = np.ascontiguousarray(new_weights, dtype=np.float64)
        self._weights_version += 1

        finished_step = self._current_step
        self._buffer.clear()
        self._overflow_cards.clear()
        self._current_step += 1
        self._last_result = StepResult(
            step=finished_step,
            skipped=False,
            num_cards=cfg.num_cards,
            total_samples=total_samples,
            old_version=old_version,
            new_version=self._weights_version,
        )
        return {
            "status": "updated",
            "step": self._current_step,
            "reported_step": finished_step,
            "duplicate": False,
            "received_shards": 0,
            "expected_shards": cfg.expected_shards,
            "weights_version": self._weights_version,
        }

    def _accepted_response(self, duplicate: bool) -> dict[str, Any]:
        return {
            "status": "duplicate" if duplicate else "accepted",
            "step": self._current_step,
            "reported_step": self._current_step,
            "duplicate": duplicate,
            "received_shards": len(self._buffer),
            "expected_shards": self._config.expected_shards,
            "weights_version": self._weights_version,
        }
