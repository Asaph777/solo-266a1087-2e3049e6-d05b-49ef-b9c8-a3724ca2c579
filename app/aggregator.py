"""Stateful gradient aggregation core.

Concurrency model: FastAPI runs the event loop single-threaded and every
public method holds ``asyncio.Lock`` while touching shared state, so the
in-memory state needs no other synchronisation.

Memory bound: only the shards of the *current* step are retained
(``num_cards * num_shards`` entries at most). Advancing a step drops every
reference to the old buffers. Weight snapshots handed to in-flight downloads
are separate ``ndarray`` copies that live until the response finishes
serialising them.

Overflow semantics: a card may report an explicit ``overflow`` (non-finite
gradient on that card), which skips the step. Separately, even when every
submitted gradient is finite, the *weighted update itself* may overflow in
float64. Such a step is recomputed in exact arithmetic; if the true final
weights still fit in float64 they are published normally (this preserves
cancellation between large opposite-sign gradients), otherwise the whole step
is skipped and the previously published version stays current.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import TaskConfig
from .schemas import SubmissionRequest


# Largest finite float64 as an exact (numerator, denominator) integer pair. A
# final weight whose true value lies outside [-MAX, MAX] cannot be published
# and forces the whole step to be skipped.
_MAX_NUM, _MAX_DEN = float(np.finfo(np.float64).max).as_integer_ratio()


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
        # Remember the most recently skipped step so overflow notices racing in
        # after the skip stay idempotent. Both explicit card overflows and
        # update-result overflows set this. Only one step is ever retained
        # (older steps remain plain stale reports).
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
        # Overflow notices for the just-skipped step stay idempotent. This
        # covers both explicit card overflows and steps skipped because their
        # updated weights fell outside float64: every card may still be
        # reporting overflow, and those notices can race in after the first
        # one already advanced the step.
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
        # that card's sample count. Counts are Python ints: the API accepts
        # arbitrary positive integers, so they may not fit any fixed width.
        counts = [
            self._buffer[(card, 0)][1] for card in range(cfg.num_cards)
        ]
        total_samples = sum(counts)

        new_weights, overflow = self._aggregate(counts, total_samples)

        finished_step = self._current_step
        self._buffer.clear()
        self._overflow_cards.clear()
        self._current_step += 1

        if overflow is not None:
            # The exact update left the finite float64 range (for example many
            # huge, same-sign gradients). Publish nothing; both download routes
            # keep serving the last valid version and the step is skipped.
            self._last_overflow_step = finished_step
            self._last_result = StepResult(
                step=finished_step,
                skipped=True,
                num_cards=cfg.num_cards,
            )
            return {
                "status": "skipped",
                "step": self._current_step,
                "reported_step": finished_step,
                "duplicate": False,
                "received_shards": 0,
                "expected_shards": cfg.expected_shards,
                "weights_version": self._weights_version,
            }

        old_version = self._weights_version
        # Publish immutably.
        self._published_weights = new_weights
        self._weights_version += 1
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

    def _aggregate(
        self, counts: list[int], total_samples: int
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """One sample-weighted SGD update.

        Returns ``(new_weights, None)`` when the update fits in float64, or
        ``(None, mask)`` when at least one final weight is non-finite / outside
        the float64 range. ``mask`` marks the offending weight positions (for
        tests and diagnostics).

        Fast path (normal training steps): each shard's weighted average and
        SGD update run as NumPy batch operations over that shard. If an
        intermediate overflows or becomes non-finite -- or a count is too large
        to be an exact float64 integer -- the affected positions are recomputed
        in exact rational arithmetic, so cancellation (e.g. ``+MAX`` and
        ``-MAX`` gradients) still yields the correct finite result instead of
        ``inf``/``NaN``.

        Memory stays bounded by one shard: only ``num_cards x shard_size``
        gradient values are materialised at a time, never the whole model.
        """
        cfg = self._config
        total = int(total_samples)
        if total <= 0:  # pragma: no cover - counts are validated as positive
            return None, np.ones(cfg.weight_size, dtype=bool)

        # Both each count and their total must be exactly representable in
        # float64 (every integer up to 2**53 is). Typical sample counts are
        # many orders of magnitude smaller; anything larger takes exact math.
        counts_exact = total <= 2**53 and all(
            count <= 2**53 for count in counts
        )
        count_array = (
            np.array(counts, dtype=np.float64) if counts_exact else None
        )

        new_weights = np.empty(cfg.weight_size, dtype=np.float64)
        overflow_mask = np.zeros(cfg.weight_size, dtype=bool)

        for shard in range(cfg.num_shards):
            start = shard * cfg.shard_size
            stop = start + cfg.shard_size
            # gradient[card, weight] for just this shard.
            block = np.empty((cfg.num_cards, cfg.shard_size), dtype=np.float64)
            for card in range(cfg.num_cards):
                block[card] = self._buffer[(card, shard)][0]

            published = self._published_weights[start:stop]
            if count_array is not None:
                with np.errstate(all="ignore"):
                    weighted = count_array @ block
                    candidate = (
                        published - cfg.learning_rate * (weighted / total)
                    )
                # An intermediate overflow turns the affected lane non-finite,
                # so a finite value here is trustworthy.
                bad = ~np.isfinite(candidate)
                new_weights[start:stop] = candidate
            else:
                bad = np.ones(cfg.shard_size, dtype=bool)

            for offset in np.flatnonzero(bad):
                value = self._exact_weight(
                    block[:, offset], counts, total, start + offset
                )
                if value is None:
                    # One out-of-range weight skips the whole step, so there is
                    # no point evaluating the remaining lanes.
                    overflow_mask[start + offset] = True
                    return None, overflow_mask
                new_weights[start + offset] = value

        return new_weights, None

    def _exact_weight(
        self,
        column: np.ndarray,
        counts: list[int],
        total_samples: int,
        weight_index: int,
    ) -> float | None:
        """Exact value of one final weight, or ``None`` if it is out of range.

        Every float64 is a dyadic rational, so with a common denominator ``D``
        (the largest power of two among the column's gradients) the weighted
        numerator ``N = Σ count_i * m_i * (D / d_i)`` is a plain Python integer.
        The update is then::

            published - lr * N / (D * total)

        evaluated once as an exact rational and rounded to float64 at the end.
        No intermediate can overflow, and cancellation between large
        opposite-sign gradients is preserved exactly. Python's big integers
        make this much faster than per-element ``Fraction`` arithmetic.
        """
        learning_rate_num, learning_rate_den = float(
            self._config.learning_rate
        ).as_integer_ratio()
        published_num, published_den = float(
            self._published_weights[weight_index]
        ).as_integer_ratio()

        ratios = [float(value).as_integer_ratio() for value in column]
        common_den = max(den for _num, den in ratios)

        numerator = 0
        for (num, den), count in zip(ratios, counts):
            numerator += int(count) * num * (common_den // den)

        total = int(total_samples)
        # final = published - lr * numerator / (common_den * total), over a
        # single common denominator. All terms below are exact integers.
        denominator = (
            published_den * learning_rate_den * common_den * total
        )
        final_num = (
            published_num * learning_rate_den * common_den * total
            - learning_rate_num * numerator * published_den
        )

        max_num, max_den = _MAX_NUM, _MAX_DEN
        if abs(final_num) * max_den <= max_num * denominator:
            return final_num / denominator
        return None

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
