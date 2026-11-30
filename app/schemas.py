"""Pydantic request models for gradient shard submissions."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SubmissionRequest(BaseModel):
    """One gradient shard (or an overflow notice) reported by one card.

    A report with ``overflow=true`` means the card hit a gradient overflow on
    this step; ``gradient`` / ``sample_count`` are then ignored.
    """

    step: int = Field(ge=0, description="Training step this report belongs to.")
    card_id: int = Field(ge=0, description="Zero-based card index.")
    shard_id: int = Field(ge=0, description="Zero-based weight shard index.")
    sample_count: int = Field(
        default=0,
        ge=0,
        description="Number of samples processed by this card on this step.",
    )
    gradient: list[float] | None = Field(
        default=None,
        description="Average gradient shard; length must equal shard_size.",
    )
    overflow: bool = Field(
        default=False,
        description="Set to true when this card's gradient overflowed on this step.",
    )
