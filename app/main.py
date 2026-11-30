"""FastAPI application: aggregation API for one distributed training task."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from .aggregator import GradientAggregator, SubmissionError
from .config import ConfigError, TaskConfig, load_config
from .schemas import SubmissionRequest


def create_app(config: TaskConfig | None = None) -> FastAPI:
    task_config = config or load_config()
    aggregator = GradientAggregator(task_config)
    app = FastAPI(
        title="Distributed Gradient Aggregation API",
        version="1.0.0",
        description=(
            "Aggregates per-card gradient shards for one training task. "
            "Any card overflow skips the step on every card; weights only "
            "change after a sample-weighted SGD update."
        ),
    )
    app.state.config = task_config
    app.state.aggregator = aggregator

    @app.exception_handler(SubmissionError)
    async def submission_error_handler(
        _request: Request, exc: SubmissionError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.code, "detail": str(exc)},
        )

    @app.exception_handler(ConfigError)
    async def config_error_handler(
        _request: Request, exc: ConfigError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": "invalid_config", "detail": str(exc)},
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        state = await aggregator.snapshot_state()
        return {"status": "ok", **state}

    @app.post("/submit")
    async def submit(req: SubmissionRequest) -> dict[str, Any]:
        """Submit a gradient shard or an overflow notice for one step."""
        return await aggregator.submit(req)

    @app.get("/status")
    async def status() -> dict[str, Any]:
        """Current step progress and the previous step's result."""
        return await aggregator.snapshot_state()

    @app.get("/weights")
    async def weights() -> JSONResponse:
        """Newest fully-published weights as a JSON array.

        The snapshot is captured when the request starts; a later SGD update
        publishes a new version immediately and never blocks this response.
        """
        weights_array, version, current_step = await aggregator.published_weights()
        return JSONResponse(
            {
                "weights_version": version,
                "step": current_step,
                "weights": weights_array.tolist(),
            }
        )

    @app.get("/weights.npy")
    async def weights_npy() -> Response:
        """Same snapshot semantics as /weights, serialized as .npy bytes."""
        weights_array, version, _step = await aggregator.published_weights()
        buffer = io.BytesIO()
        np.save(buffer, weights_array, allow_pickle=False)
        return Response(
            content=buffer.getvalue(),
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="weights_v{version}.npy"'
                ),
                "X-Weights-Version": str(version),
            },
        )

    return app


app = create_app()
