"""Example training-side client for the aggregation API.

Simulates ``num_cards`` workers that push shard gradients for a few steps,
including one mixed-precision overflow. The server itself is single-task; this
script only demonstrates the calling protocol.

Usage:
    python examples/training_client.py [base_url]
"""

from __future__ import annotations

import sys

import numpy as np
import requests


def main(base_url: str = "http://localhost:8000") -> None:
    status = requests.get(f"{base_url}/status", timeout=10).json()
    num_cards = status["num_cards"]
    num_shards = status["num_shards"]
    shard_size = (
        len(requests.get(f"{base_url}/weights", timeout=10).json()["weights"])
        // num_shards
    )
    print(
        f"task: {num_cards} cards x {num_shards} shards "
        f"(shard_size={shard_size}), current step {status['current_step']}"
    )

    rng = np.random.default_rng(42)

    for step in range(status["current_step"], status["current_step"] + 3):
        # Card 1 overflows on the second simulated step.
        if step == status["current_step"] + 1:
            resp = requests.post(
                f"{base_url}/submit",
                json={
                    "step": step,
                    "card_id": 1,
                    "shard_id": 0,
                    "overflow": True,
                },
                timeout=10,
            )
            resp.raise_for_status()
            print(f"step {step}: card 1 overflow -> {resp.json()['status']}")
            continue

        # Out-of-order submission across cards and shards.
        order = [
            (card, shard)
            for shard in range(num_shards)
            for card in range(num_cards)
        ]
        rng.shuffle(order)
        for card, shard in order:
            payload = {
                "step": step,
                "card_id": card,
                "shard_id": shard,
                "sample_count": int(rng.integers(32, 256)),
                "gradient": rng.normal(size=shard_size).tolist(),
            }
            resp = requests.post(f"{base_url}/submit", json=payload, timeout=10)
            resp.raise_for_status()
            body = resp.json()
            if body["status"] in ("updated", "skipped"):
                print(f"step {step}: {body['status']} -> next step {body['step']}")

    final = requests.get(f"{base_url}/status", timeout=10).json()
    weights = requests.get(f"{base_url}/weights", timeout=10).json()
    print("final status:", final)
    print("published weights version:", weights["weights_version"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000")
