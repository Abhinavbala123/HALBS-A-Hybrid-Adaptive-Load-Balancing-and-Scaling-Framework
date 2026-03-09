"""halbs/loops/proactive.py — 5-minute proactive scaling loop."""
import time
import json
import math
import logging
import numpy as np
import torch
import redis

logger = logging.getLogger(__name__)

RPS_PER_POD = 500       # baseline: each pod handles ~500 rps
MIN_REPLICAS = 2
MAX_REPLICAS = 50
SCALE_DEADBAND = 2      # only act if delta >= 2 replicas
COOLDOWN_SEC = 120


def proactive_tick(r: redis.Redis, forecaster, kafka_consumer,
                   scaler) -> dict:
    """Single tick of the proactive loop."""
    if not r.set("halbs:lock:proactive", "1", nx=True, ex=360):
        return {"status": "skipped", "reason": "not_leader"}

    try:
        t0 = time.monotonic()
        summary: dict = {"forecasts": [], "scale_actions": []}

        services = [
            k.decode().split(":")[-1]
            for k in r.scan_iter("halbs:features:*")
        ]

        for svc in services:
            # ── Fetch last 30 records (5 min) from Kafka ──
            records = _fetch_kafka_window(kafka_consumer, svc, window=30)
            if len(records) < 10:
                continue

            # ── Forecast ──
            x = torch.tensor([records], dtype=torch.float32)  # (1, T, 8)
            with torch.no_grad():
                pred = forecaster(x)                          # (1, 3)
            p10 = float(pred[0][0])
            p50 = float(pred[0][1])
            p90 = float(pred[0][2])
            r.set(
                f"halbs:forecast:{svc}",
                json.dumps({"p10": p10, "p50": p50, "p90": p90}),
                ex=600,
            )
            summary["forecasts"].append({"svc": svc, "p50": p50, "p90": p90})

            # ── Compute desired replicas ──
            desired = math.ceil(p90 / RPS_PER_POD) + 1
            desired = max(MIN_REPLICAS, min(MAX_REPLICAS, desired))

            current = int(r.get(f"halbs:replicas:{svc}") or MIN_REPLICAS)

            # ── Scale if needed ──
            if abs(desired - current) >= SCALE_DEADBAND:
                if not r.exists(f"halbs:cooldown:{svc}"):
                    actual = scaler.scale_deployment(svc, "production", desired)
                    r.set(f"halbs:cooldown:{svc}", "1", ex=COOLDOWN_SEC)
                    r.set(f"halbs:replicas:{svc}", str(actual), ex=600)
                    r.xadd("halbs:action_log", {
                        "type": "scale",
                        "service": svc,
                        "from": str(current),
                        "to": str(actual),
                        "ts": str(time.time()),
                    })
                    summary["scale_actions"].append({
                        "svc": svc, "from": current, "to": actual,
                    })

        summary["elapsed_s"] = round(time.monotonic() - t0, 3)
        return summary

    finally:
        r.delete("halbs:lock:proactive")


def _fetch_kafka_window(consumer, service: str, window: int = 30) -> list[list[float]]:
    """Fetch the last `window` feature vectors for a service from Kafka."""
    # Implementation depends on your Kafka consumer setup.
    # Should return a list of 8-element float lists.
    return []
