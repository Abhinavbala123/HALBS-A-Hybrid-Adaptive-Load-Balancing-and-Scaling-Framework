"""halbs/loops/reactive.py — 30-second reactive control loop."""
import time
import json
import logging
import numpy as np
import torch
import redis

logger = logging.getLogger(__name__)

ANOMALY_THRESHOLD = 0.70
MIN_WEIGHT = 5            # percent — prevent blackholing


def reactive_tick(r: redis.Redis, stgnn, ppo_agent, graph_builder,
                  edge_discoverer, prom, istio_patcher) -> dict:
    """Single tick of the reactive loop. Returns action summary."""

    # ── 1. Leader election ──
    if not r.set("halbs:lock:reactive", "1", nx=True, ex=45):
        return {"status": "skipped", "reason": "not_leader"}

    try:
        t0 = time.monotonic()

        # ── 2. Fetch features ──
        services = [
            k.decode().split(":")[-1]
            for k in r.scan_iter("halbs:features:*")
        ]
        features: dict[str, dict] = {}
        for svc in services:
            raw = r.get(f"halbs:features:{svc}")
            if raw:
                features[svc] = json.loads(raw)

        if not features:
            return {"status": "no_data"}

        # ── 3. Build graph ──
        edges = edge_discoverer.discover_edges(prom)
        graph = graph_builder.build_graph(
            {s: list(f.values()) for s, f in features.items()},
            edges,
        )

        # ── 4. Anomaly detection ──
        with torch.no_grad():
            scores = stgnn(graph.x_seq, graph.edge_index).squeeze(-1)
        for i, svc in enumerate(graph.node_names):
            score = float(scores[i])
            r.set(f"halbs:anomaly:{svc}", str(score), ex=120)

        # ── 5. Act if anomalous ──
        hot = [
            (svc, float(scores[i]))
            for i, svc in enumerate(graph.node_names)
            if float(scores[i]) > ANOMALY_THRESHOLD
        ]

        action_summary: dict = {"anomalies": len(hot), "actions": []}

        if hot:
            obs = _build_ppo_obs(features, scores, graph.node_names, r)
            raw_action, _ = ppo_agent.predict(obs, deterministic=True)

            weights = _decode_weights(raw_action, graph.node_names)
            weights = _enforce_safety(weights)

            for vs_name, ws in weights.items():
                istio_patcher.patch_virtual_service(vs_name, "production", ws)
                r.set(f"halbs:weights:{vs_name}", json.dumps(ws), ex=120)
                action_summary["actions"].append({"vs": vs_name, "weights": ws})

            r.xadd("halbs:action_log", {
                "type": "weight_patch",
                "data": json.dumps(action_summary),
                "ts": str(time.time()),
            })

        elapsed = time.monotonic() - t0
        action_summary["elapsed_s"] = round(elapsed, 3)
        return action_summary

    finally:
        r.delete("halbs:lock:reactive")


def _decode_weights(raw_action: np.ndarray, services: list[str]) -> dict:
    """Convert PPO output to {vs_name: {subset: weight_int}}."""
    n = len(services)
    raw = raw_action[:n]
    exp = np.exp(raw - np.max(raw))     # softmax
    probs = exp / exp.sum()
    int_weights = np.round(probs * 100).astype(int)
    diff = 100 - int_weights.sum()
    int_weights[np.argmax(int_weights)] += diff
    return {"frontend": {svc: int(w) for svc, w in zip(services, int_weights)}}


def _enforce_safety(weights: dict) -> dict:
    """Ensure no service gets < MIN_WEIGHT % traffic."""
    for vs, ws in weights.items():
        for svc in ws:
            if ws[svc] < MIN_WEIGHT:
                ws[svc] = MIN_WEIGHT
        total = sum(ws.values())
        if total != 100:
            biggest = max(ws, key=ws.get)
            ws[biggest] += 100 - total
    return weights


def _build_ppo_obs(features, scores, services, r) -> np.ndarray:
    """Assemble the flat observation vector for the PPO agent."""
    obs: list[float] = []
    for i, svc in enumerate(services):
        feat = list(features.get(svc, {}).values())[:8]
        feat += [0.0] * (8 - len(feat))
        anom = float(scores[i]) if i < len(scores) else 0.0
        fc = json.loads(
            r.get(f"halbs:forecast:{svc}") or '{"p10":0,"p50":0,"p90":0}'
        )
        rep = float(r.get(f"halbs:replicas:{svc}") or 1)
        obs.extend(feat + [anom, fc["p10"], fc["p50"], fc["p90"], rep / 50.0])
    # Pad to N_MAX=50 services
    obs += [0.0] * (50 * 13 - len(obs))
    return np.array(obs[:50 * 13], dtype=np.float32)
