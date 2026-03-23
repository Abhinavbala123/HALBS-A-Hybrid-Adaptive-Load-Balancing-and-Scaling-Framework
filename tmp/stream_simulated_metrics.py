import math
import os
import random
import time

from prometheus_client import CollectorRegistry, Counter, Gauge, push_to_gateway

SERVICES = ["svc-a", "svc-b", "svc-c", "svc-d"]


def build_metrics_registry(action_totals: dict[str, int], tick: int) -> CollectorRegistry:
    registry = CollectorRegistry()

    loop_duration = Gauge("halbs_loop_duration_seconds", "HALBS loop duration", ["loop"], registry=registry)
    action_taken = Counter("halbs_action_taken_total", "HALBS actions taken", ["type"], registry=registry)
    anomaly_score = Gauge("halbs_anomaly_score", "Anomaly score by service", ["service"], registry=registry)
    forecast_rps = Gauge("halbs_forecast_rps", "Forecasted RPS quantiles", ["service", "quantile"], registry=registry)
    actual_rps = Gauge("halbs_actual_rps", "Actual RPS by service", ["service"], registry=registry)
    weight_percent = Gauge("halbs_weight_percent", "Traffic weights by service", ["service", "subset"], registry=registry)
    desired_replicas = Gauge("halbs_desired_replicas", "Desired replicas by service", ["service"], registry=registry)
    actual_replicas = Gauge("halbs_actual_replicas", "Actual replicas by service", ["service"], registry=registry)
    p99_latency_ms = Gauge("halbs_p99_latency_ms", "P99 latency in milliseconds", ["service"], registry=registry)
    error_rate = Gauge("halbs_error_rate", "5xx error ratio by service", ["service"], registry=registry)
    cpu_request_cores = Gauge("halbs_cpu_request_cores", "Estimated CPU requests in cores", ["service"], registry=registry)

    reactive_s = max(0.01, random.normalvariate(0.030, 0.006))
    proactive_s = max(0.01, random.normalvariate(0.018, 0.004))
    loop_duration.labels(loop="reactive").set(reactive_s)
    loop_duration.labels(loop="proactive").set(proactive_s)

    base_load = {
        "svc-a": 1300,
        "svc-b": 780,
        "svc-c": 1180,
        "svc-d": 560,
    }

    phase = tick % 24
    spike_factor = 1.0
    if 8 <= phase <= 16:
        spike_factor = 1.55

    scores = {}
    for svc in SERVICES:
        noise = random.uniform(-0.03, 0.03)
        score = 0.22 + noise
        if svc in ("svc-a", "svc-c") and spike_factor > 1.0:
            score = min(0.98, 0.78 + random.uniform(-0.06, 0.08))
        scores[svc] = max(0.01, min(0.99, score))
        anomaly_score.labels(service=svc).set(scores[svc])

    if any(scores[s] > 0.70 for s in SERVICES):
        action_totals["weight_patch"] += 1
        action_totals["scale"] += 1

    action_taken.labels(type="weight_patch").inc(action_totals["weight_patch"])
    action_taken.labels(type="scale").inc(action_totals["scale"])

    raw_weights = {
        "svc-a": 2.3 if scores["svc-a"] > 0.7 else 1.0,
        "svc-b": 0.9,
        "svc-c": 1.9 if scores["svc-c"] > 0.7 else 1.0,
        "svc-d": 0.4,
    }

    total = sum(math.exp(v) for v in raw_weights.values())
    normalized = {svc: (math.exp(v) / total) * 100.0 for svc, v in raw_weights.items()}

    for svc in SERVICES:
        w = max(5.0, normalized[svc])
        weight_percent.labels(service=svc, subset=svc).set(w)

        observed_rps = base_load[svc] * spike_factor * random.uniform(0.94, 1.06)
        actual_rps.labels(service=svc).set(observed_rps)
        p50 = observed_rps * 1.2
        p90 = observed_rps * 2.1
        forecast_rps.labels(service=svc, quantile="p50").set(p50)
        forecast_rps.labels(service=svc, quantile="p90").set(p90)
        desired = min(50, max(2, math.ceil(p90 / 500) + 1))
        desired_replicas.labels(service=svc).set(desired)
        actual = max(2, desired - random.choice([0, 0, 1]))
        actual_replicas.labels(service=svc).set(actual)

        load_pressure = observed_rps / 1800.0
        latency = max(30.0, 85 + (load_pressure * 140) + random.uniform(-12, 16))
        p99_latency_ms.labels(service=svc).set(latency)

        err = max(0.001, min(0.18, 0.004 + (load_pressure * 0.03) + random.uniform(-0.002, 0.004)))
        error_rate.labels(service=svc).set(err)

        cpu_request_cores.labels(service=svc).set(actual * 0.25)

    return registry


def main():
    gateway = os.environ.get("PUSHGATEWAY_URL", "http://localhost:9091")
    job = os.environ.get("PUSH_JOB", "halbs-sim")
    interval = int(os.environ.get("PUSH_INTERVAL_SEC", "5"))
    cycles = int(os.environ.get("SIM_CYCLES", "120"))

    action_totals = {"weight_patch": 0, "scale": 0}

    print(f"Pushing simulated HALBS metrics to {gateway} (job={job}, interval={interval}s, cycles={cycles})")
    for tick in range(cycles):
        registry = build_metrics_registry(action_totals, tick)
        push_to_gateway(gateway, job=job, registry=registry)
        if tick % 10 == 0:
            print(f"tick={tick} pushed")
        time.sleep(interval)

    print("Done pushing simulated metrics")


if __name__ == "__main__":
    main()
