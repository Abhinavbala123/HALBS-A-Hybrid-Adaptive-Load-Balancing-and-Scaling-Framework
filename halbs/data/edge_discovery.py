"""halbs/data/edge_discovery.py — Discover service edges from Prometheus."""
from prometheus_api_client import PrometheusConnect


def discover_edges(prom: PrometheusConnect) -> list[tuple[str, str]]:
    """Query Istio metrics to find all (source, destination) service pairs."""
    results = prom.custom_query(
        "sum by (source_workload, destination_workload) "
        "(rate(istio_requests_total[5m]))"
    )
    edges: list[tuple[str, str]] = []
    for r in results:
        src = r["metric"].get("source_workload")
        dst = r["metric"].get("destination_workload")
        if src and dst and src != "unknown" and dst != "unknown":
            edges.append((src, dst))
    return edges
