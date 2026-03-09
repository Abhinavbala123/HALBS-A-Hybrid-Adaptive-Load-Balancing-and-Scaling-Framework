"""halbs/data/prom_bridge.py — Prometheus → Kafka bridge."""
import time
import json
import os
import logging

from prometheus_api_client import PrometheusConnect
from kafka import KafkaProducer

logger = logging.getLogger(__name__)

PROM_URL = os.environ["PROMETHEUS_URL"]       # e.g. http://prometheus:9090
KAFKA_BS = os.environ["KAFKA_BOOTSTRAP"]      # e.g. kafka:9092
INTERVAL = int(os.environ.get("SCRAPE_INTERVAL", "10"))

QUERIES = {
    "rps":          'rate(istio_requests_total{reporter="destination"}[30s])',
    "err_rate":     'rate(istio_requests_total{response_code=~"5.."}[30s]) '
                    '/ rate(istio_requests_total[30s])',
    "p50_lat":      'histogram_quantile(0.50, '
                    'rate(istio_request_duration_milliseconds_bucket[30s]))',
    "p99_lat":      'histogram_quantile(0.99, '
                    'rate(istio_request_duration_milliseconds_bucket[30s]))',
    "cpu_util":     'rate(container_cpu_usage_seconds_total[30s]) '
                    '/ kube_pod_resource_limits{resource="cpu"}',
    "mem_util":     'container_memory_working_set_bytes '
                    '/ kube_pod_resource_limits{resource="memory"}',
    "active_conns": 'envoy_server_total_connections '
                    '- envoy_server_parent_connections',
    "queue_depth":  'envoy_http_downstream_rq_active',
}


def create_producer() -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=KAFKA_BS,
        value_serializer=lambda v: json.dumps(v).encode(),
    )


def create_prom_client() -> PrometheusConnect:
    return PrometheusConnect(url=PROM_URL, disable_ssl=True)


def scrape_once(prom: PrometheusConnect) -> list[dict]:
    ts = time.time()
    records: dict[str, dict] = {}
    for feat, query in QUERIES.items():
        results = prom.custom_query(query)
        for r in results:
            svc = r["metric"].get(
                "destination_service_name",
                r["metric"].get("pod", "unknown"),
            )
            records.setdefault(svc, {"service": svc, "ts": ts})
            records[svc][feat] = float(r["value"][1])
    return list(records.values())


def main():
    prom = create_prom_client()
    producer = create_producer()
    logger.info("Prometheus bridge started — scraping every %ds", INTERVAL)

    while True:
        try:
            for rec in scrape_once(prom):
                producer.send("halbs.telemetry.raw", value=rec)
            producer.flush()
        except Exception:
            logger.exception("Scrape cycle failed")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    main()
