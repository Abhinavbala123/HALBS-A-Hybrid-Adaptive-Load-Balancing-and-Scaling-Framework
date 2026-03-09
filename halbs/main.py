"""halbs/main.py — HALBS controller entrypoint."""
import time
import threading
import logging
import os

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
)
logger = logging.getLogger("halbs")

REACTIVE_INTERVAL = int(os.environ.get("REACTIVE_INTERVAL_SEC", "30"))
PROACTIVE_INTERVAL = int(os.environ.get("PROACTIVE_INTERVAL_SEC", "300"))


def loop(name: str, interval: int, tick_fn, *args):
    """Run a tick function in a blocking loop with the given interval."""
    while True:
        try:
            result = tick_fn(*args)
            logger.info("[%s] %s", name, result)
        except Exception:
            logger.exception("[%s] tick failed", name)
        time.sleep(interval)


def main():
    import redis as _redis
    import torch
    from prometheus_api_client import PrometheusConnect

    from halbs.data import graph_builder, edge_discovery
    from halbs.models.stgnn_train import STGNN
    from halbs.models.cnn_lstm_train import CNNLSTMForecaster
    from halbs.actuators import istio_patch, hpa_override
    from halbs.loops.reactive import reactive_tick
    from halbs.loops.proactive import proactive_tick

    # ── Clients ──
    r = _redis.Redis.from_url(os.environ["REDIS_URL"])
    prom = PrometheusConnect(url=os.environ["PROMETHEUS_URL"], disable_ssl=True)

    # ── Models ──
    device = "cuda" if torch.cuda.is_available() else "cpu"

    stgnn = STGNN().to(device)
    stgnn.load_state_dict(torch.load("checkpoints/stgnn_anomaly.pt", map_location=device))
    stgnn.eval()

    forecaster = CNNLSTMForecaster().to(device)
    forecaster.load_state_dict(torch.load("checkpoints/cnn_lstm_forecaster.pt", map_location=device))
    forecaster.eval()

    from stable_baselines3 import PPO
    ppo_agent = PPO.load("checkpoints/ppo_halbs")

    # ── Launch loops ──
    t_reactive = threading.Thread(
        target=loop,
        args=("reactive", REACTIVE_INTERVAL, reactive_tick,
              r, stgnn, ppo_agent, graph_builder, edge_discovery,
              prom, istio_patch),
        daemon=True,
    )
    t_proactive = threading.Thread(
        target=loop,
        args=("proactive", PROACTIVE_INTERVAL, proactive_tick,
              r, forecaster, None, hpa_override),  # Kafka consumer set up separately
        daemon=True,
    )

    t_reactive.start()
    t_proactive.start()
    logger.info("HALBS controller started — reactive=%ds, proactive=%ds",
                REACTIVE_INTERVAL, PROACTIVE_INTERVAL)
    t_reactive.join()


if __name__ == "__main__":
    main()
