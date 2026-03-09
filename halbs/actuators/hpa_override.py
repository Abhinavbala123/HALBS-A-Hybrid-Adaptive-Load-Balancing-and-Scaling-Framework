"""halbs/actuators/hpa_override.py — Override HPA replica count via Scale API."""
import logging
from kubernetes import client, config

logger = logging.getLogger(__name__)

MIN_REPLICAS = 2          # hard safety floor
MAX_REPLICAS = 50         # hard safety ceiling


def scale_deployment(name: str, namespace: str, desired: int) -> int:
    """
    Set deployment replicas via the Scale sub-resource.
    Clamps to [MIN_REPLICAS, MAX_REPLICAS].

    Returns the actual replica count set.
    """
    desired = max(MIN_REPLICAS, min(MAX_REPLICAS, desired))

    config.load_incluster_config()
    apps_v1 = client.AppsV1Api()

    scale = apps_v1.read_namespaced_deployment_scale(name, namespace)
    old = scale.spec.replicas
    scale.spec.replicas = desired
    apps_v1.replace_namespaced_deployment_scale(name, namespace, scale)

    logger.info("Scaled %s/%s: %d → %d replicas", namespace, name, old, desired)
    return desired
