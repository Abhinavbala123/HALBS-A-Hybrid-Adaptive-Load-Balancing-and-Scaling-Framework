"""halbs/actuators/istio_patch.py — Patch Istio VirtualService weights."""
import logging
from kubernetes import client, config

logger = logging.getLogger(__name__)


def patch_virtual_service(
    vs_name: str,
    namespace: str,
    weights: dict[str, int],
) -> None:
    """
    Patch an Istio VirtualService to redistribute traffic.

    Parameters
    ----------
    vs_name   : VirtualService name
    namespace : K8s namespace
    weights   : {subset_name: weight_int}, weights must sum to 100
    """
    assert sum(weights.values()) == 100, "Weights must sum to 100"
    assert all(0 <= w <= 100 for w in weights.values()), "Invalid weight"

    config.load_incluster_config()
    api = client.CustomObjectsApi()

    vs = api.get_namespaced_custom_object(
        group="networking.istio.io",
        version="v1beta1",
        namespace=namespace,
        plural="virtualservices",
        name=vs_name,
    )

    # Update the first HTTP route's destination weights
    route = vs["spec"]["http"][0]["route"]
    for dest in route:
        subset = dest["destination"].get(
            "subset", dest["destination"]["host"],
        )
        if subset in weights:
            dest["weight"] = weights[subset]

    api.patch_namespaced_custom_object(
        group="networking.istio.io",
        version="v1beta1",
        namespace=namespace,
        plural="virtualservices",
        name=vs_name,
        body=vs,
    )
    logger.info("Patched VirtualService %s/%s → %s", namespace, vs_name, weights)
