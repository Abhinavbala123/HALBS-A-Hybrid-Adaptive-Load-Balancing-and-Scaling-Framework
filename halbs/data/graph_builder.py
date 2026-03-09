"""halbs/data/graph_builder.py — Build PyG Data objects from telemetry."""
import torch
from torch_geometric.data import Data


def build_graph(
    service_features: dict[str, list[float]],
    edges: list[tuple[str, str]],
) -> Data:
    """
    Build a PyTorch Geometric graph from per-service feature vectors and edges.

    Parameters
    ----------
    service_features : {service_name: [8 floats]}
    edges            : [(source_svc, dest_svc), ...]

    Returns
    -------
    torch_geometric.data.Data with x, edge_index, node_names
    """
    names = sorted(service_features.keys())
    idx = {n: i for i, n in enumerate(names)}

    x = torch.tensor(
        [service_features[n] for n in names], dtype=torch.float,
    )  # [N, 8]

    src = [idx[e[0]] for e in edges if e[0] in idx and e[1] in idx]
    dst = [idx[e[1]] for e in edges if e[0] in idx and e[1] in idx]
    edge_index = torch.tensor([src, dst], dtype=torch.long)  # [2, E]

    return Data(x=x, edge_index=edge_index, node_names=names)
