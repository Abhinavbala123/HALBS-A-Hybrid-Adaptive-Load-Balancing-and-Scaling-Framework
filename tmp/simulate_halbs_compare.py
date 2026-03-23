import json
import numpy as np
import torch
import fakeredis

from halbs.loops.reactive import reactive_tick
import halbs.loops.proactive as proactive_mod


SERVICES = ["svc-a", "svc-b", "svc-c", "svc-d"]


class MockEdgeDiscoverer:
    @staticmethod
    def discover_edges(_prom):
        return [
            ("svc-a", "svc-b"),
            ("svc-b", "svc-c"),
            ("svc-c", "svc-d"),
            ("svc-d", "svc-a"),
            ("svc-a", "svc-c"),
            ("svc-b", "svc-d"),
        ]


class MockGraph:
    def __init__(self):
        self.node_names = SERVICES
        self.edge_index = torch.tensor(
            [[0, 1, 2, 3, 0, 1], [1, 2, 3, 0, 2, 3]], dtype=torch.long
        )
        self.x_seq = torch.randn(6, len(SERVICES), 8)


class MockGraphBuilder:
    @staticmethod
    def build_graph(_features, _edges):
        return MockGraph()


class MockIstioPatcher:
    def __init__(self):
        self.calls = []

    def patch_virtual_service(self, vs_name, namespace, weights):
        self.calls.append({"vs": vs_name, "ns": namespace, "weights": weights})


class MockScaler:
    def __init__(self):
        self.calls = []

    def scale_deployment(self, svc, namespace, desired):
        self.calls.append({"svc": svc, "ns": namespace, "desired": desired})
        return desired


class STGNNBaseline:
    def __call__(self, _x_seq, _edge_index):
        return torch.tensor([[0.14], [0.09], [0.13], [0.07]], dtype=torch.float32)


class STGNNSpike:
    def __call__(self, _x_seq, _edge_index):
        return torch.tensor([[0.90], [0.26], [0.81], [0.18]], dtype=torch.float32)


class PPOStable:
    @staticmethod
    def predict(_obs, deterministic=True):
        return np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32), None


class PPOBiased:
    @staticmethod
    def predict(_obs, deterministic=True):
        return np.array([2.2, 1.0, 1.8, 0.4], dtype=np.float32), None


class ForecasterBaseline:
    def __call__(self, _x):
        return torch.tensor([[180.0, 320.0, 540.0]], dtype=torch.float32)


class ForecasterSpike:
    def __call__(self, _x):
        return torch.tensor([[900.0, 1700.0, 3400.0]], dtype=torch.float32)


def seed_redis(r):
    feature_map = {
        "svc-a": {"rps": 420, "err": 0.005, "p50": 25, "p99": 72, "cpu": 0.35, "mem": 0.45, "conn": 25, "q": 1},
        "svc-b": {"rps": 380, "err": 0.004, "p50": 23, "p99": 65, "cpu": 0.32, "mem": 0.43, "conn": 24, "q": 1},
        "svc-c": {"rps": 410, "err": 0.005, "p50": 24, "p99": 70, "cpu": 0.34, "mem": 0.44, "conn": 26, "q": 1},
        "svc-d": {"rps": 360, "err": 0.003, "p50": 22, "p99": 61, "cpu": 0.30, "mem": 0.42, "conn": 23, "q": 1},
    }
    for svc, feats in feature_map.items():
        r.set(f"halbs:features:{svc}", json.dumps(feats))
        r.set(f"halbs:replicas:{svc}", "2")


def run_case(name, stgnn, ppo, forecaster):
    r = fakeredis.FakeRedis()
    seed_redis(r)

    patcher = MockIstioPatcher()
    scaler = MockScaler()

    def fake_fetch(_consumer, _service, window=30):
        base = [300, 0.005, 22, 60, 0.30, 0.40, 20, 1]
        return [base for _ in range(window)]

    proactive_mod._fetch_kafka_window = fake_fetch

    reactive = reactive_tick(
        r=r,
        stgnn=stgnn,
        ppo_agent=ppo,
        graph_builder=MockGraphBuilder(),
        edge_discoverer=MockEdgeDiscoverer(),
        prom=object(),
        istio_patcher=patcher,
    )

    proactive = proactive_mod.proactive_tick(
        r=r,
        forecaster=forecaster,
        kafka_consumer=object(),
        scaler=scaler,
    )

    return {
        "scenario": name,
        "reactive": reactive,
        "reactive_patch_calls": patcher.calls,
        "proactive": proactive,
        "proactive_scale_calls": scaler.calls,
    }


def main():
    baseline = run_case("baseline", STGNNBaseline(), PPOStable(), ForecasterBaseline())
    spike = run_case("spike", STGNNSpike(), PPOBiased(), ForecasterSpike())

    print("=== BASELINE ===")
    print(json.dumps(baseline, indent=2))

    print("\n=== SPIKE ===")
    print(json.dumps(spike, indent=2))

    print("\n=== SUMMARY ===")
    print(json.dumps({
        "baseline": {
            "anomalies": baseline["reactive"].get("anomalies", 0),
            "patch_actions": len(baseline["reactive_patch_calls"]),
            "scale_actions": len(baseline["proactive_scale_calls"]),
        },
        "spike": {
            "anomalies": spike["reactive"].get("anomalies", 0),
            "patch_actions": len(spike["reactive_patch_calls"]),
            "scale_actions": len(spike["proactive_scale_calls"]),
        },
    }, indent=2))


if __name__ == "__main__":
    main()
