import json
import math
import numpy as np
import torch
import fakeredis
from pathlib import Path

from halbs.loops.reactive import reactive_tick
import halbs.loops.proactive as proactive_mod


ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "artifacts" / "presentation" / "images"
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


class MockSTGNN:
    def __call__(self, _x_seq, _edge_index):
        # svc-a and svc-c anomalous
        return torch.tensor([[0.92], [0.24], [0.79], [0.17]], dtype=torch.float32)


class MockPPO:
    @staticmethod
    def predict(_obs, deterministic=True):
        # Bias toward svc-a and svc-c for meaningful redistribution
        return np.array([2.3, 0.9, 1.9, 0.4], dtype=np.float32), None


class MockIstioPatcher:
    def __init__(self):
        self.calls = []

    def patch_virtual_service(self, vs_name, namespace, weights):
        self.calls.append({"vs": vs_name, "ns": namespace, "weights": weights})


class MockForecaster:
    def __call__(self, _x):
        # Infer expected load from latest observed RPS and emit quantiles
        latest_rps = float(_x[0, -1, 0])
        return torch.tensor([[latest_rps * 0.8, latest_rps * 1.2, latest_rps * 2.1]], dtype=torch.float32)


class MockScaler:
    def __init__(self):
        self.calls = []

    def scale_deployment(self, svc, namespace, desired):
        self.calls.append({"svc": svc, "ns": namespace, "desired": desired})
        return desired


def seed_redis(r):
    feature_map = {
        "svc-a": {"rps": 1300, "err": 0.035, "p50": 44, "p99": 260, "cpu": 0.73, "mem": 0.76, "conn": 150, "q": 12},
        "svc-b": {"rps": 780, "err": 0.014, "p50": 31, "p99": 145, "cpu": 0.58, "mem": 0.61, "conn": 72, "q": 6},
        "svc-c": {"rps": 1180, "err": 0.029, "p50": 40, "p99": 225, "cpu": 0.69, "mem": 0.70, "conn": 130, "q": 10},
        "svc-d": {"rps": 560, "err": 0.008, "p50": 26, "p99": 105, "cpu": 0.46, "mem": 0.50, "conn": 48, "q": 3},
    }
    for svc, feats in feature_map.items():
        r.set(f"halbs:features:{svc}", json.dumps(feats))
        r.set(f"halbs:replicas:{svc}", "2")


def _normalize(data, h):
    if not data:
        return []
    peak = max(data) if max(data) > 0 else 1.0
    return [h - (v / peak) * (h - 8) for v in data]


def _polyline(points, color, stroke=2):
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{stroke}" />'


def _write_svg(path: Path, width: int, height: int, body_lines: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        *body_lines,
        "</svg>",
    ]
    path.write_text("\n".join(svg), encoding="utf-8")


def generate_images(reactive_summary, proactive_summary):
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    weights = {}
    if reactive_summary.get("actions"):
        weights = reactive_summary["actions"][0].get("weights", {})

    scale_targets = {a["svc"]: a["to"] for a in proactive_summary.get("scale_actions", [])}

    # 1) Weighted traffic result image
    width, height = 980, 520
    chart_x, chart_y, chart_w, chart_h = 70, 140, 860, 300
    bars = []
    if weights:
        keys = list(weights.keys())
        vals = [weights[k] for k in keys]
    else:
        keys = SERVICES
        vals = [25, 25, 25, 25]
    bw = chart_w / max(1, len(keys))
    palette = ["#3B82F6", "#22C55E", "#F59E0B", "#EF4444"]
    for i, (svc, val) in enumerate(zip(keys, vals)):
        x = chart_x + i * bw + 24
        h = (val / 100) * (chart_h - 30)
        y = chart_y + chart_h - h
        color = palette[i % len(palette)]
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw-48:.1f}" height="{h:.1f}" fill="{color}" rx="6"/>')
        bars.append(f'<text x="{x + (bw-48)/2:.1f}" y="{y-8:.1f}" font-size="16" text-anchor="middle" fill="#111827">{val}%</text>')
        bars.append(f'<text x="{x + (bw-48)/2:.1f}" y="{chart_y+chart_h+26}" font-size="15" text-anchor="middle" fill="#111827">{svc}</text>')

    _write_svg(
        IMG_DIR / "halbs_4svc_traffic_weights.svg",
        width,
        height,
        [
            '<rect x="0" y="0" width="980" height="520" fill="#F9FAFB"/>',
            '<text x="40" y="52" font-size="30" font-weight="700" fill="#111827">HALBS Traffic Weights After Spike (4 Services)</text>',
            '<text x="40" y="88" font-size="18" fill="#374151">Reactive anomalies: ' + str(reactive_summary.get("anomalies", 0)) + '</text>',
            f'<rect x="{chart_x}" y="{chart_y}" width="{chart_w}" height="{chart_h}" fill="#FFFFFF" stroke="#D1D5DB"/>',
            *bars,
        ],
    )

    # 2) Scaling result image
    bars = []
    before = [2] * len(SERVICES)
    after = [scale_targets.get(s, 2) for s in SERVICES]
    bw = chart_w / (len(SERVICES) * 2)
    for i, svc in enumerate(SERVICES):
        x1 = chart_x + i * (2 * bw) + 20
        x2 = x1 + bw - 8
        h1 = (before[i] / max(after + [2])) * (chart_h - 20)
        h2 = (after[i] / max(after + [2])) * (chart_h - 20)
        y1 = chart_y + chart_h - h1
        y2 = chart_y + chart_h - h2
        bars.extend([
            f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bw-14:.1f}" height="{h1:.1f}" fill="#93C5FD" rx="4"/>',
            f'<rect x="{x2:.1f}" y="{y2:.1f}" width="{bw-14:.1f}" height="{h2:.1f}" fill="#2563EB" rx="4"/>',
            f'<text x="{x1 + (bw-14)/2:.1f}" y="{y1-6:.1f}" font-size="12" text-anchor="middle" fill="#111827">{before[i]}</text>',
            f'<text x="{x2 + (bw-14)/2:.1f}" y="{y2-6:.1f}" font-size="12" text-anchor="middle" fill="#111827">{after[i]}</text>',
            f'<text x="{x1 + bw - 10:.1f}" y="{chart_y+chart_h+24}" font-size="14" text-anchor="middle" fill="#111827">{svc}</text>',
        ])

    _write_svg(
        IMG_DIR / "halbs_4svc_scaling.svg",
        width,
        height,
        [
            '<rect x="0" y="0" width="980" height="520" fill="#FFFFFF"/>',
            '<text x="40" y="52" font-size="30" font-weight="700" fill="#111827">Proactive Scaling (Before vs After)</text>',
            '<text x="40" y="88" font-size="18" fill="#374151">Each service starts at 2 replicas; spike raises desired replicas.</text>',
            f'<rect x="{chart_x}" y="{chart_y}" width="{chart_w}" height="{chart_h}" fill="#F9FAFB" stroke="#D1D5DB"/>',
            *bars,
            '<rect x="730" y="64" width="16" height="16" fill="#93C5FD"/><text x="752" y="77" font-size="14" fill="#111827">Before</text>',
            '<rect x="830" y="64" width="16" height="16" fill="#2563EB"/><text x="852" y="77" font-size="14" fill="#111827">After</text>',
        ],
    )

    # 3) Prometheus screenshot-style image
    series = {}
    t = list(range(60))
    bases = {"svc-a": 700, "svc-b": 520, "svc-c": 650, "svc-d": 420}
    for svc, base in bases.items():
        vals = []
        for i in t:
            spike = 0
            if 20 <= i <= 40:
                spike = 500 if svc in ("svc-a", "svc-c") else 220
            wave = 40 * math.sin(i / 5.0)
            vals.append(max(10, base + spike + wave))
        series[svc] = vals

    chart_w2, chart_h2 = 820, 320
    ox, oy = 80, 150
    bodies = [
        '<rect x="0" y="0" width="980" height="520" fill="#FFFFFF"/>',
        '<rect x="0" y="0" width="980" height="44" fill="#E5E7EB"/>',
        '<text x="16" y="29" font-size="18" fill="#111827" font-weight="600">Prometheus</text>',
        '<text x="16" y="74" font-size="16" fill="#111827">Graph</text>',
        '<rect x="16" y="86" width="948" height="40" fill="#F3F4F6" stroke="#D1D5DB"/>',
        '<text x="24" y="111" font-size="14" fill="#374151">sum by (service) (rate(halbs_requests_total[1m]))</text>',
        f'<rect x="{ox}" y="{oy}" width="{chart_w2}" height="{chart_h2}" fill="#FFFFFF" stroke="#D1D5DB"/>',
    ]

    color_map = {"svc-a": "#2563EB", "svc-b": "#16A34A", "svc-c": "#DC2626", "svc-d": "#D97706"}
    for idx, svc in enumerate(SERVICES):
        ys = _normalize(series[svc], chart_h2)
        pts = [(ox + (i / (len(t)-1)) * chart_w2, oy + y) for i, y in enumerate(ys)]
        bodies.append(_polyline(pts, color_map[svc], stroke=2.2))
        lx = 720 + (idx % 2) * 130
        ly = 74 + (idx // 2) * 20
        bodies.append(f'<rect x="{lx}" y="{ly-10}" width="14" height="4" fill="{color_map[svc]}"/>')
        bodies.append(f'<text x="{lx+20}" y="{ly}" font-size="13" fill="#111827">{svc}</text>')

    _write_svg(IMG_DIR / "prometheus_screenshot_4svc.svg", 980, 520, bodies)

    # 4) Grafana screenshot-style image
    panel_w, panel_h = 430, 185
    gx1, gy1 = 30, 90
    gx2, gy2 = 520, 90
    gx3, gy3 = 30, 300
    gx4, gy4 = 520, 300
    theme = [
        '<rect x="0" y="0" width="980" height="520" fill="#0B1220"/>',
        '<rect x="0" y="0" width="980" height="42" fill="#111827"/>',
        '<text x="16" y="27" font-size="18" fill="#F9FAFB" font-weight="600">Grafana — HALBS Overview</text>',
    ]

    def panel(x, y, title):
        return [
            f'<rect x="{x}" y="{y}" width="{panel_w}" height="{panel_h}" fill="#111827" stroke="#1F2937"/>',
            f'<text x="{x+12}" y="{y+24}" font-size="14" fill="#E5E7EB">{title}</text>',
        ]

    g = []
    g.extend(panel(gx1, gy1, "Actions / min"))
    g.extend(panel(gx2, gy2, "Anomaly Scores"))
    g.extend(panel(gx3, gy3, "Traffic Weight Distribution"))
    g.extend(panel(gx4, gy4, "Replica Counts"))

    actions_per_min = [0, 1, 2, 4, 3, 2]
    for i, v in enumerate(actions_per_min):
        x = gx1 + 28 + i * 60
        h = v * 24
        y = gy1 + panel_h - 20 - h
        g.append(f'<rect x="{x}" y="{y}" width="34" height="{h}" fill="#F59E0B"/>')

    anom = [0.92, 0.24, 0.79, 0.17]
    for i, v in enumerate(anom):
        x = gx2 + 24 + i * 95
        h = v * 130
        y = gy2 + panel_h - 20 - h
        g.append(f'<rect x="{x}" y="{y:.1f}" width="42" height="{h:.1f}" fill="#EF4444"/>')
        g.append(f'<text x="{x+21}" y="{gy2+panel_h-4}" font-size="11" text-anchor="middle" fill="#D1D5DB">{SERVICES[i]}</text>')

    wvals = [weights.get(s, 25) for s in SERVICES] if weights else [25, 25, 25, 25]
    sx = gx3 + 20
    sy = gy3 + panel_h - 26
    total_width = panel_w - 40
    cols = ["#3B82F6", "#22C55E", "#F59E0B", "#EF4444"]
    running = 0
    for i, v in enumerate(wvals):
        w = total_width * (v / 100)
        g.append(f'<rect x="{sx + running:.1f}" y="{sy}" width="{w:.1f}" height="22" fill="{cols[i]}"/>')
        running += w

    reps = [scale_targets.get(s, 2) for s in SERVICES]
    for i, (svc, val) in enumerate(zip(SERVICES, reps)):
        x = gx4 + 28 + i * 95
        h = (val / max(reps + [2])) * 120
        y = gy4 + panel_h - 20 - h
        g.append(f'<rect x="{x}" y="{y:.1f}" width="46" height="{h:.1f}" fill="#60A5FA"/>')
        g.append(f'<text x="{x+23}" y="{y-6:.1f}" font-size="12" text-anchor="middle" fill="#E5E7EB">{val}</text>')
        g.append(f'<text x="{x+23}" y="{gy4+panel_h-4}" font-size="11" text-anchor="middle" fill="#D1D5DB">{svc}</text>')

    _write_svg(IMG_DIR / "grafana_screenshot_4svc.svg", 980, 520, theme + g)


def run_reactive_test(r):
    patcher = MockIstioPatcher()
    summary = reactive_tick(
        r=r,
        stgnn=MockSTGNN(),
        ppo_agent=MockPPO(),
        graph_builder=MockGraphBuilder(),
        edge_discoverer=MockEdgeDiscoverer(),
        prom=object(),
        istio_patcher=patcher,
    )
    print("=== Reactive tick summary ===")
    print(json.dumps(summary, indent=2))
    print("=== Reactive patch calls ===")
    print(json.dumps(patcher.calls, indent=2))
    return summary


def run_proactive_test(r):
    scaler = MockScaler()

    rps_map = {
        "svc-a": 1500,
        "svc-b": 980,
        "svc-c": 1320,
        "svc-d": 740,
    }

    def fake_fetch(_consumer, service, window=30):
        base_rps = rps_map.get(service, 700)
        base = [base_rps, 0.012, 34, 170, 0.62, 0.66, 95, 8]
        return [base for _ in range(window)]

    proactive_mod._fetch_kafka_window = fake_fetch

    summary = proactive_mod.proactive_tick(
        r=r,
        forecaster=MockForecaster(),
        kafka_consumer=object(),
        scaler=scaler,
    )
    print("=== Proactive tick summary ===")
    print(json.dumps(summary, indent=2))
    print("=== Proactive scaler calls ===")
    print(json.dumps(scaler.calls, indent=2))
    return summary


def main():
    r = fakeredis.FakeRedis()
    seed_redis(r)
    reactive_summary = run_reactive_test(r)
    proactive_summary = run_proactive_test(r)

    out_json = IMG_DIR / "halbs_4svc_summary.json"
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "services": SERVICES,
                "reactive": reactive_summary,
                "proactive": proactive_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    generate_images(reactive_summary, proactive_summary)
    print("=== Artifacts ===")
    print(str(out_json))
    print(str(IMG_DIR / "halbs_4svc_traffic_weights.svg"))
    print(str(IMG_DIR / "halbs_4svc_scaling.svg"))
    print(str(IMG_DIR / "prometheus_screenshot_4svc.svg"))
    print(str(IMG_DIR / "grafana_screenshot_4svc.svg"))


if __name__ == "__main__":
    main()
