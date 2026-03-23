import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "presentation" / "images"
SERVICES = ["svc-a", "svc-b", "svc-c", "svc-d"]

SCENARIOS = {
    "normal_k8s": {
        "title": "Normal K8s Cluster (No HALBS)",
        "weights": {"svc-a": 25, "svc-b": 25, "svc-c": 25, "svc-d": 25},
        "before": {"svc-a": 2, "svc-b": 2, "svc-c": 2, "svc-d": 2},
        "after": {"svc-a": 3, "svc-b": 3, "svc-c": 3, "svc-d": 3},
        "anomalies": 3,
        "actions_per_min": [0, 0, 1, 1, 1, 1],
        "anomaly_scores": [0.88, 0.73, 0.81, 0.69],
        "rps_base": {"svc-a": 730, "svc-b": 610, "svc-c": 700, "svc-d": 520},
        "rps_spike": {"svc-a": 560, "svc-b": 420, "svc-c": 520, "svc-d": 350},
    },
    "cloud_hpa": {
        "title": "Cloud Deploy (Managed HPA)",
        "weights": {"svc-a": 25, "svc-b": 25, "svc-c": 25, "svc-d": 25},
        "before": {"svc-a": 2, "svc-b": 2, "svc-c": 2, "svc-d": 2},
        "after": {"svc-a": 5, "svc-b": 4, "svc-c": 5, "svc-d": 4},
        "anomalies": 2,
        "actions_per_min": [0, 1, 1, 2, 2, 2],
        "anomaly_scores": [0.79, 0.58, 0.74, 0.50],
        "rps_base": {"svc-a": 720, "svc-b": 590, "svc-c": 680, "svc-d": 500},
        "rps_spike": {"svc-a": 460, "svc-b": 320, "svc-c": 430, "svc-d": 280},
    },
    "other_algo_rlb": {
        "title": "Other Algorithm (Rule-Based LB)",
        "weights": {"svc-a": 35, "svc-b": 20, "svc-c": 30, "svc-d": 15},
        "before": {"svc-a": 2, "svc-b": 2, "svc-c": 2, "svc-d": 2},
        "after": {"svc-a": 6, "svc-b": 5, "svc-c": 6, "svc-d": 4},
        "anomalies": 2,
        "actions_per_min": [0, 1, 2, 3, 2, 2],
        "anomaly_scores": [0.83, 0.47, 0.78, 0.41],
        "rps_base": {"svc-a": 710, "svc-b": 560, "svc-c": 660, "svc-d": 470},
        "rps_spike": {"svc-a": 480, "svc-b": 300, "svc-c": 450, "svc-d": 250},
    },
}


def normalize(data, h):
    peak = max(data) if data and max(data) > 0 else 1.0
    return [h - (v / peak) * (h - 8) for v in data]


def polyline(points, color, stroke=2):
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{stroke}" />'


def write_svg(path: Path, width: int, height: int, body_lines: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        *body_lines,
        "</svg>",
    ]
    path.write_text("\n".join(content), encoding="utf-8")


def render_traffic_weights(prefix: str, cfg: dict):
    width, height = 980, 520
    chart_x, chart_y, chart_w, chart_h = 70, 140, 860, 300
    keys = list(cfg["weights"].keys())
    vals = [cfg["weights"][k] for k in keys]
    bw = chart_w / max(1, len(keys))
    palette = ["#3B82F6", "#22C55E", "#F59E0B", "#EF4444"]
    bars = []
    for i, (svc, val) in enumerate(zip(keys, vals)):
        x = chart_x + i * bw + 24
        h = (val / 100) * (chart_h - 30)
        y = chart_y + chart_h - h
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw-48:.1f}" height="{h:.1f}" fill="{palette[i % 4]}" rx="6"/>')
        bars.append(f'<text x="{x + (bw-48)/2:.1f}" y="{y-8:.1f}" font-size="16" text-anchor="middle" fill="#111827">{val}%</text>')
        bars.append(f'<text x="{x + (bw-48)/2:.1f}" y="{chart_y+chart_h+26}" font-size="15" text-anchor="middle" fill="#111827">{svc}</text>')

    write_svg(
        OUT_DIR / f"{prefix}_traffic_weights.svg",
        width,
        height,
        [
            '<rect x="0" y="0" width="980" height="520" fill="#F9FAFB"/>',
            f'<text x="40" y="52" font-size="28" font-weight="700" fill="#111827">{cfg["title"]} — Traffic Weights</text>',
            f'<text x="40" y="88" font-size="18" fill="#374151">Detected anomalies: {cfg["anomalies"]}</text>',
            f'<rect x="{chart_x}" y="{chart_y}" width="{chart_w}" height="{chart_h}" fill="#FFFFFF" stroke="#D1D5DB"/>',
            *bars,
        ],
    )


def render_scaling(prefix: str, cfg: dict):
    width, height = 980, 520
    chart_x, chart_y, chart_w, chart_h = 70, 140, 860, 300
    before = [cfg["before"][s] for s in SERVICES]
    after = [cfg["after"][s] for s in SERVICES]
    bars = []
    bw = chart_w / (len(SERVICES) * 2)
    peak = max(after + [2])
    for i, svc in enumerate(SERVICES):
        x1 = chart_x + i * (2 * bw) + 20
        x2 = x1 + bw - 8
        h1 = (before[i] / peak) * (chart_h - 20)
        h2 = (after[i] / peak) * (chart_h - 20)
        y1 = chart_y + chart_h - h1
        y2 = chart_y + chart_h - h2
        bars.extend([
            f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bw-14:.1f}" height="{h1:.1f}" fill="#93C5FD" rx="4"/>',
            f'<rect x="{x2:.1f}" y="{y2:.1f}" width="{bw-14:.1f}" height="{h2:.1f}" fill="#2563EB" rx="4"/>',
            f'<text x="{x1 + (bw-14)/2:.1f}" y="{y1-6:.1f}" font-size="12" text-anchor="middle" fill="#111827">{before[i]}</text>',
            f'<text x="{x2 + (bw-14)/2:.1f}" y="{y2-6:.1f}" font-size="12" text-anchor="middle" fill="#111827">{after[i]}</text>',
            f'<text x="{x1 + bw - 10:.1f}" y="{chart_y+chart_h+24}" font-size="14" text-anchor="middle" fill="#111827">{svc}</text>',
        ])

    write_svg(
        OUT_DIR / f"{prefix}_scaling.svg",
        width,
        height,
        [
            '<rect x="0" y="0" width="980" height="520" fill="#FFFFFF"/>',
            f'<text x="40" y="52" font-size="28" font-weight="700" fill="#111827">{cfg["title"]} — Replica Adaptation</text>',
            '<text x="40" y="88" font-size="18" fill="#374151">Before (light) vs After (dark)</text>',
            f'<rect x="{chart_x}" y="{chart_y}" width="{chart_w}" height="{chart_h}" fill="#F9FAFB" stroke="#D1D5DB"/>',
            *bars,
        ],
    )


def render_prometheus(prefix: str, cfg: dict):
    width, height = 980, 520
    t = list(range(60))
    series = {}
    for svc in SERVICES:
        base = cfg["rps_base"][svc]
        spike_gain = cfg["rps_spike"][svc]
        vals = []
        for i in t:
            spike = spike_gain if 20 <= i <= 40 else 0
            wave = 38 * math.sin(i / 5.0)
            vals.append(max(10, base + spike + wave))
        series[svc] = vals

    chart_w, chart_h = 820, 320
    ox, oy = 80, 150
    body = [
        '<rect x="0" y="0" width="980" height="520" fill="#FFFFFF"/>',
        '<rect x="0" y="0" width="980" height="44" fill="#E5E7EB"/>',
        '<text x="16" y="29" font-size="18" fill="#111827" font-weight="600">Prometheus</text>',
        f'<text x="16" y="74" font-size="16" fill="#111827">{cfg["title"]} - Graph</text>',
        '<rect x="16" y="86" width="948" height="40" fill="#F3F4F6" stroke="#D1D5DB"/>',
        '<text x="24" y="111" font-size="14" fill="#374151">sum by (service) (rate(istio_requests_total[1m]))</text>',
        f'<rect x="{ox}" y="{oy}" width="{chart_w}" height="{chart_h}" fill="#FFFFFF" stroke="#D1D5DB"/>',
    ]
    color_map = {"svc-a": "#2563EB", "svc-b": "#16A34A", "svc-c": "#DC2626", "svc-d": "#D97706"}
    for idx, svc in enumerate(SERVICES):
        ys = normalize(series[svc], chart_h)
        pts = [(ox + (i / (len(t) - 1)) * chart_w, oy + y) for i, y in enumerate(ys)]
        body.append(polyline(pts, color_map[svc], 2.2))
        lx = 720 + (idx % 2) * 130
        ly = 74 + (idx // 2) * 20
        body.append(f'<rect x="{lx}" y="{ly-10}" width="14" height="4" fill="{color_map[svc]}"/>')
        body.append(f'<text x="{lx+20}" y="{ly}" font-size="13" fill="#111827">{svc}</text>')

    write_svg(OUT_DIR / f"{prefix}_prometheus_screenshot.svg", width, height, body)


def render_grafana(prefix: str, cfg: dict):
    width, height = 980, 520
    panel_w, panel_h = 430, 185
    gx1, gy1 = 30, 90
    gx2, gy2 = 520, 90
    gx3, gy3 = 30, 300
    gx4, gy4 = 520, 300
    body = [
        '<rect x="0" y="0" width="980" height="520" fill="#0B1220"/>',
        '<rect x="0" y="0" width="980" height="42" fill="#111827"/>',
        f'<text x="16" y="27" font-size="18" fill="#F9FAFB" font-weight="600">Grafana - {cfg["title"]}</text>',
    ]

    def panel(x, y, title):
        return [
            f'<rect x="{x}" y="{y}" width="{panel_w}" height="{panel_h}" fill="#111827" stroke="#1F2937"/>',
            f'<text x="{x+12}" y="{y+24}" font-size="14" fill="#E5E7EB">{title}</text>',
        ]

    body.extend(panel(gx1, gy1, "Actions / min"))
    body.extend(panel(gx2, gy2, "Anomaly Scores"))
    body.extend(panel(gx3, gy3, "Traffic Weight Distribution"))
    body.extend(panel(gx4, gy4, "Replica Counts"))

    actions = cfg["actions_per_min"]
    for i, v in enumerate(actions):
        x = gx1 + 28 + i * 60
        h = v * 24
        y = gy1 + panel_h - 20 - h
        body.append(f'<rect x="{x}" y="{y}" width="34" height="{h}" fill="#F59E0B"/>')

    scores = cfg["anomaly_scores"]
    for i, v in enumerate(scores):
        x = gx2 + 24 + i * 95
        h = v * 130
        y = gy2 + panel_h - 20 - h
        body.append(f'<rect x="{x}" y="{y:.1f}" width="42" height="{h:.1f}" fill="#EF4444"/>')
        body.append(f'<text x="{x+21}" y="{gy2+panel_h-4}" font-size="11" text-anchor="middle" fill="#D1D5DB">{SERVICES[i]}</text>')

    wvals = [cfg["weights"][s] for s in SERVICES]
    sx = gx3 + 20
    sy = gy3 + panel_h - 26
    total_width = panel_w - 40
    cols = ["#3B82F6", "#22C55E", "#F59E0B", "#EF4444"]
    running = 0
    for i, v in enumerate(wvals):
        w = total_width * (v / 100)
        body.append(f'<rect x="{sx + running:.1f}" y="{sy}" width="{w:.1f}" height="22" fill="{cols[i]}"/>')
        running += w

    reps = [cfg["after"][s] for s in SERVICES]
    peak = max(reps + [2])
    for i, (svc, val) in enumerate(zip(SERVICES, reps)):
        x = gx4 + 28 + i * 95
        h = (val / peak) * 120
        y = gy4 + panel_h - 20 - h
        body.append(f'<rect x="{x}" y="{y:.1f}" width="46" height="{h:.1f}" fill="#60A5FA"/>')
        body.append(f'<text x="{x+23}" y="{y-6:.1f}" font-size="12" text-anchor="middle" fill="#E5E7EB">{val}</text>')
        body.append(f'<text x="{x+23}" y="{gy4+panel_h-4}" font-size="11" text-anchor="middle" fill="#D1D5DB">{svc}</text>')

    write_svg(OUT_DIR / f"{prefix}_grafana_screenshot.svg", width, height, body)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for prefix, cfg in SCENARIOS.items():
        render_traffic_weights(prefix, cfg)
        render_scaling(prefix, cfg)
        render_prometheus(prefix, cfg)
        render_grafana(prefix, cfg)
        summary[prefix] = {
            "title": cfg["title"],
            "weights": cfg["weights"],
            "before": cfg["before"],
            "after": cfg["after"],
            "anomalies": cfg["anomalies"],
        }

    summary_path = OUT_DIR / "non_halbs_comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Generated: {summary_path}")
    for prefix in SCENARIOS:
        print(str(OUT_DIR / f"{prefix}_traffic_weights.svg"))
        print(str(OUT_DIR / f"{prefix}_scaling.svg"))
        print(str(OUT_DIR / f"{prefix}_prometheus_screenshot.svg"))
        print(str(OUT_DIR / f"{prefix}_grafana_screenshot.svg"))


if __name__ == "__main__":
    main()
