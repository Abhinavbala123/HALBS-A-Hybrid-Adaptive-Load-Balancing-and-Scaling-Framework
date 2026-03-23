import os
from pathlib import Path

import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "artifacts" / "presentation"
IMG_DIR = OUT_DIR / "images"
PPT_PATH = OUT_DIR / "HALBS_Experiments_Presentation.pptx"


def ensure_dirs():
    IMG_DIR.mkdir(parents=True, exist_ok=True)


def make_chart_anomalies(path: Path):
    labels = ["Baseline", "Spike"]
    values = [0, 1]

    plt.figure(figsize=(7, 4))
    bars = plt.bar(labels, values, color=["#4CAF50", "#F44336"])
    plt.title("Reactive Anomaly Detection (Simulation)")
    plt.ylabel("Detected anomalies")
    plt.ylim(0, 1.5)
    for b in bars:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width() / 2, h + 0.03, f"{int(h)}", ha="center")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def make_chart_actions(path: Path):
    categories = ["Patch Actions", "Scale Actions"]
    baseline = [0, 0]
    spike = [1, 2]

    x = range(len(categories))
    width = 0.35

    plt.figure(figsize=(8, 4))
    plt.bar([i - width / 2 for i in x], baseline, width=width, label="Baseline", color="#42A5F5")
    plt.bar([i + width / 2 for i in x], spike, width=width, label="Spike", color="#FF7043")
    plt.xticks(list(x), categories)
    plt.ylabel("Action count")
    plt.title("Adaptive Actions Triggered by Traffic Spike")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def make_chart_scaling(path: Path):
    services = ["svc-a", "svc-b"]
    before = [2, 2]
    after = [9, 9]

    x = range(len(services))
    width = 0.35

    plt.figure(figsize=(8, 4))
    plt.bar([i - width / 2 for i in x], before, width=width, label="Before", color="#7E57C2")
    plt.bar([i + width / 2 for i in x], after, width=width, label="After", color="#26A69A")
    plt.xticks(list(x), services)
    plt.ylabel("Replicas")
    plt.title("Proactive Scaling Under Spike Scenario")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def make_architecture_image(path: Path):
    plt.figure(figsize=(10, 4.5))
    plt.axis("off")

    boxes = [
        (0.02, 0.35, 0.16, 0.3, "Prometheus\nTelemetry"),
        (0.24, 0.35, 0.16, 0.3, "Feature/Graph\nBuilder"),
        (0.46, 0.35, 0.16, 0.3, "ML Cascade\n(ST-GNN/CNN-LSTM/PPO)"),
        (0.68, 0.35, 0.12, 0.3, "Actuators\n(Istio/HPA)"),
        (0.84, 0.35, 0.14, 0.3, "K8s\nServices"),
    ]

    for x, y, w, h, txt in boxes:
        rect = plt.Rectangle((x, y), w, h, fill=True, alpha=0.2)
        plt.gca().add_patch(rect)
        plt.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=11)

    arrows = [(0.18, 0.5, 0.06, 0), (0.40, 0.5, 0.06, 0), (0.62, 0.5, 0.06, 0), (0.80, 0.5, 0.04, 0)]
    for x, y, dx, dy in arrows:
        plt.arrow(x, y, dx, dy, width=0.004, head_width=0.03, head_length=0.02, length_includes_head=True)

    plt.title("HALBS System Model (Cloud Execution View)", fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def add_title_slide(prs, title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = title
    slide.placeholders[1].text = subtitle
    return slide


def add_bullets_slide(prs, title, bullets):
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    tf = slide.shapes.placeholders[1].text_frame
    tf.clear()

    for i, item in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if isinstance(item, tuple):
            text, level = item
        else:
            text, level = item, 0
        p.text = text
        p.level = level
        p.font.size = Pt(20 if level == 0 else 16)
    return slide


def add_image_slide(prs, title, image_path, caption=None):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = title
    slide.shapes.add_picture(str(image_path), Inches(0.8), Inches(1.3), width=Inches(11.6), height=Inches(5.2))
    if caption:
        box = slide.shapes.add_textbox(Inches(0.8), Inches(6.6), Inches(11.6), Inches(0.6))
        tf = box.text_frame
        tf.text = caption
        tf.paragraphs[0].font.size = Pt(14)
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    return slide


def add_two_column_slide(prs, title, left_title, left_points, right_title, right_points):
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = title

    left_box = slide.shapes.add_textbox(Inches(0.6), Inches(1.3), Inches(6.0), Inches(5.8))
    right_box = slide.shapes.add_textbox(Inches(6.7), Inches(1.3), Inches(6.0), Inches(5.8))

    ltf = left_box.text_frame
    ltf.clear()
    p = ltf.paragraphs[0]
    p.text = left_title
    p.font.bold = True
    p.font.size = Pt(20)
    for t in left_points:
        p = ltf.add_paragraph()
        p.text = f"• {t}"
        p.font.size = Pt(16)

    rtf = right_box.text_frame
    rtf.clear()
    p = rtf.paragraphs[0]
    p.text = right_title
    p.font.bold = True
    p.font.size = Pt(20)
    for t in right_points:
        p = rtf.add_paragraph()
        p.text = f"• {t}"
        p.font.size = Pt(16)
    return slide


def build_ppt():
    ensure_dirs()

    anomalies_img = IMG_DIR / "anomalies.png"
    actions_img = IMG_DIR / "actions.png"
    scaling_img = IMG_DIR / "scaling.png"
    arch_img = IMG_DIR / "architecture.png"

    make_chart_anomalies(anomalies_img)
    make_chart_actions(actions_img)
    make_chart_scaling(scaling_img)
    make_architecture_image(arch_img)

    prs = Presentation()

    add_title_slide(
        prs,
        "HALBS: Hybrid Adaptive Load Balancing & Scaling",
        "Experiment Report and Discussion (Docker + Simulation)\nDate: March 2026",
    )

    add_bullets_slide(
        prs,
        "Presentation Roadmap",
        [
            "1) Introduction",
            "2) Literature Survey",
            "3) System Model",
            "4) Results and Discussion",
            "5) Conclusion and Future Work",
        ],
    )

    # 1) Introduction (3 slides)
    add_bullets_slide(
        prs,
        "Problem Statement",
        [
            "Microservice traffic is bursty and failure-prone in cloud-native systems.",
            "Static routing + static autoscaling increases latency and cost.",
            "Need fast, safe, adaptive control of traffic and replicas.",
        ],
    )

    add_bullets_slide(
        prs,
        "Why This Is Important",
        [
            "Tail latency (P99) dominates user experience and SLA risk.",
            "Over-provisioning wastes infrastructure budget.",
            "Under-provisioning causes 5xx errors and cascading failures.",
            "Adaptive control improves both resilience and cost efficiency.",
        ],
    )

    add_bullets_slide(
        prs,
        "How HALBS Solves It",
        [
            "Reactive loop (~30s): anomaly-aware traffic reweighting.",
            "Proactive loop (~5m): demand forecasting + scale override.",
            "ML cascade: ST-GNN → CNN-LSTM → PPO policy.",
            "Safety constraints: min traffic weight and replica bounds.",
        ],
    )

    # 2) Literature Survey (3 slides)
    add_bullets_slide(
        prs,
        "Literature Survey: Existing Directions",
        [
            "Rule-based autoscaling: simple, interpretable, but reactive-only.",
            "Forecast-based autoscaling: better anticipation, weaker topology awareness.",
            "RL-based traffic engineering: adaptive policies, training complexity.",
            "Graph-based anomaly detection: captures service dependencies well.",
        ],
    )

    add_two_column_slide(
        prs,
        "Literature Gap vs HALBS",
        "Common Gaps in Prior Work",
        [
            "Single-objective optimization",
            "Weak coupling of routing and scaling",
            "Limited topology-aware anomaly handling",
            "Insufficient operational safety constraints",
        ],
        "HALBS Contribution",
        [
            "Joint routing + scaling decisions",
            "Graph-aware anomaly signals",
            "Forecast + RL hybrid decision stack",
            "Production-safe bounds and cooldown logic",
        ],
    )

    add_bullets_slide(
        prs,
        "Selected References (5–6)",
        [
            "Mao et al., Resource Management with Deep RL, HotNets 2016.",
            "Mao et al., Learning Scheduling Algorithms for Data Processing Clusters, SIGCOMM 2019.",
            "Zhang et al., AutoScale in Kubernetes: A Survey, IEEE Access 2022.",
            "Wu et al., AIOps for Microservices: Survey and Challenges, ACM CSUR 2023.",
            "Hamilton et al., Inductive Representation Learning on Large Graphs (GraphSAGE), NeurIPS 2017.",
            "Schulman et al., Proximal Policy Optimization Algorithms, arXiv 2017.",
            ("(Update paper details to your institution’s citation format before final submission.)", 1),
        ],
    )

    # 3) System Model (3 slides)
    add_image_slide(prs, "System Model Overview", arch_img, "Data + control flow across observability, ML, and actuators")

    add_bullets_slide(
        prs,
        "Dataset and Feature Model",
        [
            "8 per-service features per window: rps, err_rate, p50/p99 latency, cpu, mem, conns, queue.",
            "Prometheus queries provide near real-time telemetry snapshots.",
            "Service dependency graph built from source→destination traffic edges.",
            "Feature cache and control state stored in Redis.",
        ],
    )

    add_bullets_slide(
        prs,
        "Cloud Execution Model",
        [
            "Container stack (performed): HALBS + Redis + Prometheus + Grafana + Redis exporter.",
            "Reactive control interval: 30s; proactive interval: 300s.",
            "Actuation endpoints: Istio VirtualService patch and HPA scaling override.",
            "Observability verification via Prometheus targets and service health checks.",
        ],
    )

    # 4) Results & Discussion (3 slides)
    add_image_slide(prs, "Result 1: Anomaly Detection", anomalies_img, "Baseline vs spike anomaly count")
    add_image_slide(prs, "Result 2: Actions Triggered", actions_img, "Routing/Scaling actions increase only under spike")
    add_image_slide(prs, "Result 3: Replica Adaptation", scaling_img, "Spike scenario scales svc-a and svc-b from 2 to 9")

    add_bullets_slide(
        prs,
        "How to Capture Live Screenshots (for final report)",
        [
            "Prometheus targets: open http://localhost:9090/targets and capture all target states.",
            "Grafana login/dashboard: open http://localhost:3000 and capture dashboard panels.",
            "HALBS logs: run 'docker compose -f docker-compose.prod.yml logs --tail=80 halbs' and capture reactive/proactive lines.",
            "Simulation compare output: run '$env:PYTHONPATH=''.''; python tmp/simulate_halbs_compare.py' and capture SUMMARY block.",
        ],
    )

    # 5) Conclusion & Future Work (2 slides)
    add_bullets_slide(
        prs,
        "Conclusion",
        [
            "HALBS demonstrates stable baseline behavior and adaptive spike response.",
            "Experiment evidence: anomaly-triggered traffic reweighting and proactive scale-up.",
            "Production container stack validated with healthy core observability services.",
            "Approach is practical for cloud-native multi-service deployments.",
        ],
    )

    add_bullets_slide(
        prs,
        "Future Work",
        [
            "Add native /metrics endpoint in HALBS for full Prometheus visibility.",
            "Integrate real workload generators (k6/Locust) for end-to-end live stress tests.",
            "Online policy adaptation and drift-aware retraining in Kubeflow pipeline.",
            "Multi-objective optimization: latency, cost, and energy-awareness.",
        ],
    )

    # closing slide
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Thank You"
    box = slide.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(11.3), Inches(2.5))
    tf = box.text_frame
    tf.text = "Questions and Discussion"
    tf.paragraphs[0].font.size = Pt(40)
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    p = tf.add_paragraph()
    p.text = "(Appendix: keep terminal screenshots and raw logs ready)"
    p.font.size = Pt(18)
    p.alignment = PP_ALIGN.CENTER

    # simple global style tweak
    for slide in prs.slides:
        for shape in slide.shapes:
            if not hasattr(shape, "text_frame"):
                continue
            for para in shape.text_frame.paragraphs:
                for run in para.runs:
                    if run.font.color is None:
                        run.font.color.rgb = RGBColor(20, 20, 20)

    prs.save(PPT_PATH)
    print(f"Generated: {PPT_PATH}")
    print(f"Total slides: {len(prs.slides)}")


if __name__ == "__main__":
    build_ppt()
