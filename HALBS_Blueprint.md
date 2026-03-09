# HALBS — Hybrid Adaptive Load Balancing System

## Production Blueprint (5 Phases)

---

## 🎯 Objective

HALBS is a **real-time, ML-driven load-balancing control plane** that sits alongside your Kubernetes ingress layer (Istio/Envoy) and Horizontal Pod Autoscaler. In production it must:

| Responsibility | SLA Target |
|---|---|
| Detect anomalous traffic patterns (spikes, cascading failures, topology drift) | ≤ 5 s detection latency |
| Re-weight Istio VirtualService routes in real-time | ≤ 2 s action latency |
| Forecast demand 5 min ahead and pre-scale pods via HPA override | ≤ 3 % MAPE on 5-min horizon |
| Maintain P99 tail latency below service SLO | P99 ≤ 200 ms (user-facing) |
| Reduce infrastructure cost vs. static over-provisioning | ≥ 15 % cost reduction |
| Operate safely: never scale below minimum replicas, never blackhole traffic | Zero unsafe actions (hard constraints) |

### Master Prompt Briefing

> **HALBS** continuously observes an 8-feature telemetry vector per micro­service node,
> constructs a live service-dependency graph, runs three ML models in a cascading
> pipeline (anomaly detection → demand forecasting → RL-based action selection),
> and emits two classes of actuations: **(1) Istio traffic-weight patches** on a 30-second
> reactive loop and **(2) HPA replica-count overrides** on a 5-minute proactive loop.
> All decisions are logged, scored, and fed back into a continuous-learning pipeline
> so the system improves week over week.

---

## 🛠️ Tech Stack

### Compute & Orchestration

| Component | Purpose | Version / Notes |
|---|---|---|
| **Kubernetes** (EKS / GKE / AKS) | Container orchestration | ≥ 1.28 |
| **Istio** | Service mesh, traffic management | ≥ 1.20 (ambient or sidecar mode) |
| **Envoy** | Data plane proxy (bundled with Istio) | — |
| **Helm** | Package management for K8s manifests | ≥ 3.14 |

### Data & Messaging

| Component | Purpose | Version / Notes |
|---|---|---|
| **Prometheus** | Metrics collection & storage | ≥ 2.50 with remote-write |
| **Kafka** | Streaming telemetry bus | ≥ 3.6 (KRaft mode, no ZooKeeper) |
| **Redis** | State store for control loop (feature cache, lock, action log) | ≥ 7.2 (Cluster mode) |

### ML / AI

| Component | Purpose | Version / Notes |
|---|---|---|
| **PyTorch** | Core DL framework | ≥ 2.2 |
| **PyTorch Geometric (PyG)** | Graph neural network layers | ≥ 2.5 |
| **Stable-Baselines3 (SB3)** | PPO reinforcement learning agent | ≥ 2.2 |
| **MLflow** | Experiment tracking, model registry | ≥ 2.11 |
| **Kubeflow Pipelines** | Continuous retraining orchestration | ≥ 2.0 |

### Observability

| Component | Purpose |
|---|---|
| **Grafana** | Dashboards and alerting |
| **Alertmanager** | Prometheus alert routing |
| **Jaeger / Tempo** | Distributed tracing (optional enrichment) |

---

## 📦 Phase 1 — Data Pipeline

### 1.1 Instrumentation: Prometheus + Istio

Every service in the mesh already emits Envoy metrics. HALBS needs **8 features per service node** sampled at **10-second resolution**.

#### Feature Vector (per service, per 10 s window)

| Index | Feature | Prometheus Query (PromQL) | Unit |
|---|---|---|---|
| 0 | `rps` — requests per second | `rate(istio_requests_total{reporter="destination"}[30s])` | req/s |
| 1 | `err_rate` — 5xx error ratio | `rate(istio_requests_total{response_code=~"5.."}[30s]) / rate(istio_requests_total[30s])` | ratio |
| 2 | `p50_lat` — median latency | `histogram_quantile(0.50, rate(istio_request_duration_milliseconds_bucket[30s]))` | ms |
| 3 | `p99_lat` — tail latency | `histogram_quantile(0.99, rate(istio_request_duration_milliseconds_bucket[30s]))` | ms |
| 4 | `cpu_util` — pod CPU utilisation | `rate(container_cpu_usage_seconds_total[30s]) / kube_pod_resource_limits{resource="cpu"}` | ratio |
| 5 | `mem_util` — pod memory utilisation | `container_memory_working_set_bytes / kube_pod_resource_limits{resource="memory"}` | ratio |
| 6 | `active_conns` — active TCP connections | `envoy_server_total_connections - envoy_server_parent_connections` | count |
| 7 | `queue_depth` — pending requests in Envoy | `envoy_http_downstream_rq_active` | count |

#### Prometheus Scrape Config

```yaml
# prometheus-additional-scrape.yaml
scrape_configs:
  - job_name: "istio-mesh"
    kubernetes_sd_configs:
      - role: pod
    relabel_configs:
      - source_labels: [__meta_kubernetes_pod_annotation_prometheus_io_scrape]
        action: keep
        regex: "true"
      - source_labels: [__meta_kubernetes_pod_annotation_prometheus_io_port]
        action: replace
        target_label: __address__
        regex: (.+)
        replacement: "${1}:15090"
    metrics_path: /stats/prometheus
    scrape_interval: 10s
```

### 1.2 Kafka Telemetry Bus

A lightweight **bridge** process queries Prometheus every 10 seconds and publishes snapshots to Kafka.

```
Topic: halbs.telemetry.raw          partitions: 12   retention: 48 h
Topic: halbs.telemetry.features     partitions: 12   retention: 7 d
Topic: halbs.actions.log            partitions: 6    retention: 30 d
```

#### Bridge Process (Python)

```python
"""halbs/data/prom_bridge.py — Prometheus → Kafka bridge."""
import time, json, os
from prometheus_api_client import PrometheusConnect
from kafka import KafkaProducer

PROM_URL  = os.environ["PROMETHEUS_URL"]       # e.g. http://prometheus:9090
KAFKA_BS  = os.environ["KAFKA_BOOTSTRAP"]       # e.g. kafka:9092
INTERVAL  = int(os.environ.get("SCRAPE_INTERVAL", "10"))

QUERIES = {
    "rps":          'rate(istio_requests_total{reporter="destination"}[30s])',
    "err_rate":     'rate(istio_requests_total{response_code=~"5.."}[30s]) / rate(istio_requests_total[30s])',
    "p50_lat":      'histogram_quantile(0.50, rate(istio_request_duration_milliseconds_bucket[30s]))',
    "p99_lat":      'histogram_quantile(0.99, rate(istio_request_duration_milliseconds_bucket[30s]))',
    "cpu_util":     'rate(container_cpu_usage_seconds_total[30s]) / kube_pod_resource_limits{resource="cpu"}',
    "mem_util":     'container_memory_working_set_bytes / kube_pod_resource_limits{resource="memory"}',
    "active_conns": 'envoy_server_total_connections - envoy_server_parent_connections',
    "queue_depth":  'envoy_http_downstream_rq_active',
}

prom = PrometheusConnect(url=PROM_URL, disable_ssl=True)
producer = KafkaProducer(
    bootstrap_servers=KAFKA_BS,
    value_serializer=lambda v: json.dumps(v).encode(),
)

def scrape_once() -> list[dict]:
    ts = time.time()
    records = {}                       # keyed by service name
    for feat, query in QUERIES.items():
        results = prom.custom_query(query)
        for r in results:
            svc = r["metric"].get("destination_service_name",
                                   r["metric"].get("pod", "unknown"))
            records.setdefault(svc, {"service": svc, "ts": ts})[feat] = float(r["value"][1])
    return list(records.values())

def main():
    while True:
        for rec in scrape_once():
            producer.send("halbs.telemetry.raw", value=rec)
        producer.flush()
        time.sleep(INTERVAL)

if __name__ == "__main__":
    main()
```

### 1.3 Building the Topology Graph

The service-dependency graph is reconstructed from Istio telemetry (`istio_requests_total` labels contain `source_workload` and `destination_workload`).

```python
"""halbs/data/graph_builder.py — Build PyG Data objects from telemetry."""
import torch
from torch_geometric.data import Data

def build_graph(service_features: dict[str, list[float]],
                edges: list[tuple[str, str]]) -> Data:
    """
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

    x = torch.tensor([service_features[n] for n in names], dtype=torch.float)  # [N, 8]

    src = [idx[e[0]] for e in edges if e[0] in idx and e[1] in idx]
    dst = [idx[e[1]] for e in edges if e[0] in idx and e[1] in idx]
    edge_index = torch.tensor([src, dst], dtype=torch.long)                    # [2, E]

    return Data(x=x, edge_index=edge_index, node_names=names)
```

### 1.4 Edge Discovery via PromQL

```python
"""halbs/data/edge_discovery.py — Discover service edges from Prometheus."""
from prometheus_api_client import PrometheusConnect

def discover_edges(prom: PrometheusConnect) -> list[tuple[str, str]]:
    """Query Istio metrics to find all (source, destination) service pairs."""
    results = prom.custom_query(
        'sum by (source_workload, destination_workload) '
        '(rate(istio_requests_total[5m]))'
    )
    edges = []
    for r in results:
        src = r["metric"].get("source_workload")
        dst = r["metric"].get("destination_workload")
        if src and dst and src != "unknown" and dst != "unknown":
            edges.append((src, dst))
    return edges
```

---

## 🧠 Phase 2 — ML Models

HALBS runs **three models in a cascade**:

```
Telemetry → [ST-GNN Anomaly Detector] → anomaly scores
         → [CNN-LSTM Forecaster]       → 5-min demand forecast (quantiles)
         → [PPO Agent]                 → (weight_vector, scale_action)
```

---

### 2.1 Model A — ST-GNN Anomaly Detector (GraphSAGE + GRU)

**Purpose:** Score each service node 0→1 for anomalous behaviour in the last 60 s window.

#### Architecture

```
Input: (batch, T=6, N, F=8)          # 6 timesteps × N nodes × 8 features
  │
  ├─ Per-timestep GraphSAGE (2 layers, hidden=64, aggr='mean')
  │     → (batch, T, N, 64)
  │
  ├─ Per-node GRU (input=64, hidden=128, num_layers=1)
  │     → (batch, N, 128)            # last hidden state
  │
  ├─ MLP head: Linear(128→64) → ReLU → Dropout(0.2) → Linear(64→1) → Sigmoid
  │     → (batch, N, 1)              # anomaly score per node
  │
  Loss: Binary Cross-Entropy (with label smoothing 0.05)
```

#### Training Script

```python
"""halbs/models/stgnn_train.py — Train the ST-GNN anomaly detector."""
import os, torch, mlflow
import torch.nn as nn
from torch_geometric.nn import SAGEConv
from torch_geometric.loader import DataLoader
from halbs.data.dataset import HALBSTemporalGraphDataset   # custom dataset

# ── Hyperparameters ──────────────────────────────────────────────
T             = 6          # temporal window (6 × 10 s = 60 s)
F_IN          = 8          # input features
HIDDEN_GNN    = 64
HIDDEN_GRU    = 128
LR            = 1e-3
EPOCHS        = 120
BATCH         = 32
LABEL_SMOOTH  = 0.05
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

class GraphSAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, out_dim, aggr="mean")
        self.conv2 = SAGEConv(out_dim, out_dim, aggr="mean")
        self.norm  = nn.LayerNorm(out_dim)

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        x = self.norm(torch.relu(self.conv2(x, edge_index)))
        return x

class STGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.sage  = GraphSAGELayer(F_IN, HIDDEN_GNN)
        self.gru   = nn.GRU(HIDDEN_GNN, HIDDEN_GRU, batch_first=True)
        self.head  = nn.Sequential(
            nn.Linear(HIDDEN_GRU, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1), nn.Sigmoid(),
        )

    def forward(self, x_seq, edge_index):
        """
        x_seq      : (T, N, F_IN)
        edge_index : (2, E)
        returns    : (N, 1)
        """
        gnn_out = []
        for t in range(x_seq.size(0)):
            gnn_out.append(self.sage(x_seq[t], edge_index))   # (N, HIDDEN_GNN)
        gnn_out = torch.stack(gnn_out, dim=1)                  # (N, T, HIDDEN_GNN)
        _, h_n = self.gru(gnn_out)                             # h_n: (1, N, HIDDEN_GRU)
        return self.head(h_n.squeeze(0))                       # (N, 1)

def smooth_labels(y, alpha=LABEL_SMOOTH):
    return y * (1 - alpha) + 0.5 * alpha

def train():
    mlflow.set_experiment("halbs-stgnn-anomaly")
    with mlflow.start_run():
        mlflow.log_params({"T": T, "hidden_gnn": HIDDEN_GNN, "hidden_gru": HIDDEN_GRU,
                           "lr": LR, "epochs": EPOCHS, "batch": BATCH})

        dataset = HALBSTemporalGraphDataset(root="data/processed", window=T)
        loader  = DataLoader(dataset, batch_size=BATCH, shuffle=True)

        model = STGNN().to(DEVICE)
        opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        loss_fn = nn.BCELoss()

        for epoch in range(EPOCHS):
            model.train()
            epoch_loss = 0
            for batch in loader:
                batch = batch.to(DEVICE)
                pred = model(batch.x_seq, batch.edge_index)
                target = smooth_labels(batch.y)
                loss = loss_fn(pred, target)
                opt.zero_grad(); loss.backward(); opt.step()
                epoch_loss += loss.item()
            sched.step()
            avg = epoch_loss / len(loader)
            mlflow.log_metric("train_loss", avg, step=epoch)
            if epoch % 10 == 0:
                print(f"Epoch {epoch:03d}  loss={avg:.4f}")

        mlflow.pytorch.log_model(model, "stgnn-anomaly")
        torch.save(model.state_dict(), "checkpoints/stgnn_anomaly.pt")
        print("✓ ST-GNN training complete")

if __name__ == "__main__":
    train()
```

**Training command:**
```bash
python -m halbs.models.stgnn_train
# or via Kubeflow:
kfp run submit --pipeline halbs-train --param model=stgnn --param epochs=120
```

---

### 2.2 Model B — CNN-LSTM Demand Forecaster (Quantile Regression)

**Purpose:** For each service, predict the `rps` at t+5 min as 3 quantiles (P10, P50, P90) to size HPA replicas.

#### Architecture

```
Input: (batch, T=30, F=8)            # 30 × 10 s = 5 min look-back per service
  │
  ├─ Conv1D block (3 layers):
  │     Conv1d(8→32, k=3, pad=1) → BN → ReLU
  │     Conv1d(32→64, k=3, pad=1) → BN → ReLU
  │     Conv1d(64→64, k=3, pad=1) → BN → ReLU    → (batch, 64, T)
  │
  ├─ Permute → (batch, T, 64) → LSTM(64→128, layers=2, dropout=0.2)
  │     → (batch, 128)               # last hidden
  │
  ├─ 3 × Linear(128→1)               # one head per quantile
  │     → (batch, 3)                  # [P10, P50, P90]
  │
  Loss: Pinball (quantile) loss, τ ∈ {0.10, 0.50, 0.90}
```

#### Pinball Loss

$$L_\tau(y, \hat{y}) = \frac{1}{N}\sum_{i=1}^{N}\max\bigl(\tau(y_i - \hat{y}_i),\;(\tau - 1)(y_i - \hat{y}_i)\bigr)$$

#### Training Script

```python
"""halbs/models/cnn_lstm_train.py — Train demand forecaster with quantile loss."""
import torch, torch.nn as nn, mlflow

QUANTILES = [0.10, 0.50, 0.90]
T_LOOK    = 30        # 30 × 10 s = 5 min look-back
F_IN      = 8
HORIZON   = 30        # predict 5 min ahead (30 steps)
LR        = 5e-4
EPOCHS    = 200
BATCH     = 64
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

class PinballLoss(nn.Module):
    def __init__(self, quantiles):
        super().__init__()
        self.quantiles = quantiles

    def forward(self, pred, target):
        """pred: (B, Q), target: (B, 1)"""
        losses = []
        for i, tau in enumerate(self.quantiles):
            err = target.squeeze(-1) - pred[:, i]
            losses.append(torch.max(tau * err, (tau - 1) * err).mean())
        return sum(losses) / len(losses)

class CNNLSTMForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(F_IN, 32, kernel_size=3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32,  64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64,  64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
        )
        self.lstm = nn.LSTM(64, 128, num_layers=2, batch_first=True, dropout=0.2)
        self.heads = nn.ModuleList([nn.Linear(128, 1) for _ in QUANTILES])

    def forward(self, x):
        """x: (B, T, F) → (B, Q)"""
        c = self.cnn(x.permute(0, 2, 1))    # (B, 64, T)
        c = c.permute(0, 2, 1)               # (B, T, 64)
        _, (h_n, _) = self.lstm(c)           # h_n: (2, B, 128)
        h = h_n[-1]                           # (B, 128)
        return torch.cat([head(h) for head in self.heads], dim=-1)  # (B, Q)

def train():
    mlflow.set_experiment("halbs-cnn-lstm-forecast")
    with mlflow.start_run():
        mlflow.log_params({"quantiles": QUANTILES, "lr": LR, "epochs": EPOCHS,
                           "T_look": T_LOOK, "horizon": HORIZON})

        # dataset = HALBSForecastDataset(...)
        # loader  = DataLoader(dataset, batch_size=BATCH, shuffle=True)

        model   = CNNLSTMForecaster().to(DEVICE)
        opt     = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        sched   = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR*10,
                                                       steps_per_epoch=100,  # placeholder
                                                       epochs=EPOCHS)
        loss_fn = PinballLoss(QUANTILES)

        for epoch in range(EPOCHS):
            model.train()
            epoch_loss = 0
            # for batch_x, batch_y in loader:
            #     pred = model(batch_x.to(DEVICE))
            #     loss = loss_fn(pred, batch_y.to(DEVICE))
            #     opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            #     epoch_loss += loss.item()
            if epoch % 20 == 0:
                print(f"Epoch {epoch:03d}")

        mlflow.pytorch.log_model(model, "cnn-lstm-forecaster")
        torch.save(model.state_dict(), "checkpoints/cnn_lstm_forecaster.pt")
        print("✓ CNN-LSTM forecaster training complete")

if __name__ == "__main__":
    train()
```

**Training command:**
```bash
python -m halbs.models.cnn_lstm_train
```

---

### 2.3 Model C — PPO Reinforcement Learning Agent

**Purpose:** Given anomaly scores + demand forecasts + current cluster state, output:
1. **Traffic weight vector** (Dirichlet-distributed, sums to 1.0 per upstream)
2. **Scale action** (Δ replicas ∈ {-2, -1, 0, +1, +2} per service)

#### Environment Spec

```
Observation space  (Box):
  Per service (N services, flattened):
    [8 features] + [anomaly_score] + [p10_forecast, p50_forecast, p90_forecast]
    + [current_replicas / max_replicas]    → 13 dims per service
  Total: N × 13  (padded to fixed N_MAX = 50)

Action space  (Box, continuous):
  Per service:
    weight ∈ [0, 1]     (softmax-normalised post-hoc)
    scale  ∈ [-1, 1]    (discretised to Δ ∈ {-2,-1,0,+1,+2})
  Total: N_MAX × 2
```

#### Reward Function

$$R_t = w_1 \cdot R_{\text{latency}} + w_2 \cdot R_{\text{error}} + w_3 \cdot R_{\text{cost}} + w_4 \cdot R_{\text{stability}}$$

| Term | Formula | Weight |
|---|---|---|
| $R_{\text{latency}}$ | $-\max(0,\; p99\_lat - \text{SLO}) / \text{SLO}$ | $w_1 = 0.40$ |
| $R_{\text{error}}$ | $-err\_rate \times 10$ | $w_2 = 0.25$ |
| $R_{\text{cost}}$ | $-\sum \text{replicas}_i / \sum \text{max\_replicas}_i$ | $w_3 = 0.20$ |
| $R_{\text{stability}}$ | $-\lVert \mathbf{a}_t - \mathbf{a}_{t-1} \rVert_2$ (action smoothness) | $w_4 = 0.15$ |

#### Training Script

```python
"""halbs/models/ppo_train.py — Train PPO agent for load-balancing decisions."""
import gymnasium as gym
import numpy as np
import torch, mlflow
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback

N_MAX = 50          # max services (padded)
OBS_DIM = 13        # features per service
ACT_DIM = 2         # (weight, scale) per service

# ── Reward weights ───────────────────────────────────────────────
W_LATENCY   = 0.40
W_ERROR     = 0.25
W_COST      = 0.20
W_STABILITY = 0.15
SLO_P99_MS  = 200.0

class HALBSEnv(gym.Env):
    """Simulated HALBS environment for PPO training."""
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(N_MAX * OBS_DIM,), dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(N_MAX * ACT_DIM,), dtype=np.float32,
        )
        self.prev_action = np.zeros(N_MAX * ACT_DIM, dtype=np.float32)
        self.step_count = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = self.np_random.uniform(-0.5, 0.5,
                                             size=(N_MAX * OBS_DIM,)).astype(np.float32)
        self.prev_action = np.zeros(N_MAX * ACT_DIM, dtype=np.float32)
        self.step_count = 0
        return self.state, {}

    def step(self, action):
        self.step_count += 1
        # ── simulate environment response ──
        p99_lat   = max(0, 150 + 100 * float(self.state[3]))       # crude sim
        err_rate  = max(0, float(self.state[1]))
        replicas  = abs(float(self.state[12])) * N_MAX
        max_reps  = N_MAX

        r_lat     = -max(0.0, p99_lat - SLO_P99_MS) / SLO_P99_MS
        r_err     = -err_rate * 10.0
        r_cost    = -replicas / max_reps
        r_stab    = -float(np.linalg.norm(action - self.prev_action))

        reward = (W_LATENCY * r_lat + W_ERROR * r_err +
                  W_COST * r_cost + W_STABILITY * r_stab)

        self.prev_action = action.copy()
        self.state = self.np_random.uniform(-0.5, 0.5,
                                             size=(N_MAX * OBS_DIM,)).astype(np.float32)
        terminated = self.step_count >= 500
        return self.state, float(reward), terminated, False, {}

def train():
    mlflow.set_experiment("halbs-ppo-agent")
    with mlflow.start_run():
        mlflow.log_params({
            "w_latency": W_LATENCY, "w_error": W_ERROR,
            "w_cost": W_COST, "w_stability": W_STABILITY,
            "n_max": N_MAX, "slo_p99": SLO_P99_MS,
        })

        env = DummyVecEnv([lambda: HALBSEnv()])
        eval_env = DummyVecEnv([lambda: HALBSEnv()])

        model = PPO(
            "MlpPolicy", env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            verbose=1,
            device="auto",
            policy_kwargs=dict(
                net_arch=dict(pi=[256, 256], vf=[256, 256]),
                activation_fn=torch.nn.ReLU,
            ),
        )

        eval_cb = EvalCallback(eval_env, eval_freq=10_000,
                                best_model_save_path="checkpoints/ppo_best/")

        model.learn(total_timesteps=2_000_000, callback=eval_cb)
        model.save("checkpoints/ppo_halbs")
        mlflow.log_artifact("checkpoints/ppo_halbs.zip")
        print("✓ PPO training complete")

if __name__ == "__main__":
    train()
```

**Training command:**
```bash
python -m halbs.models.ppo_train
# or with GPU allocation:
CUDA_VISIBLE_DEVICES=0 python -m halbs.models.ppo_train
```

---

## 🚀 Phase 3 — Deployment

### 3.1 Kubernetes Namespace & RBAC

```yaml
# deploy/00-namespace.yaml
apiVersion: v1
kind: Namespace
metadata:
  name: halbs-system
  labels:
    istio-injection: enabled
---
# deploy/01-rbac.yaml
apiVersion: v1
kind: ServiceAccount
metadata:
  name: halbs-controller
  namespace: halbs-system
---
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRole
metadata:
  name: halbs-controller-role
rules:
  # Read pods, services, deployments
  - apiGroups: ["", "apps"]
    resources: ["pods", "services", "deployments", "replicasets"]
    verbs: ["get", "list", "watch"]
  # HPA scale override
  - apiGroups: ["apps"]
    resources: ["deployments/scale"]
    verbs: ["get", "update", "patch"]
  - apiGroups: ["autoscaling"]
    resources: ["horizontalpodautoscalers"]
    verbs: ["get", "list", "update", "patch"]
  # Istio VirtualService patching
  - apiGroups: ["networking.istio.io"]
    resources: ["virtualservices"]
    verbs: ["get", "list", "update", "patch"]
  # Read Prometheus data (optional, if using in-cluster api)
  - apiGroups: ["monitoring.coreos.com"]
    resources: ["prometheuses", "servicemonitors"]
    verbs: ["get", "list"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRoleBinding
metadata:
  name: halbs-controller-binding
subjects:
  - kind: ServiceAccount
    name: halbs-controller
    namespace: halbs-system
roleRef:
  kind: ClusterRole
  name: halbs-controller-role
  apiGroup: rbac.authorization.k8s.io
```

### 3.2 HALBS Controller Deployment

```yaml
# deploy/02-controller.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: halbs-controller
  namespace: halbs-system
  labels:
    app: halbs-controller
spec:
  replicas: 2                         # HA pair (leader election)
  selector:
    matchLabels:
      app: halbs-controller
  template:
    metadata:
      labels:
        app: halbs-controller
      annotations:
        prometheus.io/scrape: "true"
        prometheus.io/port: "8080"
    spec:
      serviceAccountName: halbs-controller
      containers:
        - name: controller
          image: halbs/controller:latest
          ports:
            - containerPort: 8080
              name: metrics
            - containerPort: 8081
              name: health
          env:
            - name: PROMETHEUS_URL
              value: "http://prometheus.monitoring.svc:9090"
            - name: KAFKA_BOOTSTRAP
              value: "kafka.halbs-system.svc:9092"
            - name: REDIS_URL
              value: "redis://redis.halbs-system.svc:6379"
            - name: MLFLOW_TRACKING_URI
              value: "http://mlflow.halbs-system.svc:5000"
            - name: REACTIVE_INTERVAL_SEC
              value: "30"
            - name: PROACTIVE_INTERVAL_SEC
              value: "300"
            - name: LOG_LEVEL
              value: "INFO"
          resources:
            requests:
              cpu: "500m"
              memory: "1Gi"
            limits:
              cpu: "2"
              memory: "4Gi"
              nvidia.com/gpu: "1"          # optional: GPU for inference
          readinessProbe:
            httpGet: { path: /healthz, port: 8081 }
            periodSeconds: 10
          livenessProbe:
            httpGet: { path: /healthz, port: 8081 }
            periodSeconds: 30
      tolerations:
        - key: "nvidia.com/gpu"
          operator: "Exists"
          effect: "NoSchedule"
```

### 3.3 Istio VirtualService Patching (via K8s API)

```python
"""halbs/actuators/istio_patch.py — Patch Istio VirtualService weights."""
import logging
from kubernetes import client, config

logger = logging.getLogger(__name__)

def patch_virtual_service(vs_name: str, namespace: str,
                          weights: dict[str, int]) -> None:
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
        group="networking.istio.io", version="v1beta1",
        namespace=namespace, plural="virtualservices", name=vs_name,
    )

    # Update the first HTTP route's destination weights
    route = vs["spec"]["http"][0]["route"]
    for dest in route:
        subset = dest["destination"].get("subset", dest["destination"]["host"])
        if subset in weights:
            dest["weight"] = weights[subset]

    api.patch_namespaced_custom_object(
        group="networking.istio.io", version="v1beta1",
        namespace=namespace, plural="virtualservices", name=vs_name,
        body=vs,
    )
    logger.info("Patched VirtualService %s/%s → %s", namespace, vs_name, weights)
```

### 3.4 HPA Override via Scale Sub-resource

```python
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
```

### 3.5 Example Istio VirtualService (managed by HALBS)

```yaml
# deploy/03-virtualservice.yaml
apiVersion: networking.istio.io/v1beta1
kind: VirtualService
metadata:
  name: frontend
  namespace: production
  labels:
    halbs.io/managed: "true"           # HALBS only touches labelled VS
spec:
  hosts:
    - frontend.production.svc.cluster.local
  http:
    - route:
        - destination:
            host: frontend
            subset: stable
          weight: 80                    # ← HALBS patches this
        - destination:
            host: frontend
            subset: canary
          weight: 20                    # ← HALBS patches this
```

---

## 🔁 Phase 4 — Control Loop

### 4.1 Redis Key Schema

```
halbs:features:{service}              → JSON, latest 8-feature vector, TTL 120 s
halbs:anomaly:{service}               → float, latest anomaly score, TTL 120 s
halbs:forecast:{service}              → JSON {p10, p50, p90}, TTL 600 s
halbs:weights:{virtualservice}        → JSON {subset: weight}, TTL 120 s
halbs:replicas:{deployment}           → int, current desired replicas, TTL 600 s
halbs:lock:reactive                   → leader lock, TTL 45 s
halbs:lock:proactive                  → leader lock, TTL 360 s
halbs:action_log                      → Redis Stream, action audit trail
halbs:cooldown:{service}              → TTL-based cooldown flag, TTL = cooldown period
```

### 4.2 Reactive Loop (every 30 seconds)

```
┌─────────────────────────────────────────────────────────────────┐
│                     REACTIVE LOOP (30 s)                        │
│                                                                 │
│  1. ACQUIRE halbs:lock:reactive (SET NX EX 45)                  │
│     └─ if fail → skip (another replica is leader)               │
│                                                                 │
│  2. FETCH features from Redis for all services                  │
│     └─ halbs:features:{svc} for each svc                        │
│                                                                 │
│  3. BUILD graph (edge_discovery + graph_builder)                 │
│                                                                 │
│  4. RUN ST-GNN → anomaly_scores[svc] ∈ [0, 1]                  │
│     └─ WRITE halbs:anomaly:{svc} for each                       │
│                                                                 │
│  5. IF any anomaly_score > 0.7:                                 │
│     a. CONSTRUCT PPO observation vector                         │
│     b. RUN PPO agent → raw_weights[], raw_scale[]               │
│     c. NORMALISE weights (softmax → ×100 → round to ints)      │
│     d. SAFETY CHECK:                                            │
│        - No service gets weight < 5 (prevent blackhole)         │
│        - Weights sum to 100                                     │
│     e. PATCH Istio VirtualService(s) via istio_patch            │
│     f. WRITE halbs:weights:{vs} to Redis                        │
│     g. LOG action to halbs:action_log stream                    │
│                                                                 │
│  6. RELEASE lock (DEL halbs:lock:reactive)                      │
│                                                                 │
│  7. PUBLISH metrics to /metrics endpoint:                       │
│     halbs_loop_duration_seconds{loop="reactive"}                │
│     halbs_anomaly_score{service=...}                            │
│     halbs_action_taken{type="weight_patch"}                     │
└─────────────────────────────────────────────────────────────────┘
```

#### Pseudocode

```python
"""halbs/loops/reactive.py — 30-second reactive control loop."""
import time, json, logging
import redis, torch
import numpy as np

logger = logging.getLogger(__name__)

ANOMALY_THRESHOLD = 0.70
MIN_WEIGHT        = 5          # percent — prevent blackholing

def reactive_tick(r: redis.Redis, stgnn, ppo_agent, graph_builder, edge_discoverer,
                  prom, istio_patcher) -> dict:
    """Single tick of the reactive loop. Returns action summary."""
    # ── 1. Leader election ──
    if not r.set("halbs:lock:reactive", "1", nx=True, ex=45):
        return {"status": "skipped", "reason": "not_leader"}

    try:
        t0 = time.monotonic()

        # ── 2. Fetch features ──
        services = [k.decode().split(":")[-1]
                    for k in r.scan_iter("halbs:features:*")]
        features = {}
        for svc in services:
            raw = r.get(f"halbs:features:{svc}")
            if raw:
                features[svc] = json.loads(raw)

        if not features:
            return {"status": "no_data"}

        # ── 3. Build graph ──
        edges = edge_discoverer.discover_edges(prom)
        graph = graph_builder.build_graph(
            {s: list(f.values()) for s, f in features.items()}, edges,
        )

        # ── 4. Anomaly detection ──
        with torch.no_grad():
            scores = stgnn(graph.x_seq, graph.edge_index).squeeze(-1)
        for i, svc in enumerate(graph.node_names):
            score = float(scores[i])
            r.set(f"halbs:anomaly:{svc}", str(score), ex=120)

        # ── 5. Act if anomalous ──
        hot = [(svc, float(scores[i]))
               for i, svc in enumerate(graph.node_names)
               if float(scores[i]) > ANOMALY_THRESHOLD]

        action_summary = {"anomalies": len(hot), "actions": []}

        if hot:
            # Build PPO observation
            obs = _build_ppo_obs(features, scores, graph.node_names, r)
            raw_action, _ = ppo_agent.predict(obs, deterministic=True)

            # Decode + safety-check weights
            weights = _decode_weights(raw_action, graph.node_names)
            weights = _enforce_safety(weights)

            # Patch each managed VirtualService
            for vs_name, ws in weights.items():
                istio_patcher.patch_virtual_service(vs_name, "production", ws)
                r.set(f"halbs:weights:{vs_name}", json.dumps(ws), ex=120)
                action_summary["actions"].append({"vs": vs_name, "weights": ws})

            # Audit log
            r.xadd("halbs:action_log", {"type": "weight_patch",
                                         "data": json.dumps(action_summary),
                                         "ts": str(time.time())})

        elapsed = time.monotonic() - t0
        action_summary["elapsed_s"] = round(elapsed, 3)
        return action_summary

    finally:
        r.delete("halbs:lock:reactive")


def _decode_weights(raw_action: np.ndarray, services: list[str]) -> dict:
    """Convert PPO output to {vs_name: {subset: weight_int}}."""
    n = len(services)
    raw = raw_action[:n]                     # first N values are weights
    exp = np.exp(raw - np.max(raw))          # softmax
    probs = exp / exp.sum()
    int_weights = np.round(probs * 100).astype(int)
    # Fix rounding so they sum to exactly 100
    diff = 100 - int_weights.sum()
    int_weights[np.argmax(int_weights)] += diff
    return {"frontend": {svc: int(w) for svc, w in zip(services, int_weights)}}


def _enforce_safety(weights: dict) -> dict:
    """Ensure no service gets < MIN_WEIGHT % traffic."""
    for vs, ws in weights.items():
        for svc in ws:
            if ws[svc] < MIN_WEIGHT:
                ws[svc] = MIN_WEIGHT
        # Re-normalise to 100
        total = sum(ws.values())
        if total != 100:
            biggest = max(ws, key=ws.get)
            ws[biggest] += 100 - total
    return weights


def _build_ppo_obs(features, scores, services, r):
    """Assemble the flat observation vector for the PPO agent."""
    obs = []
    for i, svc in enumerate(services):
        feat = list(features.get(svc, {}).values())[:8]
        feat += [0.0] * (8 - len(feat))                      # pad to 8
        anom  = float(scores[i]) if i < len(scores) else 0.0
        fc    = json.loads(r.get(f"halbs:forecast:{svc}") or '{"p10":0,"p50":0,"p90":0}')
        rep   = float(r.get(f"halbs:replicas:{svc}") or 1)
        obs.extend(feat + [anom, fc["p10"], fc["p50"], fc["p90"], rep / 50.0])
    # Pad to N_MAX=50 services
    obs += [0.0] * (50 * 13 - len(obs))
    return np.array(obs[:50 * 13], dtype=np.float32)
```

### 4.3 Proactive Loop (every 5 minutes)

```
┌─────────────────────────────────────────────────────────────────┐
│                    PROACTIVE LOOP (5 min)                        │
│                                                                 │
│  1. ACQUIRE halbs:lock:proactive (SET NX EX 360)                │
│     └─ if fail → skip                                           │
│                                                                 │
│  2. For each service:                                           │
│     a. FETCH last 5 min of features from Kafka                  │
│        (topic: halbs.telemetry.features, 30 records)            │
│     b. RUN CNN-LSTM forecaster → (P10, P50, P90) for rps       │
│     c. WRITE halbs:forecast:{svc} with TTL 600 s               │
│                                                                 │
│  3. COMPUTE desired replicas per service:                       │
│     desired = ceil(P90_rps / rps_per_pod) + 1                   │
│     clamp(MIN_REPLICAS, MAX_REPLICAS)                           │
│                                                                 │
│  4. COMPARE desired vs. current replicas:                       │
│     IF |desired - current| ≥ 2  AND  no cooldown active:        │
│        a. CALL scale_deployment(svc, namespace, desired)        │
│        b. SET halbs:cooldown:{svc} with TTL 120 s               │
│        c. WRITE halbs:replicas:{svc}                            │
│        d. LOG to halbs:action_log                               │
│                                                                 │
│  5. RELEASE lock                                                │
│                                                                 │
│  6. PUBLISH metrics:                                            │
│     halbs_forecast_rps{service=..., quantile="p50|p90"}         │
│     halbs_desired_replicas{service=...}                         │
│     halbs_scale_action{service=...}                             │
└─────────────────────────────────────────────────────────────────┘
```

#### Pseudocode

```python
"""halbs/loops/proactive.py — 5-minute proactive scaling loop."""
import time, json, math, logging
import redis, torch
import numpy as np

logger = logging.getLogger(__name__)

RPS_PER_POD   = 500        # baseline: each pod handles ~500 rps
MIN_REPLICAS  = 2
MAX_REPLICAS  = 50
SCALE_DEADBAND = 2         # only act if delta ≥ 2 replicas
COOLDOWN_SEC   = 120

def proactive_tick(r: redis.Redis, forecaster, kafka_consumer,
                   scaler) -> dict:
    """Single tick of the proactive loop."""
    if not r.set("halbs:lock:proactive", "1", nx=True, ex=360):
        return {"status": "skipped", "reason": "not_leader"}

    try:
        t0 = time.monotonic()
        summary = {"forecasts": [], "scale_actions": []}

        services = [k.decode().split(":")[-1]
                    for k in r.scan_iter("halbs:features:*")]

        for svc in services:
            # ── 2a. Get last 30 records (5 min) from Kafka ──
            records = _fetch_kafka_window(kafka_consumer, svc, window=30)
            if len(records) < 10:
                continue

            # ── 2b. Forecast ──
            x = torch.tensor([records], dtype=torch.float32)   # (1, T, 8)
            with torch.no_grad():
                pred = forecaster(x)                           # (1, 3) → [p10, p50, p90]
            p10, p50, p90 = float(pred[0][0]), float(pred[0][1]), float(pred[0][2])
            r.set(f"halbs:forecast:{svc}", json.dumps({"p10": p10, "p50": p50, "p90": p90}), ex=600)
            summary["forecasts"].append({"svc": svc, "p50": p50, "p90": p90})

            # ── 3. Compute desired replicas ──
            desired = math.ceil(p90 / RPS_PER_POD) + 1
            desired = max(MIN_REPLICAS, min(MAX_REPLICAS, desired))

            current = int(r.get(f"halbs:replicas:{svc}") or MIN_REPLICAS)

            # ── 4. Scale if needed ──
            if abs(desired - current) >= SCALE_DEADBAND:
                if not r.exists(f"halbs:cooldown:{svc}"):
                    actual = scaler.scale_deployment(svc, "production", desired)
                    r.set(f"halbs:cooldown:{svc}", "1", ex=COOLDOWN_SEC)
                    r.set(f"halbs:replicas:{svc}", str(actual), ex=600)
                    r.xadd("halbs:action_log", {
                        "type": "scale",
                        "service": svc,
                        "from": str(current),
                        "to": str(actual),
                        "ts": str(time.time()),
                    })
                    summary["scale_actions"].append({
                        "svc": svc, "from": current, "to": actual,
                    })

        summary["elapsed_s"] = round(time.monotonic() - t0, 3)
        return summary

    finally:
        r.delete("halbs:lock:proactive")


def _fetch_kafka_window(consumer, service, window=30) -> list[list[float]]:
    """Fetch the last `window` feature vectors for a service from Kafka."""
    # Implementation depends on your Kafka consumer setup
    # Returns list of 8-element float lists
    return []
```

### 4.4 Main Loop Orchestrator

```python
"""halbs/main.py — HALBS controller entrypoint."""
import time, threading, logging, os
from halbs.loops.reactive import reactive_tick
from halbs.loops.proactive import proactive_tick

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger("halbs")

REACTIVE_INTERVAL  = int(os.environ.get("REACTIVE_INTERVAL_SEC", "30"))
PROACTIVE_INTERVAL = int(os.environ.get("PROACTIVE_INTERVAL_SEC", "300"))

def loop(name, interval, tick_fn, *args):
    while True:
        try:
            result = tick_fn(*args)
            logger.info("[%s] %s", name, result)
        except Exception:
            logger.exception("[%s] tick failed", name)
        time.sleep(interval)

def main():
    # ... initialise Redis, models, Kafka, Prometheus clients ...
    t_reactive  = threading.Thread(target=loop, args=("reactive", REACTIVE_INTERVAL, reactive_tick, ...),
                                    daemon=True)
    t_proactive = threading.Thread(target=loop, args=("proactive", PROACTIVE_INTERVAL, proactive_tick, ...),
                                    daemon=True)
    t_reactive.start()
    t_proactive.start()
    logger.info("HALBS controller started")
    t_reactive.join()

if __name__ == "__main__":
    main()
```

---

## 📊 Phase 5 — Monitoring, Alerting & Continuous Learning

### 5.1 Prometheus Alert Rules

```yaml
# deploy/04-alert-rules.yaml
apiVersion: monitoring.coreos.com/v1
kind: PrometheusRule
metadata:
  name: halbs-alerts
  namespace: halbs-system
spec:
  groups:
    - name: halbs.rules
      interval: 30s
      rules:
        # ── Controller health ──
        - alert: HALBSControllerDown
          expr: up{job="halbs-controller"} == 0
          for: 2m
          labels: { severity: critical }
          annotations:
            summary: "HALBS controller is down"

        - alert: HALBSReactiveLoopSlow
          expr: halbs_loop_duration_seconds{loop="reactive"} > 10
          for: 3m
          labels: { severity: warning }
          annotations:
            summary: "Reactive loop taking > 10s (target: < 5s)"

        - alert: HALBSProactiveLoopSlow
          expr: halbs_loop_duration_seconds{loop="proactive"} > 60
          for: 5m
          labels: { severity: warning }
          annotations:
            summary: "Proactive loop taking > 60s"

        # ── Model quality ──
        - alert: HALBSAnomalyModelStale
          expr: time() - halbs_model_last_inference_ts{model="stgnn"} > 120
          for: 2m
          labels: { severity: critical }
          annotations:
            summary: "ST-GNN model hasn't run inference in 2+ minutes"

        - alert: HALBSHighAnomalyRate
          expr: avg(halbs_anomaly_score) > 0.6
          for: 5m
          labels: { severity: warning }
          annotations:
            summary: "Cluster-wide average anomaly score > 0.6 for 5 min"

        - alert: HALBSForecastDrift
          expr: |
            abs(halbs_forecast_rps{quantile="p50"} - rate(istio_requests_total[5m]))
            / (rate(istio_requests_total[5m]) + 1) > 0.30
          for: 15m
          labels: { severity: warning }
          annotations:
            summary: "Forecast drift > 30% for 15 minutes — retrain may be needed"

        # ── Safety ──
        - alert: HALBSBlackholeRisk
          expr: halbs_weight_percent < 3
          for: 1m
          labels: { severity: critical }
          annotations:
            summary: "A service is receiving < 3% traffic — possible blackhole"

        - alert: HALBSScaleFlapping
          expr: changes(halbs_desired_replicas[10m]) > 4
          for: 5m
          labels: { severity: warning }
          annotations:
            summary: "Service is being scaled >4 times in 10 min — flapping"
```

### 5.2 Grafana Dashboards

#### Dashboard: HALBS Overview

**Panels (suggested layout — 4 × 3 grid):**

| Row | Panel | Query | Viz |
|---|---|---|---|
| 1 | Reactive Loop Latency | `halbs_loop_duration_seconds{loop="reactive"}` | Time series |
| 1 | Proactive Loop Latency | `halbs_loop_duration_seconds{loop="proactive"}` | Time series |
| 1 | Actions/min | `rate(halbs_action_taken_total[5m]) * 60` | Stat |
| 1 | Controller Status | `up{job="halbs-controller"}` | Status map |
| 2 | Anomaly Scores by Service | `halbs_anomaly_score` | Heatmap |
| 2 | Forecast vs Actual RPS | `halbs_forecast_rps{quantile="p50"}` overlay `rate(istio_requests_total[1m])` | Time series |
| 2 | Forecast Error (MAPE) | custom recording rule | Gauge |
| 3 | Traffic Weights | `halbs_weight_percent` | Stacked area |
| 3 | Replica Counts | `halbs_desired_replicas` vs `kube_deployment_status_replicas` | Time series |
| 3 | Cost Proxy | `sum(kube_pod_resource_requests{resource="cpu"})` | Time series |
| 4 | P99 Latency vs SLO | `histogram_quantile(0.99, ...)` with SLO line | Time series |
| 4 | Error Rate | `sum(rate(istio_requests_total{response_code=~"5.."}[5m]))` | Time series |

```json
{
  "dashboard": {
    "title": "HALBS — Hybrid Adaptive Load Balancer",
    "uid": "halbs-overview",
    "tags": ["halbs", "ml", "load-balancing"],
    "timezone": "utc",
    "refresh": "30s",
    "panels": [
      {
        "title": "Reactive Loop Duration",
        "type": "timeseries",
        "gridPos": {"h": 8, "w": 6, "x": 0, "y": 0},
        "targets": [{"expr": "halbs_loop_duration_seconds{loop=\"reactive\"}", "legendFormat": "{{pod}}"}],
        "fieldConfig": {"defaults": {"unit": "s", "thresholds": {"steps": [{"value": 5, "color": "yellow"}, {"value": 10, "color": "red"}]}}}
      },
      {
        "title": "Anomaly Scores",
        "type": "heatmap",
        "gridPos": {"h": 8, "w": 12, "x": 6, "y": 0},
        "targets": [{"expr": "halbs_anomaly_score", "legendFormat": "{{service}}"}]
      },
      {
        "title": "Traffic Weight Distribution",
        "type": "timeseries",
        "gridPos": {"h": 8, "w": 12, "x": 0, "y": 8},
        "targets": [{"expr": "halbs_weight_percent", "legendFormat": "{{service}}/{{subset}}"}],
        "fieldConfig": {"defaults": {"custom": {"stacking": {"mode": "percent"}}}}
      },
      {
        "title": "Forecast vs Actual RPS",
        "type": "timeseries",
        "gridPos": {"h": 8, "w": 12, "x": 12, "y": 8},
        "targets": [
          {"expr": "halbs_forecast_rps{quantile=\"p50\"}", "legendFormat": "forecast-p50-{{service}}"},
          {"expr": "rate(istio_requests_total{reporter=\"destination\"}[1m])", "legendFormat": "actual-{{destination_service_name}}"}
        ]
      }
    ]
  }
}
```

### 5.3 Kubeflow Continuous Learning Pipeline

```yaml
# deploy/05-kubeflow-pipeline.yaml
apiVersion: argoproj.io/v1alpha1
kind: CronWorkflow
metadata:
  name: halbs-retrain-weekly
  namespace: halbs-system
spec:
  schedule: "0 2 * * 0"                # every Sunday 02:00 UTC
  concurrencyPolicy: Forbid
  workflowSpec:
    entrypoint: retrain-pipeline
    templates:
      - name: retrain-pipeline
        steps:
          - - name: export-data
              template: export-training-data
          - - name: train-stgnn
              template: train-model
              arguments:
                parameters: [{name: model, value: "stgnn"}]
            - name: train-forecaster
              template: train-model
              arguments:
                parameters: [{name: model, value: "cnn-lstm"}]
          - - name: evaluate
              template: evaluate-models
          - - name: promote
              template: promote-if-better

      - name: export-training-data
        container:
          image: halbs/data-tools:latest
          command: [python, -m, halbs.data.export_training_set]
          env:
            - {name: KAFKA_BOOTSTRAP, value: "kafka.halbs-system.svc:9092"}
            - {name: OUTPUT_PATH, value: "/data/training"}
          volumeMounts:
            - {name: data-vol, mountPath: /data}
        volumes:
          - name: data-vol
            persistentVolumeClaim: {claimName: halbs-training-data}

      - name: train-model
        inputs:
          parameters: [{name: model}]
        container:
          image: halbs/trainer:latest
          command: [python, -m, "halbs.models.{{inputs.parameters.model}}_train"]
          env:
            - {name: MLFLOW_TRACKING_URI, value: "http://mlflow.halbs-system.svc:5000"}
            - {name: DATA_PATH, value: "/data/training"}
          resources:
            limits:
              nvidia.com/gpu: "1"
              memory: "16Gi"
          volumeMounts:
            - {name: data-vol, mountPath: /data}

      - name: evaluate-models
        container:
          image: halbs/trainer:latest
          command: [python, -m, halbs.models.evaluate]
          env:
            - {name: MLFLOW_TRACKING_URI, value: "http://mlflow.halbs-system.svc:5000"}

      - name: promote-if-better
        container:
          image: halbs/trainer:latest
          command: [python, -m, halbs.models.promote]
          # Promotes to MLflow "Production" stage only if eval metrics improve
```

### 5.4 Weekly KPI Targets

| KPI | Target | Measurement | Alert If |
|---|---|---|---|
| **P99 Latency** | ≤ 200 ms (user-facing services) | `histogram_quantile(0.99, ...)` | > 200 ms for 5 min |
| **Error Rate** | ≤ 0.1 % | 5xx / total | > 0.5 % for 5 min |
| **Forecast MAPE** | ≤ 3 % on 5-min horizon | `abs(forecast - actual) / actual` | > 10 % for 15 min |
| **Anomaly Detection Latency** | ≤ 5 s from onset to alert | `halbs_loop_duration + detection_time` | > 10 s |
| **Action Latency** | ≤ 2 s from decision to Istio patch applied | `halbs_action_latency_seconds` | > 5 s |
| **Cost Reduction** | ≥ 15 % vs. static baseline | `(baseline_cpu - actual_cpu) / baseline_cpu` | < 10 % (review) |
| **Unsafe Actions** | 0 | blackhole events + under-min-replica events | Any > 0 |
| **Model Staleness** | Retrained ≤ 7 days ago | `time() - halbs_model_last_train_ts` | > 10 days |
| **Loop Success Rate** | ≥ 99.5 % | `success / (success + error)` | < 98 % |

### 5.5 Weekly Report Template (Auto-generated)

```
╔══════════════════════════════════════════════════════════════╗
║                  HALBS WEEKLY REPORT                         ║
║                  Week of YYYY-MM-DD                          ║
╠══════════════════════════════════════════════════════════════╣
║ P99 latency (avg / max) ........ XXX ms / XXX ms   [✓/✗]   ║
║ Error rate (avg) ............... X.XX %             [✓/✗]   ║
║ Forecast MAPE .................. X.X %              [✓/✗]   ║
║ Reactive loops run ............. XXXXX                       ║
║ Proactive loops run ............ XXXX                        ║
║ Weight patches applied ......... XXXX                        ║
║ Scale actions taken ............ XXX                         ║
║ Unsafe actions ................. 0                  [✓/✗]   ║
║ Cost vs. baseline .............. -XX.X %            [✓/✗]   ║
║ Model last retrained .......... YYYY-MM-DD         [✓/✗]   ║
║ Loop success rate .............. XX.XX %            [✓/✗]   ║
╚══════════════════════════════════════════════════════════════╝
```

---

## Appendix A — File Structure

```
halbs/
├── data/
│   ├── prom_bridge.py              # Prometheus → Kafka bridge
│   ├── graph_builder.py            # Build PyG Data objects
│   ├── edge_discovery.py           # Discover service edges
│   ├── dataset.py                  # PyTorch dataset classes
│   └── export_training_set.py      # Export Kafka → training files
├── models/
│   ├── stgnn_train.py              # ST-GNN anomaly detector training
│   ├── cnn_lstm_train.py           # CNN-LSTM forecaster training
│   ├── ppo_train.py                # PPO RL agent training
│   ├── evaluate.py                 # Cross-model evaluation
│   └── promote.py                  # MLflow model promotion
├── actuators/
│   ├── istio_patch.py              # Istio VirtualService patcher
│   └── hpa_override.py            # HPA Scale API client
├── loops/
│   ├── reactive.py                 # 30-second reactive loop
│   └── proactive.py                # 5-minute proactive loop
├── main.py                         # Controller entrypoint
├── requirements.txt
└── Dockerfile
deploy/
├── 00-namespace.yaml
├── 01-rbac.yaml
├── 02-controller.yaml
├── 03-virtualservice.yaml
├── 04-alert-rules.yaml
├── 05-kubeflow-pipeline.yaml
└── grafana/
    └── halbs-overview.json
```

## Appendix B — Requirements

```
# requirements.txt
torch>=2.2
torch-geometric>=2.5
stable-baselines3>=2.2
gymnasium>=0.29
prometheus-api-client>=0.5
kafka-python>=2.0
redis>=5.0
kubernetes>=28.0
mlflow>=2.11
numpy>=1.26
```
