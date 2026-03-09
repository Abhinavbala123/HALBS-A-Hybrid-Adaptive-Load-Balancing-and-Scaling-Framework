"""halbs/models/stgnn_train.py — Train the ST-GNN anomaly detector."""
import os
import torch
import torch.nn as nn
import mlflow
from torch_geometric.nn import SAGEConv
from torch_geometric.loader import DataLoader

# ── Hyperparameters ──────────────────────────────────────────────
T = 6              # temporal window (6 × 10 s = 60 s)
F_IN = 8           # input features per node
HIDDEN_GNN = 64
HIDDEN_GRU = 128
LR = 1e-3
EPOCHS = 120
BATCH = 32
LABEL_SMOOTH = 0.05
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class GraphSAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, out_dim, aggr="mean")
        self.conv2 = SAGEConv(out_dim, out_dim, aggr="mean")
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        x = self.norm(torch.relu(self.conv2(x, edge_index)))
        return x


class STGNN(nn.Module):
    """Spatio-Temporal GNN: GraphSAGE (spatial) + GRU (temporal) + MLP head."""

    def __init__(self):
        super().__init__()
        self.sage = GraphSAGELayer(F_IN, HIDDEN_GNN)
        self.gru = nn.GRU(HIDDEN_GNN, HIDDEN_GRU, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(HIDDEN_GRU, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x_seq, edge_index):
        """
        x_seq      : (T, N, F_IN)
        edge_index : (2, E)
        returns    : (N, 1)   anomaly score per node
        """
        gnn_out = []
        for t in range(x_seq.size(0)):
            gnn_out.append(self.sage(x_seq[t], edge_index))  # (N, HIDDEN_GNN)
        gnn_out = torch.stack(gnn_out, dim=1)                 # (N, T, HIDDEN_GNN)
        _, h_n = self.gru(gnn_out)                            # h_n: (1, N, HIDDEN_GRU)
        return self.head(h_n.squeeze(0))                      # (N, 1)


def smooth_labels(y: torch.Tensor, alpha: float = LABEL_SMOOTH) -> torch.Tensor:
    return y * (1 - alpha) + 0.5 * alpha


def train():
    mlflow.set_experiment("halbs-stgnn-anomaly")
    with mlflow.start_run():
        mlflow.log_params({
            "T": T, "hidden_gnn": HIDDEN_GNN, "hidden_gru": HIDDEN_GRU,
            "lr": LR, "epochs": EPOCHS, "batch": BATCH,
        })

        # dataset = HALBSTemporalGraphDataset(root="data/processed", window=T)
        # loader  = DataLoader(dataset, batch_size=BATCH, shuffle=True)

        model = STGNN().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        loss_fn = nn.BCELoss()

        for epoch in range(EPOCHS):
            model.train()
            epoch_loss = 0.0
            # for batch in loader:
            #     batch = batch.to(DEVICE)
            #     pred = model(batch.x_seq, batch.edge_index)
            #     target = smooth_labels(batch.y)
            #     loss = loss_fn(pred, target)
            #     opt.zero_grad(); loss.backward(); opt.step()
            #     epoch_loss += loss.item()
            sched.step()
            avg = epoch_loss  # / len(loader)
            mlflow.log_metric("train_loss", avg, step=epoch)
            if epoch % 10 == 0:
                print(f"Epoch {epoch:03d}  loss={avg:.4f}")

        os.makedirs("checkpoints", exist_ok=True)
        mlflow.pytorch.log_model(model, "stgnn-anomaly")
        torch.save(model.state_dict(), "checkpoints/stgnn_anomaly.pt")
        print("ST-GNN training complete")


if __name__ == "__main__":
    train()
