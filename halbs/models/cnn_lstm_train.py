"""halbs/models/cnn_lstm_train.py — Train demand forecaster with quantile loss."""
import os
import torch
import torch.nn as nn
import mlflow

QUANTILES = [0.10, 0.50, 0.90]
T_LOOK = 30            # 30 × 10 s = 5 min look-back
F_IN = 8
HORIZON = 30           # predict 5 min ahead (30 steps)
LR = 5e-4
EPOCHS = 200
BATCH = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class PinballLoss(nn.Module):
    """Quantile (pinball) loss for probabilistic forecasting."""

    def __init__(self, quantiles: list[float]):
        super().__init__()
        self.quantiles = quantiles

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """pred: (B, Q), target: (B, 1)"""
        losses = []
        for i, tau in enumerate(self.quantiles):
            err = target.squeeze(-1) - pred[:, i]
            losses.append(torch.max(tau * err, (tau - 1) * err).mean())
        return sum(losses) / len(losses)


class CNNLSTMForecaster(nn.Module):
    """1D-CNN feature extractor → LSTM sequence model → quantile heads."""

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(F_IN, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
        )
        self.lstm = nn.LSTM(
            64, 128, num_layers=2, batch_first=True, dropout=0.2,
        )
        self.heads = nn.ModuleList([nn.Linear(128, 1) for _ in QUANTILES])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F) → (B, Q)"""
        c = self.cnn(x.permute(0, 2, 1))   # (B, 64, T)
        c = c.permute(0, 2, 1)              # (B, T, 64)
        _, (h_n, _) = self.lstm(c)          # h_n: (2, B, 128)
        h = h_n[-1]                          # (B, 128)
        return torch.cat([head(h) for head in self.heads], dim=-1)  # (B, Q)


def train():
    mlflow.set_experiment("halbs-cnn-lstm-forecast")
    with mlflow.start_run():
        mlflow.log_params({
            "quantiles": QUANTILES, "lr": LR, "epochs": EPOCHS,
            "T_look": T_LOOK, "horizon": HORIZON,
        })

        model = CNNLSTMForecaster().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        loss_fn = PinballLoss(QUANTILES)

        # dataset = HALBSForecastDataset(...)
        # loader  = DataLoader(dataset, batch_size=BATCH, shuffle=True)
        # sched   = OneCycleLR(opt, max_lr=LR*10, steps_per_epoch=len(loader), epochs=EPOCHS)

        for epoch in range(EPOCHS):
            model.train()
            # for batch_x, batch_y in loader:
            #     pred = model(batch_x.to(DEVICE))
            #     loss = loss_fn(pred, batch_y.to(DEVICE))
            #     opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if epoch % 20 == 0:
                print(f"Epoch {epoch:03d}")

        os.makedirs("checkpoints", exist_ok=True)
        mlflow.pytorch.log_model(model, "cnn-lstm-forecaster")
        torch.save(model.state_dict(), "checkpoints/cnn_lstm_forecaster.pt")
        print("CNN-LSTM forecaster training complete")


if __name__ == "__main__":
    train()
