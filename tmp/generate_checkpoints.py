import os

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from halbs.models.stgnn_train import STGNN
from halbs.models.cnn_lstm_train import CNNLSTMForecaster
from halbs.models.ppo_train import HALBSEnv


def main():
    os.makedirs("checkpoints", exist_ok=True)

    stgnn = STGNN()
    torch.save(stgnn.state_dict(), "checkpoints/stgnn_anomaly.pt")

    forecaster = CNNLSTMForecaster()
    torch.save(forecaster.state_dict(), "checkpoints/cnn_lstm_forecaster.pt")

    env = DummyVecEnv([lambda: HALBSEnv()])
    agent = PPO("MlpPolicy", env, n_steps=64, batch_size=64, n_epochs=1, verbose=0)
    agent.save("checkpoints/ppo_halbs")

    print("Generated checkpoints:")
    for path in [
        "checkpoints/stgnn_anomaly.pt",
        "checkpoints/cnn_lstm_forecaster.pt",
        "checkpoints/ppo_halbs.zip",
    ]:
        print(f" - {path}: {'OK' if os.path.exists(path) else 'MISSING'}")


if __name__ == "__main__":
    main()
