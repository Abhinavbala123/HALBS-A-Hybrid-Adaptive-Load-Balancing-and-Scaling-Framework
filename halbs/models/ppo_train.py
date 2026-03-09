"""halbs/models/ppo_train.py — Train PPO agent for load-balancing decisions."""
import os
import gymnasium as gym
import numpy as np
import torch
import mlflow
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback

N_MAX = 50          # max services (padded)
OBS_DIM = 13        # features per service
ACT_DIM = 2         # (weight, scale) per service

# ── Reward weights ───────────────────────────────────────────────
W_LATENCY = 0.40
W_ERROR = 0.25
W_COST = 0.20
W_STABILITY = 0.15
SLO_P99_MS = 200.0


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
        self.state = self.np_random.uniform(
            -0.5, 0.5, size=(N_MAX * OBS_DIM,),
        ).astype(np.float32)
        self.prev_action = np.zeros(N_MAX * ACT_DIM, dtype=np.float32)
        self.step_count = 0
        return self.state, {}

    def step(self, action):
        self.step_count += 1

        # ── simulate environment response ──
        p99_lat = max(0, 150 + 100 * float(self.state[3]))
        err_rate = max(0, float(self.state[1]))
        replicas = abs(float(self.state[12])) * N_MAX
        max_reps = N_MAX

        r_lat = -max(0.0, p99_lat - SLO_P99_MS) / SLO_P99_MS
        r_err = -err_rate * 10.0
        r_cost = -replicas / max_reps
        r_stab = -float(np.linalg.norm(action - self.prev_action))

        reward = (W_LATENCY * r_lat + W_ERROR * r_err +
                  W_COST * r_cost + W_STABILITY * r_stab)

        self.prev_action = action.copy()
        self.state = self.np_random.uniform(
            -0.5, 0.5, size=(N_MAX * OBS_DIM,),
        ).astype(np.float32)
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

        os.makedirs("checkpoints/ppo_best", exist_ok=True)
        eval_cb = EvalCallback(
            eval_env, eval_freq=10_000,
            best_model_save_path="checkpoints/ppo_best/",
        )

        model.learn(total_timesteps=2_000_000, callback=eval_cb)
        model.save("checkpoints/ppo_halbs")
        mlflow.log_artifact("checkpoints/ppo_halbs.zip")
        print("PPO training complete")


if __name__ == "__main__":
    train()
