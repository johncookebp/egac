# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

from dataclasses import dataclass

import os
import numpy as np
import torch
import gymnasium as gym
import glob
import pandas as pd
from gymnasium.wrappers import RescaleAction
from pathlib import Path

from algorithms.td3 import Actor as TD3
from algorithms.egac import EGACActor as EGAC

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

REPO_ROOT = Path(__file__).resolve().parent.parent

ENVIRONMENTS = [
  'Ant-v4',
  'HalfCheetah-v4',
  'Hopper-v4',
  'Humanoid-v4',
  'Walker2d-v4'
]
ALGORITHMS = ['EGAC', 'TD3']
SNR_LEVELS = [np.inf, 100.0, 50.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5, 0.33]
NUM_EPISODES = 50


@dataclass
class Args:
  env_id: str = ""
  use_gac_scale: bool = True
  action_radius: float = 2.5


class SNRSensorWrapper(gym.ObservationWrapper):
  """
  Sensor Noise Wrapper. Adds noise to observation.
  """
  def __init__(self, env: gym.Env, natural_std: np.ndarray, snr: float = np.inf):
    super().__init__(env)
    self.natural_std = natural_std
    self.snr = snr

  def observation(self, obs):
    # Apply noise only if SNR is finite and greater than zero
    if np.inf > self.snr > 0:
      # noise_std = signal_std / SNR
      noise_std = (1.0 / self.snr) * self.natural_std
      noise = np.random.normal(0, noise_std)
      noisy_obs = (obs + noise).astype(np.float32)
      return noisy_obs
    return obs


def make_env(algo_type: str, env_id: str, seed: int, natural_std: np.ndarray, snr: float = np.inf) -> gym.Env:
  def thunk():
    env = gym.make(env_id)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = SNRSensorWrapper(env, natural_std=natural_std, snr=snr)
    if algo_type == "EGAC":
      env = RescaleAction(env, min_action=-1.0, max_action=1.0)
    env.action_space.seed(seed)
    return env

  return thunk


def evaluate_noise_robustness():
  base_model_dir = REPO_ROOT / "models/benchmark_main"
  base_natural_scale_dir = REPO_ROOT / "output/natural_scale"
  base_out_dir = REPO_ROOT / "output/noise_robustness"

  for env_id in ENVIRONMENTS:
    print(f"Evaluating {env_id}")
    env_out_dir = os.path.join(base_out_dir, env_id)
    os.makedirs(env_out_dir, exist_ok=True)

    results = []

    natural_std_path = os.path.join(base_natural_scale_dir, env_id, f"{env_id}_natural_std.npy")
    if not os.path.exists(natural_std_path):
      print(f"No natural scale for {env_id} skipping...")
      continue

    print(f"Loading natural scale from: {natural_std_path}")

    natural_std = np.load(natural_std_path)

    for algo_name in ALGORITHMS:
      algo_folder = algo_name.lower()
      search_path = os.path.join(base_model_dir, env_id, algo_folder, "*", "final_actor.pth")
      paths = glob.glob(search_path)

      if not paths:
        print(f"  Warning: No model files found for {algo_name} in {env_id}")
        continue

      print(f"  Processing {algo_name} ({len(paths)} models)...")

      for idx, path in enumerate(paths):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"Loading model {idx} from: {path}")
        model = torch.load(path, map_location=device, weights_only=True)

        for snr in SNR_LEVELS:
          print(f"\nTesting SNR: {snr} for {algo_name} on {env_id}")

          envs = gym.vector.SyncVectorEnv(
            [make_env(algo_name, env_id, i, natural_std, snr) for i in range(NUM_EPISODES)]
          )

          # Instantiate specific algorithm's Actor network
          if algo_name == "TD3":
            actor = TD3(envs).to(device)
          elif algo_name == "EGAC":
            args = Args()
            args.env_id = env_id
            actor = EGAC(envs, args).to(device)
          else:
            raise ValueError(f"Unknown algo type: {algo_name}")

          actor.load_state_dict(model)
          actor.eval()

          obs_eval, _ = envs.reset()
          eval_returns = []
          completed_envs = set()

          while len(completed_envs) < NUM_EPISODES:
            with torch.no_grad():
              # Get action from the algorithm's Actor's network
              if algo_name in ["TD3"]:
                action = actor(torch.Tensor(obs_eval).to(device))
                action = action.cpu().numpy().clip(envs.single_action_space.low, envs.single_action_space.high)
              else:
                action, _, _ = actor.get_action(torch.Tensor(obs_eval).to(device))
                action = action.cpu().numpy()

            obs_eval, _, term_eval, trunc_eval, info_eval = envs.step(action)

            if "final_info" in info_eval:
              for i, item in enumerate(info_eval["final_info"]):
                if item is not None and "episode" in item and i not in completed_envs:
                  eval_returns.append(item["episode"]["r"])
                  completed_envs.add(i)

          mean_return = np.mean(eval_returns)
          std_return = np.std(eval_returns)

          # Save the 'snr' metric directly to the dataframe dictionary
          results.append({
            'algo_name': algo_name,
            'model_idx': idx,
            'snr': snr,
            'mean': mean_return,
            'std': std_return
          })

          print(f"{algo_name}: SNR {snr} -> Mean Return: {mean_return:.2f} ± {std_return:.2f}")
          envs.close()

    df = pd.DataFrame(results)
    csv_path = os.path.join(env_out_dir, f"{env_id}_noise_robustness_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved environment results : {csv_path}")


if __name__ == "__main__":
  evaluate_noise_robustness()
