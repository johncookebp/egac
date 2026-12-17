# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import glob
import numpy as np
import torch
import gymnasium as gym
from pathlib import Path

from algorithms.td3 import Actor as TD3

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

REPO_ROOT = Path(__file__).resolve().parent.parent

ENVIRONMENTS = [
  'Ant-v4',
  'HalfCheetah-v4',
  'Hopper-v4',
  'Humanoid-v4',
  'Walker2d-v4'
]
NUM_EPISODES = 50


def make_env(env_id: str, seed: int) -> gym.Env:
  def thunk():
    env = gym.make(env_id)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env.action_space.seed(seed)
    return env

  return thunk


def calculate_natural_scale():
  """
  Calculate the natural scale for each dimension of all environments using TD3 over 50 evaluations episodes.
  """
  base_model_dir = REPO_ROOT / "models/benchmark_main"
  base_out_dir = REPO_ROOT / "output/natural_scale"

  for env_id in ENVIRONMENTS:
    print(f"Evaluating {env_id}")
    env_out_dir = os.path.join(base_out_dir, env_id)
    os.makedirs(env_out_dir, exist_ok=True)

    # Use TD3 to determine the environment's natural scale for each dimension.
    algo_name = "TD3"
    search_path = os.path.join(base_model_dir, env_id, algo_name.lower(), "*", "final_actor.pth")
    paths = glob.glob(search_path)

    if not paths:
      print(f"  Warning: No model files found for {algo_name} in {env_id}")
      continue

    print(f"  Processing {algo_name} ({len(paths)} models)...")

    all_observations = []

    for path in paths:
      device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

      print(f"  Loading model from: {path}")
      model = torch.load(path, map_location=device, weights_only=True)

      for i in range(NUM_EPISODES):
        envs = gym.vector.SyncVectorEnv(
          [make_env(env_id, i)]
        )

        actor = TD3(envs).to(device)
        actor.load_state_dict(model)
        actor.eval()

        obs_eval, _ = envs.reset()

        done = False
        while not done:
          all_observations.append(obs_eval[0])
          with torch.no_grad():
            action = actor(torch.Tensor(obs_eval).to(device))
            action = action.cpu().numpy().clip(envs.single_action_space.low, envs.single_action_space.high)

          obs_eval, _, term_eval, trunc_eval, info_eval = envs.step(action)
          done = term_eval[0] or trunc_eval[0]

        envs.close()

    obs_array = np.array(all_observations)
    natural_std = np.std(obs_array, axis=0)
    natural_std = np.clip(natural_std, a_min=1e-4, a_max=None)
    std_path = os.path.join(env_out_dir, f"{env_id}_natural_std.npy")
    np.save(std_path, natural_std)

    print(f"  Saved natural scale to: {std_path}")


if __name__ == "__main__":
  calculate_natural_scale()
