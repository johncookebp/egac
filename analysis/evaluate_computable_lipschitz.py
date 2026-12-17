# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import glob
import os
import re
from dataclasses import dataclass
import gymnasium as gym
from gymnasium.wrappers import RescaleAction
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from algorithms.egac import EGACActor
from algorithms.td3 import Actor as TD3Actor

# Code written with some assistance from several outputs from Gemini version 3.1 Pro between dates 01/08/2026 and 01/12/2026

REPO_ROOT = Path(__file__).resolve().parent.parent

ENVIRONMENTS = [
    'Ant-v4',
    'HalfCheetah-v4',
    'Hopper-v4',
    'Humanoid-v4',
    'Walker2d-v4',
]
ALGORITHMS = ['TD3', 'EGAC']
NUM_EPISODES = 50
EPSILON_THEORETICAL = 1e-8  # Theoretical normalisation regulariser from egac.py


@dataclass
class Args:
  env_id: str = ''
  use_gac_scale: bool = True
  action_radius: float = 1.0


def make_env(env_id: str, seed: int) -> gym.Env:
  def thunk():
    env = gym.make(env_id)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = RescaleAction(env, min_action=-1.0, max_action=1.0)
    env.action_space.seed(seed)
    return env

  return thunk


def spectral_norm(layer_weight: torch.Tensor) -> float:
  """Calculates the matrix 2-norm (spectral norm / max singular value)."""
  with torch.no_grad():
    if layer_weight.ndim == 1:
      return float(torch.linalg.vector_norm(layer_weight).item())
    return float(torch.linalg.matrix_norm(layer_weight.float(), ord=2).item())


def calculate_td3_lipschitz(actor: torch.nn.Module) -> float:
  """Calculates product of spectral norms across TD3's Linear layers (L_mu)."""
  prod = 1.0
  for layer in actor.modules():
    if isinstance(layer, torch.nn.Linear):
      prod *= spectral_norm(layer.weight)
  return prod


def calculate_egac_lipschitz(actor: EGACActor):
  """Calculates L_mu and L_r directly using exact attributes of EGACActor."""
  with torch.no_grad():
    # Shared trunk layers
    s_fc1 = spectral_norm(actor.fc1.weight)
    s_fc2 = spectral_norm(actor.fc2.weight)
    trunk_norm = s_fc1 * s_fc2

    # Direction Head: fc1 -> fc2 -> fc_dir
    s_dir = spectral_norm(actor.fc_dir.weight)
    L_mu = trunk_norm * s_dir

    # Magnitude Head: fc1 -> fc2 -> fc_r[0] -> fc_r[2]
    if getattr(actor, 'use_gac_scale', True) and hasattr(actor, 'fc_r'):
      s_r0 = spectral_norm(actor.fc_r[0].weight)
      s_r2 = spectral_norm(actor.fc_r[2].weight)
      L_r = trunk_norm * s_r0 * s_r2
    else:
      L_r = 0.0

  return L_mu, L_r


def evaluate_lipschitz_bounds():
  base_model_dir = REPO_ROOT / 'models/benchmark_main'
  base_out_dir = REPO_ROOT / 'output/lipschitz_analysis'
  os.makedirs(base_out_dir, exist_ok=True)

  all_seed_results = []
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

  for env_id in ENVIRONMENTS:
    print(f'Analysing Lipschitz Bounds for: {env_id}')

    dummy_env = gym.make(env_id)
    d = dummy_env.action_space.shape[0]
    sqrt_d = float(np.sqrt(d))
    dummy_env.close()

    for algo_name in ALGORITHMS:
      algo_folder = algo_name.lower()
      search_path = os.path.join(
          base_model_dir, env_id, algo_folder, '*', 'final_actor.pth'
      )
      paths = glob.glob(search_path)

      if not paths:
        print(f'  Warning: No model files found for {algo_name} in {env_id}')
        continue

      print(f'  Processing {algo_name} ({len(paths)} seeds)...')

      for path in paths:
        match = re.search(r'seed[_-]?(\d+)', path)
        seed_id = match.group(1) if match else os.path.basename(os.path.dirname(path))

        # TD3: Direct Weight Spectral Product
        if algo_name == 'TD3':
          dummy_sync = gym.vector.SyncVectorEnv([lambda: gym.make(env_id)])
          actor = TD3Actor(dummy_sync).to(device)
          model_weights = torch.load(path, map_location=device, weights_only=True)
          actor.load_state_dict(model_weights)
          actor.eval()
          dummy_sync.close()

          L_mu = calculate_td3_lipschitz(actor)
          L_r = 0.0
          L_computable = L_mu
          L_theoretical = L_mu

          all_seed_results.append({
              'env_id': env_id,
              'algo_name': 'TD3',
              'seed': seed_id,
              'd': d,
              'L_mu': L_mu,
              'L_r': 0.0,
              'delta_min': np.nan,
              'delta_p05': np.nan,
              'delta_mean': np.nan,
              'L_computable': L_computable,
              'L_theoretical': L_theoretical,
              'log10_L_comp': np.log10(L_computable) if L_computable > 0 else 0,
              'log10_L_theo': np.log10(L_theoretical) if L_theoretical > 0 else 0,
          })

          print(f'[TD3 | {env_id} | Seed {seed_id}] L_mu: {L_mu:.2e} (log10: {np.log10(L_mu):.2f})')

        # EGAC: Runs 50 evaluation episodes to collect empirical delta
        elif algo_name == 'EGAC':
          envs = gym.vector.SyncVectorEnv(
              [make_env(env_id, i) for i in range(NUM_EPISODES)]
          )
          args = Args(env_id=env_id, use_gac_scale=True, action_radius=1.0)
          actor = EGACActor(envs, args).to(device)
          model_weights = torch.load(path, map_location=device, weights_only=True)
          actor.load_state_dict(model_weights)
          actor.eval()

          # Compute structural spectral norms
          L_mu, L_r = calculate_egac_lipschitz(actor)

          # Rollout to record pre-activation norms ||raw_dir|| over 50 episodes
          obs_eval, _ = envs.reset()
          completed_envs = set()
          preact_norms_list = []

          while len(completed_envs) < NUM_EPISODES:
            obs_tensor = torch.Tensor(obs_eval).to(device)
            with torch.no_grad():
              raw_dir, r = actor(obs_tensor)
              norms = torch.linalg.vector_norm(raw_dir, dim=-1).cpu().numpy()
              action, _, _ = actor.get_action(obs_tensor)
              action = action.cpu().numpy()

            preact_norms_list.extend(norms)
            obs_eval, _, term_eval, trunc_eval, info_eval = envs.step(action)

            if 'final_info' in info_eval:
              for i, item in enumerate(info_eval['final_info']):
                if item is not None and 'episode' in item and i not in completed_envs:
                  completed_envs.add(i)

          envs.close()

          # Extract empirical delta distribution across all visited states
          all_norms = np.array(preact_norms_list)
          delta_min = float(np.min(all_norms))
          delta_p05 = float(np.percentile(all_norms, 5))
          delta_mean = float(np.mean(all_norms))

          # Theoretical bound (using singularity regulariser epsilon = 1e-8)
          L_theoretical = (sqrt_d / EPSILON_THEORETICAL) * L_mu + L_r

          # Computable empirical bound (using operational delta_min)
          safe_delta = max(delta_min, EPSILON_THEORETICAL)
          L_computable = (sqrt_d / safe_delta) * L_mu + L_r

          all_seed_results.append({
              'env_id': env_id,
              'algo_name': 'EGAC',
              'seed': seed_id,
              'd': d,
              'L_mu': L_mu,
              'L_r': L_r,
              'delta_min': delta_min,
              'delta_p05': delta_p05,
              'delta_mean': delta_mean,
              'L_computable': L_computable,
              'L_theoretical': L_theoretical,
              'log10_L_comp': np.log10(L_computable) if L_computable > 0 else 0,
              'log10_L_theo': np.log10(L_theoretical) if L_theoretical > 0 else 0,
          })

          print(
              f'[EGAC | {env_id} | Seed {seed_id}] '
              f'delta_min: {delta_min:.4f} (p05: {delta_p05:.4f}) | '
              f'log10(L_comp): {np.log10(L_computable):.2f} | '
              f'log10(L_theo): {np.log10(L_theoretical):.2f}'
          )

  # Export per-seed detailed results
  df = pd.DataFrame(all_seed_results)
  detailed_csv = os.path.join(base_out_dir, 'lipschitz_per_seed.csv')
  df.to_csv(detailed_csv, index=False)
  print(f'\nDetailed per-seed bounds saved to: {detailed_csv}')

  # Comprehensive summary table aggregating across seeds
  summary = (
      df.groupby(['env_id', 'algo_name', 'd'])
      .agg({
          'delta_min': ['mean', 'min'],
          'delta_p05': ['mean', 'min'],
          'L_mu': ['mean', 'std'],
          'L_r': ['mean', 'std'],
          'L_computable': ['mean', 'std'],
          'L_theoretical': ['mean', 'std'],
          'log10_L_comp': ['mean', 'std'],
          'log10_L_theo': ['mean', 'std'],
      })
      .reset_index()
  )

  summary_csv = os.path.join(base_out_dir, 'lipschitz_summary.csv')
  summary.to_csv(summary_csv, index=False)
  print(f'Aggregated summary bounds saved to: {summary_csv}')
  print('\nSummary Table:')
  print(summary.to_string())


if __name__ == '__main__':
  evaluate_lipschitz_bounds()
