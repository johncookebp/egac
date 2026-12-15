# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import datetime
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from cleanrl_utils.buffers import ReplayBuffer
from gymnasium.wrappers import RescaleAction
from torch.utils.tensorboard import SummaryWriter

@dataclass
class Args:
  exp_group: str = "dev"
  """The overarching group for the experiment (e.g., 'benchmark', 'ablation_cem', 'dev')"""
  exp_algo_name: str = os.path.basename(__file__)[: -len(".py")]
  """the name of the algorithm"""
  exp_name: str = None
  """the optional name of this experiment"""
  seed: int = 1
  """seed of the experiment"""
  torch_deterministic: bool = True
  """if toggled, `torch.backends.cudnn.deterministic=False`"""
  cuda: bool = True
  """if toggled, cuda will be enabled by default"""
  track: bool = False
  """if toggled, this experiment will be tracked with Weights and Biases"""
  wandb_project_name: str = "EGAC"
  """the wandb project name"""
  wandb_entity: str = None
  """the entity (team) of wandb project"""
  capture_video: bool = False
  """whether to capture videos of the agent performances"""

  # Algorithm-specific arguments
  env_id: str = "Ant-v4"
  """the environment id of the task"""
  total_timesteps: int = 1000000
  """total timesteps of the experiment"""
  num_envs: int = 1
  """the number of parallel game environments"""
  buffer_size: int = int(1e6)
  """the replay memory buffer size"""
  gamma: float = 0.99
  """the discount factor gamma"""
  tau: float = 0.005
  """target smoothing coefficient (default: 0.005)"""
  batch_size: int = 256
  """the batch size sampled from the replay memory"""
  learning_starts: int = int(5e3)
  """timestep to start learning"""
  policy_lr: float = 3e-4
  """the learning rate of the policy network optimiser"""
  q_lr: float = 1e-3
  """the learning rate of the Q-network optimiser"""
  policy_frequency: int = 2
  """the frequency of delayed policy updates"""
  target_network_frequency: int = 1
  """the frequency of updates for the target networks"""
  num_eval_episodes: int = 10
  """the number of deterministic evaluation episodes"""

  # Energy budget penalising excessive adaptive magnitude scaling
  sparsity_lambda: float = 0.01
  """logarithmic sparsity penalty coefficient applied to the adaptive radius"""

  # EGAC exploration and distillation arguments
  kappa_min: float = 1.0
  """minimum concentration parameter kappa used for rollout exploration"""
  kappa_max: float = 20.0
  """maximum concentration parameter kappa used for rollout exploration"""
  target_kappa_smooth: float = 1.0
  """concentration parameter used for spherical target policy smoothing"""
  awd_tau: float = 1.5
  """temperature for Advantage-Weighted Distillation (AWD)"""

  # Spherical vMF-CEM search parameters
  cem_pop_size: int = 25
  """population size for the spherical vMF-CEM search"""
  cem_parents: int = 10
  """number of elite parents retained in vMF-CEM"""
  cem_iterations: int = 2
  """number of evolutionary iterations per actor update"""
  cem_kappa_init: float = 1.0
  """fixed vMF-CEM concentration parameter"""


def make_env(env_id, seed, idx, capture_video, videos_dir):
  def thunk():
    if capture_video and idx == 0:
      env = gym.make(env_id, render_mode="rgb_array")
      env = gym.wrappers.RecordVideo(env, videos_dir)
    else:
      env = gym.make(env_id)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = RescaleAction(env, min_action=-1.0, max_action=1.0)
    env.action_space.seed(seed)
    return env

  return thunk


def normalise(vector):
  """Epsilon-stabilised projection onto the unit hypersphere."""
  return vector / torch.sqrt(torch.sum(vector ** 2, dim=-1, keepdim=True) + 1e-8)


def spherically_mix(mu_unit, kappa, xi):
  """Sample directional unit vectors via spherical mixing."""
  w = torch.sigmoid(kappa)
  mixed = (w * mu_unit) + ((1 - w) * xi)
  return normalise(mixed)


def inscribe_actions(actions_unit, r):
  """Geometric Inscription Operator bounding scaled actions inside [-1, 1]^d."""
  max_component = torch.max(torch.abs(actions_unit), dim=-1, keepdim=True)[0]
  max_safe_r = 1.0 / max_component.clamp(min=1e-6)
  r_bounded = torch.minimum(r, max_safe_r)
  return actions_unit * r_bounded


class vMFCEM:
  """Spherical Cross-Entropy Method on the unit hypersphere using vMF mixing."""

  def __init__(
    self,
    batch_size,
    action_dim,
    mu_init,
    device,
    kappa_init=1.0,
    pop_size=25,
    parents=10,
  ):
    self.batch_size = batch_size
    self.action_dim = action_dim
    self.pop_size = pop_size
    self.parents = parents
    self.device = device

    # Initialise mean direction on the unit hypersphere
    self.mu = normalise(mu_init).clone()
    self.kappa = torch.full((batch_size, 1), float(kappa_init), device=device)

    # Standard CEM/CMA-ES logarithmic rank-weights (normalised to sum to 1)
    weights = torch.log(
      (torch.tensor(parents, device=device) + 1)
      / torch.arange(1, parents + 1, device=device)
    )
    weights /= weights.sum()
    self.weights = weights.view(1, parents, 1)

  def ask(self):
    """Sample candidate unit directions around the current mean."""
    mu_expanded = self.mu.unsqueeze(1)
    kappa_expanded = self.kappa.unsqueeze(1)

    xi = normalise(
      torch.randn(self.batch_size, self.pop_size, self.action_dim, device=self.device)
    )
    actions_unit = spherically_mix(mu_expanded, kappa_expanded, xi)

    # Preserve current mean direction via elitism
    actions_unit[:, -1, :] = self.mu

    return actions_unit.view(self.batch_size * self.pop_size, self.action_dim)

  def tell(self, flattened_scores, flattened_candidates):
    """Update the vMF mean direction from elite candidates and return the fittest sample."""
    scores = flattened_scores.view(self.batch_size, self.pop_size)
    candidates = flattened_candidates.view(self.batch_size, self.pop_size, self.action_dim)

    idx_sorted = torch.argsort(scores, dim=1, descending=True)
    top_idx = idx_sorted[:, : self.parents]
    top_idx_expanded = top_idx.unsqueeze(2).expand(-1, -1, self.action_dim)
    top_elites = torch.gather(candidates, 1, top_idx_expanded)

    # Compute rank-weighted resultant vector and length (xi_bar) of elite directions
    # Generalises the unweighted formulation in Section 3.1.2 to favour top elites.
    sum_elites = torch.sum(top_elites * self.weights, dim=1)
    xi_bar = torch.norm(sum_elites, dim=-1, keepdim=True)
    self.current_xi_bar = xi_bar.mean().item()

    # Update mean direction on S^{d-1} while holding kappa fixed
    target_mu = sum_elites / xi_bar.clamp(min=1e-6)
    self.mu = target_mu / torch.norm(target_mu, dim=-1, keepdim=True).clamp(min=1e-6)

    # Extract highest-scoring candidate direction
    best_idx = idx_sorted[:, 0]
    best_idx_expanded = best_idx.unsqueeze(1).unsqueeze(2).expand(-1, 1, self.action_dim)
    best_action = torch.gather(candidates, 1, best_idx_expanded).squeeze(1)
    best_score = torch.gather(scores, 1, best_idx.unsqueeze(1)).squeeze(1)

    return best_action, best_score


class FeatureNormalisedQNetwork(nn.Module):
  def __init__(self, env, hidden_dim: int = 256):
    super().__init__()
    obs_dim = np.array(env.single_observation_space.shape).prod()
    action_dim = np.prod(env.single_action_space.shape)

    self.fc1 = nn.Linear(obs_dim + action_dim, hidden_dim)
    self.ln1 = nn.LayerNorm(hidden_dim)

    self.fc2 = nn.Linear(hidden_dim, hidden_dim)
    self.ln2 = nn.LayerNorm(hidden_dim)

    self.fc3 = nn.Linear(hidden_dim, 1)

    self.apply_orthogonal_init()

  def forward(self, x, a):
    x = torch.cat([x, a], 1)

    x = self.fc1(x)
    x = self.ln1(x)
    x = F.silu(x)

    x = self.fc2(x)
    x = self.ln2(x)
    x = F.silu(x)

    x = self.fc3(x)
    return x

  def apply_orthogonal_init(self):
    """Apply orthogonal weight initialisation across linear layers."""
    for m in self.modules():
      if isinstance(m, nn.Linear):
        gain = 1.0 if m.out_features == 1 else np.sqrt(2)
        nn.init.orthogonal_(m.weight, gain=gain)
        nn.init.constant_(m.bias, 0.0)


class EGACActor(nn.Module):
  def __init__(self, env, args: Args):
    super().__init__()
    action_dim = np.prod(env.single_action_space.shape)
    self.max_r = float(np.sqrt(action_dim))

    self.fc1 = nn.Linear(np.array(env.single_observation_space.shape).prod(), 256)
    self.fc2 = nn.Linear(256, 256)

    self.fc_dir = nn.Linear(256, action_dim)
    self.fc_r = nn.Sequential(
      nn.Linear(256, 64),
      nn.ReLU(),
      nn.Linear(64, action_dim),
      nn.Softplus(),
    )

  def forward(self, x):
    x = F.relu(self.fc1(x))
    hidden = F.relu(self.fc2(x))
    raw_dir = self.fc_dir(hidden)

    # Clamp adaptive radius between 0 and the hypercube diagonal sqrt(d)
    r = self.fc_r(hidden).clamp(min=0.0, max=self.max_r)

    return raw_dir, r

  def get_action(self, x, kappa_exploration=None):
    raw_dir, r = self(x)
    mu_unit = normalise(raw_dir)

    # Deterministic policy action when no exploration concentration is passed
    if kappa_exploration is None:
      scaled_deterministic = inscribe_actions(mu_unit, r)
      return scaled_deterministic, mu_unit, r

    # Stochastic rollout action using tracked exploration concentration
    xi = normalise(torch.randn_like(mu_unit))
    actions_unit = spherically_mix(mu_unit, kappa_exploration, xi)
    scaled_actions = inscribe_actions(actions_unit, r)

    return scaled_actions, mu_unit, r


if __name__ == "__main__":
  args = tyro.cli(Args)

  timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
  exp_name = ""
  if args.exp_name is not None:
    exp_name = f"__{args.exp_name}"
  run_name = f"{timestamp}{exp_name}__seed_{args.seed:02d}"
  log_dir = f"runs/{args.exp_group}/{args.env_id}/{args.exp_algo_name}/{run_name}"
  os.makedirs(log_dir, exist_ok=True)
  model_dir = f"models/{args.exp_group}/{args.env_id}/{args.exp_algo_name}/{run_name}"
  os.makedirs(model_dir, exist_ok=True)
  videos_dir = f"videos/{args.exp_group}/{args.env_id}/{args.exp_algo_name}/{run_name}"
  if args.capture_video:
    os.makedirs(videos_dir, exist_ok=True)

  if args.track:
    import wandb

    wandb.init(
      project=args.wandb_project_name,
      entity=args.wandb_entity,
      sync_tensorboard=True,
      config=vars(args),
      name=f"{args.exp_group}_{args.env_id}_{args.exp_algo_name}_{run_name}",
      monitor_gym=True,
      save_code=True,
    )
  writer = SummaryWriter(log_dir)
  writer.add_text(
    "hyperparameters",
    "|param|value|\n|-|-|\n%s"
    % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
  )

  random.seed(args.seed)
  np.random.seed(args.seed)
  torch.manual_seed(args.seed)
  torch.backends.cudnn.deterministic = args.torch_deterministic

  device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

  # Env setup
  envs = gym.vector.SyncVectorEnv(
    [
      make_env(args.env_id, args.seed + i, i, args.capture_video, videos_dir)
      for i in range(args.num_envs)
    ]
  )
  assert isinstance(
    envs.single_action_space, gym.spaces.Box
  ), "only continuous action space is supported"

  # Evaluation environments
  envs_eval = gym.vector.SyncVectorEnv(
    [
      make_env(args.env_id, args.seed + 1000 + i, i, False, videos_dir)
      for i in range(args.num_eval_episodes)
    ]
  )

  actor = EGACActor(envs, args).to(device)
  actor_target = EGACActor(envs, args).to(device)
  actor_target.load_state_dict(actor.state_dict())

  qf1 = FeatureNormalisedQNetwork(envs).to(device)
  qf2 = FeatureNormalisedQNetwork(envs).to(device)
  qf1_target = FeatureNormalisedQNetwork(envs).to(device)
  qf2_target = FeatureNormalisedQNetwork(envs).to(device)

  qf1_target.load_state_dict(qf1.state_dict())
  qf2_target.load_state_dict(qf2.state_dict())
  q_optimizer = optim.Adam(
    list(qf1.parameters()) + list(qf2.parameters()), lr=args.q_lr
  )
  actor_optimizer = optim.Adam(list(actor.parameters()), lr=args.policy_lr)

  envs.single_observation_space.dtype = np.float32
  rb = ReplayBuffer(
    args.buffer_size,
    envs.single_observation_space,
    envs.single_action_space,
    device,
    n_envs=args.num_envs,
    handle_timeout_termination=False,
  )
  start_time = time.time()

  kappa_ema = torch.full((args.num_envs, 1), args.kappa_min, device=device)
  tau_ema = 0.05

  obs, _ = envs.reset(seed=args.seed)
  for global_step in range(args.total_timesteps):
    if global_step < args.learning_starts:
      raw_noise = np.random.randn(
        envs.num_envs, np.prod(envs.single_action_space.shape)
      )
      norms = np.linalg.norm(raw_noise, axis=1, keepdims=True)
      actions_unit = raw_noise / np.clip(norms, a_min=1e-6, a_max=None)

      with torch.no_grad():
        _, _, r = actor.get_action(torch.Tensor(obs).to(device))
      env_actions = (
        inscribe_actions(torch.Tensor(actions_unit).to(device), r)
        .detach()
        .cpu()
        .numpy()
      )
    else:
      env_actions_tensor, _, _ = actor.get_action(
        torch.Tensor(obs).to(device), kappa_exploration=kappa_ema
      )
      env_actions = env_actions_tensor.detach().cpu().numpy()

    next_obs, rewards, terminations, truncations, infos = envs.step(env_actions)

    if "final_info" in infos:
      for info in infos["final_info"]:
        if info is not None:
          print(
            f"global_step={global_step}, episodic_return={info['episode']['r']}"
          )
          writer.add_scalar(
            "charts/episodic_return", info["episode"]["r"], global_step
          )
          writer.add_scalar(
            "charts/episodic_length", info["episode"]["l"], global_step
          )
          break

    real_next_obs = next_obs.copy()
    for idx, trunc in enumerate(truncations):
      if trunc:
        real_next_obs[idx] = infos["final_observation"][idx]
    rb.add(obs, real_next_obs, env_actions, rewards, terminations, infos)

    obs = next_obs

    if global_step > args.learning_starts:
      data = rb.sample(args.batch_size)
      with torch.no_grad():
        next_state_actions, next_mu, next_r = actor_target.get_action(
          data.next_observations
        )

        # Geometric target policy smoothing on S^{d-1}
        target_noise_kappa = torch.full_like(
          next_r[:, :1], args.target_kappa_smooth
        )
        xi = normalise(torch.randn_like(next_mu))
        smoothed_unit = spherically_mix(next_mu, target_noise_kappa, xi)
        valid_next_actions = inscribe_actions(smoothed_unit, next_r)

        qf1_next_target = qf1_target(data.next_observations, valid_next_actions)
        qf2_next_target = qf2_target(data.next_observations, valid_next_actions)
        min_qf_next_target = torch.min(qf1_next_target, qf2_next_target)

        next_q_value = data.rewards.flatten() + (
          1 - data.dones.flatten()
        ) * args.gamma * min_qf_next_target.view(-1)

      qf1_a_values = qf1(data.observations, data.actions).view(-1)
      qf2_a_values = qf2(data.observations, data.actions).view(-1)
      qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
      qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
      qf_loss = qf1_loss + qf2_loss

      q_optimizer.zero_grad()
      qf_loss.backward()
      q_optimizer.step()

      if global_step % args.policy_frequency == 0:
        pi, mean_action, r = actor.get_action(data.observations)

        # Perform vMF-CEM search for a higher-value action direction
        with torch.no_grad():
          scaled_mean_action = inscribe_actions(mean_action, r)

          actor_q1 = qf1(data.observations, scaled_mean_action)
          actor_q2 = qf2(data.observations, scaled_mean_action)
          actor_q = torch.minimum(actor_q1, actor_q2).squeeze(-1)

          # Initialise vMF-CEM around the actor's current heading
          cem = vMFCEM(
            args.batch_size,
            np.prod(envs.single_action_space.shape),
            mean_action,
            device,
            args.cem_kappa_init,
            args.cem_pop_size,
            args.cem_parents,
          )

          for _ in range(args.cem_iterations):
            candidates = cem.ask()
            obs_expanded = (
              data.observations.unsqueeze(1)
              .expand(-1, cem.pop_size, -1)
              .reshape(-1, np.prod(envs.single_observation_space.shape))
            )
            r_expanded = (
              r.unsqueeze(1)
              .expand(-1, cem.pop_size, -1)
              .reshape(-1, r.shape[-1])
            )
            scaled_candidates = inscribe_actions(candidates, r_expanded)
            q1_cands = qf1(obs_expanded, scaled_candidates)
            q2_cands = qf2(obs_expanded, scaled_candidates)
            q_cands = torch.minimum(q1_cands, q2_cands).squeeze(-1)
            best_cem_action, best_cem_q = cem.tell(q_cands, candidates)

          # Compute per-sample CEM advantage and detached distillation weights
          batch_cem_advantage = best_cem_q - actor_q
          improved_mask = batch_cem_advantage > 0
          guided_target = torch.where(
            improved_mask.unsqueeze(1), best_cem_action, mean_action
          )
          cem_advantage = batch_cem_advantage.mean().item()

          positive_adv = torch.clamp(batch_cem_advantage, min=0.0)
          awd_weights = torch.clamp(
            torch.exp(positive_adv / args.awd_tau) - 1.0, min=0.0, max=1.0
          )

        # Weight directional cosine loss by clamped exponential advantage
        cos_sim = F.cosine_similarity(mean_action, guided_target, dim=-1)
        cos_sim_value = cos_sim.mean().item()
        guide_loss = (awd_weights * (1.0 - cos_sim)).mean()
        current_xi_bar = getattr(cem, "current_xi_bar", 0.0)

        dpg_loss = -qf1(data.observations, pi).mean()

        # Logarithmic sparsity penalty on adaptive magnitude
        epsilon_mag = 0.1
        mag_loss = (
          args.sparsity_lambda
          * torch.log(1.0 + (torch.abs(r) / epsilon_mag)).mean()
        )

        actor_loss = dpg_loss + guide_loss + mag_loss

        actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_optimizer.step()

        for param, target_param in zip(
          qf1.parameters(), qf1_target.parameters()
        ):
          target_param.data.copy_(
            args.tau * param.data + (1 - args.tau) * target_param.data
          )
        for param, target_param in zip(
          qf2.parameters(), qf2_target.parameters()
        ):
          target_param.data.copy_(
            args.tau * param.data + (1 - args.tau) * target_param.data
          )
        for param, target_param in zip(
          actor.parameters(), actor_target.parameters()
        ):
          target_param.data.copy_(
            args.tau * param.data + (1 - args.tau) * target_param.data
          )

        # Update global exploration concentration via exponential moving average
        with torch.no_grad():
          kappa_target = args.kappa_min + current_xi_bar * (
            args.kappa_max - args.kappa_min
          )
          kappa_ema = (1.0 - tau_ema) * kappa_ema + tau_ema * kappa_target

      if global_step % 100 == 0:
        writer.add_scalar(
          "losses/qf1_values", qf1_a_values.mean().item(), global_step
        )
        writer.add_scalar(
          "losses/qf2_values", qf2_a_values.mean().item(), global_step
        )
        writer.add_scalar("losses/qf1_loss", qf1_loss.item(), global_step)
        writer.add_scalar("losses/qf2_loss", qf2_loss.item(), global_step)
        writer.add_scalar(
          "losses/qf_loss", qf_loss.item() / 2.0, global_step
        )
        writer.add_scalar(
          "losses/actor_loss", actor_loss.item(), global_step
        )
        writer.add_scalar("losses/dpg_loss", dpg_loss.item(), global_step)
        writer.add_scalar("losses/mag_loss", mag_loss.item(), global_step)
        writer.add_scalar(
          "charts/SPS",
          int(global_step / (time.time() - start_time)),
          global_step,
        )

        writer.add_scalar(
          "diagnostics/kappa_ema", kappa_ema.mean().item(), global_step
        )
        high_bound = envs.single_action_space.high
        low_bound = envs.single_action_space.low
        saturation_rate = np.mean(
          (env_actions >= high_bound * 0.99)
          | (env_actions <= low_bound * 0.99)
        )
        writer.add_scalar(
          "diagnostics/action_saturation", saturation_rate, global_step
        )

        writer.add_scalar(
          "losses/guided_loss", guide_loss.item(), global_step
        )
        writer.add_scalar(
          "diagnostics/cem_advantage", cem_advantage, global_step
        )
        writer.add_scalar(
          "diagnostics/cosine_similarity", cos_sim_value, global_step
        )
        writer.add_scalar(
          "diagnostics/vmf_xi_bar", cem.current_xi_bar, global_step
        )
        writer.add_scalar(
          "diagnostics/awd_weight_mean",
          awd_weights.mean().item(),
          global_step,
        )
        writer.add_scalar("diagnostics/r_mean", r.mean().item(), global_step)
        writer.add_scalar("diagnostics/r_max", r.max().item(), global_step)
        writer.add_scalar("diagnostics/r_min", r.min().item(), global_step)

    # Run deterministic evaluation
    if global_step % 10000 == 9999:
      eval_time = time.time()
      obs_eval, _ = envs_eval.reset()
      eval_returns = []
      completed_envs = set()

      while len(completed_envs) < args.num_eval_episodes:
        with torch.no_grad():
          deterministic_action_tensor, _, _ = actor.get_action(
            torch.Tensor(obs_eval).to(device)
          )
          deterministic_action = deterministic_action_tensor.cpu().numpy()

        obs_eval, _, term_eval, trunc_eval, info_eval = envs_eval.step(
          deterministic_action
        )
        if "final_info" in info_eval:
          for i, item in enumerate(info_eval["final_info"]):
            if (
              item is not None
              and "episode" in item
              and i not in completed_envs
            ):
              eval_returns.append(item["episode"]["r"])
              completed_envs.add(i)

      avg_eval_return = np.mean(eval_returns)
      writer.add_scalar(
        "charts/deterministic_eval_return", avg_eval_return, global_step
      )
      print(
        f"Step {global_step}: Deterministic Eval Return: {avg_eval_return:.2f}, time: {(time.time() - eval_time):.2f}"
      )

  envs.close()
  envs_eval.close()
  writer.close()

  # Save the model
  print("\nSaving final Actor model...")
  checkpoint = {
    "model_state_dict": actor.state_dict(),
    "target_model_state_dict": actor_target.state_dict(),
    "qf1_state_dict": qf1.state_dict(),
    "qf2_state_dict": qf2.state_dict(),
    "qf1_target_state_dict": qf1_target.state_dict(),
    "qf2_target_state_dict": qf2_target.state_dict(),
    "actor_optimizer_state_dict": actor_optimizer.state_dict(),
    "q_optimizer_state_dict": q_optimizer.state_dict(),
    "args": args,
    "global_step": global_step,
  }

  torch.save(checkpoint, f"{model_dir}/checkpoint.pth")
  torch.save(actor.state_dict(), f"{model_dir}/final_actor.pth")
  print(f"Model successfully saved to {model_dir}")
