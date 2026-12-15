# Copyright (c) 2026 John Cooke
# SPDX-License-Identifier: MIT

import os
import random
import time
import datetime
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.spectral_norm as sn
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter
from gymnasium.wrappers import RescaleAction

from cleanrl_utils.buffers import ReplayBuffer

@dataclass
class Args:
    exp_group: str = "dev"
    """The overarching group for the experiment (e.g., 'benchmark', 'ablation_cem', 'dev')"""
    exp_algo_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of the algorithm."""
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
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""

    # Algorithm specific arguments
    # env_id: str = "Hopper-v4"
    env_id: str = "Ant-v4"
    # env_id: str = "Humanoid-v4"
    """the environment id of the task"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    num_envs: int = 1
    """the number of parallel game environments"""
    buffer_size: int = int(1e6)
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 0.005
    """target smoothing coefficient (default: 0.005)"""
    batch_size: int = 256
    """the batch size of sample from the reply memory"""
    learning_starts: int = 5e3
    """timestep to start learning"""
    policy_lr: float = 3e-4
    """the learning rate of the policy network optimizer"""
    q_lr: float = 1e-3
    """the learning rate of the Q network network optimizer"""
    policy_frequency: int = 2
    """the frequency of training policy (delayed)"""
    target_network_frequency: int = 1  # Denis Yarats' implementation delays this by 2.
    """the frequency of updates for the target nerworks"""

    num_eval_episodes: int = 10
    """the number of evaluation episodes."""

    delay_steps: int = 1
    """the number of environment steps before the reward is realised."""

    # GAC Arguments

    # action_radius is only applicable when use_gac_scale
    # Note action_radius in GAC's source code is based on the unscaled environments.
    # However, EGAC uses scaled environments, therefore here action_radius is set to 1.0 for all environments.
    action_radius: float = 1.0
    """the scaling radius for the spherical action space"""
    use_gac_scale: bool = True
    """whether to use GAC's adaptive scaling or not"""

    # The following additional hyperparameters were used to make the algorithm training stable.
    # The issues they are used to solve were not mentioned in Lin's paper. A later review of Lin's source
    # code shows that Lin most solved these issues with a kappa regularisation component in the actor loss.

    # These hyperparameters determine whether and how to apply Lin's kappa regularisation
    use_gac_kappa_regularisation: bool = False
    """whether to use GAC's kappa regularisation or not."""
    gac_kappa_init: float = 2.0
    """GAC's kappa initialisation for Lin's actor kappa bounding."""
    gac_kappa_min: float = 1.0
    """GAC's min kappa for Lin's kappa regularisation loss."""
    gac_kappa_max: float = 20.0
    """GAC's max kappa for Lin's kappa regularisation loss."""


    # Without the kappa regularisation, then kappa must be clamped in the actor and a temperature parameter used in
    # the actor and critic.
    # It was found that the raw kappa from the concentration head drove the loss function too much resulting in
    # unbounded values of kappa and actor loss. alpha was added to regulate the contribution of kappa to the actor
    # loss.
    # These two parameters should be set to the same value. They are separated for the purpose of ablation studies.
    actor_alpha: float = 0.05
    """Scaling parameter for scaling kappa so the Actor prioritizes Q-values."""
    critic_alpha: float = 0.05
    """Scaling parameter for scaling kappa so the Critic prioritizes Q-values."""

    # When using GAC adaptive scaling of the action radius, the agent would tend to increase the torque
    # applied to joints and saturate the action bounds - causing a competing co-contraction of joints.
    # Therefore, a control effort penalty was added to the actor loss.
    # This represents an 'energy budget' that penalises the agent for growing the radius too large.
    # There are three approaches:
    #  none - no energy budget penalty is used
    #  l2 - driven by L2 norm
    #  spike_slab - using a spike and slab approach.
    # Options:
    # radius_penalty_type: str = "none"
    # radius_penalty_type: str = "l2"
    radius_penalty_type: str = "spike_slab"
    """Which, if any, type of radius budget penalty to use."""

    l2_lambda: float = 0.1 # Ant with grid search.
    """the penalty coefficient applied to the geometric scale when using l2 radius penalty to prevent saturated action bounds"""

    sparsity_lambda: float = 0.01 # Ant with grid search.
    """the penalty coefficient applied to the geometric scale when using spike and slab sparsity to prevent saturated action bounds"""


    # EGAC Arguments

    # The critic network can produce large 'hallucining' spikes
    # that the CEM search will find and therefore hallucinate that a poor action is better than the actor's
    # provided action. This was particularly noticed for the Humanoid task, it didn't appear to manifest for Ant.
    # Three different critic network architectures are provided for ablation study purposes
    # "standard" (ReLU/No Norm), "spectral" (SN), "feature_norm" (LayerNorm+SiLU)
    # critic_architecture: str = "standard"
    # critic_architecture: str = "spectral"
    critic_architecture: str = "feature_norm"
    """The critic architecture to use: 'standard','spectral' or 'feature_norm'."""

    # Configuration for ablation study to the allow CEM search to be turned off.
    use_cem_search: bool = True
    """if toggled off, bypasses the evolutionary search (reverting to GAC)"""

    # awd_tau: float = 4.0 # Humanoid
    awd_tau: float = 1.5 # Ant
    """temperature for the Advantage-Weighted Distillation (AWD). Lower = more aggressive CEM override."""

    # Two implementations of the CEM search are provided for ablation studies.
    # vMF uses correct spherical geometry, naive uses gaussian distribution and normalises to the sphere.
    cem_implementation: str = "vMF"
    """CEM implementation. 'vMF' or 'naive'."""

    # EGAC CEM parameters
    cem_pop_size: int = 25
    """population size for the spherical CEM search"""
    cem_parents: int = 10
    """number of elite parents kept in CEM"""
    cem_iterations: int = 2
    """number of evolutionary generations per actor update"""
    cem_kappa_init: float = 1.0
    """initial vMF CEM concentration (negative means high exploration)"""
    cem_kappa_max: float = 10.0
    """Maximum concentration parameter for vMF CEM. Set to 50000.0 for pure, unregularized vMF."""
    cem_fixed_kappa: bool = True
    """Whether to keep kappa fixed, or to apply Zhang's MLE."""
    cem_sigma_init: float = 0.05
    """initial exploration noise for the Naive Spherical CEM search (Euclidean distance)"""
    cem_use_single_critic: bool = False
    """Whether to use a single critic to evaluate CEM candidates or both."""
    cem_momentum: float = 0.0
    """How much momentum to use to when updating the mean direction. 0 - full update, 0.5 - blend old mu and new mu 50/50."""

    smooth_target: bool = True
    """whether to use target policy smoothing"""
    target_kappa_ceiling: float = 1.0
    """The kappa ceiling for target policy smoothing."""


class DelayedRewardWrapper(gym.Wrapper):
  """
  Accumulates rewards over a specified number of steps (delay_steps)
  and only returns the sum at the end of that period. Returns 0.0 otherwise.
  """

  def __init__(self, env: gym.Env, delay_steps: int=1):
    super().__init__(env)
    self.delay_steps = delay_steps
    self.step_count = 0
    self.accumulated_reward = 0.0

  def step(self, action):
    # Step the underlying environment
    obs, reward, terminated, truncated, info = self.env.step(action)

    # Accumulate the dense reward
    self.accumulated_reward += reward
    self.step_count += 1

    # If we hit the delay threshold, OR the episode ends, release the reward
    if self.step_count % self.delay_steps == 0 or terminated or truncated:
      step_reward = self.accumulated_reward
      self.accumulated_reward = 0.0  # Reset accumulator
    else:
      step_reward = 0.0  # Return zero dense reward

    return obs, step_reward, terminated, truncated, info

  def reset(self, **kwargs):
    # Reset internal tracking variables alongside the environment
    self.step_count = 0
    self.accumulated_reward = 0.0
    return self.env.reset(**kwargs)

def make_env(env_id, seed, idx, capture_video, videos_dir, delay_steps: int=1 ):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, videos_dir)
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        # Normalise the action space to [-1,1].
        env = RescaleAction(env, min_action=-1.0, max_action=1.0)
        env = DelayedRewardWrapper(env, delay_steps=delay_steps)
        env.action_space.seed(seed)
        return env

    return thunk

def normalise(vector):
  return vector / torch.sqrt(torch.sum(vector ** 2, dim=-1, keepdim=True) + 1e-8)

# Sample from vMF using Lin's spherical mixing
def spherically_mix(mu_unit, kappa, xi):
  # Concentration Control
  w = torch.sigmoid(kappa)

  # Spherical Mixing
  mixed = (w * mu_unit) + ((1 - w) * xi)
  actions_unit = normalise(mixed)

  return actions_unit

def inscribe_actions(actions_unit, r):
  # Dynamically inscribe within the boundary (ray-casting)

  max_component = torch.max(torch.abs(actions_unit), dim=-1, keepdim=True)[0]
  # Calculate the exact radius where this vector hits the MuJoCo hypercube
  max_safe_r = 1.0 / max_component.clamp(min=1e-6)

  # Inscribe the hyper-ellipsoid safely inside the hypercube limits
  r_bounded = torch.minimum(r, max_safe_r)
  scaled_actions = actions_unit * r_bounded

  return scaled_actions

# CEM Implementations

class NaiveSphericalCEM:
  """
  This CEM implementation is the naive CEM using Gaussian noise and reprojection to the hypersphere.
  Used for ablation testing.
  This implementation is based on that from GRAC (Shao et al, 2020).
  """
  def __init__(self,
               batch_size,
               action_dim,
               mu_init,
               device,
               sigma_init=1e-3,
               pop_size=25,
               damp=1e-3,
               damp_limit=1e-5,
               parents=5,
               momentum=0.5):
    self.batch_size = batch_size
    self.action_dim = action_dim
    self.pop_size = pop_size
    self.parents = parents
    self.device = device

    # mu: (num_envs, action_dim)
    # Assume mu_init is already on the sphere (radius r) from the Actor
    self.mu = mu_init.clone()

    self.cov = torch.ones(batch_size, action_dim, device=device) * sigma_init

    self.damp = damp
    self.damp_limit = damp_limit
    self.cem_tau = 0.95

    # CEM momentum to prevent premature search collapse
    self.momentum = momentum

    weights = torch.log((torch.tensor(parents, device=device) + 1) /
                        torch.arange(1, parents + 1, device=device))
    weights /= weights.sum()
    self.weights = weights.view(1, parents, 1)

  def ask(self):
    """
    Generates candidate actions projected onto the Spherical manifold.
    """
    mu_expanded = self.mu.unsqueeze(1)
    std_expanded = torch.sqrt(self.cov).unsqueeze(1)

    # Generate Raw Noise
    epsilon = torch.randn(self.batch_size, self.pop_size, self.action_dim, device=self.device)

    # Add noise to mean (creates points in flat Euclidean space)
    candidates_raw = mu_expanded + (epsilon * std_expanded)

    # Spherical Projection
    candidates = normalise(candidates_raw)

    # Enforce elitism
    candidates[:, -1, :] = self.mu

    # Return flattened candidates for the Critic
    return candidates.view(self.batch_size * self.pop_size, self.action_dim)

  def tell(self, flattened_scores, flattened_candidates):
    """
    Updates Gaussian distribution on the sphere and returns the best candidate.
    """
    scores = flattened_scores.view(self.batch_size, self.pop_size)
    candidates = flattened_candidates.view(self.batch_size, self.pop_size, self.action_dim)

    idx_sorted = torch.argsort(scores, dim=1, descending=True)
    top_idx = idx_sorted[:, :self.parents]

    top_idx_expanded = top_idx.unsqueeze(2).expand(-1, -1, self.action_dim)
    top_elites = torch.gather(candidates, 1, top_idx_expanded)

    # Calculate the unnormalised weighted sum of elites
    sum_elites = torch.sum(top_elites * self.weights, dim=1)

    # Calculate xi_bar (resultant length) for diagnostic tracking
    # If elites are perfectly aligned, xi_bar = 1.0. If spread out, xi_bar approaches 0.0.
    xi_bar = torch.norm(sum_elites, dim=-1, keepdim=True)
    self.current_xi_bar = xi_bar.mean().item()

    # Update mu (the new mean direction)
    target_mu = sum_elites / xi_bar.clamp(min=1e-6)

    # Apply momentum update
    blended_mu = (self.momentum * self.mu) + ((1.0 - self.momentum) * target_mu)
    self.mu = blended_mu / torch.norm(blended_mu, dim=-1, keepdim=True).clamp(min=1e-6)

    # Update covariance matrix
    z = top_elites - self.mu.unsqueeze(1)
    weighted_var = torch.sum(self.weights * z * z, dim=1)
    # Note: In GRAC's implementation they divided weighted_var by self.parents, however the weights are already
    # normalised. This seems to cause a variance collapse.
    new_cov = (weighted_var / self.parents) + self.damp
    self.cov = new_cov

    # Extract the winner
    best_idx = idx_sorted[:, 0]
    best_idx_expanded = best_idx.unsqueeze(1).unsqueeze(2).expand(-1, 1, self.action_dim)
    best_action = torch.gather(candidates, 1, best_idx_expanded).squeeze(1)
    best_score = torch.gather(scores, 1, best_idx.unsqueeze(1)).squeeze(1)

    # Decay dampening parameter
    self.damp = self.damp * self.cem_tau + (1 - self.cem_tau) * self.damp_limit

    return best_action, best_score

class vMFCEM:
  """
  This CEM implementation is the Spherical CEM based on vMF distribution and Lin's spherical mixing.
  """

  def __init__(self,
               batch_size,
               action_dim,
               mu_init,
               device,
               kappa_max=10.0,
               kappa_init=1.0,
               fixed_kappa=True,
               pop_size=25,
               parents=5,
               momentum=0.5):
    self.batch_size = batch_size
    self.action_dim = action_dim
    self.pop_size = pop_size
    self.parents = parents
    self.device = device
    self.kappa_max = kappa_max
    self.fixed_kappa = fixed_kappa

    # Initialize mean on the unit sphere
    # Strip the radius out immediately so mu is a strict unit vector
    self.mu = normalise(mu_init).clone()

    # Initialize concentration parameter (kappa)
    # Handle tensor-based kappa_init from the Actor
    if isinstance(kappa_init, torch.Tensor):
      self.kappa = kappa_init.clone()
    else:
      self.kappa = torch.full((batch_size, 1), float(kappa_init), device=device)

    # CEM momentum to prevent premature search collapse
    self.momentum = momentum

    weights = torch.log((torch.tensor(parents, device=device) + 1) /
                        torch.arange(1, parents + 1, device=device))
    weights /= weights.sum()
    self.weights = weights.view(1, parents, 1)

  def ask(self):
    """
    Generates candidates using Lin's O(d) Spherical Mixing.
    """
    mu_expanded = self.mu.unsqueeze(1)
    kappa_expanded = self.kappa.unsqueeze(1)

    # Spherical Noise
    xi = normalise(torch.randn(self.batch_size, self.pop_size, self.action_dim, device=self.device))

    actions_unit = spherically_mix(mu_expanded, kappa_expanded, xi)

    # Enforce elitism
    actions_unit[:, -1, :] = self.mu

    return actions_unit.view(self.batch_size * self.pop_size, self.action_dim)

  def tell(self, flattened_scores, flattened_candidates):
    """
    Updates vMF distribution and returns the best candidate.
    """
    scores = flattened_scores.view(self.batch_size, self.pop_size)
    candidates = flattened_candidates.view(self.batch_size, self.pop_size, self.action_dim)

    idx_sorted = torch.argsort(scores, dim=1, descending=True)
    top_idx = idx_sorted[:, :self.parents]

    top_idx_expanded = top_idx.unsqueeze(2).expand(-1, -1, self.action_dim)
    top_elites = torch.gather(candidates, 1, top_idx_expanded)

    # Calculate the unnormalised weighted sum of elites
    sum_elites = torch.sum(top_elites * self.weights, dim=1)

    # Calculate xi_bar (resultant length) for diagnostic tracking
    # If elites are perfectly aligned, xi_bar = 1.0. If spread out, xi_bar approaches 0.0.
    xi_bar = torch.norm(sum_elites, dim=-1, keepdim=True)
    self.current_xi_bar = xi_bar.mean().item()

    # Update mu (the new mean direction)
    target_mu = sum_elites / xi_bar.clamp(min=1e-6)

    # Apply momentum update
    blended_mu = (self.momentum * self.mu) + ((1.0 - self.momentum) * target_mu)
    self.mu = blended_mu / torch.norm(blended_mu, dim=-1, keepdim=True).clamp(min=1e-6)

    if not self.fixed_kappa:
      # Use Zhang's MLE to update kappa

      # Use a variance floor ensure that there is always some variance remaining.
      # We apply a penalty to ensure xi_bar never reaches 1.0
      damp_penalty = 0.05  # Mathematically caps xi_bar at 0.95
      safe_xi_bar = xi_bar.clamp(min=1e-6, max=1.0 - damp_penalty)

      # Zhang's MLE for Kappa
      d = self.action_dim
      xi_sq = safe_xi_bar ** 2
      new_kappa = (safe_xi_bar * d - safe_xi_bar * xi_sq) / (1.0 - xi_sq)

      # We update kappa dynamically!
      # Clamped to max to prevent PyTorch NaN errors in the sampler.
      self.kappa = new_kappa.clamp(1e-6, self.kappa_max)

    # Extract the winner
    best_idx = idx_sorted[:, 0]
    best_idx_expanded = best_idx.unsqueeze(1).unsqueeze(2).expand(-1, 1, self.action_dim)
    best_action = torch.gather(candidates, 1, best_idx_expanded).squeeze(1)
    best_score = torch.gather(scores, 1, best_idx.unsqueeze(1)).squeeze(1)

    return best_action, best_score

def make_cem(args, action_dim, mean_action, device):
    """Construct the CEM implementation based on the args."""
    if args.cem_implementation == "vMF":
        return vMFCEM(
            batch_size=args.batch_size,
            action_dim=action_dim,
            mu_init=mean_action,
            device=device,
            kappa_max=args.cem_kappa_max,
            kappa_init=args.cem_kappa_init,
            fixed_kappa=args.cem_fixed_kappa,
            pop_size=args.cem_pop_size,
            parents=args.cem_parents,
            momentum=args.cem_momentum
        )
    else:
        return NaiveSphericalCEM(
            batch_size=args.batch_size,
            action_dim=action_dim,
            mu_init=mean_action,
            device=device,
            sigma_init=args.cem_sigma_init,
            pop_size=args.cem_pop_size,
            parents=args.cem_parents,
            momentum=args.cem_momentum
        )


# ALGO LOGIC: initialize agent here:
class BaseQNetwork(nn.Module):
  def apply_orthogonal_init(self):
    """
    Applies orthogonal initialization to the network.
    """
    for m in self.modules():
      if isinstance(m, nn.Linear):
        # If it's the final output layer (size 1), use gain=1.0
        if m.out_features == 1:
          nn.init.orthogonal_(m.weight, gain=1.0)
        # Otherwise, it's a hidden layer followed by ReLU/SiLU, use gain=sqrt(2)
        else:
          nn.init.orthogonal_(m.weight, gain=np.sqrt(2))

        # Biases should always start at 0
        nn.init.constant_(m.bias, 0.0)


class SoftQNetwork(BaseQNetwork):
  def __init__(self, env, hidden_dim: int = 256):
    super().__init__()
    obs_dim = np.array(env.single_observation_space.shape).prod()
    action_dim = np.prod(env.single_action_space.shape)

    self.fc1 = nn.Linear(obs_dim + action_dim, hidden_dim)
    self.fc2 = nn.Linear(hidden_dim, hidden_dim)
    self.fc3 = nn.Linear(hidden_dim, 1)

    self.apply_orthogonal_init()

  def forward(self, x, a):
    x = torch.cat([x, a], 1)
    x = F.relu(self.fc1(x))
    x = F.relu(self.fc2(x))
    x = self.fc3(x)
    return x

class SpectralQNetwork(BaseQNetwork):
  def __init__(self, env, hidden_dim: int = 256):
    super().__init__()
    obs_dim = np.array(env.single_observation_space.shape).prod()
    action_dim = np.prod(env.single_action_space.shape)

    # Apply spectral normalisation to the hidden layers of the critic.
    self.fc1 = sn(nn.Linear(obs_dim + action_dim, hidden_dim))
    self.fc2 = sn(nn.Linear(hidden_dim, hidden_dim))
    self.fc3 = nn.Linear(hidden_dim, 1)

    self.apply_orthogonal_init()

  def forward(self, x, a):
    x = torch.cat([x, a], 1)
    x = F.relu(self.fc1(x))
    x = F.relu(self.fc2(x))
    x = self.fc3(x)
    return x

class FeatureNormalisedQNetwork(BaseQNetwork):
  def __init__(self, env, hidden_dim: int = 256):
    super().__init__()
    obs_dim = np.array(env.single_observation_space.shape).prod()
    action_dim = np.prod(env.single_action_space.shape)

    # Layer 1
    self.fc1 = nn.Linear(obs_dim + action_dim, hidden_dim)
    self.ln1 = nn.LayerNorm(hidden_dim)

    # Layer 2
    self.fc2 = nn.Linear(hidden_dim, hidden_dim)
    self.ln2 = nn.LayerNorm(hidden_dim)  #

    # Output Layer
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


# Lin's soft_clamp function
def soft_clamp(x, min_val, max_val):
  return min_val + (max_val - min_val) * torch.sigmoid(x / 5.0)

class EGACActor(nn.Module):
  def __init__(self, env, args: Args):
    super().__init__()
    self.use_gac_scale = args.use_gac_scale
    self.action_radius = args.action_radius
    self.gac_kappa_init = args.gac_kappa_init
    self.gac_kappa_min = args.gac_kappa_min
    self.gac_kappa_max = args.gac_kappa_max
    self.use_gac_kappa_regularisation = args.use_gac_kappa_regularisation

    action_dim = np.prod(env.single_action_space.shape)

    self.max_r = float(np.sqrt(action_dim))

    # Shared Backbone
    self.fc1 = nn.Linear(np.array(env.single_observation_space.shape).prod(), 256)
    self.fc2 = nn.Linear(256, 256)

    # Direction Head
    self.fc_dir = nn.Linear(256, action_dim)

    # Concentration Head
    self.fc_kappa = nn.Sequential(
      nn.Linear(256, 64),
      nn.ReLU(),
      nn.Linear(64, 1)
    )

    # Conditionally create the scale head
    if self.use_gac_scale:
      self.fc_r = nn.Sequential(
        nn.Linear(256, 64),
        nn.ReLU(),
        nn.Linear(64, action_dim),
        nn.Softplus()  # Ensures radius is always strictly positive
      )

  def forward(self, x):
    x = F.relu(self.fc1(x))
    hidden = F.relu(self.fc2(x))

    raw_dir = self.fc_dir(hidden)

    raw_kappa = self.fc_kappa(hidden)
    if not self.use_gac_kappa_regularisation:
      # Clamp kappa between 0.0 and 5.0
      # Lin mentions that empirically kappa remains in [0,5] however this was not found with the loss function from
      # the paper. Therefore, clamping of kappa is required.
      kappa = raw_kappa.clamp(0.0, 5.0)
    else:
      # Later examination of Lin's source code shows that a regularisation terms for kappa is applied to the loss function.
      # Here is Lin's management of the kappa value from the actor:
      kappa_raw_safe = soft_clamp(raw_kappa, -10.0, 4.0)
      kappa = F.softplus(kappa_raw_safe + np.log(self.gac_kappa_init)) + 1e-6

    # Determine the scale
    if self.use_gac_scale:
      # Clamp r between 0 and the theoretical hypercube corner (sqrt(d))
      r = self.fc_r(hidden).clamp(min=0.0, max=self.max_r)
    else:
      # Use raw_dir just to get the correct shape for the constant tensor
      r = torch.full_like(raw_dir, self.action_radius)

    return raw_dir, kappa, r

  def get_action(self, x):
    raw_dir, kappa, r = self(x)

    # Direction Mapping, normalised to unit sphere.
    mu_unit = normalise(raw_dir)

    # Spherical Noise
    xi = normalise(torch.randn_like(mu_unit))

    actions_unit = spherically_mix(mu_unit, kappa, xi)

    # Apply the scale inside the actor
    scaled_actions = inscribe_actions(actions_unit, r)

    return scaled_actions, kappa, mu_unit, r

  def gac_kappa_regularisation(self, kappa):
    """GAC's Kappa regularisation process. Used for ablation studies"""
    kappa_values = kappa.squeeze(-1)
    lower_penalty = F.relu(self.gac_kappa_min - kappa_values) ** 2
    upper_penalty = F.relu(kappa_values - self.gac_kappa_max) ** 2
    mean_kappa = kappa_values.mean()
    kappa_variance = kappa_values.var()
    exploration_protection = (F.relu(mean_kappa - 3.0) ** 2 +
                              F.relu(0.1 - kappa_variance) ** 2)
    kappa_safe = torch.clamp(kappa_values, min=0.1)
    kappa_entropy_reg = -torch.log(kappa_safe + 1e-8).mean()
    reg_loss = ((lower_penalty + upper_penalty).mean() +
                0.3 * exploration_protection +
                0.05 * kappa_entropy_reg)
    return reg_loss

if __name__ == "__main__":

    args = tyro.cli(Args)

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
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
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.seed + i, i, args.capture_video, videos_dir, args.delay_steps) for i in range(args.num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    # evaluation environments
    # Note: even in credit assignment problems with delay_steps > 1, the evaluation is done against the underlying
    # dense reward environment. We are testing the ability of the agent to learn under severe delayed rewards
    # but want to see the performance in a standard environment.
    envs_eval = gym.vector.SyncVectorEnv(
      [make_env(args.env_id, args.seed + 1000 + i, i, False, videos_dir, delay_steps = 1) for i in range(args.num_eval_episodes)]
    )

    actor = EGACActor(envs, args).to(device)
    if args.critic_architecture == "feature_norm":
      qf1 = FeatureNormalisedQNetwork(envs).to(device)
      qf2 = FeatureNormalisedQNetwork(envs).to(device)
      qf1_target = FeatureNormalisedQNetwork(envs).to(device)
      qf2_target = FeatureNormalisedQNetwork(envs).to(device)
    elif args.critic_architecture == "spectral":
      qf1 = SpectralQNetwork(envs).to(device)
      qf2 = SpectralQNetwork(envs).to(device)
      qf1_target = SpectralQNetwork(envs).to(device)
      qf2_target = SpectralQNetwork(envs).to(device)
    else:
      qf1 = SoftQNetwork(envs).to(device)
      qf2 = SoftQNetwork(envs).to(device)
      qf1_target = SoftQNetwork(envs).to(device)
      qf2_target = SoftQNetwork(envs).to(device)

    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())
    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=args.q_lr)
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

    actor_loss = gac_loss = guide_loss = kappa = kappa_penalty = cos_sim_value = None

    # TRY NOT TO MODIFY: start the game
    obs, _ = envs.reset(seed=args.seed)
    for global_step in range(args.total_timesteps):
        # ALGO LOGIC: put action logic here
        if global_step < args.learning_starts:
          # Generate pure random Gaussian noise for all envs
          raw_noise = np.random.randn(envs.num_envs, np.prod(envs.single_action_space.shape))

          # Project onto the unit sphere (L2 Normalisation)
          norms = np.linalg.norm(raw_noise, axis=1, keepdims=True)
          actions_unit = raw_noise / np.clip(norms, a_min=1e-6, a_max=None)

          # Apply the correct scale based on whether to use adaptive magnitude scaling or fixed radius
          if args.use_gac_scale:
            # Query the untrained Actor for its randomly initialized hyper-ellipsoid scale
            with torch.no_grad():
              _, _, _, r = actor.get_action(torch.Tensor(obs).to(device))
            env_actions = inscribe_actions(torch.Tensor(actions_unit).to(device), r).detach().cpu().numpy()
          else:
            # Apply the fixed scalar radius
            env_actions = np.clip(actions_unit * args.action_radius, -1.0, 1.0)

        else:
          # Get fully scaled and inscribed actions directly from the trained GAC Actor
          env_actions_tensor, _, _, _ = actor.get_action(torch.Tensor(obs).to(device))
          env_actions = env_actions_tensor.detach().cpu().numpy()

        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, rewards, terminations, truncations, infos = envs.step(env_actions)

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        if "final_info" in infos:
            for info in infos["final_info"]:
                if info is not None:
                    print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                    writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                    writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
                    break

        # TRY NOT TO MODIFY: save data to reply buffer; handle `final_observation`
        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_observation"][idx]
        rb.add(obs, real_next_obs, env_actions, rewards, terminations, infos)

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        obs = next_obs

        # ALGO LOGIC: training.
        if global_step > args.learning_starts:
            data = rb.sample(args.batch_size)
            with torch.no_grad():
                next_state_actions, next_state_kappa, next_mu, next_r = actor.get_action(data.next_observations)

                if args.smooth_target:
                  # Angular target policy smoothing
                  # Use Lin's spherical mixing approach to add spherical noise.
                  # Use kappa from actor but limit it to 1.0 (sigmoid(1) = 0.73)
                  # This applies a floor to the variance so that it never collapses to a single point.
                  smoothed_kappa = next_state_kappa.clamp(max=args.target_kappa_ceiling)

                  # Spherical Noise
                  xi = normalise(torch.randn_like(next_mu))

                  smoothed_unit = spherically_mix(next_mu, smoothed_kappa, xi)

                  valid_next_actions = inscribe_actions(smoothed_unit, next_r)
                else:
                  # Strict Lin (2025): Raw deterministic evaluation ---
                  # No smoothing, no bounds. Relies purely on the policy.
                  valid_next_actions = next_state_actions

                qf1_next_target = qf1_target(data.next_observations, valid_next_actions)
                qf2_next_target = qf2_target(data.next_observations, valid_next_actions)

                min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - (args.critic_alpha * next_state_kappa)
                next_q_value = data.rewards.flatten() + (1 - data.dones.flatten()) * args.gamma * (min_qf_next_target).view(-1)

            qf1_a_values = qf1(data.observations, data.actions).view(-1)
            qf2_a_values = qf2(data.observations, data.actions).view(-1)
            qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
            qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
            qf_loss = qf1_loss + qf2_loss

            # optimize the model
            q_optimizer.zero_grad()
            qf_loss.backward()
            q_optimizer.step()

            if global_step % args.policy_frequency == 0:
                for _ in range(args.policy_frequency):
                    pi, kappa, mean_action, r = actor.get_action(data.observations)

                    if args.use_cem_search:
                      # EGAC Perform a CEM search for a 'better' action.
                        with torch.no_grad():
                            # Inscribe the Actor's intent within the hypercube
                            # We need to make sure that Actor's intent is within the MuJoCo hypercube
                            # to prevent critic hallucination from unrealistic action.
                            scaled_mean_action = inscribe_actions(mean_action, r)

                            # Get baseline Q-value of the Actor's intent
                            actor_q1 = qf1(data.observations, scaled_mean_action)
                            actor_q2 = qf2(data.observations, scaled_mean_action)
                            actor_q = torch.minimum(actor_q1, actor_q2).squeeze(-1)

                            # Initialize CEM around the Actor's intent
                            cem = make_cem(args, np.prod(envs.single_action_space.shape), mean_action, device)

                            # CEM iterations
                            for _ in range(args.cem_iterations):
                                # Ask for candidates
                                candidates = cem.ask()

                                obs_expanded = data.observations.unsqueeze(1).expand(
                                  -1, cem.pop_size, -1
                                ).reshape(-1, np.prod(envs.single_observation_space.shape))

                                # Scale the candidates for the critic
                                # Expand 'r' from [batch, dim] -> [batch, pop_size, dim] -> [batch * pop_size, dim]
                                r_expanded = r.unsqueeze(1).expand(-1, cem.pop_size, -1).reshape(-1, r.shape[-1])

                                # Dynamic inscribe the candidate actions within the hypercube
                                scaled_candidates = inscribe_actions(candidates, r_expanded)

                                if args.cem_use_single_critic:
                                    # Evaluate candidates using QF1
                                    # (We use QF1 only for speed, avoiding the double-forward pass)
                                    q_cands = qf1(obs_expanded, scaled_candidates).squeeze(-1)
                                else:
                                    # Evaluate candidates through both critics
                                    q1_cands = qf1(obs_expanded, scaled_candidates)
                                    q2_cands = qf2(obs_expanded, scaled_candidates)
                                    q_cands = torch.minimum(q1_cands, q2_cands).squeeze(-1)

                                # Tell CEM the scores and update distribution
                                # Note: We pass the unit 'candidates' back to the CEM
                                # so it maintains its strict spherical geometry!
                                best_cem_action, best_cem_q = cem.tell(q_cands, candidates)

                            # Calculate per-Sample CEM advantage
                            batch_cem_advantage = best_cem_q - actor_q

                            # Verify monotonic improvement
                            # Only trust the CEM if it actually found a higher peak
                            improved_mask = batch_cem_advantage > 0
                            # Create the final guided target
                            guided_target = torch.where(improved_mask.unsqueeze(1), best_cem_action, mean_action)

                            # Diagnostic: calculate how much better the CEM candidates are.
                            cem_advantage = batch_cem_advantage.mean().item()

                            # Advantage Weighted Distillation (AWD)
                            # Only apply weights to positive advantages.
                            # Formula: clamp(exp(A_cem / tau) - 1, 0, 1)
                            positive_adv = torch.clamp(batch_cem_advantage, min=0.0)
                            awd_weights = torch.clamp(torch.exp(positive_adv / args.awd_tau) - 1.0, min=0.0, max=1.0)

                        # Guided Loss
                        # Calculate Cosine Loss (1.0 means perfectly opposite, 0.0 means perfectly aligned)
                        # Use the mean across the batch
                        cos_sim = F.cosine_similarity(mean_action, guided_target, dim=-1)
                        cos_sim_value = cos_sim.mean().item()

                        # Guide loss is heavily weighted for large advantages, and 0 for no advantage
                        guide_loss = (awd_weights * (1.0 - cos_sim)).mean()
                        current_xi_bar = getattr(cem, 'current_xi_bar', 0.0)
                    else:
                        # No guided loss
                        guide_loss = torch.tensor(0.0).to(device)

                    # Local critic evaluation
                    qf1_pi = qf1(data.observations, pi)
                    qf2_pi = qf2(data.observations, pi)
                    min_qf_pi = torch.min(qf1_pi, qf2_pi).squeeze()

                    if args.use_gac_scale:
                        # Apply the energy budget for control effort penalisation.
                        # Penalize the network for inflating the radius to prevent Q-exploitation.
                        if args.radius_penalty_type == "spike_slab":
                            epsilon = 0.1  # Width of the 'Spike'
                            r_penalty = args.sparsity_lambda * torch.log(1.0 + (torch.abs(r) / epsilon)).mean()
                        elif args.radius_penalty_type == "l2":
                            r_penalty = args.l2_lambda * r.pow(2).mean()
                        else:
                            r_penalty = 0.0
                    else:
                        r_penalty = 0.0

                    # Whether to use Lin's GAC kappa regularisation
                    # The GAC paper doesn't describe the kappa regularisation technique found in the GAC source code
                    # For ablation purposes the GAC source code's kappa regularisation is included here.
                    # This prevents the actor prioritising kappa over Q-values.
                    # When this is used then the actor_alpha should be set to 1.0
                    if args.use_gac_kappa_regularisation:
                      kappa_penalty = actor.gac_kappa_regularisation(kappa)
                    else:
                      kappa_penalty = 0.0

                    # Standard GAC Loss
                    # Scale effect of kappa so the Actor prioritizes Q-values!
                    gac_loss = ((args.actor_alpha * kappa) - min_qf_pi).mean() + r_penalty + kappa_penalty

                    # Total Loss
                    actor_loss = gac_loss + guide_loss

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    actor_optimizer.step()

            # update the target networks
            if global_step % args.target_network_frequency == 0:
                for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)
                for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

            if global_step % 100 == 0:
                writer.add_scalar("losses/qf1_values", qf1_a_values.mean().item(), global_step)
                writer.add_scalar("losses/qf2_values", qf2_a_values.mean().item(), global_step)
                writer.add_scalar("losses/qf1_loss", qf1_loss.item(), global_step)
                writer.add_scalar("losses/qf2_loss", qf2_loss.item(), global_step)
                writer.add_scalar("losses/qf_loss", qf_loss.item() / 2.0, global_step)
                if actor_loss is not None:
                    writer.add_scalar("losses/actor_loss", actor_loss.item(), global_step)
                if gac_loss is not None:
                    writer.add_scalar("losses/gac_loss", gac_loss.item(), global_step)
                print("SPS:", int(global_step / (time.time() - start_time)))
                writer.add_scalar(
                    "charts/SPS",
                    int(global_step / (time.time() - start_time)),
                    global_step,
                )

                # Diagnostic Logs
                if kappa is not None:
                    writer.add_scalar("diagnostics/kappa_mean", kappa.mean().item(), global_step)
                    writer.add_scalar("diagnostics/kappa_max", kappa.max().item(), global_step)
                    writer.add_scalar("diagnostics/kappa_min", kappa.min().item(), global_step)
                high_bound = envs.single_action_space.high
                low_bound = envs.single_action_space.low
                saturation_rate = np.mean((env_actions >= high_bound * 0.99) | (env_actions <= low_bound * 0.99))
                writer.add_scalar("diagnostics/action_saturation", saturation_rate, global_step)

                if args.use_cem_search:
                    if guide_loss is not None:
                        writer.add_scalar("losses/guided_loss", guide_loss.item(), global_step)
                    writer.add_scalar("diagnostics/cem_advantage", cem_advantage, global_step)
                    if cos_sim_value is not None:
                        writer.add_scalar("diagnostics/cosine_similarity", cos_sim_value, global_step)
                    writer.add_scalar("diagnostics/vmf_xi_bar", cem.current_xi_bar, global_step)
                    writer.add_scalar("diagnostics/awd_weight_mean", awd_weights.mean().item(), global_step)

                if args.use_gac_scale:
                    writer.add_scalar("diagnostics/r_mean", r.mean().item(), global_step)
                    writer.add_scalar("diagnostics/r_max", r.max().item(), global_step)
                    writer.add_scalar("diagnostics/r_min", r.min().item(), global_step)

                if args.use_gac_kappa_regularisation:
                    if kappa_penalty is not None:
                        writer.add_scalar("losses/kappa_reg_loss", kappa_penalty.item(), global_step)

        # Run a deterministic evaluation
        if global_step % 10000 == 9999:
            eval_time = time.time()

            obs_eval, _ = envs_eval.reset()
            eval_returns = []
            completed_envs = set()  # Track which environments have finished

            while len(completed_envs) < args.num_eval_episodes:
                with torch.no_grad():
                  # Pass observation to actor, grab ONLY the deterministic mean
                    _, _, mu, r  = actor.get_action(torch.Tensor(obs_eval).to(device))
                    deterministic_action = inscribe_actions(mu.cpu(), r.cpu()).numpy()

                # Step the evaluation environment with the mean action
                obs_eval, _, term_eval, trunc_eval, info_eval = envs_eval.step(deterministic_action)

                # Check for completed episodes using Gymnasium API
                if "final_info" in info_eval:
                    for i, item in enumerate(info_eval["final_info"]):
                        if item is not None and "episode" in item and i not in completed_envs:
                            eval_returns.append(item["episode"]["r"])
                            completed_envs.add(i)

            avg_eval_return = np.mean(eval_returns)
            writer.add_scalar("charts/deterministic_eval_return", avg_eval_return, global_step)
            print(f"Step {global_step}: Deterministic Eval Return: {avg_eval_return:.2f}, time: {(time.time() - eval_time):.2f}")

    envs.close()
    envs_eval.close()
    writer.close()

    # Save the Model
    print(f"\n💾 Saving final Actor model...")
    checkpoint = {
        'model_state_dict': actor.state_dict(),
        'qf1_state_dict': qf1.state_dict(),
        'qf2_state_dict': qf2.state_dict(),
        'qf1_target_state_dict': qf1_target.state_dict(),
        'qf2_target_state_dict': qf2_target.state_dict(),
        'actor_optimizer_state_dict': actor_optimizer.state_dict(),
        'q_optimizer_state_dict': q_optimizer.state_dict(),
        'args': args,
        'global_step': global_step,
    }

    torch.save(checkpoint, f"{model_dir}/checkpoint.pth")
    torch.save(actor.state_dict(),f"{model_dir}/final_actor.pth")
    print(f"Model successfully saved to {model_dir}")
