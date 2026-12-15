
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
from stable_baselines3.common.buffers import ReplayBuffer
from torch.utils.tensorboard import SummaryWriter
import datetime

#
# Implementation of Geometric Action Control (Lin, 2025).
#
# This is a slightly adapted version of Lin's opensource source code.
# The main changes are:
# 1. Addition of DelayedRewardWrapper to assess credit assignment problem.
# 2. Updated diagnostic logging
# 3. Storage of tensorboard logs and final model.
#

@dataclass
class Args:
    exp_group: str = "dev"
    """The overarching group for the experiment (e.g., 'benchmark', 'ablation_cem', 'dev')"""
    exp_algo_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of the algorithm."""
    exp_name: str = None
    """the optional name of this experiment"""
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = False
    wandb_project_name: str = "GAC"
    wandb_entity: str = None
    capture_video: bool = False

    # Algorithm specific arguments
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 100000
    num_envs: int = 1
    buffer_size: int = int(1e6)
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    learning_starts: int = 5e3
    policy_lr: float = 3e-4
    q_lr: float = 1e-3
    policy_frequency: int = 2
    target_network_frequency: int = 1


    alpha: float = 1.0
    """fixed"""
    autotune: bool = False
    """no autotune"""

    num_eval_episodes: int = 10
    """the number of evaluation episodes."""

    kappa_init: float = 2.0
    kappa_min: float = 1.0
    kappa_max: float = 20.0


    kappa_reg_weight: float = 1.0
    """loss weight"""
    radius: float = 1.0
    """ant r=1.0,others r=2.5"""

    delay_steps: int = 1
    """the number of environment steps before the reward is realised."""


class DelayedRewardWrapper(gym.Wrapper):
  """
  Added by John Cooke in order to test GAC using delayed rewards.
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


def make_env(env_id, seed, idx, capture_video, videos_dir, delay_steps: int=1):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, videos_dir)
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = DelayedRewardWrapper(env, delay_steps=delay_steps)
        env.action_space.seed(seed)
        return env

    return thunk


class SoftQNetwork(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.fc1 = nn.Linear(
            np.array(env.single_observation_space.shape).prod() + np.prod(env.single_action_space.shape),
            256,
        )
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, x, a):
        x = torch.cat([x, a], 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class GACActor(nn.Module):
    def __init__(self, env, args):
        super().__init__()
        self.args = args
        obs_dim = np.array(env.single_observation_space.shape).prod()
        action_dim = np.prod(env.single_action_space.shape)
        self.action_dim = action_dim
        self.register_buffer(
            "action_scale",
            torch.tensor(
                (env.single_action_space.high - env.single_action_space.low) / 2.0,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "action_bias",
            torch.tensor(
                (env.single_action_space.high + env.single_action_space.low) / 2.0,
                dtype=torch.float32,
            ),
        )

        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )

        self.mu_head = nn.Linear(256, action_dim)
        self.kappa_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        nn.init.orthogonal_(self.mu_head.weight, gain=0.1)
        nn.init.constant_(self.mu_head.bias, 0.0)
        nn.init.constant_(self.kappa_head[-1].bias, np.log(args.kappa_init))
        self.radius = args.radius

    def forward(self, x):
        shared_features = self.backbone(x)
        mu_raw = self.mu_head(shared_features)
        mu = F.normalize(mu_raw, p=2, dim=-1)
        kappa_raw = self.kappa_head(shared_features)
        def soft_clamp(x, min_val, max_val):
            return min_val + (max_val - min_val) * torch.sigmoid(x / 5.0)
        kappa_raw_safe = soft_clamp(kappa_raw, -10.0, 4.0)
        kappa = F.softplus(kappa_raw_safe + np.log(self.args.kappa_init)) + 1e-6
        return mu, kappa



    def simple_vmf_sample(self, mu, kappa):
        """Soft normalization can also be used."""
        noise = torch.randn_like(mu)
        noise = F.normalize(noise, p=2, dim=-1)
        kappa_values = kappa.squeeze(-1)
        kappa_safe = torch.clamp(kappa_values, max=20.0)
        weight = torch.sigmoid(kappa_safe * 0.5)
        sample = weight.unsqueeze(-1) * mu + (1 - weight.unsqueeze(-1)) * noise
        return sample*self.radius


    def compute_vmf_entropy_approximate(self, kappa):
        """ H ≈ -κ"""
        kappa_values = kappa.squeeze(-1)
        vmf_entropy_approx = -kappa_values
        return vmf_entropy_approx

    def compute_kappa_regularization(self, kappa):
        kappa_values = kappa.squeeze(-1)
        lower_penalty = F.relu(self.args.kappa_min - kappa_values) ** 2
        upper_penalty = F.relu(kappa_values - self.args.kappa_max) ** 2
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

    def get_action(self, x, return_vmf_entropy=False):
        mu, kappa = self.forward(x)
        d_hat = self.simple_vmf_sample(mu, kappa)
        action = d_hat * self.action_scale + self.action_bias
        vmf_entropy = self.compute_vmf_entropy_approximate(kappa)
        mean = (mu * self.radius) * self.action_scale + self.action_bias

        if return_vmf_entropy:
            return action, vmf_entropy, mean, kappa
        else:
            return action, vmf_entropy, mean



if __name__ == "__main__":
    import stable_baselines3 as sb3

    if sb3.__version__ < "2.0":
        raise ValueError("stable_baselines3>=2.0")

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

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.seed + i, i, args.capture_video, videos_dir, args.delay_steps) for i in range(args.num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    # evaluation environments
    # Note: even in credit assignment problems with delay_steps > 1, the evaluation is done against the underlying
    # dense reward environment. We are testing the ability of the agent to learn under severe delayed rewards
    # but want to see the performance in a standard environment.
    envs_eval = gym.vector.SyncVectorEnv(
      [make_env(args.env_id, args.seed + 1000 + i, i, False, videos_dir, delay_steps=1) for i in range(args.num_eval_episodes)]
    )

    actor = GACActor(envs, args).to(device)
    qf1 = SoftQNetwork(envs).to(device)
    qf2 = SoftQNetwork(envs).to(device)
    qf1_target = SoftQNetwork(envs).to(device)
    qf2_target = SoftQNetwork(envs).to(device)
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())

    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=args.q_lr)
    actor_optimizer = optim.Adam(list(actor.parameters()), lr=args.policy_lr)

    # Buffer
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
    obs, _ = envs.reset(seed=args.seed)

    print(f"🔥 Starting Fixed Kappa VMF-SAC Training")

    for global_step in range(args.total_timesteps):
        # 动作选择
        if global_step < args.learning_starts:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            actions, _, _ = actor.get_action(torch.Tensor(obs).to(device))
            actions = actions.detach().cpu().numpy()


        next_obs, rewards, terminations, truncations, infos = envs.step(actions)


        if "final_info" in infos:
            for info in infos["final_info"]:
                if info is not None:
                    episodic_return = float(info['episode']['r'])
                    print(f"global_step={global_step}, episodic_return={episodic_return:.1f}")
                    writer.add_scalar("charts/episodic_return", episodic_return, global_step)
                    writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
                    break


        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_observation"][idx]
        rb.add(obs, real_next_obs, actions, rewards, terminations, infos)
        obs = next_obs


        if global_step > args.learning_starts:
            data = rb.sample(args.batch_size)


            with torch.no_grad():
                next_state_actions, next_state_vmf_entropy, _ = actor.get_action(data.next_observations)
                qf1_next_target = qf1_target(data.next_observations, next_state_actions)
                qf2_next_target = qf2_target(data.next_observations, next_state_actions)

                min_qf_next_target = torch.min(qf1_next_target,
                                               qf2_next_target) + args.alpha * next_state_vmf_entropy.unsqueeze(-1)
                next_q_value = data.rewards.flatten() + (
                        1 - data.dones.flatten()) * args.gamma * min_qf_next_target.view(-1)

            qf1_a_values = qf1(data.observations, data.actions).view(-1)
            qf2_a_values = qf2(data.observations, data.actions).view(-1)
            qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
            qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
            qf_loss = qf1_loss + qf2_loss

            q_optimizer.zero_grad()
            qf_loss.backward()
            q_optimizer.step()


            if global_step % args.policy_frequency == 0:
                for _ in range(args.policy_frequency):
                    pi, vmf_entropy, _, kappa = actor.get_action(data.observations, return_vmf_entropy=True)
                    qf1_pi = qf1(data.observations, pi)
                    qf2_pi = qf2(data.observations, pi)
                    min_qf_pi = torch.min(qf1_pi, qf2_pi)
                    sac_actor_loss = ((-args.alpha * vmf_entropy.unsqueeze(-1)) - min_qf_pi).mean()
                    kappa_reg_loss = actor.compute_kappa_regularization(kappa)
                    actor_loss = sac_actor_loss + args.kappa_reg_weight * kappa_reg_loss
                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                    actor_optimizer.step()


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
                writer.add_scalar("losses/actor_loss", actor_loss.item(), global_step)
                writer.add_scalar("losses/kappa_reg_loss", kappa_reg_loss.item(), global_step)
                writer.add_scalar("diagnostics/kappa_mean", kappa.mean().item(), global_step)
                writer.add_scalar("diagnostics/kappa_max", kappa.max().item(), global_step)
                writer.add_scalar("diagnostics/kappa_min", kappa.min().item(), global_step)
                print("SPS:", int(global_step / (time.time() - start_time)))
                writer.add_scalar(
                    "charts/SPS",
                    int(global_step / (time.time() - start_time)),
                    global_step,
                )

                high_bound = envs.single_action_space.high
                low_bound = envs.single_action_space.low
                saturation_rate = np.mean((actions >= high_bound * 0.99) | (actions <= low_bound * 0.99))
                writer.add_scalar("diagnostics/action_saturation", saturation_rate, global_step)


        # Run a deterministic evaluation
        if global_step % 10000 == 9999:
            eval_time = time.time()

            obs_eval, _ = envs_eval.reset()
            eval_returns = []
            completed_envs = set()  # Track which environments have finished

            while len(completed_envs) < args.num_eval_episodes:
                with torch.no_grad():
                    # Pass observation to actor, grab ONLY the deterministic mean
                    _, _, mean_action  = actor.get_action(torch.Tensor(obs_eval).to(device))

                # Step the evaluation environment with the mean action scaled for the environment
                obs_eval, _, term_eval, trunc_eval, info_eval = envs_eval.step(mean_action.cpu().numpy())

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

    print(f"\n💾 Saving final model...")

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
