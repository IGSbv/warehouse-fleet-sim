"""Minimal PPO trainer for the warehouse observation/action contract."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Normal

from .environment import EnvironmentConfig, KinematicWarehouseEnv, observation_size
from .policy import ActorCritic


def train(updates: int, rollout_steps: int, output: Path, seed: int) -> Path:
    torch.manual_seed(seed)
    environment = KinematicWarehouseEnv(seed=seed)
    config = environment.config
    model = ActorCritic(observation_size(config))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    observation, _info = environment.reset()
    for update in range(updates):
        observations, actions, log_probs, rewards, values, dones = [], [], [], [], [], []
        for _step in range(rollout_steps):
            tensor_observation = torch.as_tensor(observation).unsqueeze(0)
            mean, value = model(tensor_observation)
            distribution = Normal(mean, model.log_std.exp())
            action = distribution.sample()
            next_observation, reward, done, truncated, _info = environment.step(action.squeeze(0).detach().numpy())
            observations.append(observation)
            actions.append(action.squeeze(0).detach().numpy())
            log_probs.append(distribution.log_prob(action).sum(-1).item())
            rewards.append(reward)
            values.append(value.item())
            dones.append(done or truncated)
            observation = next_observation
            if done or truncated:
                observation, _info = environment.reset()
        with torch.no_grad():
            bootstrap = model(torch.as_tensor(observation).unsqueeze(0))[1].item()
        advantages, returns = _gae(np.asarray(rewards), np.asarray(values), np.asarray(dones), bootstrap)
        observation_tensor = torch.as_tensor(np.asarray(observations), dtype=torch.float32)
        action_tensor = torch.as_tensor(np.asarray(actions), dtype=torch.float32)
        old_log_prob_tensor = torch.as_tensor(np.asarray(log_probs), dtype=torch.float32)
        advantage_tensor = torch.as_tensor(advantages, dtype=torch.float32)
        advantage_tensor = (advantage_tensor - advantage_tensor.mean()) / (advantage_tensor.std() + 1e-8)
        return_tensor = torch.as_tensor(returns, dtype=torch.float32)
        for _epoch in range(8):
            mean, value = model(observation_tensor)
            distribution = Normal(mean, model.log_std.exp())
            ratio = (distribution.log_prob(action_tensor).sum(-1) - old_log_prob_tensor).exp()
            policy_loss = -torch.min(ratio * advantage_tensor,
                                     torch.clamp(ratio, 0.8, 1.2) * advantage_tensor).mean()
            value_loss = 0.5 * (value.squeeze(-1) - return_tensor).pow(2).mean()
            entropy_bonus = distribution.entropy().sum(-1).mean()
            optimizer.zero_grad()
            (policy_loss + value_loss - 0.01 * entropy_bonus).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
        print(f'update={update + 1}/{updates} mean_reward={np.mean(rewards):.3f}')
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict': model.state_dict(), 'observation_dim': observation_size(config),
                'environment_config': config.__dict__}, output)
    return output


def _gae(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, bootstrap: float,
         gamma: float = 0.99, lam: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    advantages = np.zeros_like(rewards, dtype=np.float32)
    carry = 0.0
    next_value = bootstrap
    for index in range(len(rewards) - 1, -1, -1):
        nonterminal = 0.0 if dones[index] else 1.0
        delta = rewards[index] + gamma * next_value * nonterminal - values[index]
        carry = delta + gamma * lam * nonterminal * carry
        advantages[index] = carry
        next_value = values[index]
    return advantages, advantages + values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--updates', type=int, default=30)
    parser.add_argument('--rollout-steps', type=int, default=1024)
    parser.add_argument('--output', type=Path, default=Path('artifacts/warehouse_ppo.pt'))
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    print(f'Saved checkpoint: {train(args.updates, args.rollout_steps, args.output, args.seed)}')


if __name__ == '__main__':
    main()
