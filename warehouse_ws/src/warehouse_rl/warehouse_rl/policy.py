"""Torch actor-critic model and deterministic ONNX export wrapper."""

from __future__ import annotations

import torch
from torch import nn


class ActorCritic(nn.Module):
    def __init__(self, observation_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, 2)
        self.critic = nn.Linear(hidden_dim, 1)
        self.log_std = nn.Parameter(torch.full((2,), -0.5))

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(observation)
        return self.actor(features), self.critic(features)


class DeterministicPolicy(nn.Module):
    """Produces physical [linear m/s, angular rad/s] actions for ONNX Runtime."""

    def __init__(self, actor_critic: ActorCritic, max_linear_speed: float, max_angular_speed: float):
        super().__init__()
        self.actor_critic = actor_critic
        self.max_linear_speed = float(max_linear_speed)
        self.max_angular_speed = float(max_angular_speed)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        mean, _value = self.actor_critic(observation)
        linear = torch.sigmoid(mean[..., :1]) * self.max_linear_speed
        angular = torch.tanh(mean[..., 1:2]) * self.max_angular_speed
        return torch.cat((linear, angular), dim=-1)
