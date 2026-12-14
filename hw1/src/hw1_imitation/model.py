"""Model definitions for Push-T imitation policies."""

from __future__ import annotations

import abc
from typing import Literal, TypeAlias

import torch
from sympy.physics.units import velocity
from torch import nn


class BasePolicy(nn.Module, metaclass=abc.ABCMeta):
    """Base class for action chunking policies."""

    def __init__(self, state_dim: int, action_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size

    @abc.abstractmethod
    def compute_loss(
        self, state: torch.Tensor, action_chunk: torch.Tensor
    ) -> torch.Tensor:
        """Compute training loss for a batch."""

    @abc.abstractmethod
    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,  # only applicable for flow policy
    ) -> torch.Tensor:
        """Generate a chunk of actions with shape (batch, chunk_size, action_dim)."""


class MSEPolicy(BasePolicy):
    """Predicts action chunks with an MSE loss."""

    ### TODO: IMPLEMENT MSEPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)

        layers = []
        input_dim = self.state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        output_dim = self.chunk_size * self.action_dim
        layers.append(nn.Linear(input_dim, output_dim))

        self.network = nn.Sequential(*layers)


    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        action_chunk_pred = self.sample_actions(state)

        loss = nn.MSELoss(reduction='none')(
            action_chunk_pred,
            action_chunk,
        )

        return loss.sum(dim=(1, 2)).mean()


    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        batch_size = state.shape[0]

        pred_actions = self.network(state)

        return pred_actions.reshape(
            batch_size,
            self.chunk_size,
            self.action_dim
        )


class FlowMatchingPolicy(BasePolicy):
    """Predicts action chunks with a flow matching loss."""

    ### TODO: IMPLEMENT FlowMatchingPolicy HERE ###
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__(state_dim, action_dim, chunk_size)

        layers = []
        input_dim = self.state_dim + self.chunk_size * self.action_dim + 1

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        output_dim = self.chunk_size * self.action_dim
        layers.append(nn.Linear(input_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def predict_velocity(
            self,
            state: torch.Tensor,
            action_chunk: torch.Tensor,
            tau: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = state.shape[0]
        action_chunk = action_chunk.reshape(
            batch_size,
            -1,
        )

        network_input = torch.cat((state, action_chunk, tau), dim=-1)

        vector = self.network(network_input)

        return vector.reshape(
            batch_size,
            self.chunk_size,
            self.action_dim,
        )

    def compute_loss(
        self,
        state: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = state.shape[0]

        noise = torch.randn_like(action_chunk)

        tau = torch.rand(
            batch_size,
            1,
            1,
            device=action_chunk.device,
            dtype=action_chunk.dtype,
        )

        interpolated_action_chunk = tau * action_chunk + (1 - tau) * noise

        target_velocity = action_chunk - noise

        loss = nn.MSELoss(reduction='none')(
            self.predict_velocity(
                state,
                interpolated_action_chunk,
                tau.reshape(batch_size, -1)
            ),
            target_velocity
        )

        return loss.sum(dim=(1, 2)).mean()


    def sample_actions(
        self,
        state: torch.Tensor,
        *,
        num_steps: int = 10,
    ) -> torch.Tensor:
        if num_steps <= 0:
            raise ValueError("num_steps must be positive")

        batch_size = state.shape[0]

        action_chunk = torch.randn(
            batch_size,
            self.chunk_size,
            self.action_dim,
            device=state.device,
            dtype=torch.float32,
        )

        dt = 1.0 / num_steps

        for step in range(num_steps):
            tau = torch.full(
                (batch_size, 1),
                step / num_steps,
                device=state.device,
                dtype=torch.float32,
            )

            velocity = self.predict_velocity(
                state,
                action_chunk,
                tau
            )

            action_chunk = action_chunk + dt * velocity


        return action_chunk


PolicyType: TypeAlias = Literal["mse", "flow"]


def build_policy(
    policy_type: PolicyType,
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int,
    hidden_dims: tuple[int, ...] = (128, 128),
) -> BasePolicy:
    if policy_type == "mse":
        return MSEPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    if policy_type == "flow":
        return FlowMatchingPolicy(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dims=hidden_dims,
        )
    raise ValueError(f"Unknown policy type: {policy_type}")
