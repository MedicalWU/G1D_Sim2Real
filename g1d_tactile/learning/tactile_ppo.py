"""Asymmetric PPO: isolated tactile actor and a separate privileged critic.

Observations are flat, explicitly scaled float vectors in a Gymnasium Dict with
``actor`` and ``critic`` entries. Privileged observations never enter the actor's
extractor, action distribution, or inference path. No observation normalizer is
installed by this module.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import torch
from torch import nn


class DictBranchExtractor(BaseFeaturesExtractor):
    """Project exactly one flat observation branch to a common feature width."""

    def __init__(
        self, observation_space: spaces.Dict, branch: str = "actor", features_dim: int = 128
    ) -> None:
        branch_space = observation_space.spaces[branch]
        if not isinstance(branch_space, spaces.Box) or len(branch_space.shape) != 1:
            raise ValueError(f"{branch!r} must be a one-dimensional Box observation")
        super().__init__(observation_space, features_dim)
        self.branch = branch
        self.projection = nn.Sequential(nn.Linear(branch_space.shape[0], features_dim), nn.Tanh())

    def forward(self, observations: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.projection(observations[self.branch].float())


class AsymmetricActorCriticPolicy(ActorCriticPolicy):
    """SB3 policy with independent actor and privileged-value feature networks.

    Both branches project to ``features_dim`` so SB3's separate policy and value
    MLPs can use the same input width even when observation lengths differ.
    ``predict`` also accepts ``{"actor": actor_vector}`` at deployment time;
    rollout training and value prediction require the full observation Dict.
    """

    def __init__(
        self,
        observation_space: spaces.Dict,
        action_space: spaces.Space,
        lr_schedule,
        *,
        features_dim: int = 128,
        **kwargs: Any,
    ) -> None:
        if not isinstance(observation_space, spaces.Dict) or set(observation_space.spaces) != {"actor", "critic"}:
            raise ValueError("Asymmetric PPO requires Dict observations with actor and critic branches")
        if kwargs.pop("share_features_extractor", False):
            raise ValueError("Actor and critic feature extractors must remain separate")
        extractor_class = kwargs.pop("features_extractor_class", DictBranchExtractor)
        if extractor_class is not DictBranchExtractor:
            raise ValueError("Asymmetric PPO requires DictBranchExtractor to preserve observation isolation")
        extractor_kwargs = {"branch": "actor", "features_dim": features_dim}
        supplied_kwargs = kwargs.pop("features_extractor_kwargs", None)
        if supplied_kwargs is not None and supplied_kwargs != extractor_kwargs:
            raise ValueError("Configure the projection with features_dim, without overriding its observation branch")
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            features_extractor_class=DictBranchExtractor,
            features_extractor_kwargs=extractor_kwargs,
            share_features_extractor=False,
            **kwargs,
        )

    def _build(self, lr_schedule) -> None:
        # ActorCriticPolicy initially creates two instances of its extractor
        # class. Replace the value instance before initialization/optimizer setup.
        self.vf_features_extractor = DictBranchExtractor(
            self.observation_space, branch="critic", features_dim=self.features_dim
        )
        super()._build(lr_schedule)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        parameters = super()._get_constructor_parameters()
        parameters["features_dim"] = self.features_dim
        return parameters

    @staticmethod
    def _branch_features(
        obs: Mapping[str, torch.Tensor], extractor: DictBranchExtractor
    ) -> torch.Tensor:
        # Pass only the selected entry, including during distribution-only
        # inference. The other observation is never delivered to that network.
        return extractor({extractor.branch: obs[extractor.branch]})

    def extract_features(self, obs, features_extractor=None):
        if features_extractor is not None:
            return self._branch_features(obs, features_extractor)
        return (
            self._branch_features(obs, self.pi_features_extractor),
            self._branch_features(obs, self.vf_features_extractor),
        )

    def get_distribution(self, obs):
        features = self._branch_features(obs, self.pi_features_extractor)
        latent_pi = self.mlp_extractor.forward_actor(features)
        return self._get_action_dist_from_latent(latent_pi)

    def predict_values(self, obs) -> torch.Tensor:
        features = self._branch_features(obs, self.vf_features_extractor)
        return self.value_net(self.mlp_extractor.forward_critic(features))


def make_tactile_ppo(
    env,
    *,
    seed: int = 0,
    device: str = "auto",
    policy_kwargs: Mapping[str, Any] | None = None,
    **ppo_kwargs: Any,
) -> PPO:
    """Construct ordinary SB3 PPO with the isolated policy and no normalization.

    PPO settings such as ``n_steps``, ``batch_size`` and ``learning_rate`` pass
    through unchanged. Checkpoints load with ``stable_baselines3.PPO.load``.
    """
    return PPO(
        AsymmetricActorCriticPolicy,
        env,
        seed=seed,
        device=device,
        policy_kwargs=dict(policy_kwargs or {}),
        **ppo_kwargs,
    )


__all__ = ["AsymmetricActorCriticPolicy", "DictBranchExtractor", "make_tactile_ppo"]
