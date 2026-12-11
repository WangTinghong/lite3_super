# Copyright (c) 2026-2027 zh
"""内容：编译可微想象单步与完整返回递推，保留末端价值导数及固定目标。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .compilation import compile_kernel
from .elevation import ElevationStream, ElevationStreamState
from .interfaces import TaskState, append_history


@dataclass
class ImaginedData:
    objective: Tensor
    rewards: Tensor
    failures: Tensor
    features: Tensor
    survival: Tensor
    discounted_reward: Tensor
    bootstrap: Tensor
    survivals: Tensor
    seed_elevation: Tensor | None = None
    seed_vision_valid: Tensor | None = None


class Imagination:
    def __init__(self, task, actor, model, critic, config):
        self.task, self.actor, self.model, self.critic, self.config = task, actor, model, critic, config
        self.uses_elevation = bool(getattr(actor, "uses_elevation", False))
        if self.uses_elevation:
            self.elevation_config = actor.elevation_config
            self.elevation_stream = ElevationStream(task, self.elevation_config)
            self.step_elevation = (torch.compile(self._step_elevation, backend=config.compile_backend, dynamic=False)
                                   if config.compile_imagination else self._step_elevation)
        else:
            self.elevation_config = None
            self.elevation_stream = None
            self.step_elevation = None
        self.step = (torch.compile(self._step, backend=config.compile_backend, dynamic=False)
                     if config.compile_imagination else self._step)
        self._return_kernel = (compile_kernel(self._lambda_returns, config.compile_backend)
                               if config.compile_imagination else self._lambda_returns)

    def _step(self, state: TaskState, history: Tensor):
        action = self.actor(history)
        with torch.no_grad():
            features = self.task.privileged(state)
        predicted = self.model(state, action)
        failure = self.task.soft_termination(predicted)
        reward = self.task.reward(state, action, predicted, failure)
        frame = self.task.observe(predicted, noisy=True)
        return predicted, append_history(history, frame), reward, failure, features

    def _step_elevation(self, state: TaskState, history: Tensor, elev_state: ElevationStreamState):
        action = self.actor(history, elev_state.latched_map, elev_state.vision_valid)
        with torch.no_grad():
            features = self.task.privileged(state)
        predicted = self.model(state, action)
        failure = self.task.soft_termination(predicted)
        reward = self.task.reward(state, action, predicted, failure)
        frame = self.task.observe(predicted, noisy=True)
        next_elev = self.elevation_stream.advance(
            predicted, elev_state, noisy=True, sensor_grad=self.elevation_config.sensor_grad,
        )
        return predicted, append_history(history, frame), next_elev, reward, failure, features

    def rollout(self, seed) -> ImaginedData:
        cfg = self.config
        state, history = seed.state, seed.history
        survival = torch.ones(history.shape[0], device=history.device)
        discounted = torch.zeros_like(survival)
        rewards, failures, features, survivals = [], [], [], []
        seed_elevation = seed_vision_valid = None
        if self.uses_elevation:
            elev_state = self.elevation_stream.init_state(
                state, noisy=True, randomize_phase=True, sensor_grad=self.elevation_config.sensor_grad,
            )
            seed_elevation = elev_state.latched_map
            seed_vision_valid = elev_state.vision_valid
            for step in range(cfg.horizon):
                survivals.append(survival)
                state, history, elev_state, reward, failure, feature = self.step_elevation(state, history, elev_state)
                discounted = discounted + cfg.gamma ** step * survival * reward
                survival = survival * (1 - failure)
                rewards.append(reward.detach())
                failures.append(failure.detach())
                features.append(feature.detach())
        else:
            for step in range(cfg.horizon):
                survivals.append(survival)
                state, history, reward, failure, feature = self.step(state, history)
                discounted = discounted + cfg.gamma ** step * survival * reward
                survival = survival * (1 - failure)
                rewards.append(reward.detach())
                failures.append(failure.detach())
                features.append(feature.detach())
        endpoint = self.task.privileged(state)
        bootstrap = cfg.gamma ** cfg.horizon * survival * self.critic(endpoint)
        features.append(endpoint.detach())
        survivals.append(survival)
        return ImaginedData(discounted + bootstrap, torch.stack(rewards, dim=1), torch.stack(failures, dim=1),
                            torch.stack(features, dim=1), survival, discounted, bootstrap,
                            torch.stack(survivals, dim=1).detach(),
                            seed_elevation=seed_elevation, seed_vision_valid=seed_vision_valid)

    @torch.no_grad()
    def lambda_returns(self, data: ImaginedData) -> Tensor:
        return self._return_kernel(data)

    @torch.no_grad()
    def _lambda_returns(self, data: ImaginedData) -> Tensor:
        """固定价值快照；按参考对累计存活做比值，保留其低存活数值语义。"""
        values = self.critic(data.features)
        targets = torch.empty_like(data.rewards)
        tail = values[:, -1]
        for step in reversed(range(self.config.horizon)):
            continuation = data.survivals[:, step + 1] / data.survivals[:, step].clamp_min(1e-6)
            tail = data.rewards[:, step] + self.config.gamma * continuation * (
                (1 - self.config.lam) * values[:, step + 1] + self.config.lam * tail)
            targets[:, step] = tail
        return targets

