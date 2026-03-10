from __future__ import annotations

from math import ceil, log

import numpy as np

from of_civic_empirical.algorithms.of_civic import BraceAgent
from of_civic_empirical.env import TabularPolicy


class RecertAgent:
    def __init__(
        self,
        *,
        contexts: list | tuple,
        num_actions: int | None = None,
        num_recommendations: int | None = None,
        num_treatments: int | None = None,
        recommendation_policy_class: list[TabularPolicy],
        treatment_policy_class: list[TabularPolicy],
        delta: float = 0.1,
        recommendation_snapshot_period: int = 32,
        certificate_snapshot_period: int = 32,
        recommendation_exploration_strategy: str = "adaptive",
        certificate_exploration_scale: float = 4.0,
        certificate_structural_mode: str = "point",
    ) -> None:
        self.objective = "RECERT"
        self.rec_agent = BraceAgent(
            contexts=contexts,
            num_actions=num_actions,
            num_recommendations=num_recommendations,
            num_treatments=num_treatments,
            objective="REC",
            delta=delta,
            policy_class=recommendation_policy_class,
            exploration_strategy=recommendation_exploration_strategy,
            snapshot_period=recommendation_snapshot_period,
        )
        self.trt_agent = BraceAgent(
            contexts=contexts,
            num_actions=num_actions,
            num_recommendations=num_recommendations,
            num_treatments=num_treatments,
            objective="TRT",
            delta=delta,
            policy_class=treatment_policy_class,
            structural_mode=certificate_structural_mode,
            snapshot_period=certificate_snapshot_period,
        )
        self.certificate_exploration_scale = certificate_exploration_scale

    def _certificate_exploration_action(self, context) -> int | None:
        counts = self.trt_agent.recommendation_counts[context]
        local_round = int(counts.sum())
        required_samples = max(1, int(ceil(self.certificate_exploration_scale * log(local_round + 2.0))))
        if np.any(counts < required_samples):
            return int(np.argmin(counts))
        return None

    def select_action(self, *, context, rng: np.random.Generator) -> int:
        forced_action = self._certificate_exploration_action(context)
        if forced_action is not None:
            return forced_action
        return self.rec_agent.select_action(context=context, rng=rng)

    def record_observation(self, *, context, recommendation: int, treatment: int, reward: float) -> None:
        self.rec_agent.record_observation(
            context=context,
            recommendation=recommendation,
            treatment=treatment,
            reward=reward,
        )
        self.trt_agent.record_observation(
            context=context,
            recommendation=recommendation,
            treatment=treatment,
            reward=reward,
        )

    def recommendation_policy(self):
        return self.rec_agent.recommendation_policy()

    def treatment_policy(self):
        return self.trt_agent.treatment_policy()

    @property
    def identified_policy(self):
        return self.trt_agent.identified_policy

    @property
    def identification_time(self):
        return self.trt_agent.identification_time

    @property
    def last_snapshot(self):
        return self.trt_agent.last_snapshot


# Backward-compatible alias for the earlier manuscript/code naming.
OFCivicRecTrtCertificateAgent = RecertAgent
