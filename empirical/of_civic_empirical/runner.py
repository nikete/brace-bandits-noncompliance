from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from of_civic_empirical.env import FiniteContextNoncomplianceEnv, Observation, TabularPolicy


@dataclass
class RunResult:
    history: list[Observation]
    operational_regret: float
    best_rec_value: float
    best_trt_value: float
    final_recommendation_policy: TabularPolicy | None
    final_treatment_policy: TabularPolicy | None
    deployed_recommendation_policy: TabularPolicy | None
    deployed_treatment_policy: TabularPolicy | None
    commit_time: int | None = None
    identification_time: int | None = None


def run_agent(
    *,
    env: FiniteContextNoncomplianceEnv,
    agent,
    horizon: int,
    seed: int,
    stop_on_identification: bool = False,
) -> RunResult:
    rng = np.random.default_rng(seed)
    history: list[Observation] = []
    operational_regret = 0.0
    best_rec_policy = env.best_recommendation_policy()
    best_trt_policy = env.best_treatment_policy()

    for _ in range(horizon):
        context = env.sample_context(rng)
        recommendation = int(agent.select_action(context=context, rng=rng))
        observation = env.sample_observation(
            recommendation=recommendation,
            rng=rng,
            context=context,
        )
        agent.record_observation(
            context=observation.context,
            recommendation=observation.recommendation,
            treatment=observation.treatment,
            reward=observation.reward,
        )
        history.append(observation)
        operational_regret += (
            env.best_contextual_operational_value(context)
            - env.operational_means(context)[recommendation]
        )

        if stop_on_identification and getattr(agent, "is_finished", False):
            break

    recommendation_policy = None
    if hasattr(agent, "recommendation_policy"):
        recommendation_policy = agent.recommendation_policy()

    treatment_policy = None
    if hasattr(agent, "treatment_policy"):
        treatment_policy = agent.treatment_policy()

    deployed_recommendation_policy = getattr(agent, "committed_policy", recommendation_policy)
    if getattr(agent, "objective", None) == "REC" and getattr(agent, "committed_policy", None) is None:
        deployed_recommendation_policy = None

    deployed_treatment_policy = getattr(agent, "identified_policy", treatment_policy)
    if getattr(agent, "objective", None) == "TRT" and getattr(agent, "identified_policy", None) is None:
        deployed_treatment_policy = None

    return RunResult(
        history=history,
        operational_regret=float(operational_regret),
        best_rec_value=env.exact_rec_value(best_rec_policy),
        best_trt_value=env.exact_trt_value(best_trt_policy),
        final_recommendation_policy=recommendation_policy,
        final_treatment_policy=treatment_policy,
        deployed_recommendation_policy=deployed_recommendation_policy,
        deployed_treatment_policy=deployed_treatment_policy,
        commit_time=getattr(agent, "commit_time", None),
        identification_time=getattr(agent, "identification_time", None),
    )
