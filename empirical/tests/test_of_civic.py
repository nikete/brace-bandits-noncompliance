import numpy as np
import pytest

from of_civic_empirical.algorithms.of_civic import BraceAgent, BraceSnapshot
from of_civic_empirical.env import Observation
from of_civic_empirical.runner import run_agent
from of_civic_empirical.scenarios import strong_iv_binary_env


def _repeated_strong_iv_history(repeats: int) -> list[Observation]:
    block = [
        Observation(context=0, recommendation=0, treatment=0, reward=0.0),
        Observation(context=0, recommendation=0, treatment=0, reward=0.0),
        Observation(context=0, recommendation=0, treatment=0, reward=0.0),
        Observation(context=0, recommendation=0, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=0, reward=0.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
    ]
    return block * repeats


def test_snapshot_certifies_well_conditioned_context() -> None:
    env = strong_iv_binary_env()
    history = _repeated_strong_iv_history(repeats=512)
    policies = env.enumerate_policies()

    snapshot = BraceSnapshot.from_history(
        history=history,
        contexts=env.contexts,
        num_actions=env.num_actions,
        policy_class=policies,
        objective="TRT",
        delta=0.1,
    )

    assert snapshot.phase_time == 4096
    assert snapshot.certified[0] is True
    assert snapshot.policy_bounds[policies[1]].lower <= env.exact_trt_value(policies[1])
    assert snapshot.policy_bounds[policies[1]].upper >= env.exact_trt_value(policies[1])
    interval = snapshot.structural_intervals[0][1]
    assert interval[0] > 0.5
    assert interval[1] <= 1.0


def test_snapshot_uses_vacuous_structural_interval_without_certification() -> None:
    env = strong_iv_binary_env()
    history = _repeated_strong_iv_history(repeats=1)

    snapshot = BraceSnapshot.from_history(
        history=history,
        contexts=env.contexts,
        num_actions=env.num_actions,
        policy_class=env.enumerate_policies(),
        objective="TRT",
        delta=0.1,
    )

    assert snapshot.certified[0] is False
    assert snapshot.structural_intervals[0][0] == (0.0, 1.0)
    assert snapshot.structural_intervals[0][1] == (0.0, 1.0)


def test_of_civic_rec_commits_to_best_recommendation_policy() -> None:
    env = strong_iv_binary_env()
    agent = BraceAgent(
        contexts=env.contexts,
        num_actions=env.num_actions,
        objective="REC",
        delta=0.1,
        policy_class=env.enumerate_policies(),
    )

    result = run_agent(env=env, agent=agent, horizon=4096, seed=7, stop_on_identification=True)

    assert result.commit_time is not None
    assert result.final_recommendation_policy is not None
    assert result.final_recommendation_policy(0) == 1


def test_of_civic_trt_identifies_best_treatment_policy() -> None:
    env = strong_iv_binary_env()
    agent = BraceAgent(
        contexts=env.contexts,
        num_actions=env.num_actions,
        objective="TRT",
        delta=0.1,
        policy_class=env.enumerate_policies(),
    )

    result = run_agent(env=env, agent=agent, horizon=4096, seed=11, stop_on_identification=True)

    assert result.identification_time is not None
    assert result.final_treatment_policy is not None
    assert result.final_treatment_policy(0) == 1
