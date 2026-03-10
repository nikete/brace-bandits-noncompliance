import numpy as np

from of_civic_empirical.algorithms.of_civic import BraceAgent, BraceSnapshot
from of_civic_empirical.env import Observation
from of_civic_empirical.runner import run_agent
from of_civic_empirical.scenarios import (
    homogeneity_violation_env,
    rectangular_overidentified_env,
    strong_iv_binary_env,
)


def _rectangular_history(repeats: int) -> list[Observation]:
    block = [
        Observation(context=0, recommendation=0, treatment=0, reward=0.0),
        Observation(context=0, recommendation=0, treatment=0, reward=0.0),
        Observation(context=0, recommendation=0, treatment=0, reward=0.0),
        Observation(context=0, recommendation=0, treatment=0, reward=0.0),
        Observation(context=0, recommendation=0, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=0, reward=0.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=2, treatment=1, reward=1.0),
        Observation(context=0, recommendation=2, treatment=1, reward=1.0),
        Observation(context=0, recommendation=2, treatment=1, reward=1.0),
        Observation(context=0, recommendation=2, treatment=1, reward=1.0),
        Observation(context=0, recommendation=2, treatment=1, reward=1.0),
    ]
    return block * repeats


def _homogeneity_violation_history(repeats: int) -> list[Observation]:
    block = [
        Observation(context=0, recommendation=0, treatment=0, reward=0.0),
        Observation(context=0, recommendation=0, treatment=0, reward=0.0),
        Observation(context=0, recommendation=0, treatment=0, reward=0.0),
        Observation(context=0, recommendation=0, treatment=0, reward=0.0),
        Observation(context=0, recommendation=0, treatment=0, reward=1.0),
        Observation(context=0, recommendation=0, treatment=0, reward=1.0),
        Observation(context=0, recommendation=0, treatment=0, reward=1.0),
        Observation(context=0, recommendation=0, treatment=0, reward=1.0),
        Observation(context=0, recommendation=0, treatment=0, reward=1.0),
        Observation(context=0, recommendation=0, treatment=0, reward=1.0),
        Observation(context=0, recommendation=1, treatment=0, reward=1.0),
        Observation(context=0, recommendation=1, treatment=0, reward=1.0),
        Observation(context=0, recommendation=1, treatment=0, reward=1.0),
        Observation(context=0, recommendation=1, treatment=0, reward=1.0),
        Observation(context=0, recommendation=1, treatment=0, reward=1.0),
        Observation(context=0, recommendation=1, treatment=0, reward=1.0),
        Observation(context=0, recommendation=1, treatment=0, reward=1.0),
        Observation(context=0, recommendation=1, treatment=0, reward=1.0),
        Observation(context=0, recommendation=1, treatment=0, reward=1.0),
        Observation(context=0, recommendation=1, treatment=0, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=0.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
        Observation(context=0, recommendation=1, treatment=1, reward=1.0),
    ]
    return block * repeats


def test_rectangular_snapshot_recovers_structural_policy_with_pseudoinverse() -> None:
    env = rectangular_overidentified_env()
    history = _rectangular_history(repeats=256)
    policies = env.enumerate_treatment_policies()

    snapshot = BraceSnapshot.from_history(
        history=history,
        contexts=env.contexts,
        num_recommendations=env.num_recommendations,
        num_treatments=env.num_treatments,
        policy_class=policies,
        objective="TRT",
        delta=0.1,
        structural_mode="point",
    )

    assert snapshot.certified[0] is True
    assert snapshot.estimated_structural_means[0] is not None
    assert np.allclose(snapshot.estimated_structural_means[0], np.array([0.0, 1.0]), atol=1e-6)
    assert snapshot.policy_bounds[policies[1]].lower <= env.exact_trt_value(policies[1])
    assert snapshot.policy_bounds[policies[1]].upper >= env.exact_trt_value(policies[1])


def test_partial_identification_snapshot_contains_true_means_without_committing() -> None:
    env = homogeneity_violation_env()
    history = _homogeneity_violation_history(repeats=128)

    snapshot = BraceSnapshot.from_history(
        history=history,
        contexts=env.contexts,
        num_recommendations=env.num_recommendations,
        num_treatments=env.num_treatments,
        policy_class=env.enumerate_treatment_policies(),
        objective="TRT",
        delta=0.1,
        structural_mode="partial",
    )

    interval_zero = snapshot.structural_intervals[0][0]
    interval_one = snapshot.structural_intervals[0][1]

    assert interval_zero[0] <= 0.6 <= interval_zero[1]
    assert interval_one[0] <= 0.45 <= interval_one[1]
    assert interval_zero[1] >= interval_one[0]


def test_partial_identification_agent_abstains_on_homogeneity_violation() -> None:
    env = homogeneity_violation_env()
    agent = BraceAgent(
        contexts=env.contexts,
        num_recommendations=env.num_recommendations,
        num_treatments=env.num_treatments,
        objective="TRT",
        delta=0.1,
        policy_class=env.enumerate_treatment_policies(),
        structural_mode="partial",
    )

    result = run_agent(env=env, agent=agent, horizon=4096, seed=19, stop_on_identification=True)

    assert result.identification_time is None
    assert result.deployed_treatment_policy is None


def test_adaptive_exploration_reduces_easy_rec_regret_relative_to_uniform() -> None:
    env = strong_iv_binary_env()
    legacy = BraceAgent(
        contexts=env.contexts,
        num_recommendations=env.num_recommendations,
        num_treatments=env.num_treatments,
        objective="REC",
        delta=0.1,
        policy_class=env.enumerate_recommendation_policies(),
        exploration_strategy="uniform",
        snapshot_period=None,
    )
    adaptive = BraceAgent(
        contexts=env.contexts,
        num_recommendations=env.num_recommendations,
        num_treatments=env.num_treatments,
        objective="REC",
        delta=0.1,
        policy_class=env.enumerate_recommendation_policies(),
        exploration_strategy="adaptive",
        snapshot_period=32,
    )

    legacy_result = run_agent(env=env, agent=legacy, horizon=1024, seed=7, stop_on_identification=True)
    adaptive_result = run_agent(env=env, agent=adaptive, horizon=1024, seed=7, stop_on_identification=True)

    assert adaptive_result.operational_regret <= legacy_result.operational_regret
    assert adaptive_result.commit_time is not None


def test_adaptive_trt_exploration_keeps_the_right_structural_policy_on_easy_case() -> None:
    env = strong_iv_binary_env()
    agent = BraceAgent(
        contexts=env.contexts,
        num_recommendations=env.num_recommendations,
        num_treatments=env.num_treatments,
        objective="TRT",
        delta=0.1,
        policy_class=env.enumerate_treatment_policies(),
        exploration_strategy="adaptive",
        snapshot_period=32,
    )

    result = run_agent(env=env, agent=agent, horizon=2048, seed=11, stop_on_identification=True)

    assert result.final_treatment_policy is not None
    assert result.final_treatment_policy(0) == 1
