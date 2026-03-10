import numpy as np
import pytest

from of_civic_empirical.env import enumerate_tabular_policies
from of_civic_empirical.scenarios import (
    direct_control_equivalence_env,
    harmful_actual_trap_env,
    homogeneity_violation_env,
    operational_structural_tradeoff_env,
    proposition_private_signal_env,
    rectangular_overidentified_env,
    rare_context_env,
    scenario_catalog,
    strong_iv_binary_env,
    weak_iv_binary_env,
    weak_iv_rescued_by_extra_instrument_env,
    weak_iv_small_gap_env,
    workflow_redesign_future_control_env,
)


def test_exact_policy_values_match_strong_iv_hand_calculation() -> None:
    env = strong_iv_binary_env()

    context = env.contexts[0]
    assert np.allclose(env.compliance_matrix(context), np.array([[0.75, 0.25], [0.25, 0.75]]))
    assert np.allclose(env.structural_means(context), np.array([0.0, 1.0]))
    assert np.allclose(env.operational_means(context), np.array([0.25, 0.75]))

    recommendation_policies = enumerate_tabular_policies(env.contexts, env.num_actions)
    treatment_policies = enumerate_tabular_policies(env.contexts, env.num_actions)

    best_rec = max(recommendation_policies, key=env.exact_rec_value)
    best_trt = max(treatment_policies, key=env.exact_trt_value)

    assert best_rec(context) == 1
    assert best_trt(context) == 1
    assert env.exact_rec_value(best_rec) == pytest.approx(0.75)
    assert env.exact_trt_value(best_trt) == pytest.approx(1.0)


def test_private_signal_environment_has_strict_operational_advantage() -> None:
    env = proposition_private_signal_env()

    recommendation_policies = enumerate_tabular_policies(env.contexts, env.num_actions)
    treatment_policies = enumerate_tabular_policies(env.contexts, env.num_actions)

    best_rec = max(recommendation_policies, key=env.exact_rec_value)
    best_trt = max(treatment_policies, key=env.exact_trt_value)

    assert env.exact_rec_value(best_rec) == pytest.approx(1.0)
    assert env.exact_trt_value(best_trt) == pytest.approx(0.5)
    assert env.exact_rec_value(best_rec) > env.exact_trt_value(best_trt)


def test_direct_control_environment_collapses_rec_and_trt_for_every_policy() -> None:
    env = direct_control_equivalence_env()

    recommendation_policies = env.enumerate_recommendation_policies()
    treatment_policies = env.enumerate_treatment_policies()

    assert len(recommendation_policies) == len(treatment_policies) == 4
    for rec_policy, trt_policy in zip(recommendation_policies, treatment_policies, strict=True):
        assert rec_policy.actions == trt_policy.actions
        assert env.exact_rec_value(rec_policy) == pytest.approx(env.exact_trt_value(trt_policy))

    assert env.best_recommendation_policy().actions == (0, 1)
    assert env.best_treatment_policy().actions == (0, 1)
    assert env.exact_rec_value(env.best_recommendation_policy()) == pytest.approx(0.775)
    assert env.exact_trt_value(env.best_treatment_policy()) == pytest.approx(0.775)


def test_weak_iv_environment_is_nearly_singular() -> None:
    env = weak_iv_binary_env()
    matrix = env.compliance_matrix(env.contexts[0])

    assert np.linalg.det(matrix) == pytest.approx(0.02)
    assert np.linalg.norm(np.linalg.inv(matrix), ord=np.inf) > 10.0


def test_homogeneity_violation_environment_breaks_iv_identity_and_misranks_structural_action() -> None:
    env = homogeneity_violation_env()
    context = env.contexts[0]
    p = env.compliance_matrix(context)
    mu = env.structural_means(context)
    g = env.operational_means(context)
    pseudo_mu = np.linalg.solve(p, g)

    assert not np.allclose(g, p @ mu)
    assert int(np.argmax(mu)) == 0
    assert int(np.argmax(pseudo_mu)) == 1


def test_rare_context_environment_has_low_probability_context_and_mixed_optimum() -> None:
    env = rare_context_env()

    assert env.context_probability(1) == pytest.approx(0.05)
    best_rec = env.best_recommendation_policy()
    best_trt = env.best_treatment_policy()

    assert best_rec.actions == (1, 0)
    assert best_trt.actions == (1, 0)


def test_operational_structural_tradeoff_environment_separates_objectives_under_valid_iv() -> None:
    env = operational_structural_tradeoff_env()
    context = env.contexts[0]
    p = env.compliance_matrix(context)
    mu = env.structural_means(context)
    g = env.operational_means(context)

    assert np.allclose(g, p @ mu)
    assert env.best_recommendation_policy().actions == (0,)
    assert env.best_treatment_policy().actions == (1,)


def test_workflow_redesign_environment_makes_future_direct_control_more_valuable_than_current_rec() -> None:
    env = workflow_redesign_future_control_env()
    context = env.contexts[0]
    p = env.compliance_matrix(context)
    mu = env.structural_means(context)
    g = env.operational_means(context)

    assert np.allclose(g, p @ mu)
    assert env.best_recommendation_policy().actions == (0,)
    assert env.best_treatment_policy().actions == (1,)
    assert env.exact_rec_value(env.best_recommendation_policy()) == pytest.approx(0.69)
    assert env.exact_trt_value(env.best_treatment_policy()) == pytest.approx(0.9)
    assert env.exact_trt_value(env.best_treatment_policy()) > env.exact_rec_value(env.best_recommendation_policy())


def test_weak_iv_small_gap_environment_has_tiny_operational_gap() -> None:
    env = weak_iv_small_gap_env()
    g = env.operational_means(env.contexts[0])
    p = env.compliance_matrix(env.contexts[0])

    assert (g[1] - g[0]) == pytest.approx(0.0002)
    assert np.linalg.det(p) == pytest.approx(0.01)


def test_harmful_actual_trap_environment_makes_recommendation_zero_best() -> None:
    env = harmful_actual_trap_env()

    assert env.best_recommendation_policy().actions == (0,)
    assert env.best_treatment_policy().actions == (0,)
    assert env.exact_rec_value(env.best_recommendation_policy()) == pytest.approx(0.81)


def test_rectangular_environment_supports_distinct_recommendation_and_treatment_spaces() -> None:
    env = rectangular_overidentified_env()
    context = env.contexts[0]
    p = env.compliance_matrix(context)
    mu = env.structural_means(context)
    g = env.operational_means(context)

    assert env.num_recommendations == 3
    assert env.num_treatments == 2
    assert p.shape == (3, 2)
    assert mu.shape == (2,)
    assert g.shape == (3,)
    assert np.allclose(g, p @ mu)
    assert len(env.enumerate_recommendation_policies()) == 3
    assert len(env.enumerate_treatment_policies()) == 2
    assert env.best_recommendation_policy().actions == (2,)
    assert env.best_treatment_policy().actions == (1,)


def test_extra_instrument_rescues_weak_square_projection() -> None:
    env = weak_iv_rescued_by_extra_instrument_env()
    context = env.contexts[0]
    p = env.compliance_matrix(context)

    assert env.num_recommendations == 3
    assert env.num_treatments == 2
    assert np.linalg.svd(p, compute_uv=False)[-1] > 0.2
    assert env.best_treatment_policy().actions == (1,)


def test_scenario_catalog_includes_all_named_cases() -> None:
    catalog = scenario_catalog()

    assert "direct_control_equivalence" in catalog
    assert "strong_iv_easy" in catalog
    assert "weak_iv_small_gap" in catalog
    assert "operational_structural_tradeoff" in catalog
    assert "workflow_redesign_future_control" in catalog
    assert "harmful_actual_trap" in catalog
    assert "rectangular_overidentified" in catalog
    assert "weak_iv_rescued_by_extra_instrument" in catalog
