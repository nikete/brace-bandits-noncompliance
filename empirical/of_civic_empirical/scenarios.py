from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from of_civic_empirical.env import FiniteContextNoncomplianceEnv, LatentType


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    description: str
    highlight: str
    builder: Callable[[], FiniteContextNoncomplianceEnv]
    default_horizon: int
    default_seeds: int
    tracks: tuple[str, ...]


def strong_iv_binary_env() -> FiniteContextNoncomplianceEnv:
    return FiniteContextNoncomplianceEnv(
        contexts=[0],
        context_probabilities={0: 1.0},
        num_actions=2,
        latent_types={
            0: [
                (0.50, LatentType(compliance_map=(0, 1), reward_probs=(0.0, 1.0))),
                (0.25, LatentType(compliance_map=(0, 0), reward_probs=(0.0, 1.0))),
                (0.25, LatentType(compliance_map=(1, 1), reward_probs=(0.0, 1.0))),
            ]
        },
    )


def direct_control_equivalence_env() -> FiniteContextNoncomplianceEnv:
    return FiniteContextNoncomplianceEnv(
        contexts=[0, 1],
        context_probabilities={0: 0.5, 1: 0.5},
        num_actions=2,
        latent_types={
            0: [
                (1.0, LatentType(compliance_map=(0, 1), reward_probs=(0.8, 0.2))),
            ],
            1: [
                (1.0, LatentType(compliance_map=(0, 1), reward_probs=(0.25, 0.75))),
            ],
        },
    )


def proposition_private_signal_env() -> FiniteContextNoncomplianceEnv:
    return FiniteContextNoncomplianceEnv(
        contexts=[0],
        context_probabilities={0: 1.0},
        num_actions=2,
        latent_types={
            0: [
                (0.50, LatentType(compliance_map=(0, 0), reward_probs=(1.0, 0.0))),
                (0.50, LatentType(compliance_map=(1, 0), reward_probs=(0.0, 1.0))),
            ]
        },
    )


def weak_iv_binary_env() -> FiniteContextNoncomplianceEnv:
    return FiniteContextNoncomplianceEnv(
        contexts=[0],
        context_probabilities={0: 1.0},
        num_actions=2,
        latent_types={
            0: [
                (0.02, LatentType(compliance_map=(0, 1), reward_probs=(0.0, 1.0))),
                (0.49, LatentType(compliance_map=(0, 0), reward_probs=(0.0, 1.0))),
                (0.49, LatentType(compliance_map=(1, 1), reward_probs=(0.0, 1.0))),
            ]
        },
    )


def weak_iv_small_gap_env() -> FiniteContextNoncomplianceEnv:
    return FiniteContextNoncomplianceEnv(
        contexts=[0],
        context_probabilities={0: 1.0},
        num_actions=2,
        latent_types={
            0: [
                (0.01, LatentType(compliance_map=(0, 1), reward_probs=(0.49, 0.51))),
                (0.495, LatentType(compliance_map=(0, 0), reward_probs=(0.49, 0.51))),
                (0.495, LatentType(compliance_map=(1, 1), reward_probs=(0.49, 0.51))),
            ]
        },
    )


def homogeneity_violation_env() -> FiniteContextNoncomplianceEnv:
    return FiniteContextNoncomplianceEnv(
        contexts=[0],
        context_probabilities={0: 1.0},
        num_actions=2,
        latent_types={
            0: [
                (0.50, LatentType(compliance_map=(0, 1), reward_probs=(0.2, 0.9))),
                (0.50, LatentType(compliance_map=(0, 0), reward_probs=(1.0, 0.0))),
            ]
        },
    )


def operational_structural_tradeoff_env() -> FiniteContextNoncomplianceEnv:
    return FiniteContextNoncomplianceEnv(
        contexts=[0],
        context_probabilities={0: 1.0},
        num_actions=2,
        latent_types={
            0: [
                (0.80, LatentType(compliance_map=(1, 0), reward_probs=(0.4, 0.9))),
                (0.10, LatentType(compliance_map=(0, 1), reward_probs=(0.4, 0.9))),
                (0.10, LatentType(compliance_map=(1, 1), reward_probs=(0.4, 0.9))),
            ]
        },
    )


def workflow_redesign_future_control_env() -> FiniteContextNoncomplianceEnv:
    return FiniteContextNoncomplianceEnv(
        contexts=[0],
        context_probabilities={0: 1.0},
        num_actions=2,
        latent_types={
            0: [
                (0.70, LatentType(compliance_map=(1, 0), reward_probs=(0.2, 0.9))),
                (0.10, LatentType(compliance_map=(0, 1), reward_probs=(0.2, 0.9))),
                (0.20, LatentType(compliance_map=(0, 0), reward_probs=(0.2, 0.9))),
            ]
        },
    )


def harmful_actual_trap_env() -> FiniteContextNoncomplianceEnv:
    return FiniteContextNoncomplianceEnv(
        contexts=[0],
        context_probabilities={0: 1.0},
        num_actions=2,
        latent_types={
            0: [
                (0.70, LatentType(compliance_map=(1, 1), reward_probs=(0.9, 0.9))),
                (0.30, LatentType(compliance_map=(0, 1), reward_probs=(0.6, 0.1))),
            ]
        },
    )


def rectangular_overidentified_env() -> FiniteContextNoncomplianceEnv:
    return FiniteContextNoncomplianceEnv(
        contexts=[0],
        context_probabilities={0: 1.0},
        num_recommendations=3,
        num_treatments=2,
        latent_types={
            0: [
                (0.60, LatentType(compliance_map=(0, 1, 1), reward_probs=(0.0, 1.0))),
                (0.20, LatentType(compliance_map=(0, 0, 1), reward_probs=(0.0, 1.0))),
                (0.20, LatentType(compliance_map=(1, 1, 1), reward_probs=(0.0, 1.0))),
            ]
        },
    )


def weak_iv_rescued_by_extra_instrument_env() -> FiniteContextNoncomplianceEnv:
    return FiniteContextNoncomplianceEnv(
        contexts=[0],
        context_probabilities={0: 1.0},
        num_recommendations=3,
        num_treatments=2,
        latent_types={
            0: [
                (0.49, LatentType(compliance_map=(0, 0, 1), reward_probs=(0.0, 1.0))),
                (0.49, LatentType(compliance_map=(1, 1, 1), reward_probs=(0.0, 1.0))),
                (0.02, LatentType(compliance_map=(0, 1, 1), reward_probs=(0.0, 1.0))),
            ]
        },
    )


def rare_context_env() -> FiniteContextNoncomplianceEnv:
    return FiniteContextNoncomplianceEnv(
        contexts=[0, 1],
        context_probabilities={0: 0.95, 1: 0.05},
        num_actions=2,
        latent_types={
            0: [
                (0.50, LatentType(compliance_map=(0, 1), reward_probs=(0.0, 1.0))),
                (0.25, LatentType(compliance_map=(0, 0), reward_probs=(0.0, 1.0))),
                (0.25, LatentType(compliance_map=(1, 1), reward_probs=(0.0, 1.0))),
            ],
            1: [
                (0.50, LatentType(compliance_map=(0, 1), reward_probs=(1.0, 0.0))),
                (0.25, LatentType(compliance_map=(0, 0), reward_probs=(1.0, 0.0))),
                (0.25, LatentType(compliance_map=(1, 1), reward_probs=(1.0, 0.0))),
            ],
        },
    )


def scenario_catalog() -> dict[str, ScenarioSpec]:
    return {
        "direct_control_equivalence": ScenarioSpec(
            name="direct_control_equivalence",
            description="Classical direct-control regime with no action-treatment gap.",
            highlight="REC and TRT collapse when recommendations equal delivered treatments.",
            builder=direct_control_equivalence_env,
            default_horizon=2048,
            default_seeds=10,
            tracks=("REC", "TRT", "INF", "RECERT"),
        ),
        "strong_iv_easy": ScenarioSpec(
            name="strong_iv_easy",
            description="Benign one-context strong-IV problem.",
            highlight="Unsafe baselines can be much faster than BRACE when identification is easy.",
            builder=strong_iv_binary_env,
            default_horizon=4096,
            default_seeds=10,
            tracks=("REC", "TRT", "INF", "RECERT"),
        ),
        "private_signal_operational": ScenarioSpec(
            name="private_signal_operational",
            description="Operational recommendation strictly dominates any direct learner-measurable treatment policy.",
            highlight="REC can be superior to TRT even in a simple one-context environment.",
            builder=proposition_private_signal_env,
            default_horizon=4096,
            default_seeds=10,
            tracks=("REC", "TRT", "RECERT"),
        ),
        "weak_iv_abstention": ScenarioSpec(
            name="weak_iv_abstention",
            description="Near-singular compliance matrix with a large treatment gap.",
            highlight="BRACE certifies nothing and keeps wide intervals under weak identification.",
            builder=weak_iv_binary_env,
            default_horizon=2048,
            default_seeds=10,
            tracks=("REC", "TRT", "INF", "RECERT"),
        ),
        "weak_iv_small_gap": ScenarioSpec(
            name="weak_iv_small_gap",
            description="Near-singular compliance matrix and tiny structural gap.",
            highlight="Unsafe structural learners are noisy while BRACE should abstain.",
            builder=weak_iv_small_gap_env,
            default_horizon=4096,
            default_seeds=10,
            tracks=("TRT", "INF", "RECERT"),
        ),
        "operational_structural_tradeoff": ScenarioSpec(
            name="operational_structural_tradeoff",
            description="Homogeneous, invertible environment where REC-optimal and TRT-optimal policies differ.",
            highlight="Objective choice matters even when IV assumptions hold.",
            builder=operational_structural_tradeoff_env,
            default_horizon=4096,
            default_seeds=10,
            tracks=("REC", "TRT", "RECERT"),
        ),
        "workflow_redesign_future_control": ScenarioSpec(
            name="workflow_redesign_future_control",
            description="The current recommendation channel hides a treatment that would dominate under direct control.",
            highlight="Current participants may rationally prefer REC, while future redesign favors TRT and INF.",
            builder=workflow_redesign_future_control_env,
            default_horizon=4096,
            default_seeds=10,
            tracks=("REC", "TRT", "INF", "RECERT"),
        ),
        "harmful_actual_trap": ScenarioSpec(
            name="harmful_actual_trap",
            description="Selection on actual treatment makes Actual-UCB prefer the harmful action.",
            highlight="Observable realized treatment can still be a misleading update target.",
            builder=harmful_actual_trap_env,
            default_horizon=4096,
            default_seeds=10,
            tracks=("REC", "TRT", "RECERT"),
        ),
        "rectangular_overidentified": ScenarioSpec(
            name="rectangular_overidentified",
            description="Three recommendations identify two treatments through an overidentified compliance matrix.",
            highlight="Rectangular IV structure relaxes the paper's square-action restriction.",
            builder=rectangular_overidentified_env,
            default_horizon=4096,
            default_seeds=10,
            tracks=("REC", "TRT", "INF", "RECERT"),
        ),
        "weak_iv_rescued_by_extra_instrument": ScenarioSpec(
            name="weak_iv_rescued_by_extra_instrument",
            description="A third recommendation repairs a weak two-recommendation first stage.",
            highlight="Extra instruments can restore identification that fails in the square projection.",
            builder=weak_iv_rescued_by_extra_instrument_env,
            default_horizon=4096,
            default_seeds=10,
            tracks=("TRT", "INF", "RECERT"),
        ),
        "homogeneity_violation": ScenarioSpec(
            name="homogeneity_violation",
            description="Structural IV identity fails because reward differences depend on compliance type.",
            highlight="Certification cannot fix model misspecification when homogeneity is false.",
            builder=homogeneity_violation_env,
            default_horizon=2048,
            default_seeds=10,
            tracks=("REC", "TRT", "INF", "RECERT"),
        ),
        "rare_context": ScenarioSpec(
            name="rare_context",
            description="Two-context problem with one low-probability context.",
            highlight="Rare contexts make safe simultaneous guarantees expensive.",
            builder=rare_context_env,
            default_horizon=4096,
            default_seeds=10,
            tracks=("REC", "TRT", "RECERT"),
        ),
    }
