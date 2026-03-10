from __future__ import annotations

from collections.abc import Callable

from of_civic_empirical.algorithms.compliance_aware import (
    ActualUCBAgent,
    ChosenUCBAgent,
    ComplyUCBAgent,
    HierarchicalBanditAgent,
    ThompsonBoundedAgent,
)
from of_civic_empirical.algorithms.kallus import (
    TwoSLSAdaptiveAgent,
    TwoSLSEpsilonDecayAgent,
    TwoSLSFixedScheduleAgent,
)
from of_civic_empirical.algorithms.inference import NaiveStructuralIntervalAgent
from of_civic_empirical.algorithms.joint import RecertAgent
from of_civic_empirical.algorithms.of_civic import BraceAgent
from of_civic_empirical.runner import RunResult, run_agent


AgentBuilder = Callable[[], object]


def build_track(track_name: str, env) -> dict[str, AgentBuilder]:
    contexts = env.contexts
    num_recommendations = env.num_recommendations
    num_treatments = env.num_treatments
    recommendation_policies = env.enumerate_recommendation_policies()
    treatment_policies = env.enumerate_treatment_policies()
    is_square = num_recommendations == num_treatments

    if track_name == "REC":
        track = {
            "BRACE-REC": lambda: BraceAgent(
                contexts=contexts,
                num_recommendations=num_recommendations,
                num_treatments=num_treatments,
                objective="REC",
                delta=0.1,
                policy_class=recommendation_policies,
            ),
            "BRACE-REC-FAST": lambda: BraceAgent(
                contexts=contexts,
                num_recommendations=num_recommendations,
                num_treatments=num_treatments,
                objective="REC",
                delta=0.1,
                policy_class=recommendation_policies,
                exploration_strategy="adaptive",
                snapshot_period=32,
            ),
            "Chosen-UCB": lambda: ChosenUCBAgent(
                contexts=contexts,
                num_actions=num_recommendations,
            ),
            "ThompsonBounded": lambda: ThompsonBoundedAgent(
                contexts=contexts,
                num_actions=num_recommendations,
            ),
        }
        if is_square:
            track.update(
                {
                    "Actual-UCB": lambda: ActualUCBAgent(
                        contexts=contexts,
                        num_actions=num_recommendations,
                    ),
                    "Comply-UCB": lambda: ComplyUCBAgent(
                        contexts=contexts,
                        num_actions=num_recommendations,
                    ),
                    "HierarchicalBandit": lambda: HierarchicalBanditAgent(
                        contexts=contexts,
                        num_actions=num_recommendations,
                    ),
                }
            )
        return track

    if track_name == "TRT":
        track = {
            "BRACE-TRT": lambda: BraceAgent(
                contexts=contexts,
                num_recommendations=num_recommendations,
                num_treatments=num_treatments,
                objective="TRT",
                delta=0.1,
                policy_class=treatment_policies,
            ),
            "BRACE-TRT-FAST": lambda: BraceAgent(
                contexts=contexts,
                num_recommendations=num_recommendations,
                num_treatments=num_treatments,
                objective="TRT",
                delta=0.1,
                policy_class=treatment_policies,
                exploration_strategy="adaptive",
                snapshot_period=32,
            ),
            "BRACE-TRT-Partial": lambda: BraceAgent(
                contexts=contexts,
                num_recommendations=num_recommendations,
                num_treatments=num_treatments,
                objective="TRT",
                delta=0.1,
                policy_class=treatment_policies,
                structural_mode="partial",
                exploration_strategy="adaptive",
                snapshot_period=32,
            ),
            "2SLS-epsilon-decay": lambda: TwoSLSEpsilonDecayAgent(
                contexts=contexts,
                num_recommendations=num_recommendations,
                num_treatments=num_treatments,
                alpha=1.0,
            ),
            "2SLS-fixed-schedule": lambda: TwoSLSFixedScheduleAgent(
                contexts=contexts,
                num_recommendations=num_recommendations,
                num_treatments=num_treatments,
                alpha=1.0,
            ),
            "2SLS-adaptive": lambda: TwoSLSAdaptiveAgent(
                contexts=contexts,
                num_recommendations=num_recommendations,
                num_treatments=num_treatments,
                gamma=20.0,
            ),
        }
        if is_square:
            track.update(
                {
                    "Chosen-UCB": lambda: ChosenUCBAgent(
                        contexts=contexts,
                        num_actions=num_recommendations,
                    ),
                    "Actual-UCB": lambda: ActualUCBAgent(
                        contexts=contexts,
                        num_actions=num_recommendations,
                    ),
                }
            )
        return track

    if track_name == "INF":
        return {
            "BRACE-INF": lambda: BraceAgent(
                contexts=contexts,
                num_recommendations=num_recommendations,
                num_treatments=num_treatments,
                objective="INF",
                delta=0.1,
                policy_class=treatment_policies,
            ),
            "BRACE-INF-Partial": lambda: BraceAgent(
                contexts=contexts,
                num_recommendations=num_recommendations,
                num_treatments=num_treatments,
                objective="INF",
                delta=0.1,
                policy_class=treatment_policies,
                structural_mode="partial",
                exploration_strategy="adaptive",
                snapshot_period=32,
            ),
            "Naive-Structural-Intervals": lambda: NaiveStructuralIntervalAgent(
                contexts=contexts,
                num_recommendations=num_recommendations,
                num_treatments=num_treatments,
                policy_class=treatment_policies,
            ),
        }

    if track_name == "RECERT":
        return {
            "RECERT": lambda: RecertAgent(
                contexts=contexts,
                num_recommendations=num_recommendations,
                num_treatments=num_treatments,
                recommendation_policy_class=recommendation_policies,
                treatment_policy_class=treatment_policies,
            ),
        }

    raise ValueError(f"Unknown track: {track_name}")


def run_track(
    *,
    env,
    track: dict[str, AgentBuilder],
    horizon: int,
    seed: int,
    stop_on_identification: bool = False,
) -> dict[str, RunResult]:
    results: dict[str, RunResult] = {}
    for offset, (name, builder) in enumerate(track.items()):
        results[name] = run_agent(
            env=env,
            agent=builder(),
            horizon=horizon,
            seed=seed + offset,
            stop_on_identification=stop_on_identification,
        )
    return results
