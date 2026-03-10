# Implementation Plan

## Reading of the paper

The paper is most concrete in the finite-context square-IV regime. That is the right place
to start the empirical study because:

- the paper gives a fully specified algorithm there;
- the theoretical claims are finite-sample and objective-specific;
- the closest literature baselines can be mapped into the same simulator by maintaining
  per-context state.

The rich-context score in Section 6 is a roadmap rather than a complete online algorithm,
so it is not part of the first implementation tranche.

## Benchmark scope

The study is split into three tracks.

### REC track

Goal: compare algorithms that optimize recommendation welfare in the current workflow.

Algorithms:

- `BRACE-REC`
- `Chosen-UCB` / `UCB-ITT`
- `Actual-UCB` / `UCB-AT`
- `Comply-UCB`
- `HierarchicalBandit`
- `ThompsonBounded`

Primary metrics:

- cumulative operational regret;
- probability of identifying the REC-optimal policy;
- commit time when the algorithm has an explicit stopping rule.

### TRT track

Goal: compare algorithms that learn the best treatment rule under homogeneity and
identifiability.

Algorithms:

- `BRACE-TRT`
- `2SLS-epsilon-decay`
- `2SLS-fixed-schedule`
- `2SLS-adaptive`
- `Chosen-UCB` and `UCB-AT` as negative controls for structural learning

Primary metrics:

- simple regret of the final estimated treatment policy;
- probability of recovering the TRT-optimal policy;
- identification time;
- certification rate for BRACE.

### INF track

Goal: test the paper's anytime-valid interval construction.

Algorithms:

- `BRACE-INF`
- naive plug-in structural intervals without certification or anytime correction

Primary metrics:

- phase-endpoint coverage;
- all-time coverage under optional stopping by piecewise-constant extension;
- mean interval width;
- certified-context share.

## Environment suite

The simulator uses latent compliance types and treatment-specific Bernoulli rewards.
Each environment defines:

- a finite context distribution `nu`;
- a finite action/treatment set `[K]`;
- per-context latent type mixtures, where a type contains:
  - a compliance map `z -> x`;
  - treatment reward probabilities `P(Y = 1 | x, type, w)`.

This is expressive enough for both identification-friendly and identification-failing cases.

Planned environments:

1. `strong_iv_contextual`: homogeneous, well-conditioned compliance matrices.
2. `weak_iv_contextual`: homogeneous but nearly singular compliance matrices.
3. `objective_mismatch_private_signal`: REC strictly dominates any direct learner-measurable
   treatment policy, matching Proposition 1.
4. `homogeneity_violation`: structural target exists but `g != P mu`, so IV inversion is
   misspecified.
5. `rare_context`: one low-probability context stresses context aggregation and stopping.

## Design decisions

- All contextual baselines are implemented as one independent noncontextual learner per
  observed context. This keeps the comparison honest: every algorithm sees the same
  context and can condition on it before acting.
- REC and TRT are evaluated separately because the paper's central claim is that they are
  distinct objectives, not different metrics for the same objective.
- Literature baselines from offline IV, DML, or binary-IV ATE inference are excluded from
  the first tranche because they target different estimands and would confound the study.

## TDD sequence

1. Lock down the simulator:
   exact policy values, compliance matrices, and policy enumeration.
2. Lock down BRACE math:
   phase statistics, certification, local intervals, aggregation, and stopping.
3. Lock down literature baselines:
   protocol updates, 2SLS plug-in estimates, and exploration schedules.
4. Lock down end-to-end benchmark behavior with a smoke test over a small horizon and a
   fixed seed.

## Acceptance criteria

- tests cover simulator correctness, exact REC/TRT values, and key algorithm invariants;
- BRACE REC/TRT stop only when intervals separate in tests with deterministic data;
- BRACE falls back to vacuous structural intervals when certification fails;
- 2SLS baselines recover the correct treatment in a strong-IV toy problem;
- the experiment runner produces comparable summaries for REC, TRT, and INF tracks.
