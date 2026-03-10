# BRACE Empirical Study

This package implements a finite-context empirical benchmark for the algorithms
in the paper in `../paper/` and the closest comparable baselines from the cited
noncompliance bandit literature.

The benchmark is organized around three objectives from the paper:

- `REC`: operational recommendation welfare in the current workflow.
- `TRT`: structural treatment learning for a future direct-assignment regime.
- `INF`: sequential interval validity for structural policy values.

Implemented components are documented in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

## Development

Run the tests with:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q --assert=plain
```

Generate the benchmark report with:

```bash
python -m of_civic_empirical.report --output-dir artifacts/latest_brace
```
