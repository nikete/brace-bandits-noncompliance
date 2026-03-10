# BRACE: Bandits with Recommendations, Abstention, and Certified Effects

This repository contains the paper source, empirical benchmark code, and Lean
formalization for the BRACE project on bandits with noncompliance.

## Repository layout

- `paper/`: arXiv-ready LaTeX source and figures.
- `empirical/`: Python package, tests, and benchmark artifacts for the finite-context empirical study.
- `lean/`: Lean project formalizing the finite-context core results.

## Quick start

### Paper

Build the manuscript from `paper/`:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

### Empirical benchmark

Run the empirical tests from `empirical/`:

```bash
cd empirical
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q --assert=plain
```

Regenerate the benchmark report:

```bash
cd empirical
python -m of_civic_empirical.report --output-dir artifacts/latest_brace
```

### Lean formalization

Build the Lean development from `lean/`:

```bash
cd lean
lake build
```

## Included benchmark outputs

The committed benchmark artifacts under `empirical/artifacts/latest_brace/`
correspond to the current paper figures and summary tables.
