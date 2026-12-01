# Student Risk Early-Warning with Bayesian Networks & Fairness Audit

A focused machine learning and probabilistic modeling project predicting secondary-school failure risk (final grade below 10 out of 20 on the [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) dataset), comparing model variants, and auditing group disparities.

Core components are implemented from scratch in NumPy rather than wrapped in a black-box graphical model library:
- **Discrete Bayesian Network (`src/student_risk/bayesnet.py`)**: CPT fitting with hierarchical Dirichlet smoothing, Markov blankets, and `do()` interventions.
- **Exact & Sampling Inference (`src/student_risk/inference.py`)**: Variable elimination, prior sampling, rejection sampling, and likelihood weighting, verified against brute-force joint enumeration and the textbook sprinkler network.
- **Fairness Audit (`src/student_risk/fairness.py`)**: Per-group metrics, max-minus-min gaps evaluated via permutation tests (rather than upward-biased bootstrap percentile intervals), and counterfactual attribute-flip checks.

## Model Variants Compared

- **`unaware`**: Excludes `sex`, `address`, and `parent_edu` ("fairness through unawareness").
- **`aware`**: Includes `sex`, `address`, and `parent_edu` directly as parents of `risk`.
- **`naive_bayes`**: Treats `risk` as the sole parent of every feature.
- **`logreg_unaware`**: One-hot encoded logistic regression baseline on the same features as `unaware`.

Run without `--include-g1` for a pre-term warning (no grades) or with `--include-g1` to include the first-period grade (`G1`).

## How to Run Locally

```bash
git clone <your-repo-url>
cd student-risk-bayes

python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

pip install -e ".[dev]"
pytest -q
```

Run the audit experiment (downloads the UCI dataset via `ucimlrepo`, or pass `--csv path/to/student-por.csv` / `--synthetic` for a quick smoke test):

```bash
python scripts/run_audit.py
python scripts/run_audit.py --include-g1 --out results_g1
```

Outputs are written to `results/summary.md`, CSV tables, and `results/figures/*.png`.
