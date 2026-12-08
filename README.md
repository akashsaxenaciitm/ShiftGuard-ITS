# ShiftGuard-ITS

Code, configurations, and results for the article

> **ShiftGuard: Risk-Aware Spatiotemporal Traffic Forecasting under Compound Regime
> Shifts and Sensor Outages**
> Santosh Sahu, Ruchi Jain, Praveen Kumar Mannepalli, Akash Saxena, Kamlesh Ahuja,
> Dharmendra Yadav

The study asks whether a traffic forecaster stays accurate, reports honest
uncertainty, and knows when not to be trusted when detectors fail and traffic
conditions shift at the same time. It contributes:

- a **model-agnostic reliability recipe**: structured-outage training augmentation,
  a Laplace median–scale output, prequential node–horizon conformal calibration, an
  origin-level act/abstain controller certified on disjoint past data, and
  freshness-based evidence gating for silent sensors;
- a **deployment-feasible evaluation protocol**: outages persist across forecast
  origins, outcomes from failed sensors are withheld from calibration, and
  abstention is scored against a historical-profile fallback;
- a **recipe-versus-architecture test**: five standard baselines retrained with the
  identical recipe, and a full ablation of the compact reference model, ShiftGuard.

## Repository layout

| Path | Contents |
|---|---|
| `src/shiftguard/` | Models, baselines, outage generators, calibration, risk controller, metrics |
| `scripts/` | Data download and preprocessing, training, evaluation, statistics, table and figure builders |
| `configs/` | Experiment configuration |
| `tests/` | Automated tests |
| `artifacts/` | Per-run results (JSON), aggregated summaries (`artifacts/summary/*.csv`), environment manifest |
| `paper/` | Generated tables (`generated_*.tex`), figures, and bibliography |
| `paper_apin/` | Manuscript source (Springer Nature template) and Supplementary Information |
| `docs/` | Experimental protocol, model provenance notes, literature evidence matrix |

Trained checkpoints, saved outage masks, and prediction tensors are not tracked
because of their size; the scripts regenerate them deterministically from the fixed
seeds (1, 12, 42, 123, 2026).

## Data

METR-LA and PEMS-BAY are public benchmarks, available from the
[DCRNN data-preparation page](https://github.com/liyaguang/DCRNN#data-preparation)
and its [linked archive](https://drive.google.com/drive/folders/10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX).
PEMS-BAY originates from the California Department of Transportation
[Performance Measurement System](https://pems.dot.ca.gov/). The raw files are not
redistributed here; `scripts/download_data.py` fetches them and verifies checksums.

## Requirements

Python 3.11 or 3.12 with PyTorch (the confirmatory runs used PyTorch 2.13.0 with CUDA 13.0
on an NVIDIA GeForce RTX 5060 Laptop GPU). Install the package and its dependencies
with:

```bash
pip install -e ".[train,test]"
```

The exact package, CUDA, GPU, and driver snapshot is in `artifacts/environment.json`.

## Reproducing the results

```bash
# 1. Data
python scripts/download_data.py
python scripts/preprocess.py METR-LA
python scripts/preprocess.py PEMS-BAY

# 2. Classical controls and clean training (five seeds)
python scripts/evaluate_classical.py METR-LA
python scripts/train_ridge.py METR-LA
python scripts/run_matrix.py --datasets METR-LA PEMS-BAY --seeds 1 12 42 123 2026 --skip-stress

# 3. Validation-only reference-model selection
python scripts/validation_model_selection.py

# 4. Deployment-feasible evaluation (primary evidence) and its report
python scripts/evaluate_deployment.py --models shiftguard_noreliability staeformer
python scripts/aggregate_deployment.py
python scripts/build_deployment_report.py

# 5. Natural missingness, window-level stress (Supplementary Information), statistics
python scripts/run_natural_missingness_matrix.py
python scripts/run_stress_matrix.py
python scripts/aggregate_results.py
python scripts/statistical_tests.py
python scripts/stress_statistical_tests.py

# 6. Efficiency
python scripts/benchmark_efficiency.py --models staeformer shiftguard
python scripts/plot_efficiency_tradeoff.py
```

Every number in the manuscript is generated from the stored results in
`artifacts/`; literature-reported values are kept in a separate contextual table and
never enter significance tests.

## Building the manuscript

`paper_apin/` is a flat LaTeX folder. Compile `main.tex` (and `supplementary.tex`)
with pdfLaTeX and BibTeX, for example on Overleaf.

## Tests

```bash
pytest tests
```
