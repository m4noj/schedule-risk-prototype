# NirmanNet — Synthetic Construction Schedule Risk Demo

NirmanNet is an educational research prototype for exploring probabilistic completion-time estimation on a simplified multi-tower activity network. It combines a directed acyclic graph (DAG), Critical Path Method (CPM), Monte Carlo simulation and quantile-regression models.

> **Important:** This repository uses only generated synthetic scenarios. Its numerical results measure how well a fitted surrogate approximates the included simulator. They are not evidence of accuracy on real construction projects and must not be used for contractual, safety-critical or operational scheduling decisions.

## What the demo does

1. Builds a simplified activity network with site-level excavation/foundation tasks and repeated floor-level work packages.
2. Computes deterministic earliest-start/earliest-finish times using CPM.
3. Samples uncertain activity durations and runs the network repeatedly with Monte Carlo simulation.
4. Extracts 36 aggregate graph-derived features and trains quantile regressors for P10–P90 of the simulated completion-time distribution.
5. Compares model predictions with independent Monte Carlo reference samples on held-out synthetic scenarios.

The model estimates the completion time of this **illustrative core network only**. It does not model procurement, approvals, weather-event occurrence, rework, commissioning, possession, detailed calendars or resource-constrained scheduling. The fixed activity sequence is a modelling choice, not an industry standard.

## Synthetic assumptions and provenance

All durations, project sizes, worker metadata and uncertainty multipliers are generic values selected for this demonstration. They are not collected from a company, engineer, contractor, historical project or external dataset. The uniform independent duration distribution is a transparent baseline assumption. The generated datasets and weights included in this repository are freshly created from the public code and this synthetic configuration.

See [`data/DATA_CARD.md`](data/DATA_CARD.md) for the complete data-generation specification and [`MODEL_CARD.md`](MODEL_CARD.md) for intended use and limitations.

## Quick start (Linux / Debian)

Python 3.11–3.13 is recommended. Run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run a prediction with the included synthetic-trained artefact:

```bash
python scripts/predict_example.py --towers 2 --floors 3 --deadline 34
```

The output reports deterministic CPM duration, predicted P10–P90 quantiles and (only when the supplied deadline lies inside the predicted P10–P90 interval) a coarse inverse-interpolation estimate. This probability is approximate and simulator-based.

## Reproduce the public synthetic experiment

The archive includes the generated datasets, fitted model and metric summaries for immediate demonstration. To regenerate them from source, run:

```bash
python data/build_dataset.py
python train/train_histgb.py
python eval/evaluate_all.py
python scripts/make_plots.py
```

The default dataset profile is deliberately compact for a laptop demo: 200 training projects, 40 validation projects and 40 projects in each of four test groups. Simulation counts and random seeds are recorded in `data/generated/manifest.json`. Regeneration overwrites the generated split files and should be followed by retraining and reevaluation.

Run the functional checks (the test files expose direct test runners):

```bash
python tests/test_cpm.py
python tests/test_sim.py
python tests/test_model.py
python tests/test_csv_input.py
python tests/test_deadline_metrics.py
python tests/test_model_artifact.py
```

## Optional Streamlit interface

```bash
pip install -r requirements-app.txt
streamlit run app/app.py
```

## Project structure

```text
sim/                 CPM, DAG generator and Monte Carlo engine
data/                Synthetic dataset builder, data card and CSV template
models/              Inference and domain validation helpers
models/weights/      Public synthetic-trained model artefacts
train/               Quantile-model training and baseline comparisons
eval/                Held-out synthetic evaluation and metrics
app/                 Optional Streamlit interface
scripts/             CLI example, CSV prediction and plotting
tests/               Simulator, model and input tests
results/             Public synthetic metrics and plots
```

## Results from the included synthetic run

The selected inference bundle is **Ridge regression**, chosen by validation pinball loss. Its mean P10–P90 quantile MAE on the four held-out synthetic groups was:

| Test group | Mean quantile MAE |
|---|---:|
| Held-out configurations (in-domain) | 0.231 days |
| Upper-size tail slice | 0.412 days |
| Wider uncertainty-range stress | 0.306 days |
| Combined upper-size / uncertainty stress | 0.399 days |

Each group contains 40 generated projects. Metrics compare model outputs with independent finite Monte Carlo reference samples. The upper-size test is a tail-slice experiment, not an independent size-OOD guarantee. The stress results are properties of this synthetic experiment only. Full metrics and project-bootstrap intervals are in `results/metrics_summary.csv` and `results/metrics_all.json`.

![Synthetic test quantile MAE comparison](results/plots/model_comparison_mae.png)

![Synthetic quantile calibration](results/plots/quantile_calibration.png)

## Model interpretation

The selected application model is determined by validation pinball loss from the implemented candidates. Separate quantile models estimate the log ratio `log(T / T_CPM)` at nine levels from P10 to P90. Predicted duration quantiles are reconstructed as `T_CPM * exp(predicted_log_ratio)` and made non-decreasing to prevent quantile crossing.

A smaller validation loss is a model-selection result for this generated experiment only. It does not establish superiority on real project data. The test reference is itself a finite Monte Carlo estimate, not exact ground truth.

## Responsible use

- Do not upload company schedules, client or worker identifiers, internal correspondence, private model files or company-calibrated artefacts to this repository.
- Do not interpret synthetic metrics as real-world forecast accuracy.
- Do not use the demo for possession-date commitments, contractual decisions, resource allocation or safety-critical decisions.
- Validate activity topology, duration assumptions, calendar semantics and resource constraints with qualified domain specialists before attempting any operational adaptation.

## Licence

Released under the MIT License. See [`LICENSE`](LICENSE).
