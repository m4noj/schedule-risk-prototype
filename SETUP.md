# Start here

## 1. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Run included synthetic model

```bash
python scripts/predict_example.py --towers 2 --floors 3 --deadline 34
```

## 3. Run tests

```bash
python tests/test_cpm.py
python tests/test_sim.py
python tests/test_model.py
python tests/test_csv_input.py
python tests/test_deadline_metrics.py
python tests/test_model_artifact.py
```

## 4. Regenerate and retrain

```bash
python data/build_dataset.py
python train/train_histgb.py
python eval/evaluate_all.py
python scripts/make_plots.py
```

This regenerates the synthetic splits, overwrites the manifest, retrains the candidate regressors and recalculates test metrics. Preserve a copy of the included artefacts before rerunning if you need to compare versions.

## 5. Optional interface

```bash
pip install -r requirements-app.txt
streamlit run app/app.py
```

## Scope reminder

This repository contains only a synthetic demonstration. Its assumptions and numerical performance do not establish accuracy on actual construction projects.
