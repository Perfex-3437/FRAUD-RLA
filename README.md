# FRAUD-RLA

A research prototype that trains an XGBoost fraud classifier and a PPO agent against its decision boundary.

## Setup

```bash
python -m venv .venv
. .venv/bin/activate
pip install pandas numpy gymnasium xgboost joblib scikit-learn stable-baselines3
```

## Data

The full NIBSS datasets and trained artifacts are intentionally excluded from Git because they are generated locally and exceed GitHub's normal file-size limit. The repository includes `data/nibss_fraud_sample.csv` as a small example.

To run the training script, place the source dataset at `data/nibss_fraud_dataset.csv`, then create the cleaned training dataset:

```bash
python fix_dataset.py
python rl_fraud_attack.py
```

On the first run, `rl_fraud_attack.py` trains and saves the feature scaler, XGBoost classifier, and PPO agent under `models/`. Later runs load those saved artifacts. Set `FORCE_RETRAIN = True` only to deliberately rebuild them.
