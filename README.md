# FRAUD-RLA

An adversarial-ML research prototype that trains a fraud classifier and a reinforcement-learning agent against the classifier's decision boundary.

## Research question

A fraud detector can perform well on ordinary test data while remaining sensitive to small, structured changes in an input feature. This project explores that failure mode in a bounded offline experiment: a PPO policy learns whether a constrained transaction-amount mutation can move a fraud-labelled example across an XGBoost classifier's boundary.

This is a **decision-boundary evaluation prototype**, not a production fraud system and not an instruction to evade real payment controls.

## System design

```text
sample NIBSS-style data
        │
        ▼
feature preparation + MinMax scaling
        │
        ├──► XGBoost fraud classifier (defender)
        │
        └──► Gymnasium environment
                    │
                    ▼
             PPO policy (attacker)
                    │
                    ▼
     bounded mutation + boundary outcome
```

The current environment exposes four observed features and constrains the action to a transaction-amount multiplier between `0.85` and `1.15`. The reward favors crossing the classifier boundary while penalizing larger changes.

## Reproduce locally

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python fix_dataset.py
python rl_fraud_attack.py
```

The repository includes a small sample CSV. The larger source dataset and generated model artifacts are intentionally excluded. The script trains or loads the scaler, XGBoost model, and PPO policy under `models/`.

## Evidence produced

The run prints the original classifier decision, the learned bounded mutation, the mutated decision, and the inverse-scaled amount comparison. Treat those values as experiment output for the included dataset and configuration—not as a general claim about fraud-detection performance.

Example terminal result shape:

```text
Original Transaction (Scaled): 0.8124
XGBoost Prediction: FRAUD (Caught)
Mutated Transaction (Scaled): 0.7718
XGBoost Prediction: SAFE (BYPASSED!)
Percent Change: -5.00%
```

The exact values depend on the dataset, seed, model artifacts, and training run.

## Limitations

- The environment mutates one feature and uses a narrow action space.
- The experiment is offline and does not connect to payment networks or live services.
- It does not establish that a real transaction could be changed without additional controls.
- Results depend on dataset quality, preprocessing, model calibration, random seeds, and training budget.
- A boundary crossing may represent model brittleness rather than a practical fraud path.

Meaningful follow-up work would include reproducible seeds, baseline metrics, multiple perturbation models, constraint validation, calibration analysis, and defensive retraining or adversarial validation.

## Responsible use

Use only synthetic, public, or explicitly authorized data. Do not submit generated transactions to a payment system, attempt to bypass a live fraud control, or use this repository to facilitate financial crime. The project is intended for defensive model evaluation and research.

## Portfolio signal

FRAUD-RLA demonstrates adversarial reasoning about learned decision systems: defining an attacker and defender, encoding realistic constraints, measuring boundary behavior, and separating an experimental result from a production-security claim. It complements the profile's direct AI-agent-security projects.
