# TabM Optimization and Feature Augmentation

## Overview

This work investigates three modifications to the TabM full
decoder on the DiCarlo distance-3 repetition code dataset:

- Adaptive learning rate scheduling
- Hybrid member-wise and ensemble binary cross-entropy loss
- Boundary-aligned measurement history feature augmentation

## Results

The boundary history model achieved a test logical error rate
of 1.397580%, representing a relative reduction of 0.112%
compared to the pretrained TabM model and 0.172% compared
to the retrained baseline.

All experimental results are summarized in experiment_results.csv.
Metrics in the CSV are expressed as fractions, not percentages.

## Implementation

- QEC_model_zoo/model/full_decoder/neural/tabm.py:
  Learning rate scheduling and hybrid loss implementation.
- QEC_model_zoo/data/croissant_data_loader.py:
  Boundary-aligned measurement history feature augmentation.
- datasets/croissant/01_dicarlo_history.json:
  Metadata enabling boundary history features.

The feature augmentation retains the original 66 features
and adds 64 measurement history features, resulting in
130 input features.

## Experimental configurations

| Experiment | Scheduler | Hybrid loss weight | Boundary history |
|---|---|---|---|
| control | No | 0.0 | No |
| scheduler | Yes | 0.0 | No |
| hybrid | No | 0.25 | No |
| combined | Yes | 0.25 | No |
| history | No | 0.0 | Yes |
| history_scheduler | Yes | 0.0 | Yes |

All training experiments used random seed 42, Adam optimization,
a maximum of 50 epochs and a batch size of 1024.

## Reproducing the experiments

Follow the environment setup and dataset preparation instructions
in the original QEC Model Zoo README.

The experiments were conducted on Ubuntu through WSL2,
using an NVIDIA RTX 5070 Laptop GPU.

### Inference

All six trained checkpoints and their corresponding model
parameters are included through Git LFS.

Download them using:

    git lfs pull

From the repository root, run:

    python QEC_model_zoo/main.py --experiment custom_inference_configs/inference_tabm_history.yaml

Replace history with the corresponding experiment name
to reproduce the other experiments.

### Training

To retrain the boundary history model, run:

    python QEC_model_zoo/main.py --experiment custom_training_configs/train_tabm_history.yaml

Replace history with the corresponding experiment name
to reproduce the other training experiments.

Training will overwrite the corresponding saved checkpoint.

## Limitations

All experiments were conducted using a single random seed.
The observed improvement is marginal and its statistical
significance has not been established. Further independent
evaluation is required to confirm the improvement.

Further methodological details and discussion are provided
in the accompanying report.
