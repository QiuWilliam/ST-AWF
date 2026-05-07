# ST-AWF

Official code for the paper **"Spatial-temporal Attributes Enhanced Prompt Weighting and Fusion for Video Recognition"**.

## Overview

This repository contains training and evaluation code for ST-AWF, along with configuration files for zero-shot, few-shot, and base-to-novel settings.

## Repository Structure

- `main.py`: training and evaluation entry point.
- `configs/`: experiment configurations.
- `datasets/`: dataset loaders and pipelines.
- `datasets_splits/`: dataset split files.
- `labels/`: label lists for supported datasets.
- `trainers/`: model trainers.
- `utils/`: common utilities (config, logging, optimizer, etc.).

## Installation

```bash
pip install -r requirements.txt
```

## Data Preparation

Update the dataset root in your chosen config file (replace `<dataset_name>` with the dataset name, e.g., `kinetics400`):

```yaml
DATA:
  ROOT: '/path/to/dataset/<dataset_name>'
```

Ensure the split files in `datasets_splits/` and label lists in `labels/` match your dataset layout.

## Training

```bash
torchrun --nproc_per_node <num_gpus> main.py --config configs/zero_shot/train/k400/16_16_vifi_clip.yaml --output exp
```

You can override config values with `--opts KEY VALUE` and adjust batch size or accumulation with `--batch-size` and `--accumulation-steps`.

## Evaluation

```bash
torchrun --nproc_per_node <num_gpus> main.py --config <config.yaml> --resume <checkpoint.pth> --only_test
```
