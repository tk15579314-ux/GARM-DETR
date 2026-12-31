# GARM-DETR

Official implementation of **GARM-DETR: Quality-Supervised Refinement Residual Modulation for X-Ray Prohibited Item Detection**.

## Overview

GARM-DETR introduces quality-supervised refinement residual modulation into RT-DETR through three components:

- Candidate Anchoring (CA)
- Refinement Guidance Estimator (RGE)
- Adaptive Refinement Modulation (ARM)

## Installation

    conda create -n garm-detr python=3.10 -y
    conda activate garm-detr

Install PyTorch and Torchvision for your CUDA environment:

https://pytorch.org/get-started/locally/

Install the remaining dependencies:

    pip install -r requirements.txt

## Datasets

| Dataset | Official download page |
| --- | --- |
| HiXray | https://github.com/HiXray-author/HiXray |
| PIDRay (expanded version) | https://github.com/lutao2021/PIDray |

Datasets must be obtained from their original providers in accordance with their terms of use.

Prepare COCO-format annotations using the following directory structure.

    dataset/
    ├── hixray/
    │   ├── images/train/
    │   ├── images/val/
    │   └── annotations/
    │       ├── instances_train.json
    │       └── instances_val.json
    ├── pidray_yolo/
    │   └── images/
    │       ├── train/
    │       └── val/
    └── pidray/
        └── annotations/
            ├── instances_train.json
            └── instances_val.json

Preserve the original dataset splits, class mapping, and negative images. For YOLO-format annotations, the conversion utilities are provided in the tools directory. Use zero-based contiguous COCO category IDs (0–7 for HiXray and 0–11 for PIDRay) consistent with the released configurations. Use the original COCO annotations if they already match the required layout and mapping.

For PIDRay, the conversion utility expects labels under `dataset/pidray_yolo/labels/train/` and `dataset/pidray_yolo/labels/val/`. Verify that the class order in the conversion script matches your source annotations before running it.

    python tools/convert_pidray_yolo_to_coco_full.py

## Training

Run commands from the repository root.

### HiXray

    python tools/train.py -c configs/rtdetr/rtdetr_r50vd_6x_hixray_icqr_v22a_full_seed2026.yml --seed 2026

### PIDRay

    python tools/train.py -c configs/rtdetr/rtdetr_r50vd_6x_pidray_icqr_v22a_full_seed2026.yml --seed 2026

The corresponding RT-DETR baseline configurations are also included.

## Evaluation

    python tools/train.py -c configs/rtdetr/rtdetr_r50vd_6x_hixray_icqr_v22a_full_seed2026.yml -r /path/to/your/checkpoint.pth --test-only

## Model Weights

Source code, experiment configurations, and dataset preparation utilities are provided. Trained GARM-DETR checkpoints are not distributed.

Users can train their own models with the provided configurations. The HiXray configuration uses the upstream RT-DETR backbone initialization; those upstream weights are not included in this repository.

## Acknowledgements

This implementation is based on [RT-DETR](https://github.com/lyuwenyu/RT-DETR).

We thank the authors of RT-DETR, HiXray, and PIDRay.

This repository contains modifications to the original RT-DETR implementation, including the decoder, criterion, shared encoder code, and dataset-specific configuration and utilities. The published GARM-DETR configurations use the native encoder path; optional legacy X-ray encoder enhancement code is not enabled.

## License

Apache License 2.0. See [LICENSE](LICENSE).
