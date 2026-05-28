# Dermatological Image Classification with Semantic Validation

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?logo=pytorch)
![WandB](https://img.shields.io/badge/Weights%20%26%20Biases-tracked-blue?logo=weightsandbiases)
![Dataset](https://img.shields.io/badge/Dataset-HAM10000-green)
![UTBM](https://img.shields.io/badge/UTBM-DS50%20H2025-lightgrey)

> **Multi-class skin lesion classification on HAM10000 — MobileNetV2 / ResNet50 with class weighting, data augmentation, and an OWL ontology semantic validation layer.**

---

## Overview

This project classifies dermoscopic images into 7 skin disease categories using deep learning. It goes beyond standard image classification by adding a **semantic validation step**: predictions are cross-checked against the [DERMO OWL ontology](http://purl.obolibrary.org/obo/DERMO.owl) (3521 classes) to flag clinically implausible outputs.

**Dataset:** [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) — 10,015 dermoscopic images across 7 lesion classes.

| Class | Label | Count |
|-------|-------|-------|
| Melanocytic nevi | `nv` | ~6705 (67%) |
| Melanoma | `mel` | ~1113 |
| Benign keratosis | `bkl` | ~1099 |
| Basal cell carcinoma | `bcc` | ~514 |
| Actinic keratoses | `akiec` | ~327 |
| Vascular lesions | `vasc` | ~142 |
| Dermatofibroma | `df` | ~115 |

---

## Pipeline

```
HAM10000 images + metadata CSV
    │
    ▼
EDA (class distribution, age/sex/localization plots, sample grid)
    │
    ▼
HAM10000Dataset (custom PyTorch Dataset)
  + class-weighted CrossEntropy (compute_class_weight)
    │
    ▼
MobileNetV2 / ResNet50 (ImageNet pretrained)
  + custom head: Dropout(0.4) → Linear(→7)
  + progressive unfreezing at step 2000
    │
    ▼
Evaluation: confusion matrix, classification_report
    │
    ▼
Semantic Validation (owlready2 + DERMO ontology)
  → flag ontologically implausible predictions
    │
    ▼
Interactive prediction: image + age/sex/localization → diagnosis + semantic check
```

---

## Key Results

```
              precision    recall  f1-score
bkl             0.68       0.33      0.45
nv              0.80       0.97      0.87
df              ...
mel             ...
...
```

Tracked with WandB project `DS50`.

---

## Stack

- `torch`, `torchvision` — MobileNetV2 / ResNet50, custom Dataset, training loop
- `wandb` — experiment tracking
- `sklearn` — class weight computation, classification report, confusion matrix
- `owlready2` — OWL ontology loading and semantic validation (DERMO ontology)
- `pandas`, `seaborn`, `matplotlib` — EDA and visualization

---

## Setup

```bash
# 1. Clone and install
git clone https://github.com/HaoqiTan/derm-classification
cd derm-classification
pip install -r requirements.txt

# 2. Download HAM10000 from Kaggle
# https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
# Extract to:  data/HAM10000_images_part_1/  and  data/HAM10000_images_part_2/
#              data/HAM10000_metadata.csv

# 3. Configure paths (.env or environment variables)
cp .env.example .env
# Edit .env:
#   WANDB_API_KEY=...
#   HAM10000_CSV=data/HAM10000_metadata.csv
#   HAM10000_PART1=data/HAM10000_images_part_1
#   HAM10000_PART2=data/HAM10000_images_part_2
#   OWL_PATH=dermatology.owl   (optional — only for semantic validation cells)

# 4. Run notebook
jupyter notebook DS50_Final_Skin_Disease_Classification.ipynb

# 5. (Optional) Random Forest baseline
jupyter notebook DS50_RandomForest.ipynb
```

> **Note on the OWL ontology:** The semantic validation cells require `dermatology.owl` (DERMO ontology).  
> Download from: https://obofoundry.org/ontology/dermo.html  
> These cells can be skipped without affecting the classification results.

---

## Project Structure

```
de