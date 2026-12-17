# Architectural and Optimisation Effects in Kuzushiji-MNIST Classification

A comparative empirical study of **Multilayer Perceptrons (MLPs)** and a compact **Convolutional Neural Network (CNN)** for 10-class historical Japanese cursive character recognition on the **Kuzushiji-MNIST (KMNIST)** benchmark, implemented in PyTorch.

Developed for the **Hands-on Artificial Intelligence** course at **INESC TEC (LIAAD)** and the **Faculty of Engineering, University of Porto (FEUP)**.

---

## Overview

Historical Japanese cursive characters (*Kuzushiji*) exhibit substantial intra-class visual variation, making KMNIST a more challenging drop-in benchmark than standard MNIST. This project investigates:

1. **MLP Width vs. Depth:** Whether a shallow wide MLP or a deeper MLP performs better under an approximately matched parameter budget (~50K parameters).
2. **Optimization & Augmentation:** How Momentum SGD and Adam behave across architectures, and how conservative training-only affine augmentation affects CNN validation performance.
3. **Methodological Rigor:** A transparent evaluation comparing test-set confusion matrices, per-class recall, 95% Wilson score confidence intervals, and explicit threats to validity (confounded capacity/split sizes, checkpoint selection at the epoch cap, and validation vs. test selection).

---

## Repository Structure

```text
.
├── Documentation/
│   └── Kuzushiji_MNIST_MLP_CNN.pdf   # Full comparative final report
├── src/
│   ├── MLP_code.ipynb                # Wide & Deep MLP experiments (SGD vs. Adam)
│   └── CNN_code.ipynb                # CNN architecture, optimizer & augmentation experiments
└── README.md
```

---

## Dataset & Experimental Setup

- **Dataset:** [Kuzushiji-MNIST (ROIS-DS CODH)](https://github.com/rois-codh/kmnist) — 60,000 official training images and 10,000 official test images ($28 \times 28$ grayscale, 10 balanced classes).
- **MLP Pipeline:**
  - **Split & Preprocessing:** 50,000 train / 10,000 validation (`seed=7`), normalized with `mean=0.5, std=0.5`, batch size 64, no augmentation.
  - **Architectures:**
    - **Wide MLP:** `784 → 64 → 10` (ReLU, He/Kaiming normal init) — **50,890** trainable parameters.
    - **Deep MLP:** `784 → 56 → 36 → 24 → 10` (ReLU, He/Kaiming normal init) — **47,150** trainable parameters.
  - **Training:** Cross-entropy loss, Momentum SGD (`lr=0.01`, `momentum=0.9`) vs. Adam (`lr=0.001`), max 25 epochs, early stopping (`patience=5`) restoring best validation-loss weights.
- **CNN Pipeline (`KMNISTCNN`):**
  - **Split & Preprocessing:** Stratified 54,000 train / 6,000 validation (`seed=42`), standardized using training-only statistics (`mean=0.1917`, `std=0.3483`), batch size 128.
  - **Architecture:** 2 convolutional blocks (`Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2` with 32 and 64 channels) + classifier head (`Flatten 3136 → Dropout(0.25) → Linear(128) → ReLU → Dropout(0.25) → Linear(10)`) — **421,834** trainable parameters.
  - **Augmentation (training-only):** `RandomAffine(degrees=7, translate=(0.06, 0.06), scale=(0.95, 1.05))` (no flips, to preserve character identity).
  - **Training:** Cross-entropy loss, `weight_decay=1e-4`, max 15 epochs, early stopping (`patience=4`, `min_delta=1e-4`). Five manually specified runs: 4 augmented (SGD `0.01`/`0.03`, Adam `0.0005`/`0.001`) + 1 paired non-augmented run (Adam `0.0005`).

---

## Results

### Official Test Set Performance (10,000 Images)

| Configuration | Parameters | Test Accuracy | Macro-F1 | Errors | 95% Wilson CI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Wide MLP + Adam** | 50,890 | 85.80% | 85.77% | 1,420 | [85.10, 86.47]% |
| **Deep MLP + Adam** | 47,150 | 85.42% | 85.43% | 1,458 | [84.71, 86.10]% |
| **Wide MLP + SGD** | 50,890 | 85.38% | 85.37% | 1,462 | [84.67, 86.06]% |
| **Deep MLP + SGD** | 47,150 | 84.91% | 85.00% | 1,509 | [84.20, 85.60]% |
| **CNN + Adam (no aug.)** | 421,834 | **96.05%** | **96.05%** | **395** | [95.65, 96.41]% |

- The evaluated CNN achieves a **+10.25 percentage-point** accuracy gain and **72.18% fewer errors** (1,025 fewer misclassifications) than the best MLP.
- Recall improves across all 10 classes (gains from +3.6 pp to +15.7 pp), with the largest improvements on classes 9 (+15.7 pp) and 4 (+14.9 pp).

### CNN Validation Ranking (6,000 Images)

| Optimizer | Learning Rate | Augmentation | Best Epoch | Best Val Loss | Val Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SGD** (`momentum=0.9`) | 0.03 | Yes | 15 | **0.0340** | **99.03%** |
| **SGD** (`momentum=0.9`) | 0.01 | Yes | 13 | 0.0376 | 98.98% |
| **Adam** | 0.001 | Yes | 15 | 0.0382 | 98.97% |
| **Adam** | 0.0005 | Yes | 15 | 0.0388 | 98.97% |
| **Adam** | 0.0005 | No | 15 | 0.0451 | 98.85% |

---

## Methodological Notes & Limitations

As detailed in the [final report](Documentation/Kuzushiji_MNIST_MLP_CNN.pdf):

- **Confounded Architectural Comparison:** The CNN has $8.29\times$ more parameters than the wide MLP (95.19% concentrated in its first dense layer), uses 54,000 vs. 50,000 training images, and includes BatchNorm, Dropout, and weight decay. The accuracy gap therefore reflects the full system rather than an isolated causal effect of convolution.
- **Validation vs. Test Selection:** Augmented SGD (`lr=0.03`) ranked first on CNN validation, whereas Adam (`lr=0.0005`, no augmentation) was the configuration evaluated on the official test set.
- **Epoch Cap:** The tested CNN achieved its lowest validation loss at the 15-epoch limit, meaning full convergence was not established.

---

## Getting Started

### Requirements

- Python 3.9+
- `torch`, `torchvision`
- `scikit-learn`, `numpy`, `pandas`, `matplotlib`

### Installation & Execution

```bash
pip install torch torchvision scikit-learn numpy pandas matplotlib jupyter
```

Run either notebook in `src/` from top to bottom. Torchvision will automatically download the KMNIST dataset into `./data/` on the first run.

---

## Authors

- **Guillermo García de Miguel** — INESC TEC (Zaragoza, Spain) | *Design and experimental analysis of the Wide and Deep MLPs (SGD vs. Adam).*
- **Leonel Olímpio Silima** — FEUP & INESC TEC, LIAAD (Porto, Portugal) | *Design and experimental analysis of the CNNs (optimization, augmentation, and comparative report integration).*
````[cite: 17, 31, 32]