# C4-Net: A Transformer–CNN Fuzzy Ensemble Model for Cervical Cancer Cell Classification

C4-Net combines a vision transformer (**EVA-02 Large**) and a lightweight CNN (**MobileNetV3-Large, ImageNet-21k pre-trained**) with a parameter-free **fuzzy rank-based ensemble**. Both models are fine-tuned on the same data splits, and their class probabilities are fused to give the final prediction.

## Notebooks

| Notebook | Dataset | Platform | What it does |
|---|---|---|---|
| `C4Net_SIPaKMeD_5fold.ipynb` | SIPaKMeD (4,049 single-cell images, 5 classes) | Kaggle (GPU T4) | 5-fold CV: trains EVA-02 and MobileNetV3, applies the fuzzy ensemble, reports metrics, McNemar tests, confusion matrix and training curves |
| `C4Net_BMT_5fold.ipynb` | BMT (600 multicellular ThinPrep images, 3 classes) | Google Colab (GPU L4) | Same pipeline on BMT |

Both notebooks are saved with their outputs, so all results can be read without re-running them.

## Results (stratified 5-fold cross-validation, mean ± SD)

**SIPaKMeD (5 classes)**

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| EVA-02 | 98.25 ± 0.55% | 0.9826 ± 0.0055 | 0.9826 ± 0.0054 | 0.9825 ± 0.0055 |
| MobileNetV3 | 97.31 ± 0.73% | 0.9735 ± 0.0069 | 0.9733 ± 0.0072 | 0.9730 ± 0.0074 |
| **C4-Net** | **98.27 ± 0.49%** | **0.9828 ± 0.0049** | **0.9829 ± 0.0048** | **0.9828 ± 0.0049** |

**BMT (NILM / LSIL / HSIL)**

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| EVA-02 | 97.00 ± 1.39% | 0.9717 ± 0.0123 | 0.9700 ± 0.0139 | 0.9702 ± 0.0138 |
| MobileNetV3 | 94.83 ± 3.25% | 0.9494 ± 0.0320 | 0.9483 ± 0.0325 | 0.9482 ± 0.0326 |
| **C4-Net** | **97.50 ± 1.18%** | **0.9757 ± 0.0111** | **0.9750 ± 0.0118** | **0.9751 ± 0.0117** |

The notebooks also report MobileNetV3 with ImageNet-1k weights for comparison.

## Datasets

- **SIPaKMeD:** Plissiti et al., ICIP 2018. Add it to the Kaggle notebook as an input dataset. The notebook uses the cropped single-cell images.
- **BMT (Brown Multicellular ThinPrep):** Welch et al., *Scientific Data* 11, 1444 (2024), available from Synapse (doi:10.7303/syn55259257). Put the images in Google Drive and set `BMT_DIR` in the notebook. Annotated duplicate copies are excluded automatically.

## Evaluation protocol

- **SIPaKMeD:** 5 stratified folds (seed 42). Per fold, one fold is the test set, and the rest is split 85/15 into train/validation (about 2,753/486/810 images). 25 epochs.
- **BMT:** 5 stratified folds (seed 42), 360/120/120 train/validation/test images per fold. 50 epochs.
- **Checkpoints:** selected by validation accuracy. Test data are used only for reporting.

## Main settings

- **Optimiser:** AdamW (weight decay 0.05) with cosine schedule and 2-epoch warm-up, mixed precision.
- **Learning rate / batch size:** EVA-02: lr 3e-5, batch 16. MobileNetV3: lr 1e-4, batch 32.
- **Regularisation:** label smoothing 0.1; Mixup (α 0.8) / CutMix (α 1.0) on 50% of batches, switched off for the last 3 epochs; SupCon loss (τ 0.07, weight 0.1).
- **Input size:** 224×224, except MobileNetV3 on BMT, which uses 448×448.

## Requirements

Python 3, PyTorch, `timm`, scikit-learn, SciPy, pandas, matplotlib, seaborn. The notebooks install anything missing.
