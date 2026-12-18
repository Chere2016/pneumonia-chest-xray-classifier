# Pneumonia Detection from Chest X-Rays

This model looks at a chest X-ray and says whether it shows pneumonia or a normal lung. I built it in PyTorch for a medical image classification course in my Master's.

The best model (Exp 5) finds **403 of 409 pneumonia cases (98.5% recall)** in a held-out test set of 582 X-rays. It also raises 22 false alarms on the 173 normal X-rays.

In medical screening, missing a sick patient is worse than a false alarm, because a doctor checks every flagged image anyway. That is why I focused on recall (how many sick patients are found) and not only accuracy.

## Data

The dataset is the [Kaggle Chest X-Ray Pneumonia dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia): 5,856 X-rays of children, labelled NORMAL or PNEUMONIA.

**A new split by patient.** Some patients have more than one X-ray. In the original Kaggle split, the same patient can appear in both training and test, so the model is tested on people it has already seen. `scripts/split_data.py` reads the patient ID from each file name and splits the patients 80/10/10 into train, validation and test. Each patient is in only one set.

**Class imbalance.** There are about 3 times more pneumonia images than normal ones. A `WeightedRandomSampler` picks normal images more often, so batches are roughly balanced.

**Preprocessing.** X-rays have different shapes. `scripts/preprocess_images.py` pads each image with black borders to make it square, then resizes it to 224x224. This keeps the lungs from being stretched.

**Augmentation.** Only random horizontal flips during training.

## Model

A small CNN written from scratch, called `MedicalCNN`, with about 422,000 parameters.

```
Input X-ray (3 x 224 x 224)
  -> 4 conv blocks, each: Conv 3x3 -> BatchNorm -> ReLU -> MaxPool
     channels 32 -> 64 -> 128 -> 256
  -> Global average pooling (one number per channel)
  -> Linear 256 -> 128 -> ReLU -> Dropout 0.5
  -> Linear 128 -> 1  (score for pneumonia)
```

Global average pooling takes the average of each feature map instead of flattening it. This keeps the model small.

During training, the model with the best validation AUC is saved.

## Experiments

All six runs use the same model. I changed mostly the learning rate and how it goes down over time (the scheduler).

| Exp | What changed | Val AUC | Test recall | Test F1 | Missed / false alarms |
|-----|--------------|---------|-------------|---------|----------------------|
| 1 | Baseline, learning rate 1e-3 | 0.9929 | not run | not run | - |
| 2 | Learning rate 1e-4, ReduceLROnPlateau | 0.9903 | 0.8900 | 0.9309 | 45 / 9 |
| 3 | Gentler learning rate drops | 0.9920 | 0.9609 | 0.9656 | 16 / 12 |
| 4 | Cosine schedule with restarts | 0.9925 | 0.9951 | 0.9389 | 2 / 51 |
| **5** | **Cosine schedule, no restarts** | **0.9932** | **0.9853** | **0.9664** | **6 / 22** |
| 6 | Warm-up, then cosine schedule | 0.9927 | 0.9927 | 0.9323 | 3 / 56 |

What I learned from them:

- **Exp 2:** a bug in `train.py` ignored the scheduler settings in the config. The learning rate dropped to almost zero, and most epochs learned nothing. Exp 3 fixed the bug.
- **Exp 4 and 6** missed almost no pneumonia cases, but called many normal lungs sick (51 and 56 false alarms).
- **Exp 5** had the best balance: few missed cases and fewer false alarms. It also had the highest validation AUC.

## Results (Exp 5, test set)

| Metric | Score |
|--------|-------|
| Recall (pneumonia found) | 98.53% |
| Precision (flagged images that are really pneumonia) | 94.82% |
| Specificity (normal lungs called normal) | 87.28% |
| F1 | 0.9664 |
| Accuracy | 95.19% |
| AUC | 0.9787 |

![Confusion matrix](models/medical_cnn_chest_xray_exp5_test_cm_t0.5.png)

![Sample predictions](models/medical_cnn_chest_xray_exp5_sample_predictions.png)

*20 test images. The evaluation script picks some wrong predictions on purpose, so the share of red is higher than in the full test set. All 4 mistakes shown here are normal lungs called pneumonia.*

## How to run it

1. Download the dataset from Kaggle (link above) and put its `train`, `val` and `test` folders in `data/`.
2. Install the packages:
   ```bash
   pip install torch torchvision scikit-learn matplotlib pyyaml pillow tqdm wandb
   ```
3. Make the patient-level split, then pad and resize the images. Both scripts have the data path written at the top, so change it to your own first. Note: `split_data.py` moves the files, it does not copy them.
   ```bash
   python scripts/split_data.py
   python scripts/preprocess_images.py
   ```
4. Train the best setup:
   ```bash
   python src/train.py --config configs/train_config_exp5.yaml
   ```
   The scripts in `scripts/` start the same runs, but they were written for a university server. Change the folder and GPU number in them first.
5. Evaluate on the test set:
   ```bash
   python src/evaluate.py --model models/medical_cnn_chest_xray_exp5_best_model.pth --data_dir data_resized --threshold 0.5
   ```

Training curves for all runs are on [Weights & Biases](https://wandb.ai/u1999542-university-of-girona/medical-image-classifier). Model weights are not in this repo because of their size.

## Project layout

```
configs/   one YAML file per experiment (train_config.yaml is Exp 1)
scripts/   data split, preprocessing and training launch scripts
src/       dataset.py, model.py, train.py, evaluate.py
models/    saved metrics, confusion matrices and sample predictions
```

## Limitations

- I picked Exp 5 after seeing the test results of all runs. It also had the best validation AUC, but the test numbers may be a little optimistic.
- The test set is small: 173 normal and 409 pneumonia X-rays. One more missed case changes recall by about 0.25%.
- All X-rays are of children from one hospital. The model has not been tested on adults or on other X-ray machines.
- The loss uses `pos_weight` = normal count / pneumonia count (about 0.36). The sampler already balances the classes, so this second correction gives pneumonia images less weight than normal ones.
- The decision threshold is fixed at 0.5. A different threshold would trade false alarms against missed cases.
