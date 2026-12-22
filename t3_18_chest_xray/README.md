# Chest X-ray Pneumonia Screening (catalog #18, Tier 3)

> **Research and education only.** This is a course project, not a medical device. It must not be used to diagnose anyone.

Classifies paediatric chest X-rays as normal or pneumonia and shows which regions drove the decision. Most of the work went into the mistakes this dataset invites: patient leakage, class imbalance, and reporting accuracy instead of sensitivity and specificity.

**Result:** on the official test set (624 X-rays: 234 normal, 390 pneumonia), EfficientNet-B0 reaches **ROC-AUC 0.961**. At the default 0.5 threshold it has **98.7% sensitivity and 78.2% specificity** (accuracy 91.0%, F1 0.932): it missed 5 of 390 pneumonia cases and flagged 51 of 234 normal X-rays. The threshold tuned on validation (0.285) did not carry over: it raised sensitivity only to 99.0% and cut specificity to 70.1%. This test set is known to differ from the training images, which this result reflects. The patient-grouped split kept every patient in only one split (4,652 train / 580 validation).

## What it does

1. **Data:** the Kermany et al. chest X-ray set (5,863 images). Its official `val` folder has only 16 images, so train + val are pooled and **re-split by patient**. The patient id is parsed from the file name (`person123_…`, `IM-0115-…`), and the code checks that no patient is in both splits. The official test set (624 images) is used only once, at the end.
2. **Imbalance:** pneumonia outnumbers normal about 3 to 1 in training, so the loss uses inverse-frequency class weights.
3. **Model:** EfficientNet-B0 transfer learning in two stages, as in the other projects. Augmentation is small rotations, shifts and contrast changes, with **no horizontal flip**, since a flipped chest puts the heart on the wrong side.
4. **Threshold:** besides the default 0.5, the operating point is picked on the validation set (Youden's J) and then applied unchanged to the test set.
5. **Metrics:** sensitivity, specificity, precision, F1, ROC-AUC, the confusion matrix, and accuracy by subtype (normal / bacterial / viral).
6. **Explainability:** occlusion maps (slide a grey patch and see how much p(pneumonia) drops) next to Grad-CAM, for correct and wrong cases. This checks that the model looks at the lungs and not at text markers or the image edges.

## How to run

```bash
pip install -r requirements.txt
pytest -q
python main.py train --data /path/to/chest-xray-pneumonia
```

Dataset: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), Kermany et al., Cell 2018, CC BY 4.0.

Python · PyTorch · torchvision · scikit-learn · OpenCV. CSE381 Computer Vision, MSA University.
