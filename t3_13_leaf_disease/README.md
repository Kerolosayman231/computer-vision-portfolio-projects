# Leaf Disease Detector (catalog #13, Tier 3)

Photograph a plant leaf and get the likely disease out of 38 PlantVillage classes (14 crops), with a Grad-CAM heatmap showing which spots on the leaf drove the decision.

**Result:** on the held-out test set (4,794 images, 38 classes), EfficientNet-B0 reaches **98.5% accuracy (macro-F1 0.984, balanced accuracy 98.4%)**. The colour + texture kNN baseline gets **77.0% (macro-F1 0.751)**, so transfer learning adds **21.5 accuracy points**. Run on a Kaggle T4 with up to 1,000 images per class (31,962 images, split 22,374 / 4,794 / 4,794). The best validation epoch was the 5th of 6, and training took 16 minutes.

## What it does

1. **Data:** the colour copy of PlantVillage. The dataset also ships grayscale and segmented copies, and these are skipped. The split is 70 / 15 / 15, stratified by class and grouped by the file-name id, so copies of one photo can't land in both train and test.
2. **Classical baseline** (Week 11): an HSV colour histogram (8×4×4) plus a uniform-LBP texture histogram, fed to distance-weighted kNN.
3. **Transfer learning** (Week 12): EfficientNet-B0 trained in two stages. First the backbone is frozen and only the new head trains. Then the last 3 blocks are fine-tuned at a 10× lower learning rate. Augmentation: random crop, flips (leaves have no up or down), colour jitter. The best epoch is chosen by validation macro-F1.
4. **Evaluation:** test accuracy, macro-F1 and per-class F1, the five hardest classes, a confusion matrix, and the accuracy gain over the baseline.
5. **Explainability:** Grad-CAM on correct and wrong test predictions.

## How to run

```bash
pip install -r requirements.txt
pytest -q                                           # synthetic leaves, CPU, seconds
python main.py train --data /path/to/plantvillage   # GPU recommended; or run the Kaggle notebook
python main.py predict --model outputs/best.pt my_leaf.jpg
```

Dataset: [PlantVillage on Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset). Its images are photographed on a plain background, so accuracy on leaves still attached to a plant in a field will be lower.

Python · PyTorch · torchvision · OpenCV · scikit-learn. CSE381 Computer Vision, MSA University.
