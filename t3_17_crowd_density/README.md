# Crowd Density Estimator (catalog #17, Tier 3)

Estimates how many people are in a photo by predicting a density map, a heatmap whose total is the count. It then labels the scene as safe, caution or overcrowded. Detecting each person fails once heads overlap, and density maps were designed for exactly that case.

**Result:** on ShanghaiTech Part B, the classical regression baseline counts with a test **MAE of 49.7 people (RMSE 76.9)**. CSRNet-lite was down to a **validation MAE of 23.1** after 13 of 80 epochs in the first Kaggle run, about half the baseline's error. That run was cut off before the test-set evaluation (split 360 / 40 / 316), so the final test MAE will be added after the rerun with `notebooks/tier3_kaggle.ipynb`.

## What it does

1. **Data:** ShanghaiTech Part B: street scenes of 9–578 people, with 400 training and 316 test images, and one annotated point per head.
2. **Ground-truth density:** a unit-mass Gaussian (σ = 4 px) is placed on each head, so the map sums to the count. It is sum-pooled to 1/8 resolution, which keeps the count unchanged.
3. **Model, CSRNet-lite:** the first 10 conv layers of ImageNet VGG16 as the front end, then three dilated convolutions. Dilation widens the receptive field without losing resolution. Training uses random 384 px crops and flips, a pixel loss plus a small count loss, and a 10× lower learning rate on the pretrained front.
4. **Classical baseline:** ridge regression from image-level cues (edge density, FAST corner count, texture energy) to the count.
5. **Evaluation:** MAE and RMSE of the count on the official test set, for both methods. Crowd levels use thresholds in people per megapixel, set from the training counts (33rd and 80th percentiles), and are scored for accuracy against the true count's level.

## How to run

```bash
pip install -r requirements.txt
pytest -q
python main.py train --data /path/to/ShanghaiTech --part B
python main.py count --model outputs/best.pt street.jpg   # writes street_density.jpg
```

Dataset: [ShanghaiTech](https://www.kaggle.com/datasets/tthien/shanghaitech) (Zhang et al., CVPR 2016). The model follows CSRNet (Li et al., CVPR 2018), with a smaller back end.

Python · PyTorch · OpenCV · SciPy · scikit-learn. CSE381 Computer Vision, MSA University.
