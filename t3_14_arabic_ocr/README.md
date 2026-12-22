# Arabic Handwritten Letter Recognition (catalog #14, Tier 3)

Recognises the 28 handwritten Arabic letters, then reads short strings of letters by segmenting them first. Three models are compared on the same split: a classical one, a CNN built from scratch, and a pretrained network.

**Result:** kNN on HOG features scores **78.1%** on the 3,360 official test letters. The CNN trained from scratch reached **98.3% validation accuracy** by epoch 16 of 25 in the first Kaggle run (split 12,096 / 1,344 / 3,360). That run was cut off before the test-set evaluation and the ResNet18 comparison, so those numbers will be added after the rerun with `notebooks/tier3_kaggle.ipynb`.

## What it does

1. **Data:** AHCD, with 13,440 training and 3,360 test letters (32×32, written by 60 people). Each CSV row stores its image column by column, so `ahcd/data.py` transposes every image back upright. 10% of the training set, stratified, is held out for validation.
2. **Three recognisers:**
   - kNN on HOG features (Week 11);
   - a small CNN from scratch (~0.3 M parameters);
   - ResNet18 transfer learning, with the letter upsampled to 64×64 (Week 12).

   Both CNNs train with small random rotations, scales and shifts. There are no flips, because a mirrored letter can become a different letter.
3. **Error analysis:** per-letter accuracy and the most-confused pairs. Many Arabic letters differ only in their dots (ب ت ث, ج ح خ), so these pairs are where errors are expected.
4. **Letter strings:** 3–6 held-out test letters are placed right to left with random gaps and baseline shifts. `words.segment` finds them with connected components, merging dots into their letter's box. Each crop is classified, and the string is scored with word accuracy and character error rate (edit distance).

Limitation: AHCD letters are isolated forms. In real Arabic words most letters join, so true word recognition would need connected-script segmentation or a sequence model (CRNN + CTC). The letter-string test checks the segment-then-classify pipeline. It does not claim cursive word reading.

## How to run

```bash
pip install -r requirements.txt
pytest -q
python main.py train --data /path/to/ahcd1     # folder with csvTrainImages... csv files
```

Dataset: [AHCD on Kaggle](https://www.kaggle.com/datasets/mloey1/ahcd1) (El-Sawy, Loey & El-Bakry, 2017).

Python · PyTorch · OpenCV · scikit-learn. CSE381 Computer Vision, MSA University.
