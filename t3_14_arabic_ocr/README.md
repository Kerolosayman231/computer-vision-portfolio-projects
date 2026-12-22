# Arabic Handwritten Letter Recognition (catalog #14, Tier 3)

Recognises the 28 handwritten Arabic letters, then reads short strings of letters by segmenting them first. Three models are compared on the same split: a classical one, a CNN built from scratch, and a pretrained network.

**Result:** on the 3,360 official test letters, both CNNs reach **98.5% accuracy**: the small CNN trained from scratch (0.3 M parameters, 25 epochs) and ResNet18 transfer learning (12 epochs). kNN on HOG features gets **78.1%**. On 500 test strings of 3–6 handwritten letters, segmentation found the right number of letters in **98.6%** of them, the character error rate was **14.5%**, and **50.2%** of strings were read with no mistake. One wrong letter spoils a whole string, so string accuracy is much lower than letter accuracy.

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
