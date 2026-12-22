# Automated Bubble-Sheet Exam Grader (catalog #5, Tier 1)

Grades multiple-choice answer sheets from a phone photo, so a whole class can be marked from a folder of pictures. It reports each student's score and flags double or faint marks for a person to check, so they are not silently marked wrong. It also produces an item analysis (facility and discrimination per question) for the course team.

![photo to graded sheet](assets/photo_to_graded.jpg)
*Left: tilted, unevenly lit photo. Right: rectified and graded. Green = correct answer marked; red = the correct answer the student missed; orange = flagged for review.*

**Result (20 simulated students, 800 answers, each photo tilted and unevenly lit):** **99.9%** of answers read correctly. **39 of 40** deliberately ambiguous or double marks were flagged for review, and no clean answer was flagged by mistake. The one miss was a very faint mark read as blank.

## How it works

1. **Template** (`omr/template.py`): an A4 sheet with four ArUco corner markers and 40 questions × A–E. The layout is computed, so the printed sheet and the grader always agree.
2. **Rectify:** detect the 4 markers, compute the homography from their outer corners, and inverse-warp to a flat 1240×1754 sheet.
3. **Ink mask:** a morphological closing estimates the paper's brightness, which is divided out to flatten shadows, then thresholded. A plain adaptive threshold with a window about the size of a bubble hollowed out the filled marks in early tests.
4. **Bubbles:** external contours of the right area and roundness, each snapped to its template slot. Bubbles the contour search misses fall back to the template position.
5. **Fill ratio** inside each bubble's inner disk, so the printed outline does not count. Over 55% means a mark, 30–55% means faint.
6. **Decision:** one clear mark is the answer. Two marks are flagged **MULTIPLE**, a faint mark is flagged **AMBIGUOUS** (the brief's stretch goal), and none is **BLANK**.
7. **Reports:** `scores.csv` (score, questions to review) and `item_analysis.csv`. Facility is the share of students who got the question right. Discrimination is the facility in the top 27% of students minus the facility in the bottom 27%.

## How to run

```bash
pip install -r requirements.txt
pytest -q
python main.py template                                  # data/sheet.png -> print on A4 at 100%
python main.py grade photos/*.jpg --key ABCDEABCDE...    # one letter per question
python main.py evaluate                                  # the numbers above
```

The evaluation photos come from `omr/synth.py`, which fills the sheet with pencil-like marks and photographs it with a simulated tilted camera, uneven light, blur and noise. The brief suggests 10–20 real sheets filled by volunteers as the next step: print `data/sheet.png` and run `grade`.

## What I learned
Every lighting failure I hit came from the threshold step, not from detection. Flattening the paper brightness first made one global threshold work across shadows. Flagging uncertain marks instead of guessing changes what a grader is for: a few sheets go to a human, and no student loses marks to a smudge.

Python · OpenCV (ArUco, contours) · NumPy. CSE381 Computer Vision, MSA University.
