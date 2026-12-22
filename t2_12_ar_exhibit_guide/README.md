# AR Museum & Campus Exhibit Guide (catalog #12, Tier 2)

Point a camera at a printed marker beside an exhibit, and an information card appears anchored to the wall next to it. The card tilts and shrinks with the marker as you walk around, and it shows the distance to the marker. Each marker id brings up its own exhibit (the brief's stretch goal: multiple markers with different content).

![AR guide frames](assets/montage.jpg)

**Result:** the camera calibration from 13 chessboard photos reprojects with an **RMS error of 0.41 px**. In a 60-frame simulated walk-around with two markers at 45–95 cm, every sighting was detected, 120 of 120. The estimated marker position was off by a **median 5.0 mm** (95th percentile 15.8 mm) and the orientation by a median 1.8°. The 95th percentile for orientation is 11.9°, from near head-on views, where a single square's tilt is hardest to tell apart.

## How it works

1. **One-time calibration** (Week 9, `arguide/calibrate.py`): chessboard corners, refined to sub-pixel, go into `calibrateCamera` (Zhang's method) to give K and the distortion coefficients, saved to `data/camera.yml`. When the video resolution differs, K is rescaled.
2. **Detect** ArUco markers (4×4 dictionary) with sub-pixel corner refinement.
3. **Pose:** `solvePnP` with the IPPE_SQUARE solver, which is built for a single planar square, gives the marker's rotation and translation in millimetres.
4. **Overlay:** the info card is defined in the marker's own plane, to its right. Its 3D corners are projected with the pose, and the rendered card is warped there with a homography. Axes are drawn on the marker.
5. **Content:** `EXHIBITS` in `arguide/ar.py` maps marker id to title and lines.

The walk-around is simulated (`arguide/synth.py`): markers are rendered with the calibrated K at known poses, so the pose error is measured exactly. On a real camera, run `run --show`.

## How to run

```bash
pip install -r requirements.txt
pytest -q
python main.py calibrate           # bundled chessboards -> data/camera.yml
python main.py markers             # data/markers/*.png - print so the black square is 50 mm
python main.py demo                # outputs/ar_demo.mp4 + montage + pose_errors.json
python main.py run --source 0 --show      # live webcam; calibrate your own camera first for accuracy
```

## What I learned
Calibration is what makes AR millimetre-accurate: with the wrong focal length, the card still sticks to the marker but every distance is off by the same factor. A single square marker has a near-symmetric pose when seen head-on, which is where the largest orientation errors came from. More markers or a slight viewing angle fix it.

Python · OpenCV (calib3d, ArUco) · NumPy. CSE381 Computer Vision, MSA University.
