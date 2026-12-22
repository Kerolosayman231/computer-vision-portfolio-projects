# Landmark & Campus Panorama Stitcher (catalog #3, Tier 1)

Stitches **any number** of overlapping photos into one panorama, **in any input order**. The stitcher finds which photos overlap, puts them in order, and blends them into one image. That covers the brief's stretch goal: N-image stitching with automatic ordering.

![panorama](assets/panorama_sweep.jpg)

**Result:** four views of a scene, given in shuffled order, were put back left to right (view0 → view3) and stitched. 93–98% of the ratio-test matches were RANSAC inliers. On a real two-photo street pair, 139 of 278 matches were inliers, with a mean reprojection error of 1.09 px.

| Input (shuffled) | Real street pair |
|---|---|
| ![input](assets/input_shuffled.jpg) | ![street](assets/panorama_street.jpg) |

## How it works

1. SIFT features in each photo.
2. For **every pair**: Lowe ratio test (0.75), then a RANSAC homography (4 px). A pair counts as linked if it has at least 20 inliers.
3. **Ordering:** the maximum spanning tree of the "inlier count" graph keeps the most reliable links, so a photo with no overlap is left out instead of breaking the result.
4. **Reference** = the photo with the most inliers, usually the middle one. Every other photo is mapped to it by chaining pair homographies along the tree.
5. The canvas is sized from the warped corners, and each photo is inverse-warped onto it.
6. **Feather blending:** each pixel is a weighted average, and a photo's weight grows with distance from its own edge.
7. `--cylindrical F` first projects the photos onto a cylinder. This is for sweeps wider than ~90°, where a flat plane stretches the outer photos.

## How to run

```bash
pip install -r requirements.txt
pytest -q                                   # shuffled sweep is re-ordered; an unrelated photo is rejected
python main.py demo                         # outputs/demo_sweep.jpg + demo_street.jpg (+ .json reports)
python main.py stitch my_photos/*.jpg       # your own series, any order
```

**Taking your own series:** stand in one spot, turn the camera instead of walking, and overlap each shot with the next by ~40%.

The demo sweep comes from `panorama/simulate.py`, a virtual camera turning in place (H = K·R·K⁻¹). So it is a controlled test with a known answer, not a photo series. Real photos go in through `main.py stitch`.

## What I learned
Matching every pair and keeping only the strongest links made ordering automatic. It also made the stitcher tolerant of an unrelated photo, which a fixed left-to-right chain would have stitched in wrongly. Choosing the middle photo as the reference matters: chaining all homographies from one end stretches the far images far more than the same chain from the centre.

Python · OpenCV · NumPy. CSE381 Computer Vision, MSA University.
