"""N-image panorama stitching with automatic image ordering.

1. SIFT features in every image.
2. Every pair: Lowe ratio test (0.75) -> RANSAC homography -> inlier count.
3. Image graph: an edge per pair with enough inliers, weighted by inlier count.
   The maximum spanning tree keeps the most reliable links, so the input order
   does not matter (the brief's stretch goal: automatic pairwise ordering).
4. Reference image = the one with the most inliers to the others (usually the
   middle of the sweep). Every other image is mapped to it by chaining the pair
   homographies along the tree.
5. All images are warped onto one canvas and feather-blended: each pixel is a
   weighted mean, with weights that grow with distance from each image's border.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class PairResult:
    i: int
    j: int
    matches: int
    inliers: int
    H: np.ndarray | None  # maps image i into image j
    reproj_px: float = float("nan")

    @property
    def inlier_ratio(self) -> float:
        return self.inliers / self.matches if self.matches else 0.0


@dataclass
class Panorama:
    image: np.ndarray
    reference: int
    order: list[int]                       # left-to-right order of the inputs on the canvas
    pairs: list[PairResult] = field(default_factory=list)
    tree_edges: list[tuple[int, int]] = field(default_factory=list)


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def detect(images: list[np.ndarray]):
    sift = cv2.SIFT_create()
    return [sift.detectAndCompute(_gray(im), None) for im in images]


def match_pair(f1, f2, ratio: float = 0.75, ransac_px: float = 4.0, min_matches: int = 12) -> tuple:
    (k1, d1), (k2, d2) = f1, f2
    if d1 is None or d2 is None or len(d1) < 2 or len(d2) < 2:
        return 0, 0, None, float("nan")
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < min_matches:
        return len(good), 0, None, float("nan")
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    if H is None:
        return len(good), 0, None, float("nan")
    inl = mask.ravel().astype(bool)
    proj = cv2.perspectiveTransform(src[inl], H).reshape(-1, 2)
    err = float(np.linalg.norm(proj - dst[inl].reshape(-1, 2), axis=1).mean()) if inl.any() else float("nan")
    return len(good), int(inl.sum()), H, err


def pairwise(images, ratio=0.75, min_inliers=20) -> list[PairResult]:
    feats = detect(images)
    out = []
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            m, n_in, H, err = match_pair(feats[i], feats[j], ratio)
            out.append(PairResult(i, j, m, n_in if n_in >= min_inliers else 0, H if n_in >= min_inliers else None, err))
    return out


def max_spanning_tree(n: int, pairs: list[PairResult]) -> list[tuple[int, int]]:
    """Kruskal on descending inlier counts."""
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    edges = []
    for p in sorted((p for p in pairs if p.H is not None), key=lambda p: -p.inliers):
        a, b = find(p.i), find(p.j)
        if a != b:
            parent[a] = b
            edges.append((p.i, p.j))
    return edges


def homographies_to_reference(n, pairs, edges):
    """Choose the reference and return {image: H mapping it into the reference frame}."""
    lookup = {}
    for p in pairs:
        if p.H is not None:
            lookup[(p.i, p.j)] = p.H
            lookup[(p.j, p.i)] = np.linalg.inv(p.H)
    adj = {k: [] for k in range(n)}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    score = np.zeros(n)
    for p in pairs:
        score[p.i] += p.inliers
        score[p.j] += p.inliers
    connected = [k for k in range(n) if adj[k]] or [0]
    ref = max(connected, key=lambda k: score[k])
    Hs = {ref: np.eye(3)}
    q = deque([ref])
    while q:
        cur = q.popleft()
        for nb in adj[cur]:
            if nb not in Hs:
                Hs[nb] = Hs[cur] @ lookup[(nb, cur)]  # nb -> cur -> ... -> ref
                q.append(nb)
    return ref, Hs


def cylindrical(img: np.ndarray, f: float) -> np.ndarray:
    """Project onto a cylinder of radius f (pixels). Use for sweeps wider than ~90 degrees,
    where a flat reference plane would stretch the outer images without limit."""
    h, w = img.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    theta = (xx - w / 2) / f
    hh = (yy - h / 2) / f
    x = f * np.tan(theta) + w / 2
    y = f * hh / np.cos(theta) + h / 2
    return cv2.remap(img, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def stitch(images: list[np.ndarray], ratio: float = 0.75, min_inliers: int = 20,
           cylindrical_f: float | None = None) -> Panorama:
    if len(images) < 2:
        raise ValueError("need at least two images")
    if cylindrical_f:
        images = [cylindrical(im, cylindrical_f) for im in images]
    pairs = pairwise(images, ratio, min_inliers)
    edges = max_spanning_tree(len(images), pairs)
    ref, Hs = homographies_to_reference(len(images), pairs, edges)
    missing = [k for k in range(len(images)) if k not in Hs]
    if len(Hs) < 2:
        raise RuntimeError("no image pair overlaps enough to stitch")

    corners = {}
    for k, H in Hs.items():
        h, w = images[k].shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        corners[k] = cv2.perspectiveTransform(c, H).reshape(-1, 2)
    allc = np.concatenate(list(corners.values()))
    xmin, ymin = np.floor(allc.min(0)).astype(int)
    xmax, ymax = np.ceil(allc.max(0)).astype(int)
    W, Hh = int(xmax - xmin), int(ymax - ymin)
    if W * Hh > 60e6:
        raise RuntimeError("panorama would be enormous: the sweep is too wide for one plane; try --cylindrical")
    T = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], np.float64)

    acc = np.zeros((Hh, W, 3), np.float64)
    wsum = np.zeros((Hh, W), np.float64)
    for k, H in Hs.items():
        img = images[k]
        h, w = img.shape[:2]
        M = T @ H
        warped = cv2.warpPerspective(img, M, (W, Hh)).astype(np.float64)
        mask = cv2.warpPerspective(np.ones((h, w), np.uint8), M, (W, Hh), flags=cv2.INTER_NEAREST)
        wt = cv2.distanceTransform(mask, cv2.DIST_L2, 5).astype(np.float64)
        acc += warped * wt[..., None]
        wsum += wt
    pano = (acc / np.maximum(wsum, 1e-6)[..., None]).clip(0, 255).astype(np.uint8)
    order = sorted(Hs, key=lambda k: corners[k][:, 0].mean())
    if missing:
        print(f"warning: images {missing} did not connect to the panorama and were left out")
    return Panorama(pano, ref, order, pairs, edges)


def crop_to_content(img: np.ndarray) -> np.ndarray:
    """Trim the black border around the stitched area."""
    m = img.max(axis=2) > 0
    ys, xs = np.nonzero(m)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else img
