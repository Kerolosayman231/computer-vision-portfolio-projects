"""Marker-based AR exhibit guide.

    python main.py calibrate                       # data/calibration/*.jpg -> data/camera.yml
    python main.py markers                         # data/markers/marker_<id>.png to print
    python main.py demo                            # simulated walk-around: video, montage, pose errors
    python main.py run --source 0 --show           # live webcam (needs opencv-python, not -headless)
    python main.py run --source clip.mp4           # a recorded clip -> outputs/ar_clip.mp4
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np

from arguide.ar import ARUCO_DICT, EXHIBITS, detect, draw
from arguide.calibrate import calibrate, load, save, scale_intrinsics
from arguide.synth import orbit_poses, render

OUT = Path("outputs")
CAM = Path("data/camera.yml")


def cmd_calibrate(a):
    K, dist, rms, size, n = calibrate(sorted(glob.glob(a.images)), tuple(a.pattern), a.square_mm)
    save(CAM, K, dist, size)
    print(json.dumps({"photos_used": n, "rms_reprojection_px": round(rms, 3), "image_size": size,
                      "fx": round(K[0, 0], 1), "fy": round(K[1, 1], 1), "cx": round(K[0, 2], 1), "cy": round(K[1, 2], 1)}))


def cmd_markers(a):
    d = Path("data/markers")
    d.mkdir(parents=True, exist_ok=True)
    for i in EXHIBITS:
        m = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), i, 600)
        cv2.imwrite(str(d / f"marker_{i}.png"), cv2.copyMakeBorder(m, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255))
    print(f"{len(EXHIBITS)} markers in {d} - print so the black square is {a.size_mm:.0f} mm")


def rot_err_deg(r1, r2):
    R = cv2.Rodrigues(r1)[0].T @ cv2.Rodrigues(r2)[0]
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def cmd_demo(a):
    K, dist, size = load(CAM)
    OUT.mkdir(exist_ok=True)
    bg = cv2.imread("data/wall.jpg")
    poses_a, poses_b = orbit_poses(a.frames), orbit_poses(a.frames, dist_mm=750)
    writer = cv2.VideoWriter(str(OUT / "ar_demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, size)
    terr, rerr, missed, shots = [], [], 0, []
    rng = np.random.default_rng(0)
    for k, ((ra, ta), (rb, tb)) in enumerate(zip(poses_a, poses_b)):
        ta2 = ta + np.array([[-90], [0], [0]])          # exhibit 2 on the left
        tb2 = tb + np.array([[110], [60], [0]])         # exhibit 3 further away, right
        frame = render(K, size, [2, 3], [(ra, ta2), (rb, tb2)], background=bg, rng=rng)
        dets = {d.id: d for d in detect(frame, K, np.zeros(5))}
        for mid, (rv, tv) in ((2, (ra, ta2)), (3, (rb, tb2))):
            if mid not in dets:
                missed += 1
                continue
            terr.append(float(np.linalg.norm(dets[mid].tvec - tv)))
            rerr.append(rot_err_deg(dets[mid].rvec, rv))
        vis = draw(frame, list(dets.values()), K, np.zeros(5))
        writer.write(vis)
        if k in (0, a.frames // 2, a.frames - 1):
            shots.append(vis)
    writer.release()
    cv2.imwrite(str(OUT / "montage.jpg"), np.concatenate(shots, 1))
    res = {"frames": a.frames, "marker_sightings": 2 * a.frames, "missed": missed,
           "translation_error_mm": {"median": round(float(np.median(terr)), 1), "p95": round(float(np.percentile(terr, 95)), 1)},
           "rotation_error_deg": {"median": round(float(np.median(rerr)), 2), "p95": round(float(np.percentile(rerr, 95)), 2)}}
    (OUT / "pose_errors.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def cmd_run(a):
    K0, dist, size0 = load(CAM)
    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.source}")
    writer = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        K = scale_intrinsics(K0, size0, (frame.shape[1], frame.shape[0]))
        vis = draw(frame, detect(frame, K, dist, a.size_mm), K, dist, a.size_mm)
        if a.show:
            cv2.imshow("AR guide (q to quit)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            if writer is None:
                OUT.mkdir(exist_ok=True)
                writer = cv2.VideoWriter(str(OUT / f"ar_{Path(str(a.source)).stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         cap.get(cv2.CAP_PROP_FPS) or 25, (frame.shape[1], frame.shape[0]))
            writer.write(vis)
    cap.release()
    if writer:
        writer.release()


def main(argv=None):
    ap = argparse.ArgumentParser(description="AR exhibit guide")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("calibrate"); p.add_argument("--images", default="data/calibration/*.jpg")
    p.add_argument("--pattern", type=int, nargs=2, default=[9, 6], help="inner corners per row, column")
    p.add_argument("--square-mm", type=float, default=25.0); p.set_defaults(fn=cmd_calibrate)
    p = sub.add_parser("markers"); p.add_argument("--size-mm", type=float, default=50); p.set_defaults(fn=cmd_markers)
    p = sub.add_parser("demo"); p.add_argument("--frames", type=int, default=60); p.set_defaults(fn=cmd_demo)
    p = sub.add_parser("run"); p.add_argument("--source", default="0"); p.add_argument("--show", action="store_true")
    p.add_argument("--size-mm", type=float, default=50.0); p.set_defaults(fn=cmd_run)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
