| File | Use | Source |
|---|---|---|
| `calibration/left*.jpg` | 13 chessboard photos (9×6 inner corners) for the one-time calibration demo | OpenCV `samples/data/` |
| `camera.yml` | intrinsics from `python main.py calibrate` | generated |
| `markers/marker_<id>.png` | print these; each id shows a different exhibit card | generated |
| `wall.jpg` | background for the simulated walk-around | OpenCV `samples/data/home.jpg` |

For your own camera: print a chessboard, take 10–15 photos from different angles, then `python main.py calibrate --images "mine/*.jpg" --square-mm <size>`.
OpenCV samples: [OpenCV repository](https://github.com/opencv/opencv/tree/4.x/samples/data), Apache 2.0.
