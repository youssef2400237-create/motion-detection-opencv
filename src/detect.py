"""Motion detection with bounding boxes: frame differencing vs MOG2.

Pipeline: acquisition -> noise removal (blur) -> segmentation (difference or
background subtraction, threshold, morphology) -> contours -> red bounding boxes.

This file is also the single home of the motion detector: evaluate.py and
video_boxes.py import MotionDetector and boxes_from_mask from here, so all three
scripts use exactly the same detection steps.

Note: this detects ANY moving thing (people, pets, cars, waving curtains, camera
shake), not only humans. It works best with a fixed camera.

Usage (from project root):
    py src/detect.py "data/frames/test/Walking/Walking (69)"      # both methods side by side
    py src/detect.py my_video.mp4 mog2                            # one method: diff | mog2
Output: results/<name>_<method>.mp4 and 3 sample images.
"""
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png"}
ROOT = Path(__file__).resolve().parents[1]

# Detector settings shared by every script
DIFF_THRESH = 15     # grey-level change that counts as motion
MOG_HISTORY = 100    # frames MOG2 uses to learn the background
MOG_VAR = 25         # MOG2 variance threshold
MOG_WARMUP = 5       # MOG2 frames ignored while the background is being learned
MIN_AREA = 0.004     # smallest box kept, as a fraction of the frame area


def shrink(f, max_w=640):
    h, w = f.shape[:2]
    return cv2.resize(f, (max_w, int(h * max_w / w))) if w > max_w else f


def load_frames(path, max_frames=300):
    path = Path(path)
    frames = []
    if path.is_dir():
        for p in sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)[:max_frames]:
            img = cv2.imread(str(p))
            if img is not None:
                frames.append(shrink(img))
    else:
        cap = cv2.VideoCapture(str(path))
        while len(frames) < max_frames:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(shrink(f))
        cap.release()
    return frames


class MotionDetector:
    """Gives a binary motion mask for each frame, using frame differencing or MOG2.

    step:   differencing compares with the frame `step` positions back (1 = previous frame).
    mask() returns None while there is no mask yet (first frame(s), or MOG2 warm-up).
    """

    def __init__(self, method="diff", step=1, history=MOG_HISTORY, warmup=MOG_WARMUP):
        if method not in ("diff", "mog2"):
            raise ValueError(f"method must be 'diff' or 'mog2', not {method!r}")
        self.method, self.warmup, self.n = method, warmup, 0
        self.buf = deque(maxlen=step + 1)
        self.mog = (cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=MOG_VAR,
                                                       detectShadows=True)
                    if method == "mog2" else None)

    def mask(self, frame):
        blur = cv2.GaussianBlur(frame, (5, 5), 0)  # noise removal
        self.n += 1
        if self.method == "diff":
            g = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
            self.buf.append(g)
            if len(self.buf) < self.buf.maxlen:
                return None
            return cv2.threshold(cv2.absdiff(g, self.buf[0]), DIFF_THRESH, 255, cv2.THRESH_BINARY)[1]
        m = (self.mog.apply(blur) == 255).astype(np.uint8) * 255  # 127 = shadow, dropped
        return None if self.n <= self.warmup else m


def boxes_from_mask(mask, min_area, dilate=15):
    # morphology: remove specks, then merge body parts into one blob
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) >= min_area]


def detect(frames, method):
    h, w = frames[0].shape[:2]
    min_area = MIN_AREA * h * w
    det = MotionDetector(method)
    out, counts = [], []
    for f in frames:
        mask = det.mask(f)
        boxes = [] if mask is None else boxes_from_mask(mask, min_area)
        vis = f.copy()
        for x, y, bw, bh in boxes:
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 0, 255), 2)
        cv2.putText(vis, method, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        out.append(vis)
        counts.append(len(boxes))
    return out, counts


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    method = sys.argv[2] if len(sys.argv) > 2 else "both"
    if method not in ("diff", "mog2", "both"):
        sys.exit("Method must be diff, mog2 or both.")
    frames = load_frames(src)
    if len(frames) < 3:
        sys.exit("Need at least 3 frames.")
    methods = ["diff", "mog2"] if method == "both" else [method]
    runs = {m: detect(frames, m) for m in methods}
    for m, (_, counts) in runs.items():
        print(f"{m}: boxes in {sum(c > 0 for c in counts)}/{len(counts)} frames, "
              f"mean {np.mean(counts):.2f} boxes/frame")

    tiled = [np.hstack([runs[m][0][i] for m in methods]) for i in range(len(frames))]
    if tiled[0].shape[0] < 300:  # small dataset frames: enlarge for viewing
        tiled = [cv2.resize(t, None, fx=2, fy=2) for t in tiled]
    h, w = tiled[0].shape[:2]
    tiled = [t[: h // 2 * 2, : w // 2 * 2] for t in tiled]
    h, w = tiled[0].shape[:2]

    outdir = ROOT / "results"
    outdir.mkdir(exist_ok=True)
    name = src.stem if src.is_file() else src.name
    vw = cv2.VideoWriter(str(outdir / f"{name}_{method}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    for t in tiled:
        vw.write(t)
    vw.release()
    for i in np.linspace(min(10, len(tiled) - 1), len(tiled) - 1, 3).astype(int):
        cv2.imwrite(str(outdir / f"{name}_{method}_{i:03d}.jpg"), tiled[i])
    print(f"Saved video and sample images to {outdir}")
