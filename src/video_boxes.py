"""Draw red boxes around moving regions in a video and save a new video.

Usage (from the project root):
    py src/video_boxes.py my_video.mp4                  # -> results/my_video_boxes.mp4
    py src/video_boxes.py my_video.mp4 out.mp4          # choose the output file
    py src/video_boxes.py my_video.mp4 out.mp4 mog2     # use MOG2 instead of frame differencing

Boxes go around ANY moving thing (people, animals, cars, swaying objects), not only humans.
Works best with a fixed camera. The output has no sound.
"""
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from detect import MotionDetector, boxes_from_mask

ROOT = Path(__file__).resolve().parents[1]
MAX_W = 960   # wider videos are shrunk to this width
STEP = 2      # frame differencing compares with the frame 2 steps back


def merge_small(boxes, margin):
    """Join a small fragment (e.g. a head box) to a big box it touches.
    Boxes of similar size (two people) are left separate."""
    boxes = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(len(boxes)):
                if i == j:
                    continue
                a, b = boxes[i], boxes[j]            # a = candidate fragment, b = big box
                if a[2] * a[3] > 0.3 * b[2] * b[3]:
                    continue
                touch = (a[0] - margin < b[0] + b[2] and b[0] - margin < a[0] + a[2] and
                         a[1] - margin < b[1] + b[3] and b[1] - margin < a[1] + a[3])
                if not touch:
                    continue
                x1, y1 = min(a[0], b[0]), min(a[1], b[1])
                x2, y2 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                if (x2 - x1) * (y2 - y1) <= 1.4 * b[2] * b[3]:   # only if the big box barely grows
                    boxes[j] = [x1, y1, x2 - x1, y2 - y1]
                    del boxes[i]
                    changed = True
                    break
            if changed:
                break
    return [tuple(b) for b in boxes]


def main():
    args = sys.argv[1:]
    method = "mog2" if "mog2" in args else "diff"
    args = [a for a in args if a not in ("diff", "mog2")]
    if not args:
        sys.exit(__doc__)
    src = Path(args[0])
    if len(args) > 1:
        out = Path(args[1])
    else:
        (ROOT / "results").mkdir(exist_ok=True)
        out = ROOT / "results" / f"{src.stem}_boxes.mp4"

    cap = cv2.VideoCapture(str(src))
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"Cannot read video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    h0, w0 = frame.shape[:2]
    scale = min(1.0, MAX_W / w0)
    w, h = int(w0 * scale) // 2 * 2, int(h0 * scale) // 2 * 2   # even size for the encoder

    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    d = max(9, int(w * 0.03)) | 1          # dilation size: joins body parts into one blob
    min_area = 0.003 * w * h
    thick = max(2, w // 400)
    # Same detector as detect.py/evaluate.py. Full-frame-rate video gets a longer MOG2
    # history/warm-up and a 2-frame step, because motion between consecutive frames is small.
    det = MotionDetector(method, step=STEP, history=200, warmup=10)
    hist = deque(maxlen=2)   # motion masks of the last 2 frames, combined to reduce flicker

    n = with_boxes = 0
    while ok:
        frame = cv2.resize(frame, (w, h))
        mask = det.mask(frame)
        if mask is None:
            mask = np.zeros((h, w), np.uint8)
        hist.append(mask)
        for m in list(hist)[:-1]:
            mask = cv2.bitwise_or(mask, m)
        boxes = boxes_from_mask(mask, min_area, dilate=d)
        boxes = merge_small(boxes, margin=int(w * 0.01))
        for x, y, bw, bh in boxes:
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 0, 255), thick)
        writer.write(frame)
        n += 1
        with_boxes += bool(boxes)
        if n % 100 == 0:
            print(f"  {n} frames...", flush=True)
        ok, frame = cap.read()

    writer.release()
    cap.release()
    print(f"Done: {n} frames, boxes drawn in {with_boxes}. Saved to {out}")


if __name__ == "__main__":
    main()
