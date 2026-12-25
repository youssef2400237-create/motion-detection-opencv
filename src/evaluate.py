"""Evaluate motion detection per clip: moving (Walking*) vs still (Sitting, Standing Still).

No training. For each clip, the detector's boxes give a motion score (average share of the
frame covered by boxes). One threshold is chosen on train+val, then scored on the test split.
Run from the project root:  py src/evaluate.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from detect import MIN_AREA, MotionDetector, boxes_from_mask, load_frames

ROOT = Path(__file__).resolve().parents[1]
MOVING = {"walking", "walking while using phone"}
STILL = {"sitting", "standing still"}


def clip_score(frames, method):
    """Mean fraction of the frame covered by motion boxes (same detector as detect.py)."""
    h, w = frames[0].shape[:2]
    min_area = MIN_AREA * h * w
    det = MotionDetector(method)
    cover = []
    for f in frames:
        mask = det.mask(f)
        if mask is None:  # first frame / MOG2 warm-up
            continue
        boxes = boxes_from_mask(mask, min_area)
        cover.append(min(sum(bw * bh for _, _, bw, bh in boxes) / (h * w), 1.0))
    return float(np.mean(cover)) if cover else 0.0


def list_clips(split):
    root = ROOT / "data/frames" / split
    items = []
    for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
        key = cdir.name.lower()
        if key in MOVING:
            lab = 1
        elif key in STILL:
            lab = 0
        else:
            continue
        for clip in sorted(p for p in cdir.iterdir() if p.is_dir()):
            items.append((cdir.name, clip, lab))
    return items


def score_split(split):
    items = list_clips(split)
    scores = {"diff": [], "mog2": []}
    y, names = [], []
    for i, (cname, clip, lab) in enumerate(items):
        frames = load_frames(clip)
        if len(frames) < 8:
            continue
        for m in scores:
            scores[m].append(clip_score(frames, m))
        y.append(lab)
        names.append(cname)
        if i % 50 == 0:
            print(f"  {split}: {i}/{len(items)}", flush=True)
    return {m: np.array(v) for m, v in scores.items()}, np.array(y), np.array(names)


def best_threshold(s, y):
    u = np.unique(s)
    cand = (u[:-1] + u[1:]) / 2 if len(u) > 1 else u
    accs = [((s >= t).astype(int) == y).mean() for t in cand]
    return float(cand[int(np.argmax(accs))])


print("Scoring clips (no training involved)...")
tr, va, te = score_split("train"), score_split("val"), score_split("test")
print(f"clips: train {len(tr[1])}, val {len(va[1])}, test {len(te[1])}\n")

(ROOT / "results").mkdir(exist_ok=True)
for m, label in (("diff", "Frame differencing"), ("mog2", "MOG2 background subtraction")):
    s_fit = np.concatenate([tr[0][m], va[0][m]])
    y_fit = np.concatenate([tr[1], va[1]])
    t = best_threshold(s_fit, y_fit)
    fit_acc = ((s_fit >= t).astype(int) == y_fit).mean()

    s_te, y_te, n_te = te[0][m], te[1], te[2]
    pred = (s_te >= t).astype(int)
    cm = np.array([[((y_te == a) & (pred == b)).sum() for b in (0, 1)] for a in (0, 1)])
    acc = (pred == y_te).mean()
    prec = cm[1, 1] / max(cm[1, 1] + cm[0, 1], 1)
    rec = cm[1, 1] / max(cm[1, 1] + cm[1, 0], 1)

    print(f"=== {label} ===")
    print(f"threshold (box coverage) = {t:.4f}  | accuracy on train+val = {fit_acc:.3f}")
    print(f"TEST accuracy = {acc:.3f} ({(pred == y_te).sum()}/{len(y_te)})  "
          f"precision(moving) = {prec:.2f}  recall(moving) = {rec:.2f}")
    print("Confusion matrix (rows = true still/moving, cols = predicted still/moving):")
    print(cm)
    for c in sorted(set(n_te)):
        print(f"  {c:28s} predicted moving: {pred[n_te == c].mean():.2f}  ({(n_te == c).sum()} clips)")
    print()

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Still", "Moving"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Still", "Moving"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{label}\naccuracy {acc:.3f}")
    for a in (0, 1):
        for b in (0, 1):
            ax.text(b, a, int(cm[a, b]), ha="center", va="center",
                    color="white" if cm[a, b] > cm.max() / 2 else "black", fontsize=14)
    plt.tight_layout()
    plt.savefig(ROOT / "results" / f"motion_confusion_{m}.png", dpi=150)
    plt.close(fig)

print("Saved results/motion_confusion_diff.png and results/motion_confusion_mog2.png")