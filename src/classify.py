"""Recognition stage: classify each clip as moving or still with KNN, Random Forest and SVM.

Pipeline: frames -> blur -> frame differencing -> threshold -> morphology -> contours/boxes
-> description (7 hand-made motion features per clip) -> classifier (KNN / RF / SVM).

The features come from the same MotionDetector used by detect.py. Each classifier's settings
are chosen by 5-fold cross-validation on train+val, and the best model is then fitted on
train+val. The test split is used only once, for the reported results.
Run from the project root:  py src/classify.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from detect import MIN_AREA, MotionDetector, boxes_from_mask, load_frames
from evaluate_common import list_clips

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "clip_features.npz"
FEATURES = ["mean box coverage", "std of coverage", "max coverage", "share of frames with a box",
            "mean number of boxes", "mean raw motion pixels", "mean largest box"]


def clip_features(frames):
    """Description stage: 7 numbers that summarise the motion in one clip."""
    h, w = frames[0].shape[:2]
    min_area = MIN_AREA * h * w
    det = MotionDetector("diff")
    cover, nbox, raw, largest = [], [], [], []
    for f in frames:
        mask = det.mask(f)
        if mask is None:
            continue
        boxes = boxes_from_mask(mask, min_area)
        areas = [bw * bh for _, _, bw, bh in boxes]
        cover.append(min(sum(areas) / (h * w), 1.0))
        nbox.append(len(boxes))
        raw.append((mask > 0).mean())
        largest.append(max(areas, default=0) / (h * w))
    cover = np.array(cover)
    return [cover.mean(), cover.std(), cover.max(), (cover > 0).mean(),
            np.mean(nbox), np.mean(raw), np.mean(largest)]


def build(split):
    X, y = [], []
    items = list_clips(split)
    for i, (_, clip, lab) in enumerate(items):
        frames = load_frames(clip)
        if len(frames) < 8:
            continue
        X.append(clip_features(frames))
        y.append(lab)
        if i % 50 == 0:
            print(f"  {split}: {i}/{len(items)}", flush=True)
    return np.array(X), np.array(y)


if CACHE.exists():
    d = np.load(CACHE)
    Xtr, ytr, Xva, yva, Xte, yte = (d[k] for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte"))
    print("Loaded cached features from", CACHE)
else:
    print("Extracting features...")
    (Xtr, ytr), (Xva, yva), (Xte, yte) = build("train"), build("val"), build("test")
    CACHE.parent.mkdir(exist_ok=True)
    np.savez(CACHE, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte)
print(f"clips: train {len(ytr)}, val {len(yva)}, test {len(yte)}\n")

Xfit, yfit = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
models = {
    "KNN": (make_pipeline(StandardScaler(), KNeighborsClassifier()),
            {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 15]}),
    "Random Forest": (RandomForestClassifier(random_state=42),
                      {"n_estimators": [100, 300], "max_depth": [None, 5, 10]}),
    "SVM": (make_pipeline(StandardScaler(), SVC(random_state=42)),
            {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1]}),
}

results = {}
for name, (est, grid) in models.items():
    gs = GridSearchCV(est, grid, cv=5, scoring="accuracy").fit(Xfit, yfit)
    pred = gs.predict(Xte)
    cm = np.array([[((yte == a) & (pred == b)).sum() for b in (0, 1)] for a in (0, 1)])
    acc = (pred == yte).mean()
    prec = cm[1, 1] / max(cm[1, 1] + cm[0, 1], 1)
    rec = cm[1, 1] / max(cm[1, 1] + cm[1, 0], 1)
    results[name] = (cm, acc)
    print(f"=== {name} ===")
    print(f"best settings {gs.best_params_}  | 5-fold CV accuracy on train+val = {gs.best_score_:.3f}")
    print(f"TEST accuracy = {acc:.3f} ({(pred == yte).sum()}/{len(yte)})  "
          f"precision(moving) = {prec:.2f}  recall(moving) = {rec:.2f}")
    print("Confusion matrix (rows = true still/moving, cols = predicted still/moving):")
    print(cm, "\n")

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (name, (cm, acc)) in zip(axes, results.items()):
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Still", "Moving"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Still", "Moving"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{name}\naccuracy {acc:.3f}")
    for a in (0, 1):
        for b in (0, 1):
            ax.text(b, a, int(cm[a, b]), ha="center", va="center",
                    color="white" if cm[a, b] > cm.max() / 2 else "black", fontsize=14)
plt.tight_layout()
plt.savefig(ROOT / "results" / "classifier_confusion.png", dpi=150)
print("Saved results/classifier_confusion.png")
