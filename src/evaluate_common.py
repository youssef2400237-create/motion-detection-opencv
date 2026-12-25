"""Clip listing shared by evaluate.py and classify.py (importing evaluate.py would re-run it)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOVING = {"walking", "walking while using phone"}
STILL = {"sitting", "standing still"}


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
