"""Train the model you will actually use, on every image you have.

    python train_final.py --data data --extra data_extra_organic --out models/sorter.joblib

Use run_experiment.py to find out how good it is. Use this script to build the sorter.
"""
import argparse
from pathlib import Path

import numpy as np

from sorter.data import CLASSES, _images
from sorter.model import train, save_model


def collect(class_dir, extra_dir, cap, rng):
    paths = []
    for root in (Path(class_dir), Path(extra_dir) if extra_dir else None):
        if root is None or not root.exists():
            continue
        groups = [d for d in sorted(root.iterdir()) if d.is_dir()]
        paths += [p for g in groups for p in _images(g)] if groups else _images(root)
    if len(paths) > cap:
        paths = [paths[i] for i in rng.choice(len(paths), cap, replace=False)]
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--extra", default="data_extra_organic", help="optional extra organic item types")
    ap.add_argument("--max-per-class", type=int, default=450)
    ap.add_argument("--out", default="models/sorter.joblib")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    paths, labels = [], []
    for c in CLASSES:
        extra = a.extra if c == "organic" else None
        items = collect(Path(a.data) / c, extra, a.max_per_class, rng)
        paths += items
        labels += [c] * len(items)
        print(f"{c}: {len(items)} images")
    model = train(paths, labels, {})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_model(model, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
