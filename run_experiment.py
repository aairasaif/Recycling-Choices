"""Train, test on unseen items, find the confusions, add data, retest.

    python run_experiment.py --data data --out results

Stage 1  train a baseline on a SMALL set of images
Stage 2  test on items the model has never seen; accuracy per category + confusion matrix
Stage 3  find the most common mix-up and add more training images for those categories
Stage 4  retrain, retest on the SAME unseen items, compare
Control  add the same number of images spread evenly over all categories (does targeting help?)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score

from sorter.data import CLASSES, make_split, load_features
from sorter.features import border_features
from sorter.model import train, evaluate, top_confusions, mistake_montage, build_model


def labels_for(split, which, per_class=None, start=0):
    paths, labels = [], []
    for c in CLASSES:
        items = split[c][which]
        if per_class is not None:
            items = items[start:start + per_class]
        paths += items
        labels += [c] * len(items)
    return paths, labels


def add_images(split, classes_counts, base_n):
    """Extra training images drawn from the unused pool: {class: how_many}."""
    paths, labels = [], []
    for c, n in classes_counts.items():
        items = split[c]["pool"][base_n:base_n + n]
        paths += items
        labels += [c] * len(items)
    return paths, labels


ARMS = ["baseline", "pair", "missed", "spread", "full"]
ARM_NAMES = {"baseline": "1. Baseline (small set)",
             "pair": "2. + data, both classes",
             "missed": "3. + data, missed class",
             "spread": "4. + data, spread evenly",
             "full": "5. All data (reference)"}


def run_one(data_dir, seed, base_n, extra_n, cache):
    split = make_split(data_dir, seed)
    test_p, test_y = labels_for(split, "test")
    base_p, base_y = labels_for(split, "pool", per_class=base_n)

    m0 = train(base_p, base_y, cache)
    arms = {"baseline": (m0, evaluate(m0, test_p, test_y, cache))}
    (true_c, pred_c, count) = top_confusions(arms["baseline"][1]["cm"], 1)[0]

    budget = 2 * extra_n   # every arm adds the same number of images
    plans = {"pair": {true_c: extra_n, pred_c: extra_n},
             "missed": {true_c: budget},
             "spread": {c: budget // len(CLASSES) for c in CLASSES}}
    for name, plan in plans.items():
        ap, ay = add_images(split, plan, base_n)
        m = train(base_p + ap, base_y + ay, cache)
        arms[name] = (m, evaluate(m, test_p, test_y, cache))

    all_p, all_y = labels_for(split, "pool")
    m = train(all_p, all_y, cache)
    arms["full"] = (m, evaluate(m, test_p, test_y, cache))

    return {"seed": seed, "top_confusion": [true_c, pred_c, count], "budget": budget,
            "arms": {k: v[1] for k, v in arms.items()}, "models": {k: v[0] for k, v in arms.items()},
            "test": (test_p, test_y), "split": split,
            "held_out_organic": split["organic"]["info"]["held_out_item_types"]}


def border_check(split, base_n, cache):
    """Can the backdrop alone (outer 8 px frame) name the class? If yes, beware shortcuts."""
    tr_p, tr_y = labels_for(split, "pool", per_class=base_n * 3)
    te_p, te_y = labels_for(split, "test")
    Xtr = load_features(tr_p, cache, fn=border_features, tag="b")
    Xte = load_features(te_p, cache, fn=border_features, tag="b")
    m = build_model().fit(Xtr, tr_y)
    pred = m.predict(Xte)
    te_y = np.array(te_y)
    return {c: float((pred[te_y == c] == c).mean()) for c in CLASSES}, float(accuracy_score(te_y, pred))


def plot_cms(r0, r1, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, r, title in zip(axes, (r0, r1), ("Before (baseline)", "After (added data)")):
        cm = r["cm"]
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum(1).max())
        ax.set_xticks(range(4), CLASSES, rotation=30)
        ax.set_yticks(range(4), CLASSES)
        ax.set_xlabel("Model said")
        ax.set_ylabel("Really was")
        ax.set_title(f"{title}\noverall {r['overall']:.0%}")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fmt_row(name, r):
    cells = "  ".join(f"{r['per_class'][c]:>7.0%}" for c in CLASSES)
    return f"{name:<27}{cells}   {r['overall']:>7.1%}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--base-n", type=int, default=40, help="baseline training images per class")
    ap.add_argument("--extra-n", type=int, default=120, help="images added per focus class")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--no-mask", action="store_true", help="keep the photo backdrop (no background removal)")
    a = ap.parse_args()
    import sorter.features as F
    F.USE_BACKGROUND_MASK = not a.no_mask
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = {}

    runs = [run_one(a.data, seed, a.base_n, a.extra_n, cache) for seed in range(a.seeds)]
    d = runs[0]
    A = d["arms"]
    mode = "backdrop kept" if a.no_mask else "backdrop removed"

    # ---------- Detailed report for seed 0 ----------
    print("=" * 84)
    print(f"DETAILED RUN (split 0, {mode}): {d['budget']} images added per strategy, "
          f"{len(d['test'][0])} unseen test images")
    print(f"Organic test items are fruit/veg types never seen in training: {d['held_out_organic']}")
    print("=" * 84)
    print(f"{'Accuracy per category':<27}" + "  ".join(f"{c:>7}" for c in CLASSES) + "   overall")
    print(fmt_row(ARM_NAMES["baseline"], A["baseline"]))
    r0 = A["baseline"]
    print("\nConfusion matrix, baseline (rows = really was, columns = model said):")
    print(f"{'':>9}" + "".join(f"{c:>9}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f"{c:>9}" + "".join(f"{r0['cm'][i, j]:>9}" for j in range(4)))
    print("\nBiggest mix-ups (baseline):")
    for t, p, n in top_confusions(r0["cm"], 4):
        print(f"  {t} mistaken for {p}: {n} items")
    print(f"\nAfter adding data (same retest set):")
    print(f"{'':<27}" + "  ".join(f"{c:>7}" for c in CLASSES) + "   overall")
    for k in ARMS:
        print(fmt_row(ARM_NAMES[k], A[k]))

    mistake_montage(A["baseline"]["wrong"], out / "mistakes_before.jpg")
    mistake_montage(A["spread"]["wrong"], out / "mistakes_after.jpg")
    plot_cms(A["baseline"], A["spread"], out / "confusion_matrices.png")

    # ---------- Fairness check ----------
    border_pc, border_all = border_check(d["split"], a.base_n, cache)
    print("\nBackdrop-only check (classifier sees ONLY the outer frame of each photo; guessing = 25%):")
    print("  " + "  ".join(f"{c} {border_pc[c]:.0%}" for c in CLASSES) + f"   overall {border_all:.0%}")

    # ---------- Summary over all splits ----------
    print("\n" + "=" * 84)
    print(f"AVERAGE OVER {a.seeds} RANDOM SPLITS, {mode} (mean ± std)")
    print("=" * 84)
    print(f"{'':<27}" + "  ".join(f"{c:>11}" for c in CLASSES) + "     overall")
    summary = {}
    for k in ARMS:
        arr = np.array([[r["arms"][k]["per_class"][c] for c in CLASSES] + [r["arms"][k]["overall"]] for r in runs])
        m, sd = arr.mean(0), arr.std(0)
        summary[k] = {"mean": dict(zip(CLASSES + ["overall"], m.round(4))),
                      "std": dict(zip(CLASSES + ["overall"], sd.round(4)))}
        print(f"{ARM_NAMES[k]:<27}" + "  ".join(f"{x:>5.0%}±{y:<4.0%}" for x, y in zip(m[:4], sd[:4])) +
              f"   {m[4]:.1%}±{sd[4]:.1%}")
    print()
    for k in ("pair", "missed", "spread"):
        g = np.array([r["arms"][k]["overall"] - r["arms"]["baseline"]["overall"] for r in runs])
        print(f"Overall change vs baseline, {ARM_NAMES[k][3:]:<24}: {g.mean():+.1%}  (improved in {(g > 0).sum()}/{a.seeds} splits)")
    from collections import Counter
    print("Most common top mix-up across splits:",
          Counter(f"{r['top_confusion'][0]}->{r['top_confusion'][1]}" for r in runs).most_common(3))

    def clean(r):
        return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items() if k != "wrong"}
    json.dump({"mode": mode, "summary": summary, "backdrop_only": border_pc,
               "split0": {k: clean(v) for k, v in A.items()}},
              open(out / "results.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
