"""Does adding NEW KINDS of items fix a confusion better than adding MORE of the same kinds?

Setup: the baseline's worst organic mistakes are dark shiny fruit (plum) read as metal and
pale yellow corn read as paper. We add organic training images from fruit/veg types that are in
neither the training nor test sets, and compare with adding the same number of extra images
of kinds the model already knows.

    python run_variety_topup.py --data data --extra data_extra_organic
"""
import argparse
from pathlib import Path

import numpy as np

from sorter.data import CLASSES, _images, _spread
from sorter.model import train, evaluate
import run_experiment as R

SIBLINGS = ["eggplant", "grape_blue", "beetroot", "cherry_wax_black", "mulberry",   # dark and shiny
            "corn_husk", "banana_lady_finger", "pepino"]                              # pale yellow, elongated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--extra", default="data_extra_organic")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--base-n", type=int, default=40)
    ap.add_argument("--spread-n", type=int, default=60, help="per-class images in the 'spread' step")
    ap.add_argument("--add-n", type=int, default=120, help="extra organic images in each compared arm")
    a = ap.parse_args()
    import sorter.features as F
    F.USE_BACKGROUND_MASK = True

    new_kinds = []
    per = a.add_n // len(SIBLINGS)
    for v in SIBLINGS:
        new_kinds += _spread(_images(Path(a.extra) / v), per)

    cache, rows = {}, []
    for seed in range(a.seeds):
        split = R.make_split(a.data, seed)
        test_p, test_y = R.labels_for(split, "test")
        base_p, base_y = R.labels_for(split, "pool", per_class=a.base_n)
        sp_p, sp_y = R.add_images(split, {c: a.spread_n for c in CLASSES}, a.base_n)
        start = a.base_n + a.spread_n
        more_p = split["organic"]["pool"][start:start + a.add_n]          # more of known kinds
        arms = {
            "A. 100 per class (spread)": (base_p + sp_p, base_y + sp_y),
            "B. A + more of known kinds": (base_p + sp_p + more_p, base_y + sp_y + ["organic"] * len(more_p)),
            "C. A + new kinds": (base_p + sp_p + new_kinds, base_y + sp_y + ["organic"] * len(new_kinds)),
        }
        held = split["organic"]["info"]["held_out_item_types"]
        wrong_names = {}
        for name, (p, y) in arms.items():
            r = evaluate(train(p, y, cache), test_p, test_y, cache)
            wrong = {str(w[0]) for w in r["wrong"]}
            hard = {}
            for t in ("plum", "corn"):
                if t in held:
                    items = [q for q, lab in zip(test_p, test_y) if lab == "organic" and q.parent.name == t]
                    hard[t] = 1 - np.mean([str(q) in wrong for q in items])
            rows.append({"seed": seed, "arm": name, "overall": r["overall"],
                         **{c: r["per_class"][c] for c in CLASSES}, **hard})
        print(f"seed {seed} done (held out organic: {held})", flush=True)

    import collections
    print("\nAverage over", a.seeds, "splits")
    print(f"{'':<30}" + "".join(f"{c:>9}" for c in CLASSES) + f"{'overall':>9}{'plum':>8}{'corn':>8}")
    for name in dict.fromkeys(r["arm"] for r in rows):
        rs = [r for r in rows if r["arm"] == name]
        def m(k):
            v = [r[k] for r in rs if k in r]
            return (f"{np.mean(v):>8.0%}", len(v)) if v else ("      --", 0)
        print(f"{name:<30}" + "".join(m(c)[0] + " " for c in CLASSES).replace("  ", " ") +
              f"{m('overall')[0]}" + m("plum")[0] + m("corn")[0])
    n_plum = len([r for r in rows if r["arm"].startswith("A") and "plum" in r])
    n_corn = len([r for r in rows if r["arm"].startswith("A") and "corn" in r])
    print(f"(plum is held out in {n_plum} splits, corn in {n_corn}; those columns average only those splits)")


if __name__ == "__main__":
    main()
