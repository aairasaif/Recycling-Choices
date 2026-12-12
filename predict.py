"""Use the trained sorter on a photo, a video file, or a live camera.

    python predict.py --image bottle.jpg
    python predict.py --camera 0                      # hold an item inside the green box, q to quit
    python predict.py --video clip.mp4 --save out.mp4 --no-window
"""
#to run, enter (in terminal): python predict.py --camera 0 

import argparse
from collections import deque

import cv2
import numpy as np

from sorter.features import extract_features
from sorter.model import load_model

# What each category means for the bin. Edit these to match your school's bins.
BINS = {"paper": ("PAPER BIN", (219, 140, 40)),
        "plastic": ("CONTAINERS BIN", (60, 190, 240)),
        "metal": ("CONTAINERS BIN", (180, 180, 180)),
        "organic": ("COMPOST BIN", (80, 170, 60))}

# Whether each category goes in the recycling, with the message and its colour (BGR)
RECYCLE = {"paper":   ("YES, RECYCLE IT", (60, 180, 75)),
           "plastic": ("YES, RECYCLE IT", (60, 180, 75)),
           "metal":   ("YES, RECYCLE IT", (60, 180, 75)),
           "organic": ("NO, DO NOT RECYCLE. COMPOST IT", (0, 165, 255))}

MIN_CONFIDENCE = 0.65   # below this the sorter says "not sure" instead of guessing


def classify(model, img_bgr):
    probs = model.predict_proba([extract_features(img_bgr)])[0]
    return dict(zip(model.classes_, probs))


def verdict(probs):
    label = max(probs, key=probs.get)
    return label, probs[label]


def center_box(frame, frac=0.6):
    h, w = frame.shape[:2]
    s = int(min(h, w) * frac)
    x0, y0 = (w - s) // 2, (h - s) // 2
    return x0, y0, x0 + s, y0 + s


def draw(frame, box, label, conf, probs):
    x0, y0, x1, y1 = box
    sure = conf >= MIN_CONFIDENCE
    bin_name, color = BINS[label] if sure else ("NOT SURE - ASK A TEACHER", (0, 0, 220))
    recycle_msg, recycle_color = RECYCLE[label] if sure else ("NOT SURE IF IT IS RECYCLABLE", (0, 0, 220))
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 3)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 94), (30, 30, 30), -1)   # taller banner (was 64)
    text = f"{label.upper()}  {conf:.0%}" if sure else f"best guess: {label} {conf:.0%}"
    cv2.putText(frame, text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "-> " + bin_name, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    cv2.putText(frame, "Recyclable? " + recycle_msg, (12, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.7, recycle_color, 2, cv2.LINE_AA)
    for i, (c, p) in enumerate(sorted(probs.items(), key=lambda kv: -kv[1])):
        y = frame.shape[0] - 14 - 22 * i
        cv2.rectangle(frame, (12, y - 12), (12 + int(160 * p), y), BINS[c][1], -1)
        cv2.putText(frame, f"{c} {p:.0%}", (180, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def run_stream(model, source, save, show, every=3, smooth=7):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {source!r}")
    writer, history, n = None, deque(maxlen=smooth), 0
    probs = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        box = center_box(frame)
        if n % every == 0:                     # classify every few frames to stay smooth
            x0, y0, x1, y1 = box
            history.append(classify(model, frame[y0:y1, x0:x1]))
            probs = {c: float(np.mean([h[c] for h in history])) for c in history[0]}   # steady, not jumpy
        label, conf = verdict(probs)
        draw(frame, box, label, conf, probs)
        if save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
            writer.write(frame)
        if show:
            cv2.imshow("Recycling sorter (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n += 1
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/sorter.joblib")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image")
    g.add_argument("--camera", type=int)
    g.add_argument("--video")
    ap.add_argument("--save", help="write the annotated result (image or mp4)")
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args()
    model = load_model(a.model)

    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            raise SystemExit(f"Could not read {a.image}")
        probs = classify(model, img)
        label, conf = verdict(probs)
        bin_name = BINS[label][0] if conf >= MIN_CONFIDENCE else "NOT SURE - ASK A TEACHER"
        recycle_text = RECYCLE[label][0] if conf >= MIN_CONFIDENCE else "NOT SURE"
        print(f"{a.image}: {label} ({conf:.0%}) -> {bin_name} | Recyclable: {recycle_text}")
        print("  " + ", ".join(f"{c} {p:.0%}" for c, p in sorted(probs.items(), key=lambda kv: -kv[1])))
        if a.save or not a.no_window:
            out = img.copy()
            draw(out, (0, 0, out.shape[1] - 1, out.shape[0] - 1), label, conf, probs)
            if a.save:
                cv2.imwrite(a.save, out)
            if not a.no_window:
                cv2.imshow("Recycling sorter", out); cv2.waitKey(0)
    else:
        run_stream(model, a.camera if a.camera is not None else a.video, a.save, not a.no_window)


if __name__ == "__main__":
    main()