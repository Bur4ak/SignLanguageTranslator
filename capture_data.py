"""
Collects training data from your own webcam.

Usage:
    .venv\\Scripts\\python.exe capture_data.py A T S
    .venv\\Scripts\\python.exe capture_data.py A T S K V Y I --n 24
    .venv\\Scripts\\python.exe capture_data.py A T S --prefix alice

How it works:
The current model is good at FINDING the hand (mAP50 0.95) and bad at telling
A from T. So we let the model find the box and override the class with the
letter you specify. If the model finds no box, the whole ROI is used as the box
(the hand fills the square anyway).

Output:
    data/train/images/<prefix>_<letter>_<n>.jpg  + data/train/labels/...txt   (80%)
    data/valid/images/...                        + data/valid/labels/...       (20%)

Keys:
    space  start recording this letter
    n      skip this letter
    q      quit
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
RUNS_DIR = PROJECT_ROOT / "runs"
DATA_DIR = PROJECT_ROOT / "data"
DEVICE = 0 if torch.cuda.is_available() else "cpu"

NAMES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CLASS_ID = {letter: i for i, letter in enumerate(NAMES)}

CAM_INDEX = 0
CAM_WIDTH, CAM_HEIGHT = 1280, 720
CAM_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
ROI_RATIO = 0.55
EVERY_N_FRAMES = 6        # ~5 samples/s: leaves time to vary the angle slightly
VALID_EVERY = 5           # every 5th sample goes to valid (20%)

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 220, 0)
GREY = (130, 130, 130)
WHITE = (255, 255, 255)
RED = (0, 0, 255)
AMBER = (0, 190, 255)


def find_best_weights():
    """The current model is used to find the box; without one we fall back to the ROI."""
    candidates = sorted(
        RUNS_DIR.glob("*/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def next_index(prefix, letter):
    """Do not overwrite when the same letter is collected a second time."""
    existing = list(DATA_DIR.glob(f"*/images/{prefix}_{letter}_*.jpg"))
    return len(existing)


def save_sample(crop, prefix, letter, index, model):
    split = "valid" if index % VALID_EVERY == VALID_EVERY - 1 else "train"
    img_dir = DATA_DIR / split / "images"
    lbl_dir = DATA_DIR / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{prefix}_{letter}_{index:03d}"
    cv2.imwrite(str(img_dir / f"{stem}.jpg"), crop)

    h, w = crop.shape[:2]
    box = None
    if model is not None:
        res = model.predict(crop, conf=0.25, imgsz=640, device=DEVICE, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            i = int(res.boxes.conf.argmax())
            x1, y1, x2, y2 = map(float, res.boxes.xyxy[i])
            # YOLO format: centre_x centre_y width height (all normalised 0-1)
            box = ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)

    if box is None:
        # Model found nothing: slightly inset box, assuming the hand fills the ROI
        box = (0.5, 0.5, 0.92, 0.92)

    cx, cy, bw, bh = box
    (lbl_dir / f"{stem}.txt").write_text(
        f"{CLASS_ID[letter]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8"
    )
    return split, box is not None


def clear_label_caches():
    """
    Important: Ultralytics keeps the label list in a .cache file. If it is not
    deleted, the images you just collected are IGNORED during training.
    """
    removed = []
    for cache in DATA_DIR.glob("*/labels.cache"):
        cache.unlink()
        removed.append(cache.name)
    return removed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("letters", nargs="+", help="letters to collect, e.g. A T S")
    parser.add_argument("--n", type=int, default=20, help="samples per letter (default 20)")
    parser.add_argument("--prefix", default="webcam",
                        help="file name prefix, e.g. your name (default: webcam)")
    args = parser.parse_args()

    letters = [x.upper() for x in args.letters]
    bad = [x for x in letters if x not in CLASS_ID]
    if bad:
        sys.exit(f"[ERROR] invalid letter: {bad}")
    prefix = args.prefix.strip().lower()
    if not prefix.isalnum():
        sys.exit(f"[ERROR] --prefix must be alphanumeric, got: {args.prefix!r}")

    weights = find_best_weights()
    model = YOLO(str(weights)) if weights else None
    print(f"[MODEL] {weights if weights else 'none - boxes will be written as the ROI'}")
    print(f"[DEVICE] {DEVICE}")

    cap = cv2.VideoCapture(CAM_INDEX, CAM_BACKEND)
    if not cap.isOpened():
        sys.exit(f"[ERROR] could not open camera {CAM_INDEX}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    roi_size = int(min(h, w) * ROI_RATIO)
    half = roi_size // 2
    cx, cy = w // 2, h // 2
    rx1, ry1 = cx - half, cy - half
    rx2, ry2 = cx + half, cy + half

    print(f"[CAMERA] {w}x{h} | ROI {roi_size}x{roi_size}")
    print(f"[PLAN] {len(letters)} letters x {args.n} samples = {len(letters) * args.n} images")
    print("[KEYS] space=start recording  n=skip letter  q=quit\n")

    totals = {"train": 0, "valid": 0}
    quit_requested = False

    for letter in letters:
        if quit_requested:
            break

        start_index = next_index(prefix, letter)
        captured = 0
        recording = False
        frame_counter = 0

        while captured < args.n:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] frame read failed.")
                quit_requested = True
                break

            frame = cv2.flip(frame, 1)
            crop = frame[ry1:ry2, rx1:rx2].copy()

            if recording:
                frame_counter += 1
                if frame_counter % EVERY_N_FRAMES == 0:
                    split, from_model = save_sample(
                        crop, prefix, letter, start_index + captured, model
                    )
                    totals[split] += 1
                    captured += 1
                    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), GREEN, 10)

            # --- overlay ---
            color = GREEN if recording else GREY
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), color, 3)
            cv2.putText(frame, letter, (rx1, ry1 - 20), FONT, 2.2, AMBER, 4, cv2.LINE_AA)
            cv2.putText(frame, f"{captured}/{args.n}", (rx1 + 90, ry1 - 20),
                        FONT, 1.0, WHITE, 2, cv2.LINE_AA)

            bar_w = rx2 - rx1
            cv2.rectangle(frame, (rx1, ry2 + 14), (rx2, ry2 + 24), (60, 60, 60), cv2.FILLED)
            filled = int(bar_w * captured / args.n)
            if filled:
                cv2.rectangle(frame, (rx1, ry2 + 14), (rx1 + filled, ry2 + 24),
                              GREEN, cv2.FILLED)

            msg = ("RECORDING - vary the angle slightly, move the hand a little"
                   if recording else "SPACE = start   n = skip   q = quit")
            cv2.putText(frame, msg, (30, h - 30), FONT, 0.8,
                        RED if recording else WHITE, 2, cv2.LINE_AA)

            cv2.imshow("Data Capture", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                quit_requested = True
                break
            elif key == ord("n"):
                break
            elif key == ord(" "):
                recording = True

        print(f"  {letter}: {captured} samples")

    cap.release()
    cv2.destroyAllWindows()

    removed = clear_label_caches()
    print("\n" + "=" * 60)
    print(f"COLLECTED  train: {totals['train']}   valid: {totals['valid']}")
    if removed:
        print(f"Label caches removed: {', '.join(removed)}")
        print("(otherwise the new images would be ignored during training)")
    print("\nNext step:  .venv\\Scripts\\python.exe train.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
