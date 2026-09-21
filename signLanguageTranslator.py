"""
Real-time ASL alphabet translator.

Run:
    .venv\\Scripts\\python.exe signLanguageTranslator.py

Keys:
    q      quit
    c      clear text
    space  insert space (corrects the last word)
    b      delete the last letter (backspace)
    s      save the text as .txt under output/
    d      diagnostics: show the top 3 candidate letters and their confidences
    a      toggle spelling correction
    r      fixed box <-> free tracking (default: fixed box)
    +/-    box size in fixed-box mode

Design note (scale mismatch):
In the training images the hand filled ~70% of the frame; on a webcam it is
closer to ~10%, a scale the model has never seen, so it cannot find it. The fix
is NOT to feed the full frame to the model but to always crop and feed a square
region in which the hand appears large. Which region is cropped depends on the mode:

    FIXED BOX : a fixed square at the centre of the frame
    TRACKING  : 1.7x the last known hand box; when the hand is lost, a grid
                scan (21 windows, one batched predict) locates it again

FIXED BOX is the default: the detection area is limited to the centre of the
frame, so a face or furniture in the background never reaches the model. 'r'
turns on free tracking - you can hold your hand anywhere, but the background
gets fed to the model too.

Tracking guards its lock with two thresholds: SEARCH_CONF (0.60) to lock on,
TRACK_KEEP_CONF (0.45) to keep the lock. Without the second one, a lock on the
wrong object was never released.
"""

import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from autocorrect import Autocorrect

# ---------------------------------------------------------------- settings
PROJECT_ROOT = Path(__file__).resolve().parent
RUNS_DIR = PROJECT_ROOT / "runs"
OUTPUT_DIR = PROJECT_ROOT / "output"

DEVICE = 0 if torch.cuda.is_available() else "cpu"   # CPU works, just slower

CAM_INDEX = 0
CAM_WIDTH, CAM_HEIGHT = 1280, 720
# DirectShow avoids the ~5 s start-up delay of the default MSMF backend on
# Windows; other platforms pick their own default.
CAM_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

CONF_THRESHOLD = 0.70    # confidence required to commit a letter
SEARCH_CONF = 0.60       # confidence required for the grid scan to lock on.
                         # Lower (0.30) locked onto background objects such as
                         # the bed or a face.
TRACK_KEEP_CONF = 0.45   # confidence required to KEEP the lock. Frames below
                         # this count as "lost" - otherwise DEBUG_CONF almost
                         # always returns a box, so a lock on the wrong object
                         # would never be released.
DEBUG_CONF = 0.10        # so the 'd' overlay can show the competing letters

WINDOW_FRAMES = 6        # ~0.2 s @30fps: length of the decision window
VOTE_RATIO = 0.8         # commit when this share of the window agrees (5 of 6).
                         # A "same letter N frames in a row" rule resets the
                         # counter on a single dropped frame; voting forgives one.
COOLDOWN_FRAMES = 4      # silence after a commit; lowering the hand must not retrigger

TRACK_MARGIN = 1.70      # region processed while locked = last box times this.
                         # At 1.7 the hand fills ~59% of the crop, close to the
                         # ~70% seen in training, so one pass is enough.
LOST_PATIENCE = 6        # frames without a hand before falling back to the grid scan
SCAN_WINDOW_RATIO = 0.55 # grid window = this fraction of the short side
SCAN_STRIDE_RATIO = 0.5  # windows overlap by this fraction
SCAN_IMGSZ = 320         # the scan only asks "where is the hand" - half resolution is enough

FIXED_ROI_RATIO = 0.55   # size of the fixed box (default mode)
MAX_VISIBLE_CHARS = 34   # characters that fit in the subtitle strip

BAR_HEIGHT = 90
FONT = cv2.FONT_HERSHEY_SIMPLEX

GREEN = (0, 220, 0)
WHITE = (255, 255, 255)
GREY = (130, 130, 130)
BLACK = (0, 0, 0)
AMBER = (0, 190, 255)
CYAN = (220, 190, 0)


def find_best_weights() -> Path:
    """Returns the best.pt of the most recently trained run."""
    found = sorted(
        RUNS_DIR.glob("*/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not found:
        raise SystemExit(
            f"[ERROR] no best.pt found under {RUNS_DIR}.\n"
            "        Train first: .venv\\Scripts\\python.exe train.py"
        )
    return found[0]


def open_camera() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(CAM_INDEX, CAM_BACKEND)
    if not cap.isOpened():
        raise SystemExit(f"[ERROR] could not open camera {CAM_INDEX}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    return cap


def square_region(box, w, h, margin):
    """Square region around the box, clamped to the frame."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = int(min(max(x2 - x1, y2 - y1) * margin, min(w, h)))
    sx1 = int(min(max(cx - side / 2, 0), w - side))
    sy1 = int(min(max(cy - side / 2, 0), h - side))
    return sx1, sy1, sx1 + side, sy1 + side


def scan_regions(w, h):
    """Overlapping square windows scanned when the hand is lost."""
    side = int(min(w, h) * SCAN_WINDOW_RATIO)
    stride = max(int(side * SCAN_STRIDE_RATIO), 1)
    xs = sorted({*range(0, max(w - side, 0) + 1, stride), max(w - side, 0)})
    ys = sorted({*range(0, max(h - side, 0) + 1, stride), max(h - side, 0)})
    for y in ys:
        for x in xs:
            yield x, y, x + side, y + side


def scan_for_hand(model, frame, w, h):
    """
    Scans the whole grid in ONE predict call when the hand is lost.
    Sending the 21 windows one by one took ~150 ms; batching them fills the
    GPU and brings that down to a few milliseconds.
    The class is irrelevant here - only the location of the most confident box.
    """
    regions = list(scan_regions(w, h))
    crops = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in regions]
    results = model.predict(crops, conf=SEARCH_CONF, imgsz=SCAN_IMGSZ,
                            device=DEVICE, verbose=False)

    best, best_conf = None, 0.0
    for (rx, ry, _, _), res in zip(regions, results):
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            continue
        i = int(boxes.conf.argmax())
        conf = float(boxes.conf[i])
        if conf > best_conf:
            bx1, by1, bx2, by2 = map(int, boxes.xyxy[i])
            best, best_conf = (rx + bx1, ry + by1, rx + bx2, ry + by2), conf
    return best


def detect_in(model, frame, region, conf):
    """
    Crops the region and runs the model. Returns candidates sorted by
    confidence; boxes are mapped back to full-frame coordinates.
    NMS is per class, so A and T can come out together as separate boxes on
    the same hand - the 'd' overlay is fed from this list.
    """
    x1, y1, x2, y2 = region
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    boxes = model.predict(crop, conf=conf, imgsz=640,
                          device=DEVICE, verbose=False)[0].boxes
    if boxes is None or len(boxes) == 0:
        return None

    out = []
    for i in boxes.conf.argsort(descending=True)[:5]:
        i = int(i)
        bx1, by1, bx2, by2 = map(int, boxes.xyxy[i])
        out.append((
            model.names[int(boxes.cls[i])],
            float(boxes.conf[i]),
            (x1 + bx1, y1 + by1, x1 + bx2, y1 + by2),
        ))
    return out


def draw_brackets(frame, region, color):
    """Corner brackets - hide less of the image than a full rectangle."""
    x1, y1, x2, y2 = region
    arm = int((x2 - x1) * 0.18)
    for cx, cy, dx, dy in (
        (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)
    ):
        cv2.line(frame, (cx, cy), (cx + dx * arm, cy), color, 3)
        cv2.line(frame, (cx, cy), (cx, cy + dy * arm), color, 3)


def draw_progress(frame, region, ratio):
    """Vote progress: lets the user see when the letter is about to be written."""
    x1, _, x2, y2 = region
    width = x2 - x1
    top = y2 + 14
    cv2.rectangle(frame, (x1, top), (x2, top + 8), (60, 60, 60), cv2.FILLED)
    filled = int(width * min(ratio, 1.0))
    if filled > 0:
        cv2.rectangle(frame, (x1, top), (x1 + filled, top + 8), AMBER, cv2.FILLED)


def draw_subtitle_bar(frame, sentence, note, h, w):
    """Live subtitle in the bottom strip. Height is derived from the frame, not fixed."""
    top = h - BAR_HEIGHT
    cv2.rectangle(frame, (0, top), (w, h), BLACK, cv2.FILLED)
    cv2.line(frame, (0, top), (w, top), (45, 45, 45), 2)

    visible = sentence[-MAX_VISIBLE_CHARS:]
    if len(sentence) > MAX_VISIBLE_CHARS:
        visible = "..." + visible[3:]
    cv2.putText(frame, visible, (18, top + 58), FONT, 1.4, WHITE, 3, cv2.LINE_AA)
    cv2.putText(frame, f"{len(sentence)} chars", (w - 190, top + 26),
                FONT, 0.5, GREY, 1, cv2.LINE_AA)
    if note:
        cv2.putText(frame, note, (18, top + 24), FONT, 0.6, CYAN, 1, cv2.LINE_AA)


def main():
    weights = find_best_weights()
    print(f"[MODEL] {weights}")
    print(f"[DEVICE] {DEVICE}" + ("" if DEVICE != "cpu" else "  (no CUDA GPU - expect lower FPS)"))
    model = YOLO(str(weights))

    speller = Autocorrect()
    print(f"[DICT] {len(speller)} words")

    cap = open_camera()
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    active_h = h - BAR_HEIGHT          # the subtitle strip is not part of the detection area
    print(f"[CAMERA] {w}x{h}")

    needed_votes = max(2, round(WINDOW_FRAMES * VOTE_RATIO))
    print(f"[DEBOUNCE] {needed_votes} of last {WINDOW_FRAMES} frames "
          f"(~{WINDOW_FRAMES / 30:.2f} s)")
    print("[MODE] fixed box - press 'r' for free tracking")
    print("[KEYS] q=quit  c=clear  space=space  b=backspace  s=save "
          " d=debug  a=autocorrect  r=tracking/fixed  +/-=box size")

    sentence = ""
    history = deque(maxlen=WINDOW_FRAMES)   # predictions of the last N frames
    cooldown = 0            # silence counter after a commit
    flash = 0               # brief visual feedback when a letter is added
    debug = False
    autocorrect_on = True
    auto_mode = False       # False: fixed box (default), True: free tracking.
                            # Fixed box is the default because it limits the
                            # detection area to the centre of the frame; a face
                            # or furniture in the background never reaches the
                            # model. Tracking is more comfortable but riskier.
    note, note_ttl = "", 0  # correction notice

    tracked = None          # last known hand box (full-frame coordinates)
    lost = 0
    fixed_size = int(min(active_h, w) * FIXED_ROI_RATIO)

    fps_window = deque(maxlen=30)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] frame read failed, exiting.")
            break
        t0 = time.perf_counter()

        frame = cv2.flip(frame, 1)   # mirror view: hand movement feels natural

        # --- locate the hand and classify it in the same pass -------------
        # While locked, 1.7x the tracked box is already a tight enough crop;
        # no separate search pass is needed. While lost, the grid scan only
        # finds the location and classification happens on the next frame.
        candidates = []
        crop_region = None

        if auto_mode:
            if tracked is None:
                found = scan_for_hand(model, frame, w, active_h)
                if found:
                    tracked, lost = found, 0
            if tracked is not None:
                crop_region = square_region(tracked, w, active_h, TRACK_MARGIN)
                candidates = detect_in(model, frame, crop_region, DEBUG_CONF) or []
                if candidates and candidates[0][1] >= TRACK_KEEP_CONF:
                    tracked, lost = candidates[0][2], 0
                else:
                    lost += 1
                    if lost > LOST_PATIENCE:
                        tracked, crop_region, candidates = None, None, []
        else:
            cx, cy = w // 2, active_h // 2
            half = fixed_size // 2
            crop_region = (cx - half, cy - half, cx + half, cy + half)
            candidates = detect_in(model, frame, crop_region, DEBUG_CONF) or []
            draw_brackets(frame, crop_region, GREEN if candidates else GREY)

        detected = None
        if candidates and candidates[0][1] >= CONF_THRESHOLD:
            detected, best_conf, (bx1, by1, bx2, by2) = candidates[0]
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), GREEN, 2)
            cv2.putText(frame, f"{detected} {best_conf:.2f}", (bx1, by1 - 10),
                        FONT, 0.9, GREEN, 2, cv2.LINE_AA)

        # --- voting window -------------------------------------------------
        history.append(detected)
        counts = Counter(x for x in history if x is not None)
        winner, votes = counts.most_common(1)[0] if counts else (None, 0)

        if cooldown > 0:
            cooldown -= 1
        elif winner is not None and votes >= needed_votes:
            sentence += winner
            history.clear()          # so the same letter is not written again immediately
            cooldown = COOLDOWN_FRAMES
            flash = 8

        # --- overlay -------------------------------------------------------
        if auto_mode and crop_region:
            draw_brackets(frame, crop_region, GREEN)
        if crop_region:
            draw_progress(frame, crop_region, votes / needed_votes)
            if winner:
                cv2.putText(frame, winner, (crop_region[0], crop_region[1] - 18),
                            FONT, 1.2, AMBER, 3, cv2.LINE_AA)
        elif auto_mode:
            cv2.putText(frame, "searching for hand...", (w // 2 - 150, active_h // 2),
                        FONT, 0.8, GREY, 2, cv2.LINE_AA)

        if flash > 0:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), GREEN, 6)
            flash -= 1

        if debug and candidates:
            cv2.putText(frame, "candidates", (w - 250, 40), FONT, 0.6, GREY, 1, cv2.LINE_AA)
            for j, (name, conf, _) in enumerate(candidates[:3]):
                color = GREEN if conf >= CONF_THRESHOLD else GREY
                cv2.putText(frame, f"{j + 1}. {name}   {conf:.2f}",
                            (w - 250, 76 + j * 36), FONT, 0.85, color, 2, cv2.LINE_AA)

        fps_window.append(1.0 / max(time.perf_counter() - t0, 1e-6))
        fps = sum(fps_window) / len(fps_window)
        mode = "track" if auto_mode else "fixed"
        spell = "spell:on" if autocorrect_on else "spell:off"
        cv2.putText(frame, f"{fps:5.1f} FPS  |  {mode}  |  {spell}", (18, 34),
                    FONT, 0.7, GREEN, 2, cv2.LINE_AA)

        if note_ttl > 0:
            note_ttl -= 1
        else:
            note = ""
        draw_subtitle_bar(frame, sentence, note, h, w)
        cv2.imshow("ASL Translator", frame)

        # --- keyboard ------------------------------------------------------
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            sentence, note, note_ttl = "", "", 0
        elif key == ord(" "):
            # Space marks a word boundary; the correction is applied here
            head, _, last = sentence.rpartition(" ")
            fixed = speller.correct(last) if autocorrect_on and last else None
            if fixed:
                sentence = (head + " " if head else "") + fixed
                note, note_ttl = f"{last} -> {fixed}", 60
            sentence += " "
            history.clear()
            cooldown = COOLDOWN_FRAMES
        elif key == ord("b"):
            sentence = sentence[:-1]
        elif key == ord("a"):
            autocorrect_on = not autocorrect_on
        elif key == ord("r"):
            auto_mode = not auto_mode
            tracked, lost = None, 0
            history.clear()
            note, note_ttl = ("free tracking" if auto_mode else "fixed box"), 45
        elif key == ord("s") and sentence.strip():
            OUTPUT_DIR.mkdir(exist_ok=True)
            path = OUTPUT_DIR / f"sentence_{time.strftime('%Y%m%d_%H%M%S')}.txt"
            path.write_text(sentence, encoding="utf-8")
            print(f"[SAVED] {path}")
        elif key in (ord("+"), ord("=")):
            fixed_size = min(fixed_size + 20, min(active_h, w))
        elif key == ord("-"):
            fixed_size = max(fixed_size - 20, 120)

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[RESULT] {sentence}")


if __name__ == "__main__":
    main()
