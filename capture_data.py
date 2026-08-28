"""
Kendi webcam'inden egitim verisi toplar.

Kullanim:
    .venv\\Scripts\\python.exe capture_data.py A T S
    .venv\\Scripts\\python.exe capture_data.py A T S K V Y I --n 24

Nasil calisiyor:
Mevcut model ELI BULMAKTA iyi (mAP50 0.95), A'yi T'den AYIRMAKTA kotu.
O yuzden kutuyu modele buldurup sinifi senin verdigin harfle degistiriyoruz.
Model kutuyu bulamazsa ROI'nin tamami kutu sayilir (el zaten kareyi dolduruyor).

Kayit yeri:
    data/train/images/burak_<harf>_<no>.jpg  + data/train/labels/...txt   (%80)
    data/valid/images/...                    + data/valid/labels/...       (%20)

Klavye:
    space  o harf icin kayda basla
    n      bu harfi atla
    q      cikis
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
RUNS_DIR = PROJECT_ROOT / "runs"
DATA_DIR = PROJECT_ROOT / "data"

NAMES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CLASS_ID = {letter: i for i, letter in enumerate(NAMES)}

CAM_INDEX = 0
CAM_WIDTH, CAM_HEIGHT = 1280, 720
ROI_RATIO = 0.55
EVERY_N_FRAMES = 6        # ~5 kare/sn: acini hafifce degistirmene zaman kalsin
VALID_EVERY = 5           # her 5. ornek valid'e gider (%20)

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 220, 0)
GREY = (130, 130, 130)
WHITE = (255, 255, 255)
RED = (0, 0, 255)
AMBER = (0, 190, 255)


def find_best_weights():
    """Kutu bulmak icin mevcut modeli kullaniyoruz; yoksa ROI'ye geri duseriz."""
    candidates = sorted(
        RUNS_DIR.glob("*/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def next_index(letter):
    """Ayni harfi ikinci kez toplarsan uzerine yazmasin."""
    existing = list(DATA_DIR.glob(f"*/images/burak_{letter}_*.jpg"))
    return len(existing)


def save_sample(crop, letter, index, model):
    split = "valid" if index % VALID_EVERY == VALID_EVERY - 1 else "train"
    img_dir = DATA_DIR / split / "images"
    lbl_dir = DATA_DIR / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    stem = f"burak_{letter}_{index:03d}"
    cv2.imwrite(str(img_dir / f"{stem}.jpg"), crop)

    h, w = crop.shape[:2]
    box = None
    if model is not None:
        res = model.predict(crop, conf=0.25, imgsz=640, device=0, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            i = int(res.boxes.conf.argmax())
            x1, y1, x2, y2 = map(float, res.boxes.xyxy[i])
            # YOLO formati: merkez_x merkez_y genislik yukseklik (hepsi 0-1 arasi)
            box = ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)

    if box is None:
        # Model bulamadi: el ROI'yi dolduruyor varsayimiyla hafif icerlek bir kutu
        box = (0.5, 0.5, 0.92, 0.92)

    cx, cy, bw, bh = box
    (lbl_dir / f"{stem}.txt").write_text(
        f"{CLASS_ID[letter]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8"
    )
    return split, box is not None


def clear_label_caches():
    """
    Onemli: Ultralytics etiket listesini .cache dosyasinda tutar.
    Silinmezse yeni topladigin goruntuler egitimde GORMEZDEN GELINIR.
    """
    removed = []
    for cache in DATA_DIR.glob("*/labels.cache"):
        cache.unlink()
        removed.append(cache.name)
    return removed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("letters", nargs="+", help="toplanacak harfler, orn: A T S")
    parser.add_argument("--n", type=int, default=20, help="harf basina ornek (varsayilan 20)")
    args = parser.parse_args()

    letters = [x.upper() for x in args.letters]
    bad = [x for x in letters if x not in CLASS_ID]
    if bad:
        sys.exit(f"[HATA] Gecersiz harf: {bad}")

    weights = find_best_weights()
    model = YOLO(str(weights)) if weights else None
    print(f"[MODEL] {weights if weights else 'yok - kutular ROI olarak yazilacak'}")

    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit(f"[HATA] Kamera {CAM_INDEX} acilamadi.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    roi_size = int(min(h, w) * ROI_RATIO)
    half = roi_size // 2
    cx, cy = w // 2, h // 2
    rx1, ry1 = cx - half, cy - half
    rx2, ry2 = cx + half, cy + half

    print(f"[KAMERA] {w}x{h} | ROI {roi_size}x{roi_size}")
    print(f"[PLAN] {len(letters)} harf x {args.n} ornek = {len(letters) * args.n} goruntu")
    print("[TUSLAR] space=kayda basla  n=harfi atla  q=cikis\n")

    totals = {"train": 0, "valid": 0}
    quit_requested = False

    for letter in letters:
        if quit_requested:
            break

        start_index = next_index(letter)
        captured = 0
        recording = False
        frame_counter = 0

        while captured < args.n:
            ok, frame = cap.read()
            if not ok:
                print("[UYARI] Kare okunamadi.")
                quit_requested = True
                break

            frame = cv2.flip(frame, 1)
            crop = frame[ry1:ry2, rx1:rx2].copy()

            if recording:
                frame_counter += 1
                if frame_counter % EVERY_N_FRAMES == 0:
                    split, from_model = save_sample(
                        crop, letter, start_index + captured, model
                    )
                    totals[split] += 1
                    captured += 1
                    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), GREEN, 10)

            # --- arayuz ---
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

            msg = ("KAYIT - acini hafifce degistir, elini biraz oynat"
                   if recording else "SPACE = basla   n = atla   q = cikis")
            cv2.putText(frame, msg, (30, h - 30), FONT, 0.8,
                        RED if recording else WHITE, 2, cv2.LINE_AA)

            cv2.imshow("Veri Toplama", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                quit_requested = True
                break
            elif key == ord("n"):
                break
            elif key == ord(" "):
                recording = True

        print(f"  {letter}: {captured} ornek")

    cap.release()
    cv2.destroyAllWindows()

    removed = clear_label_caches()
    print("\n" + "=" * 60)
    print(f"TOPLANDI  train: {totals['train']}   valid: {totals['valid']}")
    if removed:
        print(f"Etiket cache'leri silindi: {', '.join(removed)}")
        print("(silinmeseydi yeni goruntuler egitimde gormezden gelinirdi)")
    print("\nSiradaki adim:  .venv\\Scripts\\python.exe train.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
