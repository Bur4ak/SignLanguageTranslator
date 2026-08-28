"""
Gercek zamanli ASL alfabesi cevirmeni.

Calistirma:
    .venv\\Scripts\\python.exe signLanguageTranslator.py

Klavye:
    q      cikis
    c      metni temizle
    space  bosluk ekle
    b      son harfi sil (backspace)
    s      metni output/ altina .txt olarak kaydet
    d      teshis: en yuksek 3 aday harfi ve guvenlerini goster
    +/-    ROI karesini buyut / kucult

Tasarim notu (ROI):
Egitim goruntulerinde el kadraji neredeyse dolduruyordu (ortalama kutu
genisligi ~%70). Webcam'de el kadrajin ~%10'u olur; model bu olcegi hic
gormedigi icin bulamaz. Cozum: ekranin ortasindaki sabit kareyi kirpip
SADECE onu modele veriyoruz. Modele giden goruntu boylece egitim
dagilimina benziyor. Yan fayda: 1280x720 yerine ~400x400 isliyoruz.
"""

import time
from collections import Counter, deque
from pathlib import Path

import cv2
from ultralytics import YOLO

# ---------------------------------------------------------------- ayarlar
PROJECT_ROOT = Path(__file__).resolve().parent
RUNS_DIR = PROJECT_ROOT / "runs"
OUTPUT_DIR = PROJECT_ROOT / "output"

CAM_INDEX = 0
CAM_WIDTH, CAM_HEIGHT = 1280, 720

CONF_THRESHOLD = 0.70    # halusinasyon filtresi
DEBUG_CONF = 0.10        # modelden dusuk esikle tahmin al: karar icin CONF_THRESHOLD
                         # uygulanir, ama 'd' ekraninda rakip harfleri gorebilelim
WINDOW_FRAMES = 6        # ~0.2 sn @30fps: karar penceresinin uzunlugu
VOTE_RATIO = 0.8         # pencerede bu oranda ayni harf gorulurse yaz (6'da 5).
                         # "ust uste N kare ayni" kurali tek bir kare kaymasinda
                         # sayaci sifirlar; oylama bir kare kaybini affediyor.
COOLDOWN_FRAMES = 4      # yazdiktan sonra sessizlik; elini indirirken 2. kez tetiklemesin
ROI_RATIO = 0.55         # ROI kenari = kisa kenarin bu orani
MAX_VISIBLE_CHARS = 34   # altyazi seridine sigan harf sayisi

BAR_HEIGHT = 90
FONT = cv2.FONT_HERSHEY_SIMPLEX

GREEN = (0, 220, 0)
WHITE = (255, 255, 255)
GREY = (130, 130, 130)
BLACK = (0, 0, 0)
AMBER = (0, 190, 255)


def find_best_weights() -> Path:
    """En son egitilen kosunun best.pt'sini bulur."""
    candidates = sorted(
        RUNS_DIR.glob("*/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise SystemExit(
            f"[ERROR] no best.pt found under {RUNS_DIR}.\n"
            "       Train first: .venv\\Scripts\\python.exe train.py"
        )
    return candidates[0]


def open_camera() -> cv2.VideoCapture:
    # CAP_DSHOW: Windows'ta varsayilan MSMF backend'i acilista ~5 sn bekletir.
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit(f"[ERROR] could not open camera {CAM_INDEX}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    return cap


def draw_roi(frame, x1, y1, x2, y2, active):
    """Kose parantezleri seklinde ROI cercevesi - tam kutudan daha az goruntu kapatir."""
    color = GREEN if active else GREY
    arm = int((x2 - x1) * 0.18)
    for cx, cy, dx, dy in (
        (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)
    ):
        cv2.line(frame, (cx, cy), (cx + dx * arm, cy), color, 3)
        cv2.line(frame, (cx, cy), (cx, cy + dy * arm), color, 3)


def draw_progress(frame, x1, y2, width, ratio):
    """Debounce ilerlemesi: kullanici harfin ne zaman yazilacagini gorsun."""
    bar_y = y2 + 14
    cv2.rectangle(frame, (x1, bar_y), (x1 + width, bar_y + 8), (60, 60, 60), cv2.FILLED)
    filled = int(width * min(ratio, 1.0))
    if filled > 0:
        cv2.rectangle(frame, (x1, bar_y), (x1 + filled, bar_y + 8), AMBER, cv2.FILLED)


def draw_subtitle_bar(frame, sentence, h, w):
    """Alt seride canli altyazi. Yukseklik kare boyutundan hesaplanir, sabit degil."""
    top = h - BAR_HEIGHT
    cv2.rectangle(frame, (0, top), (w, h), BLACK, cv2.FILLED)
    cv2.line(frame, (0, top), (w, top), (45, 45, 45), 2)

    visible = sentence[-MAX_VISIBLE_CHARS:]
    if len(sentence) > MAX_VISIBLE_CHARS:
        visible = "..." + visible[3:]
    cv2.putText(frame, visible, (18, top + 58), FONT, 1.4, WHITE, 3, cv2.LINE_AA)
    cv2.putText(frame, f"{len(sentence)} chars", (w - 190, top + 26),
                FONT, 0.5, GREY, 1, cv2.LINE_AA)


def main():
    weights = find_best_weights()
    print(f"[MODEL] {weights}")
    model = YOLO(str(weights))

    cap = open_camera()
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    print(f"[CAMERA] {w}x{h}")
    print("[KEYS] q=quit  c=clear  space=space  b=backspace  s=save  d=debug  +/-=ROI")

    roi_size = int(min(h - BAR_HEIGHT, w) * ROI_RATIO)

    needed_votes = max(2, round(WINDOW_FRAMES * VOTE_RATIO))
    print(f"[DEBOUNCE] son {WINDOW_FRAMES} karenin {needed_votes} tanesi "
          f"(~{WINDOW_FRAMES / 30:.2f} sn)")

    sentence = ""
    history = deque(maxlen=WINDOW_FRAMES)   # son N karenin tahminleri
    candidate = None      # penceredeki en cok oy alan harf
    cooldown = 0          # yazdiktan sonraki sessizlik sayaci
    flash = 0             # yeni harf eklendiginde kisa gorsel geri bildirim
    debug = False         # 'd' ile acilir: en yuksek 3 aday harf ve guvenleri

    fps_window = deque(maxlen=30)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] frame read failed, exiting.")
            break
        t0 = time.perf_counter()

        frame = cv2.flip(frame, 1)   # ayna gorunumu: el hareketi sezgisel olsun

        # --- ROI'yi hesapla ve kirp ------------------------------------
        cx, cy = w // 2, (h - BAR_HEIGHT) // 2
        half = roi_size // 2
        rx1, ry1 = max(cx - half, 0), max(cy - half, 0)
        rx2, ry2 = min(cx + half, w), min(cy + half, h - BAR_HEIGHT)
        roi = frame[ry1:ry2, rx1:rx2]

        # --- sadece ROI'yi modele ver ----------------------------------
        results = model.predict(roi, conf=DEBUG_CONF, imgsz=640,
                                device=0, verbose=False)

        # Tum adaylari guvene gore sirala. NMS sinif bazli calistigi icin
        # ayni el uzerinde A ve T ayri kutular olarak birlikte cikabiliyor;
        # 'd' ekraninda hangi harflerin yaristigi buradan gorunuyor.
        candidates = []
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            for i in boxes.conf.argsort(descending=True)[:5]:
                i = int(i)
                candidates.append((
                    model.names[int(boxes.cls[i])],
                    float(boxes.conf[i]),
                    tuple(map(int, boxes.xyxy[i])),
                ))

        detected = None
        if candidates and candidates[0][1] >= CONF_THRESHOLD:
            detected, best_conf, (bx1, by1, bx2, by2) = candidates[0]
            cv2.rectangle(frame, (rx1 + bx1, ry1 + by1),
                          (rx1 + bx2, ry1 + by2), GREEN, 2)
            cv2.putText(frame, f"{detected} {best_conf:.2f}",
                        (rx1 + bx1, ry1 + by1 - 10), FONT, 0.9, GREEN, 2, cv2.LINE_AA)

        # --- debounce: kayan pencerede cogunluk oylamasi ------------------
        history.append(detected)
        counts = Counter(x for x in history if x is not None)
        candidate, votes = counts.most_common(1)[0] if counts else (None, 0)

        if cooldown > 0:
            cooldown -= 1
        elif candidate is not None and votes >= needed_votes:
            sentence += candidate
            history.clear()          # ayni harf hemen tekrar yazilmasin
            cooldown = COOLDOWN_FRAMES
            flash = 8

        # --- arayuz -----------------------------------------------------
        draw_roi(frame, rx1, ry1, rx2, ry2, detected is not None)
        draw_progress(frame, rx1, ry2, rx2 - rx1, votes / needed_votes)

        if candidate is not None:
            cv2.putText(frame, candidate, (rx1, ry1 - 18), FONT, 1.2, AMBER, 3, cv2.LINE_AA)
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
        cv2.putText(frame, f"{fps:5.1f} FPS", (18, 34), FONT, 0.7, GREEN, 2, cv2.LINE_AA)

        draw_subtitle_bar(frame, sentence, h, w)
        cv2.imshow("ASL Translator", frame)

        # --- klavye -----------------------------------------------------
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            sentence = ""
        elif key == ord(" "):
            sentence += " "
            cooldown = COOLDOWN_FRAMES
        elif key == ord("b"):
            sentence = sentence[:-1]
        elif key == ord("d"):
            debug = not debug
        elif key == ord("s") and sentence.strip():
            OUTPUT_DIR.mkdir(exist_ok=True)
            path = OUTPUT_DIR / f"cumle_{time.strftime('%Y%m%d_%H%M%S')}.txt"
            path.write_text(sentence, encoding="utf-8")
            print(f"[SAVED] {path}")
        elif key in (ord("+"), ord("=")):
            roi_size = min(roi_size + 20, min(h - BAR_HEIGHT, w))
        elif key == ord("-"):
            roi_size = max(roi_size - 20, 120)

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[RESULT] {sentence}")


if __name__ == "__main__":
    main()
