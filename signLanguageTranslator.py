"""
Gercek zamanli ASL alfabesi cevirmeni.

Calistirma:
    .venv\\Scripts\\python.exe signLanguageTranslator.py

Klavye:
    q      cikis
    c      metni temizle
    space  bosluk ekle (son kelimeyi duzeltir)
    b      son harfi sil (backspace)
    s      metni output/ altina .txt olarak kaydet
    d      teshis: en yuksek 3 aday harfi ve guvenlerini goster
    a      kelime duzeltmesini ac/kapat
    r      sabit kare <-> serbest takip (varsayilan: sabit kare)
    +/-    sabit kare modunda kare boyutu

Tasarim notu (olcek uyusmazligi):
Egitim goruntulerinde el kadraji ~%70 dolduruyordu; webcam'de ~%10 kalir ve
model bu olcegi hic gormedigi icin bulamaz. Cozum tam kareyi modele vermek
DEGIL, her zaman elin buyuk gorundugu bir kare bolgeyi kirpip vermek.
Kirpilan bolge moda gore degisir:

    SABIT KARE : kadrajin ortasindaki sabit kare
    TAKIP      : son bilinen el kutusunun 1.7 kati; el kayipsa izgara
                 taramasi (21 pencere, tek toplu predict) konumu bulur

Varsayilan SABIT KARE modudur: tespit alani kadrajin ortasiyla sinirlidir, arka
plandaki yuz veya mobilya modele hic ulasmaz. 'r' serbest takibi acar - elini
istedigin yerde tutabilirsin, ama arka plan da modele girer.

Takipte kilit iki esikle korunur: kilitlenmek icin SEARCH_CONF (0.60), kilidi
surdurmek icin TRACK_KEEP_CONF (0.45). Ikincisi olmadan yanlis bir nesneye
kilitlenildiginde hic birakilmiyordu.
"""

import time
from collections import Counter, deque
from pathlib import Path

import cv2
from ultralytics import YOLO

from autocorrect import Autocorrect

# ---------------------------------------------------------------- ayarlar
PROJECT_ROOT = Path(__file__).resolve().parent
RUNS_DIR = PROJECT_ROOT / "runs"
OUTPUT_DIR = PROJECT_ROOT / "output"

CAM_INDEX = 0
CAM_WIDTH, CAM_HEIGHT = 1280, 720

CONF_THRESHOLD = 0.70    # harfin yazilmasi icin gereken guven
SEARCH_CONF = 0.60       # izgara taramasinin kilitlenmesi icin gereken guven.
                         # Dusuk tutunca (0.30) yatak, yuz gibi arka plan
                         # nesnelerine kilitleniyordu.
TRACK_KEEP_CONF = 0.45   # kilidi SURDURMEK icin gereken guven. Bunun altina
                         # dusen kareler "kayip" sayilir - aksi halde
                         # DEBUG_CONF neredeyse her zaman bir kutu dondurdugu
                         # icin yanlis bir nesneye kilitlenince hic birakilmaz.
DEBUG_CONF = 0.10        # 'd' ekraninda rakip harfleri gorebilmek icin

WINDOW_FRAMES = 6        # ~0.2 sn @30fps: karar penceresinin uzunlugu
VOTE_RATIO = 0.8         # pencerede bu oranda ayni harf gorulurse yaz (6'da 5).
                         # "ust uste N kare ayni" kurali tek bir kare kaymasinda
                         # sayaci sifirlar; oylama bir kare kaybini affediyor.
COOLDOWN_FRAMES = 4      # yazdiktan sonra sessizlik; elini indirirken 2. kez tetiklemesin

TRACK_MARGIN = 1.70      # kilitliyken islenen bolge = son kutunun bu kati.
                         # 1.7'de el kirpimin ~%59'unu doldurur; egitimdeki ~%70'e
                         # yakin oldugu icin tek gecis yetiyor.
LOST_PATIENCE = 6        # bu kadar kare bulunamazsa izgara taramasina don
SCAN_WINDOW_RATIO = 0.55 # izgara penceresi = kisa kenarin bu orani
SCAN_STRIDE_RATIO = 0.5  # pencereler bu oranda ust uste biner
SCAN_IMGSZ = 320         # tarama sadece "el nerede" sorusu - yari cozunurluk yeter

FIXED_ROI_RATIO = 0.55   # 'r' ile acilan sabit kare modunun boyutu
MAX_VISIBLE_CHARS = 34   # altyazi seridine sigan harf sayisi

BAR_HEIGHT = 90
FONT = cv2.FONT_HERSHEY_SIMPLEX

GREEN = (0, 220, 0)
WHITE = (255, 255, 255)
GREY = (130, 130, 130)
BLACK = (0, 0, 0)
AMBER = (0, 190, 255)
CYAN = (220, 190, 0)


def find_best_weights() -> Path:
    """En son egitilen kosunun best.pt'sini bulur."""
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
    # CAP_DSHOW: Windows'ta varsayilan MSMF backend'i acilista ~5 sn bekletir.
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit(f"[ERROR] could not open camera {CAM_INDEX}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    return cap


def square_region(box, w, h, margin):
    """Kutunun etrafinda, kadraja sigdirilmis kare bolge."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = int(min(max(x2 - x1, y2 - y1) * margin, min(w, h)))
    sx1 = int(min(max(cx - side / 2, 0), w - side))
    sy1 = int(min(max(cy - side / 2, 0), h - side))
    return sx1, sy1, sx1 + side, sy1 + side


def scan_regions(w, h):
    """El kaybedildiginde taranan ust uste binen kare pencereler."""
    side = int(min(w, h) * SCAN_WINDOW_RATIO)
    stride = max(int(side * SCAN_STRIDE_RATIO), 1)
    xs = sorted({*range(0, max(w - side, 0) + 1, stride), max(w - side, 0)})
    ys = sorted({*range(0, max(h - side, 0) + 1, stride), max(h - side, 0)})
    for y in ys:
        for x in xs:
            yield x, y, x + side, y + side


def scan_for_hand(model, frame, w, h):
    """
    El kaybedildiginde tum izgarayi TEK predict cagrisinda tarar.
    21 pencereyi tek tek gondermek ~150 ms suruyordu; toplu gondermek
    GPU'yu doldurdugu icin bunu bir kac milisaniyeye indiriyor.
    Sinifi umursamiyoruz, sadece en yuksek guvenli kutunun yerini.
    """
    regions = list(scan_regions(w, h))
    crops = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in regions]
    results = model.predict(crops, conf=SEARCH_CONF, imgsz=SCAN_IMGSZ,
                            device=0, verbose=False)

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
    Bolgeyi kirpip modeli kosar. Adaylari guvene gore sirali dondurur;
    kutular tam kare koordinatlarina geri haritalanir.
    NMS sinif bazli oldugu icin ayni el uzerinde A ve T ayri kutular olarak
    birlikte cikabiliyor - 'd' ekrani bu listeden besleniyor.
    """
    x1, y1, x2, y2 = region
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    boxes = model.predict(crop, conf=conf, imgsz=640,
                          device=0, verbose=False)[0].boxes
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
    """Kose parantezleri - tam kutudan daha az goruntu kapatir."""
    x1, y1, x2, y2 = region
    arm = int((x2 - x1) * 0.18)
    for cx, cy, dx, dy in (
        (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)
    ):
        cv2.line(frame, (cx, cy), (cx + dx * arm, cy), color, 3)
        cv2.line(frame, (cx, cy), (cx, cy + dy * arm), color, 3)


def draw_progress(frame, region, ratio):
    """Oylama ilerlemesi: kullanici harfin ne zaman yazilacagini gorsun."""
    x1, _, x2, y2 = region
    width = x2 - x1
    top = y2 + 14
    cv2.rectangle(frame, (x1, top), (x2, top + 8), (60, 60, 60), cv2.FILLED)
    filled = int(width * min(ratio, 1.0))
    if filled > 0:
        cv2.rectangle(frame, (x1, top), (x1 + filled, top + 8), AMBER, cv2.FILLED)


def draw_subtitle_bar(frame, sentence, note, h, w):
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
    if note:
        cv2.putText(frame, note, (18, top + 24), FONT, 0.6, CYAN, 1, cv2.LINE_AA)


def main():
    weights = find_best_weights()
    print(f"[MODEL] {weights}")
    model = YOLO(str(weights))

    speller = Autocorrect()
    print(f"[DICT] {len(speller)} words")

    cap = open_camera()
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    active_h = h - BAR_HEIGHT          # altyazi seridi tespit alanina dahil degil
    print(f"[CAMERA] {w}x{h}")

    needed_votes = max(2, round(WINDOW_FRAMES * VOTE_RATIO))
    print(f"[DEBOUNCE] {needed_votes} of last {WINDOW_FRAMES} frames "
          f"(~{WINDOW_FRAMES / 30:.2f} s)")
    print("[MODE] fixed box - press 'r' for free tracking")
    print("[KEYS] q=quit  c=clear  space=space  b=backspace  s=save "
          " d=debug  a=autocorrect  r=tracking/fixed  +/-=box size")

    sentence = ""
    history = deque(maxlen=WINDOW_FRAMES)   # son N karenin tahminleri
    cooldown = 0            # yazdiktan sonraki sessizlik sayaci
    flash = 0               # yeni harf eklendiginde kisa gorsel geri bildirim
    debug = False
    autocorrect_on = True
    auto_mode = False       # False: sabit kare (varsayilan), True: serbest takip.
                            # Sabit kare varsayilan cunku tespit alanini kadrajin
                            # ortasiyla sinirlar; arka plandaki yuz/mobilya
                            # modele hic ulasmaz. Takip daha rahat ama daha riskli.
    note, note_ttl = "", 0  # duzeltme bildirimi

    tracked = None          # elin bilinen son kutusu (tam kare koordinatlari)
    lost = 0
    fixed_size = int(min(active_h, w) * FIXED_ROI_RATIO)

    fps_window = deque(maxlen=30)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] frame read failed, exiting.")
            break
        t0 = time.perf_counter()

        frame = cv2.flip(frame, 1)   # ayna gorunumu: el hareketi sezgisel olsun

        # --- eli bul, ayni gecişte siniflandir ---------------------------
        # Kilitliyken tracked kutusunun 1.7 kati zaten yeterince sikı bir
        # kirpim; ayri bir arama gecisine gerek yok. Kayipken izgara taramasi
        # sadece konumu bulur, siniflandirma bir sonraki karede yapilir.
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

        # --- oylama penceresi -------------------------------------------
        history.append(detected)
        counts = Counter(x for x in history if x is not None)
        winner, votes = counts.most_common(1)[0] if counts else (None, 0)

        if cooldown > 0:
            cooldown -= 1
        elif winner is not None and votes >= needed_votes:
            sentence += winner
            history.clear()          # ayni harf hemen tekrar yazilmasin
            cooldown = COOLDOWN_FRAMES
            flash = 8

        # --- arayuz -----------------------------------------------------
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

        # --- klavye -----------------------------------------------------
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            sentence, note, note_ttl = "", "", 0
        elif key == ord(" "):
            # Bosluk = kelime sinirini isaretler; duzeltme burada uygulanir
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
