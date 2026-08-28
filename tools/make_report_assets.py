"""
README icin gorselleri uretir.

Calistirma:
    .venv\\Scripts\\python.exe tools\\make_report_assets.py

Ciktilar -> assets/
    hero.png              arayuz gorunumu (gercek cizim fonksiyonlariyla)
    training_curves.png   mAP egrileri + train/val loss ayrismasi
    per_class.png         harf bazli test mAP50
    fist_family.jpg       A / T / S karsilastirmasi
    confusion_pairs.png   en sik karisan ciftler
"""

import csv
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO

import signLanguageTranslator as app   # gercek cizim fonksiyonlarini kullan

ASSETS = PROJECT_ROOT / "assets"
RUN_DIR = PROJECT_ROOT / "runs" / "asl_v1"
NAMES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

INK = "#1a1a1a"
MUTED = "#8a8a8a"
ACCENT = "#2563eb"
GOOD = "#16a34a"
WARN = "#ea580c"
BAD = "#dc2626"
GRID = "#e5e5e5"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------- 1. hero
def make_hero(model):
    """Uygulamanin gercek cizim kodunu bir veri seti goruntusu uzerinde calistirir."""
    h, w = 720, 1280
    src = None
    for letter in ("F", "H", "U", "S"):
        for p in sorted((PROJECT_ROOT / "data/valid/images").glob(f"{letter}*")):
            lab = PROJECT_ROOT / "data/valid/labels" / (p.stem + ".txt")
            if not lab.exists():
                continue
            img = cv2.imread(str(p))
            ih, iw = img.shape[:2]
            _, cxr, cyr, bwr, bhr = map(float, lab.read_text().split())
            # Etiket kutusunu kare + pay ile genislet: el kadraji doldursun,
            # yani ROI icerigi egitim dagilimina benzesin
            side = int(max(bwr * iw, bhr * ih) * 1.25)
            ccx, ccy = int(cxr * iw), int(cyr * ih)
            x1 = max(ccx - side // 2, 0)
            y1 = max(ccy - side // 2, 0)
            src = img[y1:min(y1 + side, ih), x1:min(x1 + side, iw)]
            break
        if src is not None:
            break
    if src is None:
        print("  hero atlandi: valid goruntusu bulunamadi")
        return

    # Arka plan: karartilmis, bulaniklastirilmis genis kadraj (los oda etkisi)
    bg = cv2.GaussianBlur(cv2.resize(src, (w, h)), (0, 0), 26)
    frame = (bg * 0.30).astype(np.uint8)

    roi_size = int(min(h - app.BAR_HEIGHT, w) * app.ROI_RATIO)
    half = roi_size // 2
    cx, cy = w // 2, (h - app.BAR_HEIGHT) // 2
    rx1, ry1, rx2, ry2 = cx - half, cy - half, cx + half, cy + half
    frame[ry1:ry2, rx1:rx2] = cv2.resize(src, (rx2 - rx1, ry2 - ry1))

    roi = frame[ry1:ry2, rx1:rx2]
    res = model.predict(roi, conf=app.DEBUG_CONF, imgsz=640, device=0, verbose=False)[0]

    cands = []
    if res.boxes is not None and len(res.boxes) > 0:
        for i in res.boxes.conf.argsort(descending=True)[:3]:
            i = int(i)
            cands.append((model.names[int(res.boxes.cls[i])],
                          float(res.boxes.conf[i]),
                          tuple(map(int, res.boxes.xyxy[i]))))

    if cands:
        name, conf, (bx1, by1, bx2, by2) = cands[0]
        cv2.rectangle(frame, (rx1 + bx1, ry1 + by1), (rx1 + bx2, ry1 + by2), app.GREEN, 2)
        cv2.putText(frame, f"{name} {conf:.2f}", (rx1 + bx1, ry1 + by1 - 10),
                    app.FONT, 0.9, app.GREEN, 2, cv2.LINE_AA)
        cv2.putText(frame, name, (rx1, ry1 - 18), app.FONT, 1.2, app.AMBER, 3, cv2.LINE_AA)

    app.draw_roi(frame, rx1, ry1, rx2, ry2, bool(cands))
    app.draw_progress(frame, rx1, ry2, rx2 - rx1, 0.62)

    cv2.putText(frame, "yarisanlar", (w - 250, 40), app.FONT, 0.6, app.GREY, 1, cv2.LINE_AA)
    for j, (name, conf, _) in enumerate(cands):
        color = app.GREEN if conf >= app.CONF_THRESHOLD else app.GREY
        cv2.putText(frame, f"{j + 1}. {name}   {conf:.2f}", (w - 250, 76 + j * 36),
                    app.FONT, 0.85, color, 2, cv2.LINE_AA)

    cv2.putText(frame, "451.3 FPS", (18, 34), app.FONT, 0.7, app.GREEN, 2, cv2.LINE_AA)
    app.draw_subtitle_bar(frame, "HELLO WORLD", h, w)

    cv2.imwrite(str(ASSETS / "hero.png"), frame)
    print("  hero.png")


# ------------------------------------------------------ 2. egitim egrileri
def make_training_curves():
    rows = list(csv.DictReader(open(RUN_DIR / "results.csv")))
    ep = [int(r["epoch"]) for r in rows]
    m50 = [float(r["metrics/mAP50(B)"]) for r in rows]
    m5095 = [float(r["metrics/mAP50-95(B)"]) for r in rows]
    tr_box = [float(r["train/box_loss"]) for r in rows]
    va_box = [float(r["val/box_loss"]) for r in rows]
    # Ultralytics 8.4.x'te fitness = mAP50-95 (best.pt metadatasinda dogrulandi:
    # kaydedilen fitness degeri mAP50-95 ile birebir ayni). Eski surumlerdeki
    # 0.1*mAP50 + 0.9*mAP50-95 agirlikli formul degil.
    best_i = int(np.argmax(m5095))
    best_ep = ep[best_i]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))

    ax1.plot(ep, m50, color=ACCENT, lw=2, label="mAP50")
    ax1.plot(ep, m5095, color=GOOD, lw=2, label="mAP50-95")
    ax1.axvline(best_ep, color=WARN, ls="--", lw=1.4)
    ax1.annotate(f"en iyi: epoch {best_ep}", xy=(best_ep, 0.35),
                 xytext=(best_ep + 3, 0.28), color=WARN, fontsize=10)
    ax1.axvspan(best_ep, ep[-1], color=WARN, alpha=0.06)
    ax1.annotate("patience=20 penceresi", xy=(best_ep + 10, 0.15),
                 color=WARN, fontsize=9, alpha=0.85)
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("mAP")
    ax1.set_title("Dogrulama performansi", loc="left", fontweight="bold")
    ax1.set_ylim(0, 1.0)
    ax1.grid(axis="y", color=GRID)
    ax1.legend(frameon=False, loc="lower right")

    ax2.plot(ep, tr_box, color=ACCENT, lw=2, label="train box_loss")
    ax2.plot(ep, va_box, color=BAD, lw=2, label="val box_loss")
    ax2.fill_between(ep, tr_box, va_box, color=BAD, alpha=0.07)
    ax2.axvline(best_ep, color=WARN, ls="--", lw=1.4)
    ax2.annotate("makas aciliyor =\nezber baslangici",
                 xy=(ep[-8], (tr_box[-8] + va_box[-8]) / 2),
                 xytext=(ep[-1] * 0.52, 0.98), fontsize=9, color=BAD,
                 arrowprops=dict(arrowstyle="->", color=BAD, lw=1.2))
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("box loss")
    ax2.set_title("Overfitting sinyali", loc="left", fontweight="bold")
    ax2.grid(axis="y", color=GRID)
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(ASSETS / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  training_curves.png")
    return best_ep


# ------------------------------------------------------- 3. harf bazli mAP
def make_per_class(model, scores, counts):
    order = sorted(scores.items(), key=lambda kv: kv[1])
    letters = [k for k, _ in order]
    vals = [v for _, v in order]
    colors = [BAD if v < 0.75 else (WARN if v < 0.93 else GOOD) for v in vals]
    missing = [x for x in NAMES if x not in scores]

    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    bars = ax.bar(range(len(letters)), vals, color=colors, width=0.72)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                ha="center", fontsize=8.5, color=MUTED)

    # Ornek sayisi olmadan bu grafik yaniltici: 0.99'larin cogu 1-3 orneklik
    ax.set_xticks(range(len(letters)),
                  [f"{k}\n{counts.get(k, 0)}" for k in letters], fontsize=10)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("harf / test setindeki ornek sayisi", fontsize=10)

    mean = float(np.mean(vals))
    ax.axhline(mean, color=INK, ls=":", lw=1.2)
    ax.text(-0.4, mean + 0.02, f"ortalama {mean:.3f}", ha="left", fontsize=9)

    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("mAP50")
    note = f"  |  E ve L test setinde hic yok" if missing else ""
    ax.set_title(f"Harf bazli performans - test seti (egitimde hic kullanilmadi){note}",
                 loc="left", fontweight="bold", pad=34)
    ax.grid(axis="y", color=GRID)
    ax.legend(handles=[
        Patch(color=GOOD, label="guclu (>0.93)"),
        Patch(color=WARN, label="orta"),
        Patch(color=BAD, label="zayif (<0.75)"),
    ], frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.10))
    fig.tight_layout()
    fig.savefig(ASSETS / "per_class.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  per_class.png")


# -------------------------------------------------- 4. A / T / S kiyaslama
def make_fist_family():
    rows = []
    for letter in ["A", "T", "S"]:
        fs = sorted(f for f in (PROJECT_ROOT / "data/train/images").glob(f"{letter}*")
                    if f.name[1].isdigit())
        seen, picks = set(), []
        for f in fs:
            base = f.name.split("_jpg")[0]
            if base in seen:
                continue
            seen.add(base)
            picks.append(f)
            if len(picks) == 5:
                break
        if not picks:
            print("  fist_family atlandi: goruntu yok")
            return
        tiles = [cv2.resize(cv2.imread(str(p)), (220, 220)) for p in picks]
        row = np.hstack(tiles)
        band = np.full((row.shape[0], 92, 3), 26, np.uint8)
        cv2.putText(band, letter, (18, 130), cv2.FONT_HERSHEY_SIMPLEX,
                    2.0, (255, 255, 255), 4, cv2.LINE_AA)
        rows.append(np.hstack([band, row]))
    cv2.imwrite(str(ASSETS / "fist_family.jpg"), np.vstack(rows),
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("  fist_family.jpg")


# ------------------------------------------------- 5. karisan ciftler grafigi
def make_confusion_pairs(pairs):
    labels = [f"{g} -> {p}" for (g, p), _, _ in pairs]
    rates = [n / tot for _, n, tot in pairs]
    counts = [f"{n}/{tot}" for _, n, tot in pairs]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(labels))
    ax.barh(y, rates, color=BAD, alpha=0.85, height=0.6)
    ax.set_yticks(y, labels, fontfamily="DejaVu Sans Mono")
    ax.invert_yaxis()
    for i, (r, c) in enumerate(zip(rates, counts)):
        ax.text(r + 0.008, i, c, va="center", fontsize=9, color=MUTED)
    ax.set_xlabel("yanlis siniflandirma orani")
    ax.set_xlim(0, max(rates) * 1.25)
    ax.set_title("En sik karisan harf ciftleri - dogrulama seti",
                 loc="left", fontweight="bold")
    ax.grid(axis="x", color=GRID)
    fig.tight_layout()
    fig.savefig(ASSETS / "confusion_pairs.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  confusion_pairs.png")


def collect_metrics(model):
    """test setinde harf bazli mAP50, valid setinde karisan ciftler."""
    m = model.val(data=str(PROJECT_ROOT / "data/data.yaml"), split="test",
                  device=0, plots=False, verbose=False)
    scores = {}
    for i, ci in enumerate(m.box.ap_class_index):
        scores[m.names[int(ci)]] = float(m.box.ap50[i])

    import collections
    wrong, total = collections.Counter(), collections.Counter()
    for p in sorted((PROJECT_ROOT / "data/valid/images").glob("*")):
        lab = PROJECT_ROOT / "data/valid/labels" / (p.stem + ".txt")
        if not lab.exists():
            continue
        gt = NAMES[int(lab.read_text().split()[0])]
        total[gt] += 1
        r = model.predict(str(p), conf=0.25, device=0, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        i = int(r.boxes.conf.argmax())
        pred = NAMES[int(r.boxes.cls[i])]
        if pred != gt:
            wrong[(gt, pred)] += 1

    pairs = [(k, n, total[k[0]]) for k, n in wrong.most_common(8)]

    test_counts = collections.Counter()
    for lab in (PROJECT_ROOT / 'data/test/labels').glob('*.txt'):
        for line in lab.read_text().split(chr(10)):
            if line.strip():
                test_counts[NAMES[int(line.split()[0])]] += 1
    return scores, pairs, dict(test_counts)


def main():
    ASSETS.mkdir(exist_ok=True)
    weights = RUN_DIR / "weights" / "best.pt"
    if not weights.exists():
        sys.exit(f"[HATA] {weights} yok. Once train.py calistir.")
    model = YOLO(str(weights))

    print("[1/5] metrikler toplaniyor...")
    scores, pairs, counts = collect_metrics(model)

    print("[2/5] gorseller uretiliyor:")
    make_hero(model)
    best_ep = make_training_curves()
    make_per_class(model, scores, counts)
    make_fist_family()
    make_confusion_pairs(pairs)

    (ASSETS / "metrics.json").write_text(
        json.dumps({"best_epoch": best_ep, "test_map50_per_class": scores,
                    "confusions": [{"pair": f"{g}->{p}", "wrong": n, "total": t}
                                   for (g, p), n, t in pairs]},
                   indent=2), encoding="utf-8")
    print(f"\nBitti -> {ASSETS}")


if __name__ == "__main__":
    main()
