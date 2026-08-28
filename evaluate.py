"""
Egitim sonrasi durustluk kontrolu.

val split'i early stopping icin kullandik, yani best.pt o sete gore secildi.
Bu yuzden val skoru artik tarafsiz degil. test split'ine hic dokunulmadi;
gercek genelleme yetenegi orada gorunur.

Calistirma:
    .venv\\Scripts\\python.exe evaluate.py
"""

from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_YAML = PROJECT_ROOT / "data" / "data.yaml"
RUNS_DIR = PROJECT_ROOT / "runs"

# Bu harfler tek karede cozulemez (hareketli isaretler) - raporda ayri tutuyoruz.
MOTION_LETTERS = {"J", "Z"}


def find_best_weights() -> Path:
    """En son egitilen kosunun best.pt'sini bulur."""
    candidates = sorted(
        RUNS_DIR.glob("*/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise SystemExit(
            f"[HATA] {RUNS_DIR} altinda best.pt yok. Once train.py calistir."
        )
    return candidates[0]


def per_class_map50(metrics) -> dict:
    """Ultralytics surumleri arasinda alan adlari degisiyor; ikisini de dene."""
    names = metrics.names
    box = metrics.box
    out = {}
    try:
        for i, cls_idx in enumerate(box.ap_class_index):
            out[names[int(cls_idx)]] = float(box.ap50[i])
    except (AttributeError, IndexError):
        for cls_idx, value in enumerate(box.maps):
            out[names[cls_idx]] = float(value)
    return out


def run(model: YOLO, split: str):
    print(f"\n{'=' * 60}\n{split.upper()} SPLIT\n{'=' * 60}")
    metrics = model.val(
        data=str(DATA_YAML),
        split=split,
        device=0,
        plots=True,
        verbose=False,
    )
    print(f"  mAP50    : {metrics.box.map50:.4f}")
    print(f"  mAP50-95 : {metrics.box.map:.4f}")
    print(f"  precision: {metrics.box.mp:.4f}")
    print(f"  recall   : {metrics.box.mr:.4f}")
    return metrics


def main() -> None:
    weights = find_best_weights()
    print(f"[MODEL] {weights}")

    model = YOLO(str(weights))

    val_metrics = run(model, "val")
    test_metrics = run(model, "test")

    # --- overfit sinyali -------------------------------------------------
    gap = val_metrics.box.map50 - test_metrics.box.map50
    print(f"\n{'=' * 60}\nOVERFIT KONTROLU\n{'=' * 60}")
    print(f"  val mAP50 - test mAP50 = {gap:+.4f}")
    if gap > 0.10:
        print("  -> Fark buyuk. Model val setine uyum saglamis olabilir.")
    elif gap < -0.10:
        print("  -> Test val'den belirgin iyi. test seti kucuk (72 goruntu), gurultu olabilir.")
    else:
        print("  -> Fark makul. Model genelliyor.")

    # --- en zayif harfler ------------------------------------------------
    scores = per_class_map50(test_metrics)
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    print(f"\n{'=' * 60}\nEN ZAYIF 8 HARF (test mAP50)\n{'=' * 60}")
    for letter, score in ranked[:8]:
        tag = "  <- hareketli harf, beklenen" if letter in MOTION_LETTERS else ""
        print(f"  {letter}: {score:.3f}{tag}")

    plots_dir = weights.parent.parent
    print(f"\n{'=' * 60}")
    print("Goz atilacak grafikler:")
    print(f"  {plots_dir / 'results.png'}                    <- loss egrileri")
    print(f"  {plots_dir / 'confusion_matrix_normalized.png'} <- hangi harf hangisiyle karisiyor")
    print("=" * 60)


if __name__ == "__main__":
    main()
