"""
Post-training honesty check.

The val split was used for early stopping, i.e. best.pt was selected against it,
so the val score is no longer unbiased. The test split was never touched; true
generalisation shows up there.

Run:
    .venv\\Scripts\\python.exe evaluate.py
"""

from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_YAML = PROJECT_ROOT / "data" / "data.yaml"
RUNS_DIR = PROJECT_ROOT / "runs"
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# These letters cannot be resolved from a single frame (motion signs) - reported separately.
MOTION_LETTERS = {"J", "Z"}


def find_best_weights() -> Path:
    """Returns the best.pt of the most recently trained run."""
    candidates = sorted(
        RUNS_DIR.glob("*/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise SystemExit(
            f"[ERROR] no best.pt under {RUNS_DIR}. Run train.py first."
        )
    return candidates[0]


def per_class_map50(metrics) -> dict:
    """Field names change between Ultralytics versions; try both."""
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
        device=DEVICE,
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
    print(f"[DEVICE] {DEVICE}")

    model = YOLO(str(weights))

    val_metrics = run(model, "val")
    test_metrics = run(model, "test")

    # --- overfitting signal ---------------------------------------------
    gap = val_metrics.box.map50 - test_metrics.box.map50
    print(f"\n{'=' * 60}\nOVERFITTING CHECK\n{'=' * 60}")
    print(f"  val mAP50 - test mAP50 = {gap:+.4f}")
    if gap > 0.10:
        print("  -> Large gap. The model may have fitted the val set.")
    elif gap < -0.10:
        print("  -> Test clearly above val. The test set is small (72 images); may be noise.")
    else:
        print("  -> Reasonable gap. The model generalises.")

    # --- weakest letters ------------------------------------------------
    scores = per_class_map50(test_metrics)
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    print(f"\n{'=' * 60}\nWEAKEST 8 LETTERS (test mAP50)\n{'=' * 60}")
    for letter, score in ranked[:8]:
        tag = "  <- motion letter, expected" if letter in MOTION_LETTERS else ""
        print(f"  {letter}: {score:.3f}{tag}")

    plots_dir = weights.parent.parent
    print(f"\n{'=' * 60}")
    print("Plots worth a look:")
    print(f"  {plots_dir / 'results.png'}                    <- loss curves")
    print(f"  {plots_dir / 'confusion_matrix_normalized.png'} <- which letter is confused with which")
    print("=" * 60)


if __name__ == "__main__":
    main()
