"""
ASL alphabet - YOLOv8 training script.

Run (from the project root):
    .venv\\Scripts\\python.exe train.py

Output: runs/asl_v1/weights/best.pt  (weights with the best validation score)
        runs/asl_v1/weights/last.pt  (final epoch)
        runs/asl_v1/results.png      (loss curves - overfitting is read from here)
        runs/asl_v1/confusion_matrix_normalized.png
"""

from pathlib import Path

import torch
from ultralytics import YOLO

# ---------------------------------------------------------------- settings
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_YAML = PROJECT_ROOT / "data" / "data.yaml"

MODEL = "yolov8n.pt"   # 3.2M parameters. 's' overfits 504 unique images too easily.
EPOCHS = 100           # ~10 s/epoch on a 5070 Ti -> ~15 min total
IMGSZ = 640
BATCH = 16
PATIENCE = 20          # stop on its own if val does not improve for 20 epochs
SEED = 42
RUN_NAME = "asl_v1"


def check_gpu() -> None:
    """Passing 'device=0' to a CPU build produces confusing errors; catch it up front."""
    if not torch.cuda.is_available():
        raise SystemExit(
            "\n[ERROR] torch cannot see a GPU.\n"
            f"        Installed version: {torch.__version__}\n"
            "        Training on CPU is impractical (hours instead of minutes).\n"
            "        Blackwell (RTX 50xx) needs the cu128 build:\n"
            "        .venv\\Scripts\\python.exe -m pip install --force-reinstall "
            "torch torchvision --index-url https://download.pytorch.org/whl/cu128\n"
        )
    name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"[GPU] {name} | {vram:.1f} GB | torch {torch.__version__}")


def main() -> None:
    check_gpu()

    if not DATA_YAML.exists():
        raise SystemExit(f"[ERROR] data.yaml not found: {DATA_YAML}")

    model = YOLO(MODEL)

    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=0,
        workers=4,             # 8 workers occasionally deadlock on Windows
        cache=False,           # 'ram' is copied per worker on Windows -> bad allocation
        amp=True,              # mixed precision: ~2x faster, fine on Blackwell
        seed=SEED,             # reproducibility
        patience=PATIENCE,     # early stopping
        plots=True,            # loss curves + confusion matrix + PR curve
        val=True,
        fliplr=0.5,            # horizontal flip: makes it work with the left hand too
        project=str(PROJECT_ROOT / "runs"),  # same place regardless of the working directory
        name=RUN_NAME,
        exist_ok=False,        # if the name exists, increments to asl_v12, asl_v13...
        verbose=True,
    )

    best = Path(model.trainer.best)
    print("\n" + "=" * 60)
    print("TRAINING FINISHED")
    print(f"  best.pt : {best}")
    print(f"  last.pt : {best.with_name('last.pt')}")
    print(f"  plots   : {best.parent.parent / 'results.png'}")
    print("\nNext step:  .venv\\Scripts\\python.exe evaluate.py")
    print("=" * 60)


if __name__ == "__main__":
    # Windows starts new processes with 'spawn'; without this guard the dataloader
    # workers re-run the script from the top and loop forever.
    main()
