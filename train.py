"""
ASL Alfabesi - YOLOv8 egitim betigi.

Calistirma (proje ana dizininden):
    .venv\\Scripts\\python.exe train.py

Cikti:  runs/asl_v1/weights/best.pt  (en iyi val skoruna sahip agirliklar)
        runs/asl_v1/weights/last.pt  (son epoch)
        runs/asl_v1/results.png      (loss egrileri - overfit buradan okunur)
        runs/asl_v1/confusion_matrix_normalized.png
"""

from pathlib import Path

import torch
from ultralytics import YOLO

# ---------------------------------------------------------------- ayarlar
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_YAML = PROJECT_ROOT / "data" / "data.yaml"

MODEL = "yolov8n.pt"   # 3.2M parametre. 504 essiz goruntu icin 's' fazla ezberler.
EPOCHS = 100           # 5070 Ti'de epoch ~10 sn -> toplam ~15 dk
IMGSZ = 640
BATCH = 16
PATIENCE = 20          # 20 epoch val iyilesmezse egitim kendi durur
SEED = 42
RUN_NAME = "asl_v1"


def check_gpu() -> None:
    """CPU build ile 'device=0' vermek anlasilmasi zor hatalar uretir; basta yakala."""
    if not torch.cuda.is_available():
        raise SystemExit(
            "\n[HATA] torch GPU'yu goremiyor.\n"
            f"        Kurulu surum: {torch.__version__}\n"
            "        Blackwell (RTX 50xx) icin cu128 build sart:\n"
            "        .venv\\Scripts\\python.exe -m pip install --force-reinstall "
            "torch torchvision --index-url https://download.pytorch.org/whl/cu128\n"
        )
    name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"[GPU] {name} | {vram:.1f} GB | torch {torch.__version__}")


def main() -> None:
    check_gpu()

    if not DATA_YAML.exists():
        raise SystemExit(f"[HATA] data.yaml bulunamadi: {DATA_YAML}")

    model = YOLO(MODEL)

    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=0,              # RTX 5070 Ti
        workers=4,             # Windows'ta 8 worker zaman zaman kilitleniyor
        cache=False,           # 'ram' Windows'ta her worker'a kopyalanir -> bad allocation
        amp=True,              # mixed precision: ~2x hiz, Blackwell'de sorunsuz
        seed=SEED,             # tekrarlanabilirlik
        patience=PATIENCE,     # early stopping
        plots=True,            # loss egrileri + confusion matrix + PR curve
        val=True,
        fliplr=0.5,            # ayna cevirme: sol elle de calismasini saglar
        project=str(PROJECT_ROOT / "runs"),  # nereden calistirilirsa calistirilsin ayni yer
        name=RUN_NAME,
        exist_ok=False,        # ayni isim varsa asl_v12, asl_v13... diye artirir
        verbose=True,
    )

    best = Path(model.trainer.best)
    print("\n" + "=" * 60)
    print("EGITIM BITTI")
    print(f"  best.pt : {best}")
    print(f"  last.pt : {best.with_name('last.pt')}")
    print(f"  grafik  : {best.parent.parent / 'results.png'}")
    print("\nSiradaki adim:  .venv\\Scripts\\python.exe evaluate.py")
    print("=" * 60)


if __name__ == "__main__":
    # Windows 'spawn' ile yeni surec acar; bu guard olmadan dataloader
    # worker'lari betigi bastan calistirir ve sonsuz donguye girer.
    main()
