# SignLanguageTranslator

Real-time American Sign Language (ASL) fingerspelling recognition with YOLOv8 and OpenCV.
Detected letters are debounced and streamed into a live subtitle strip at the bottom of the
webcam window.

```
 [ROI frame ]   ->  YOLOv8n  ->  conf >= 0.70  ->  18-frame debounce  ->  subtitle
```

---

## Results

Trained on an RTX 5070 Ti (Blackwell, CUDA 12.8). 65 epochs in **7.4 minutes**.

| Split | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| val (144 img) | 0.949 | 0.796 | 0.887 | 0.870 |
| **test (72 img)** | **0.953** | **0.802** | **0.913** | **0.854** |

The held-out test split scores *slightly higher* than validation (gap `-0.004`). Since `best.pt`
was selected on validation, a near-zero gap is the cleanest available evidence that the model
generalised rather than memorised the 504 unique training images.

Top-1 letter accuracy on validation: **88.2%** (127/144).

### Inference speed

```
preprocess 0.1 ms   inference 1.0 ms   postprocess 1.1 ms   =  2.2 ms/frame  (~450 FPS)
```

The webcam (30 FPS) is the bottleneck, not the model.

---

## Dataset

[ASL Alphabet](https://universe.roboflow.com/burak-yildirim/american-sign-language-alphabet-miocm-338or/dataset/1)
(Roboflow, CC BY 4.0) — 26 classes, one bounding box per image.

| | files | unique source images |
|---|---|---|
| train | 1512 | 504 (3x Roboflow augmentation) |
| valid | 144 | 144 |
| test | 72 | 72 |

Images are **not** committed. `data/data.yaml` carries the Roboflow URL; re-download and drop
`train/`, `valid/`, `test/` into `data/`.

Train/valid/test were checked for leakage by source filename before training — the intersection
is empty, so augmented copies of the same photo never straddle a split.

---

## Setup

PyTorch must be installed **first and separately**. The default PyPI wheel is CPU-only on
Windows, and on Blackwell cards (`sm_120`) that means `torch.cuda.is_available()` returns
`False` with no obvious explanation.

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify before training:

```bash
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Expected: `2.11.0+cu128 True`

---

## Usage

```bash
.venv\Scripts\python.exe train.py                 # train (100 epochs, early stopping)
.venv\Scripts\python.exe evaluate.py              # val + test metrics, overfit check
.venv\Scripts\python.exe signLanguageTranslator.py  # live webcam translator
.venv\Scripts\python.exe capture_data.py A T S    # add your own training samples
```

### Translator keys

| key | action |
|---|---|
| `q` | quit |
| `c` | clear text |
| `space` | insert space |
| `b` | backspace |
| `s` | save text to `output/` |
| `d` | diagnostics — top 3 candidate letters and confidences |
| `+` / `-` | resize the ROI frame |

---

## Design notes

**ROI cropping.** In the training images the hand fills roughly 70% of the frame. On a 1280x720
webcam it occupies closer to 10% — a scale the model has never seen. Instead of feeding the full
frame, a fixed square at the centre of the view is cropped and passed to the model alone, which
puts the input back into the training distribution. Detected boxes are mapped back to full-frame
coordinates for display.

**Debounce.** A letter is committed only after 18 consecutive frames (~0.6 s) of the same
prediction above the confidence threshold, followed by a 12-frame cooldown so that lowering the
hand cannot retrigger the same letter. A progress bar under the ROI shows how far along the hold
is.

**Confidence threshold 0.70.** Most misclassifications arrive with low confidence, so a high
threshold converts "wrong letter" into "no letter" — the cheaper failure for the user.

**Early stopping.** `patience=20`. Training was requested for 100 epochs, stopped at 65, and the
best weights come from epoch 45. Note this tracks validation fitness (`0.1*mAP50 + 0.9*mAP50-95`)
rather than the train/val loss gap — what actually protects against overfitting is that `best.pt`
is only overwritten when fitness improves.

**Self-labelling capture.** `capture_data.py` uses the current model to locate the hand and
overrides the predicted class with the letter you specify. Localisation is already strong
(mAP50 0.95); only fine-grained classification needs more data. It also clears
`labels.cache` — without that, newly captured images are silently ignored on the next run.

---

## Known limitations

**J and Z are motion letters.** In ASL they are traced through the air. A single-frame detector
cannot represent them; the model learns the static end pose from this dataset, which scores well
on the dataset and does not correspond to the real sign. Fixing this needs a temporal model.

**The closed-fist family confuses.** A, T and S differ only in thumb placement, and the thumb is
frequently occluded. Measured confusions on validation:

| true → predicted | rate |
|---|---|
| A → T | 2/5 |
| K → V | 2/6 |
| V → W | 2/5 |
| Y → I | 2/8 |
| C ↔ O | 1 each |

Every one of these is a genuinely similar hand shape, which suggests the model learned hand
geometry rather than background artefacts.

**Single signer.** The dataset is one person, one skin tone, a handful of indoor backgrounds.
Accuracy on a different hand or in different lighting will be lower. `capture_data.py` exists to
close that gap on your own setup.

**Per-class metrics are noisy.** Some letters have only 1–3 instances in the validation split
(X: 1, I: 2, C: 3, W: 3). Individual scores for those classes carry little information.

---

## License

Code: MIT. Dataset: CC BY 4.0, attributed above.
