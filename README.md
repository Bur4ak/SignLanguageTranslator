<p align="right">
  <b>English</b> &nbsp;·&nbsp; <a href="README.tr.md">Türkçe</a>
</p>

<div align="center">

# SignLanguageTranslator

**Real-time American Sign Language fingerspelling recognition**
YOLOv8 · OpenCV · CUDA 12.8

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%2B%20cu128-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.131-0B23A9)](https://ultralytics.com)
[![mAP50](https://img.shields.io/badge/test%20mAP50-0.953-16a34a)](#results)
[![Speed](https://img.shields.io/badge/end--to--end-131%20FPS-2563eb)](#inference-speed)
[![License](https://img.shields.io/badge/license-MIT-8a8a8a)](LICENSE)

<img src="assets/hero.png" width="820" alt="Translator interface">

<sub>Rendered with the application's own detection and drawing code over a validation image.
The hand is deliberately off-centre: brackets follow wherever the model finds it. Live confidence,
vote progress bar, candidate panel, and a spelling correction in the subtitle strip.</sub>

</div>

---

## Overview

A webcam window that reads ASL fingerspelling and types it into a subtitle strip. The hand is
located anywhere in frame and tracked between frames, predictions are pooled over a short sliding
window before a letter is committed, and each finished word is passed through a confusion-aware
spelling correction. The resulting text can be edited with the keyboard and saved to disk.

| | |
|---|---|
| **Task** | 26-class object detection (A–Z), one hand per frame |
| **Model** | YOLOv8n — 3.0 M parameters, 8.1 GFLOPs |
| **Training data** | 504 unique source images (1512 after 3× augmentation) |
| **Test mAP50** | **0.953** on 72 held-out images |
| **Latency** | **7.6 ms/frame** end to end (131 FPS) |
| **Training time** | 7.4 minutes, 65 epochs, RTX 5070 Ti |

---

## Pipeline

```mermaid
flowchart TB
    A["Webcam 1280×720 @ 30 FPS"] --> B{"Hand tracked?"}
    B -- no --> S["Grid scan<br/>21 windows, one batch<br/>20 ms"]
    S --> B
    B -- yes --> C["Crop 1.7× last box<br/>hand fills ~50%"]
    C --> D["YOLOv8n<br/>7.6 ms"]
    D --> E{"conf ≥ 0.70?"}
    E -- no --> F["No letter emitted"]
    E -- yes --> G["Majority vote<br/>5 of last 6 frames"]
    G --> H["Cooldown 4 frames"]
    H --> I["Append letter"]
    I --> J{"space pressed?"}
    J -- yes --> K["Confusion-aware<br/>spell correction"]
    K --> L["Subtitle strip"]
    J -- no --> L
```

Locating the hand before classifying it is the load-bearing design decision — see
[Design decisions](#design-decisions).

---

## Results

Training ran on an RTX 5070 Ti (Blackwell, `sm_120`) with `torch 2.11.0+cu128`.
100 epochs were requested; early stopping halted at epoch 65 with the best weights from
**epoch 45**.

| Split | Images | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| validation | 144 | 0.887 | 0.870 | 0.949 | 0.796 |
| **test** (held out) | 72 | **0.913** | **0.854** | **0.953** | **0.802** |

**Generalisation gap: `−0.004`.** The test split scores marginally *higher* than validation.
Since `best.pt` was selected on validation, a near-zero gap is the strongest evidence available
that the network learned hand geometry rather than memorising 504 training images.

Top-1 letter accuracy on validation: **88.2%** (127 / 144 at `conf ≥ 0.25`).

### Training curves

![Training curves](assets/training_curves.png)

The left panel shows validation mAP plateauing around epoch 20 and peaking at 45. The right
panel is the reason training was stopped: training box loss keeps falling while validation box
loss drifts upward. That widening gap is the model beginning to memorise, and everything after
epoch 45 was wasted compute.

Early stopping uses `patience=20` against Ultralytics' *fitness* metric, which in 8.4.x is
simply mAP50-95 (verified against the `fitness` field stored inside `best.pt`). Note that this
tracks *validation performance plateauing*, not the train/val loss gap directly — what actually
guards against overfitting is that `best.pt` is only overwritten when fitness improves.

### Per-class performance

![Per-class mAP50](assets/per_class.png)

Sample counts are printed under each letter deliberately. Most classes have 1–5 instances in
the test split, so an individual 0.99 carries little information; the aggregate and the clear
outliers are what matter. `I` is weak in both validation (0.53) and test (0.57) — two
independent small samples agreeing makes it a real weakness rather than noise.

### Inference speed

Ultralytics reports 1.0 ms of pure model time per image. End-to-end application timings,
measured on synthetic 1280×720 frames, include crop, preprocessing, NMS and Python overhead:

| Path | Per frame | FPS |
|---|---|---|
| Hand tracked (normal case) | 7.6 ms | **131** |
| Grid scan, hand found | 20 ms | 50 |
| Grid scan, empty frame (worst case) | 14.8 ms | 67 |

The grid scan runs only while no hand is tracked. Batching its 21 windows into a single
`predict` call rather than looping matters a great deal here — the loop took ~150 ms, which
would have made the window visibly stutter whenever the hand left frame.

Even the worst path clears the 30 FPS webcam by more than 2×, so the decision window is bounded
by human hand-holding speed rather than by compute.

---

## Error analysis

![Confusion pairs](assets/confusion_pairs.png)

Every frequent confusion is between hand shapes that genuinely resemble each other:

| Pair | Rate | Why |
|---|---|---|
| A → T | 2/5 | Both closed fists; only the thumb position differs |
| K → V | 2/6 | Index and middle finger raised in both |
| V → W | 2/5 | Two fingers vs three |
| Y → I | 2/8 | Pinky extended in both |
| C ↔ O | 1 each | Both rounded hand shapes |

That the errors are geometrically sensible — rather than arbitrary, like A → W — suggests the
network keyed on hand shape rather than on background artefacts.

The closed-fist family is the hardest case:

![A, T and S compared](assets/fist_family.jpg)

Fifteen training images, three classes, one distinguishing feature: where the thumb sits.
In **A** it rests against the side of the fist, in **T** it protrudes between index and middle
finger, in **S** it crosses in front. When the hand is rotated so the thumb is occluded, A and T
are not separable from a single frame at any resolution.

---

## Dataset

[ASL Alphabet](https://universe.roboflow.com/burak-yildirim/american-sign-language-alphabet-miocm-338or/dataset/1)
— Roboflow, CC BY 4.0. 26 classes, exactly one bounding box per image.

| Split | Files | Unique source images |
|---|---|---|
| train | 1512 | 504 (3× Roboflow augmentation) |
| valid | 144 | 144 |
| test | 72 | 72 |

**Leakage was checked before training.** Roboflow emits three augmented copies per source photo
under names like `A0_jpg.rf.<hash>.jpg`; if copies of one photo land on both sides of a split,
validation scores are inflated. Intersecting the source stems across splits returned the empty
set, so the numbers above are trustworthy.

Images are not committed to this repository. `data/data.yaml` carries the Roboflow URL —
download the YOLOv8 export and place `train/`, `valid/`, `test/` under `data/`.

---

## Setup

> [!IMPORTANT]
> Install PyTorch **first and separately**. The default PyPI wheel is CPU-only on Windows, and
> on Blackwell cards (`sm_120`, RTX 50-series) that produces `torch.cuda.is_available() == False`
> with no obvious cause. A plain `pip install torch` will also silently skip the reinstall if a
> CPU build is already present — hence `--force-reinstall`.

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify before training — the `+cu128` suffix is the part that matters:

```bash
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

```
2.11.0+cu128 True
```

> [!NOTE]
> **No NVIDIA GPU?** The translator, evaluation and capture scripts fall back to CPU
> automatically — expect tens of milliseconds per frame instead of 7.6 ms, still usable.
> Training (`train.py`) requires CUDA.
> **Linux / macOS:** use `.venv/bin/python` in place of `.venv\Scripts\python.exe` and pick the
> PyTorch wheel for your platform from [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Usage

```bash
.venv\Scripts\python.exe train.py                    # train, 100 epochs w/ early stopping
.venv\Scripts\python.exe evaluate.py                 # val + test metrics, overfit check
.venv\Scripts\python.exe signLanguageTranslator.py   # live translator
.venv\Scripts\python.exe capture_data.py A T S       # add your own training samples
.venv\Scripts\python.exe tools\make_report_assets.py # regenerate the charts in this README
```

A trained `best.pt` ships with the repository, so the translator runs without training first.
`capture_data.py` accepts `--n` (samples per letter, default 20) and `--prefix` (file name
prefix, default `webcam`) so that samples from different people stay distinguishable.

### Translator controls

| Key | Action |
|---|---|
| <kbd>q</kbd> | Quit |
| <kbd>c</kbd> | Clear text |
| <kbd>space</kbd> | Insert space |
| <kbd>b</kbd> | Backspace |
| <kbd>s</kbd> | Save text to `output/` |
| <kbd>d</kbd> | Diagnostics — top 3 candidate letters with confidences |
| <kbd>a</kbd> | Toggle spelling correction |
| <kbd>r</kbd> | Toggle tracking / fixed-box mode |
| <kbd>+</kbd> / <kbd>-</kbd> | Resize the box in fixed mode |

The app starts in **fixed-box mode**: hold your hand inside the bracketed square at the centre.
The amber bar fills as the vote accumulates; when it completes, the letter joins the subtitle
strip. Pressing space corrects the word just finished, and the substitution is shown above the
text.

<kbd>r</kbd> switches to **free tracking**, where the brackets follow the hand anywhere in frame.
That is more comfortable, but it also exposes the whole background to the model — a face or a
patterned duvet can be picked up as a letter. Fixed-box mode is the default because it makes that
impossible by construction.

---

## Design decisions

### Locate first, then classify — closing a scale domain gap

In the training images the hand fills roughly 70% of the frame. On a 1280×720 webcam at a
comfortable distance it occupies closer to 10% — a scale the network has never seen. Feeding the
full frame produces either no detections or confidences below threshold, regardless of how good
the reported mAP is.

The first version solved this with a fixed square at the centre of the view: crop it, classify
it, map the box back. That worked, but it forced the user to hold their hand inside a box, which
is the most obvious tell that a demo is fragile.

Free tracking (<kbd>r</kbd>) keeps the crop and drops the box:

- **Tracked.** The region processed is the last known hand box scaled by 1.7. The hand fills
  roughly half of it, close enough to the training distribution to detect confidently, and both
  the new location and the letter come out of the same pass — 7.6 ms.
- **Lost.** Twenty-one overlapping square windows tile the frame and go to the model as **one
  batched call**. Only the location is needed here, so it runs at `imgsz=320` and `conf=0.30`.
  Measured detection down to a 140 px hand in a 1280×720 frame.

Batching the scan is not a micro-optimisation. Looping over the 21 windows took ~150 ms per
frame, which turns into a visible stutter every time the hand leaves the frame; one batched call
is ~20 ms.

**Tracking needs two thresholds, not one.** Locking on requires `conf ≥ 0.60`; *staying* locked
requires `conf ≥ 0.45`. An earlier version only asked whether the crop returned any box at all,
and since the detection pass runs at `conf = 0.10` to populate the candidate panel, almost
anything qualifies — once the tracker latched onto a face or a piece of furniture it never let
go. The release threshold drops the lock after 6 consecutive low-confidence frames.

Because the background is exposed to the model in this mode, the fixed box remains the default
and free tracking is opt-in.

### Debounce converts frame-level noise into stable text

A letter is committed when it wins **5 of the last 6 frames** (~0.2 s), followed by a **4-frame
cooldown** so that lowering the hand cannot retrigger the same letter.

A sliding-window vote is used rather than a run of consecutive identical predictions. With a
strict run, a single dropped frame resets the counter, so shortening the window makes letters
harder to enter rather than faster — the failure is invisible to the user, who simply keeps
holding. A majority vote tolerates one bad frame in six at the same latency. A progress bar under
the ROI shows how far the vote has advanced, which removes the guesswork about when a letter will
register.

### A high confidence threshold trades misses for errors

At `conf = 0.70`, most misclassifications fall below the bar and produce *no letter* rather than
a *wrong letter*. For a text-entry interface a miss costs one repeated gesture; a wrong character
costs a backspace and breaks reading flow. Combined with debouncing, a transient K→V flicker has
to win 5 of 6 frames to reach the output.

### Spelling correction reuses the measured confusion matrix

The model's errors are not uniformly distributed: A↔T, K↔V, V↔W and Y↔I account for most of
them, because those hand shapes genuinely resemble each other. A plain edit-distance corrector
throws that information away.

Instead, substitutions between measured-confusable letters cost less than arbitrary ones — 0.35
for A↔T against 1.0 for an unrelated pair. The correction applied on <kbd>space</kbd> therefore
prefers the word the model was *likely* to have mangled:

```
HELLT  →  HELLO        VATER  →  WATER        HOVSE  →  HOUSE
KAT    →  CAT          MAME   →  NAME         XQZJ   →  (unchanged)
```

The cost budget scales with word length (`0.34 × len`, minimum 1.0), so a short word gets one
cheap edit and nonsense is left alone rather than forced onto the nearest dictionary entry.
The bundled list in `resources/words_en.txt` holds 1195 common English words and can be swapped
for any larger wordlist.

### Capture is self-labelling

`capture_data.py` uses the current model to locate the hand and overrides the predicted class
with the letter you specify. Localisation is already strong (mAP50 0.95); only fine-grained
classification needs more data, so there is no reason to draw boxes by hand. It also deletes
`labels.cache` on exit — Ultralytics caches the label manifest, and without clearing it newly
captured images are silently ignored on the next training run.

---

## Project structure

```
├── train.py                     training with GPU precondition check + early stopping
├── evaluate.py                  val/test comparison as an overfit check
├── capture_data.py              self-labelling webcam capture
├── signLanguageTranslator.py    live translator
├── autocorrect.py               confusion-aware spelling correction
├── resources/
│   └── words_en.txt             1195-word English dictionary
├── tools/
│   └── make_report_assets.py    regenerates every chart in this README
├── data/
│   └── data.yaml                dataset config (images not committed)
├── runs/asl_v1/
│   ├── weights/best.pt          trained model, 6.3 MB
│   ├── results.csv              per-epoch metrics
│   └── *.png                    Ultralytics plots
└── assets/                      README figures
```

---

## Known limitations

**J and Z cannot work.** Both are traced through the air in ASL. A single-frame detector has no
representation for motion; the model learns the static end pose present in this dataset, which
scores well on the dataset and does not correspond to the real sign. Resolving this requires a
temporal model (e.g. an LSTM or transformer over a landmark sequence), not a better detector.

**The closed-fist family is unreliable.** A, T and S differ only by thumb placement, and the
thumb is frequently occluded. Measured rates are in [Error analysis](#error-analysis).

**One signer, one room.** The dataset is a single person's hand, one skin tone, a handful of
indoor backgrounds. Accuracy on a different hand or in different lighting will be lower.
`capture_data.py` exists to close that gap on a specific setup — collect all 26 letters rather
than only the failing ones, or the model can learn "this camera ⇒ these classes" as a shortcut.

**Per-class metrics are noisy.** Several letters have 1–3 instances in the test split, and E and
L are absent from it entirely. Individual per-class scores should not be read as precise.

---

## Roadmap

- [ ] Fine-tune on webcam-captured samples across all 26 letters
- [ ] Temporal model for J and Z
- [x] Word-level autocorrect over the emitted character stream
- [x] Remove the fixed ROI box in favour of hand tracking
- [ ] ONNX / TensorRT export for deployment beyond a CUDA workstation

---

## License

Code released under the MIT License — see [LICENSE](LICENSE).
Dataset: CC BY 4.0, attributed above.
