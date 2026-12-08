# Self-Verifying Real-Time Dice Recognition for Snakes and Ladders

A real-time, classical computer vision system (no deep learning) that reads a standard 16 mm white die from an overhead smartphone/USB camera and drives a digital **Snakes and Ladders** board game.

Instead of trusting raw single-frame pip counts, the pipeline combines a **temporal roll-event state machine** with **three verification layers** (dual-method pip consensus, canonical $3 \times 3$ geometric layout checking, and multi-frame majority voting with a reject option) to prevent glare or motion blur from corrupting game state.

---

## Key Features & Architecture

* **Acquisition & Calibration ([`src/acquisition/`](src/acquisition/)):** Unified `VideoStream` supporting USB webcams, virtual cameras (`--backend`, `--fourcc`), direct HTTP/RTSP streams (e.g. DroidCam), recorded `.mp4` files, and a `synthetic` mode, plus interactive ROI calibration and ground-truth clip recording.
* **Dual-Resolution Preprocessing ([`src/vision/preprocessing.py`](src/vision/preprocessing.py)):** Downscales the ROI ($0.5\times$) for fast die localization while preserving full-resolution grayscale for crisp pip segmentation.
* **Classical Die Detection & Upright Warping ([`src/vision/die_detector.py`](src/vision/die_detector.py)):** Adaptive thresholding (`use_adaptive=True`), morphological closing/opening, rotated bounding-box filtering with a single-die ambiguity guard, and perspective warping to a $120 \times 120$ upright face patch.
* **Temporal Roll-Event State Machine ([`src/vision/roll_tracker.py`](src/vision/roll_tracker.py)):** Tracks centroid motion across `IDLE` → `MOVING` → `SETTLED` → `DONE` so each physical throw triggers exactly one evaluation after settling.
* **Dual-Method Pip Counting & 3-Layer Verification ([`src/vision/pip_detector.py`](src/vision/pip_detector.py), [`src/vision/verifier.py`](src/vision/verifier.py)):**
  1. `SimpleBlobDetector` and connected-components consensus.
  2. Canonical $3 \times 3$ grid template verification (rejects glare spots, partial occlusions, and cell collisions).
  3. Multi-frame majority voting (`RollVoter`) with a confidence gate (`min_confidence=0.70`), emitting `UNCERTAIN` instead of committing an error.
* **Unified Snakes & Ladders App ([`src/game/board.py`](src/game/board.py), [`src/ui/app.py`](src/ui/app.py)):** Split-screen PyGame board (1–4 players) + annotated live camera HUD with manual keyboard overrides.
* **Evaluation & Ablation Suite ([`src/evaluation/benchmark.py`](src/evaluation/benchmark.py)):** Automated 200-roll benchmark, 5-way ablation study, accuracy-rejection sweep, confusion matrix, and failure gallery generation.

---

## Installation

> **Python 3.14 note:** If `pygame==2.6.1` fails to build from source on Python 3.14, install `pygame-ce` as a drop-in `pygame` replacement.

```powershell
# Using pip / uv
uv pip install opencv-python numpy matplotlib pandas scikit-learn pytest pygame-ce
# Or on Python <= 3.13:
pip install -r requirements.txt
```

---

## Quick Start

### 1. Calibrate Play-Area ROI & Record Dataset Clips
Works with a USB webcam index (`--source 0`, `1`, …), a DroidCam HTTP stream (`--source http://<PHONE_IP>:4747/video`), or `synthetic`:

```powershell
python -m src.acquisition.calibrate --source 1
```

**Calibration & Recording Controls:**
* **Left-Click + Drag:** Draw play-area ROI rectangle (green box)
* **`S`:** Save source and ROI to `config/calibration.json`
* **`L`:** Re-apply camera exposure/focus/WB locks
* **`R`:** Start / Stop recording raw `.mp4` clip to `data/recordings/`
* **`1`–`6`:** Log ground-truth roll (`1`–`6`) to `data/ground_truth.csv` *(while recording)*
* **`U`:** Undo last logged roll in the current clip
* **`Q` / `Esc`:** Finalize recording and quit

### 2. Play Live Snakes & Ladders

```powershell
python -m src.ui.app --players 2
```

*(Uses `config/calibration.json` by default; override with `--source <index|url|path>`.)*

**Game Controls:**
* **`1`–`6`:** Manual roll override
* **`Space`:** Pause / resume automatic vision detection
* **`U`:** Undo last move
* **`R`:** Reset game
* **`Q` / `Esc`:** Quit

---

## Evaluation & Dataset (200 Physical Rolls)

The raw dataset of **200 physical dice rolls** across 11 `.mp4` clips (~1.31 GB total) is hosted in **[GitHub Releases (`v1.0.0`)](https://github.com/lejxz/cv-dice-snakes-ladders/releases/tag/v1.0.0)**, while the ground-truth labels are tracked in [`data/ground_truth.csv`](data/ground_truth.csv).

To reproduce the benchmark locally:
1. Download `recordings-dataset-v1.0.zip` from the [v1.0.0 Release](https://github.com/lejxz/cv-dice-snakes-ladders/releases/tag/v1.0.0) and extract the `.mp4` files into `data/recordings/`.
2. Run:
   ```powershell
   python -m src.evaluation.benchmark
   ```

### Results Summary (200 Rolls)

| Configuration | Detected | Accepted | Rejected | Correct | Accepted Accuracy | Overall Accuracy | Missed Rate | Mean FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Pipeline** | 197 / 200 | 123 | 77 | 121 | **98.37%** | 60.5% | 1.5% | **158.6** |
| **No 3×3 Grid** | 197 / 200 | 174 | 26 | 171 | **98.28%** | 85.5% | 1.5% | 158.6 |
| **Single-Frame** | 197 / 200 | 123 | 77 | 121 | 98.37% | 60.5% | 1.5% | 159.8 |
| **Blob Only** | 197 / 200 | 123 | 77 | 121 | 98.37% | 60.5% | 1.5% | 158.5 |
| **CC Only** | 197 / 200 | 123 | 77 | 121 | 98.37% | 60.5% | 1.5% | 158.5 |

Generated outputs in [`reports/`](reports/):
* [`reports/ablation_table.csv`](reports/ablation_table.csv)
* [`reports/ablation_comparison.png`](reports/ablation_comparison.png)
* [`reports/accuracy_rejection_curve.png`](reports/accuracy_rejection_curve.png)
* [`reports/confusion_matrix.png`](reports/confusion_matrix.png)
* [`reports/failure_gallery.png`](reports/failure_gallery.png)

---

## Project Structure

```text
├── config/                  # Saved camera & ROI calibration (calibration.json)
├── concept/                 # Project concept, literature review, and 8-step plan
├── data/
│   ├── ground_truth.csv     # 200 labeled roll timestamps & ground-truth values
│   └── recordings/          # Raw .mp4 clips (hosted in GitHub Releases)
├── docs/                    # Introduction & references
├── reports/                 # Evaluation CSV and plots
├── src/
│   ├── acquisition/         # VideoStream, VideoRecorder, GroundTruthLogger, calibration CLI
│   ├── evaluation/          # Benchmark, ablation suite, and plotting
│   ├── game/                # SnakesAndLaddersGame board engine
│   ├── ui/                  # Unified PyGame + OpenCV HUD application
│   └── vision/              # Preprocessing, die detector, roll tracker, pip detector, verifier
└── tests/                   # Step-by-step unit & integration tests
```
