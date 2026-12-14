# Demo Prep: Live Runbook & Pipeline Walkthrough (Steps 1–6)

## 1. Demo Runbook

Run from the repository root using the virtual environment Python:

* **Live Demo** (reads `config/calibration.json`, currently `http://192.168.1.4:4747/video`):
  ```powershell
  .\venv\Scripts\python.exe -m src.ui.app --players 2
  ```
* **Backup Demo** (if Wi-Fi/DroidCam drops, play back a recorded `.mp4` clip):
  ```powershell
  .\venv\Scripts\python.exe -m src.ui.app --players 2 --source data/recordings/roll_20261208_134625.mp4
  ```
* **Re-calibrate ROI** (if camera angle shifts):
  ```powershell
  .\venv\Scripts\python.exe -m src.acquisition.calibrate --source http://192.168.1.4:4747/video
  ```
  *Drag green ROI rectangle -> `S` to save -> `Q` to quit.*

### On-Screen Visuals & Controls
* **Top-right `120x120` inset** with `3x3` grid overlay: shows the perspective-warped upright die face.
* **Color-coded die bounding box** (`_box_color` in `src/ui/app.py`):
  * **Yellow:** `MOVING`
  * **Cyan:** `SETTLED` / settling
  * **Green:** `DONE` & accepted roll (advances game)
  * **Red:** `DONE` & rejected (`Uncertain Read -> Please Re-Roll`)
* **Keyboard Controls:** `1`–`6` manual roll override, `Space` pause/resume vision, `U` undo last move, `R` reset game, `Q`/`Esc` quit.

---

## 2. End-to-End Pipeline Architecture (Steps 1–6)

```mermaid
flowchart TD
    A["Step 1: Video Acquisition & Calibration<br/>(1080p/720p @ ~30 FPS, Locked Camera, ROI)"] --> B["Step 2: Frame Preprocessing<br/>(Grayscale, Gaussian Blur, Dual-Res Copy)"]
    B --> C["Step 3: Classical Die Detection<br/>(Adaptive Threshold, Morphology, Rotated Rect)"]
    C --> D["Step 4: Roll Event Detection (FSM)"]
    D -->|Settled Frame| E["Step 5: Pip Recognition & Dual-Counting<br/>(Upright Crop, Blob Detection + Connected Components)"]
    E --> F["Step 6: Self-Verification & Majority Voting<br/>(3×3 Pip Grid Matching + Multi-Frame Vote + Confidence)"]
    F -->|Verified Value 1–6| G["Step 7: Snakes & Ladders Game & UI<br/>(PyGame Board + OpenCV Annotated Feed + Override)"]
    F -->|Uncertain Read| H["Reject & Prompt Re-Roll"]
    G --> I["Step 8: Evaluation & Ablation Suite<br/>(≥100 Rolls, Confusion Matrix, Ablation, Failure Gallery, FPS)"]
```

In `VisionDiceController.process_frame()` (`src/ui/app.py`), frames acquired in Step 1 pass through `src/vision/` (Steps 2–6):

```text
Step 1: VideoStream (src/acquisition/camera.py)
  │  OpenCV VideoCapture (USB / DroidCam HTTP / .mp4 / synthetic) + ROI calibration
  ▼
Step 2: preprocess_frame()                 [src/vision/preprocessing.py]
  │  Dual-res grayscale: 0.5x blurred (localization) + 1.0x blurred (pip reading)
  ▼
Step 3: detect_die()                       [src/vision/die_detector.py]
  │  Adaptive threshold -> Morph close/open -> Contour filter -> 120x120 warpPerspective
  ▼
Step 4: RollTracker.update()               [src/vision/roll_tracker.py]
  │  State machine: IDLE -> MOVING -> SETTLED (10 stable frames) -> DONE
  │  (Steps 5 & 6 only run while state == "SETTLED")
  ▼
Step 5: detect_pips()                      [src/vision/pip_detector.py]
  │  Otsu + clear border -> SimpleBlobDetector + 8-Connected Components
  ▼
Step 6: verify_frame() + RollVoter.add()   [src/vision/verifier.py]
     Dual-count match -> 3x3 canonical layout check -> 12-frame vote (>= 70% conf)
```

---

## 3. Technology Used in Steps 1–6

| Step | Module | Core Technologies & Algorithms | Why It's Used |
| :--- | :--- | :--- | :--- |
| **Step 1: Acquisition & Calibration** | `src/acquisition/camera.py`, `src/acquisition/calibrate.py`, `src/config.py` | **OpenCV `cv2.VideoCapture`** (USB `CAP_DSHOW`/`CAP_MSMF`, HTTP/RTSP streams like DroidCam, `.mp4` files, plus a NumPy/OpenCV `synthetic` generator), `CAP_PROP_*` camera locks, **JSON** (`config/calibration.json`) | Unifies live cameras, phone streams, and test clips behind one API; locking exposure, focus, and white balance prevents lighting flicker from breaking thresholds. |
| **Step 2: Dual-Resolution Preprocessing** | `src/vision/preprocessing.py` | **NumPy** ROI slicing, **`cv2.cvtColor`** (`BGR2GRAY`), **`cv2.resize`** (`INTER_AREA` at `0.5x`), **`cv2.GaussianBlur`** (`3x3` full-res, `5x5` downscaled) | Separates speed from detail: `0.5x` + `5x5` blur speeds up die search and suppresses grain, while `1.0x` + `3x3` blur keeps small 16 mm pips sharp. |
| **Step 3: Die Detection & Upright Warping** | `src/vision/die_detector.py` | **`cv2.adaptiveThreshold`** (`ADAPTIVE_THRESH_GAUSSIAN_C`, block `51`, C `-15`), **Morphology** (`5x5` `MORPH_CLOSE` + `3x3` `MORPH_OPEN`), **`cv2.findContours`** (`RETR_EXTERNAL`), **`cv2.minAreaRect`**, **`cv2.getPerspectiveTransform` + `cv2.warpPerspective`** | Adaptive thresholding handles uneven room lighting; closing/opening cleans pip dents and dust; perspective warping normalizes any die rotation into a `120x120` upright patch. |
| **Step 4: Roll Event State Machine** | `src/vision/roll_tracker.py` | **Deterministic Finite State Machine (FSM)** (`IDLE` → `MOVING` → `SETTLED` → `DONE`) using **Euclidean centroid distance** (`math.hypot`) | Prevents reading motion-blurred frames mid-throw and latches `DONE` so a resting die isn't double-counted every frame. |
| **Step 5: Pip Segmentation & Dual Counting** | `src/vision/pip_detector.py` | **Otsu's Thresholding** (`THRESH_BINARY_INV \| THRESH_OTSU`), **`3x3` Morph Open/Close**, **`cv2.floodFill`** border clearing, **`cv2.SimpleBlobDetector`**, **`cv2.connectedComponentsWithStats`** (8-connectivity + `4πA/P²` circularity) | Otsu adapts automatically to local face contrast; running two independent classical detectors (Blob + CCA) catches segmentation edge cases when they disagree. |
| **Step 6: Self-Verification & Majority Voting** | `src/vision/verifier.py` | **Dual-method consensus**, **Canonical `3x3` grid pattern matching** (`frozenset` across 90° rotations), **Multi-frame majority voting** (`collections.Counter` over `12` frames, `min_confidence=0.70`) | Rejects glare spots, edge artifacts, or partial occlusions that pass raw pip counts, emitting `UNCERTAIN` instead of corrupting the board state. |

---

## 4. Detailed Code Walkthrough (Small-but-Important Details)

### Step 1: `src/acquisition/camera.py` & `src/config.py` — Acquisition & ROI
* **Resolution Negotiation (`VideoStream.open`):** Tries `1920x1080` first and automatically falls back to `1280x720` if the webcam doesn't support 1080p, targeting `30` FPS.
* **Camera Control Locks (`lock_camera_controls`):** Sets `CAP_PROP_AUTO_EXPOSURE=1` (manual), `CAP_PROP_AUTOFOCUS=0`, and `CAP_PROP_AUTO_WB=0` on live USB cameras so auto-exposure/focus hunting doesn't shift brightness or blur mid-roll.
* **ROI Clamping (`ROIConfig.clamp`):** Safely bounds the calibrated rectangle (`727x527` in `config/calibration.json`) inside the frame dimensions so out-of-bounds slices never crash.

### Step 2: `src/vision/preprocessing.py` — Dual-Resolution Views
* **ROI Cropping First:** Cropping to the play-area ROI before blurring/resizing avoids wasting CPU on the surrounding table and board.
* **Recognition Stream (`recognition_gray`):** Keeps **full `1.0x` resolution** with only a light **`3x3` Gaussian blur (`sigma=0.8`)**. This removes single-pixel sensor noise **while ensuring individual pips on a small 16 mm die retain sharp edges** for Otsu thresholding.
* **Detection Stream (`detection_gray`):** Downscales by `scale=0.5` using **`cv2.INTER_AREA`** (area averaging prevents aliasing artifacts when shrinking) followed by a heavier **`5x5` Gaussian blur (`sigma=1.2`)** to smooth out surface texture so the die contour is clean and fast to find (`4x` fewer pixels).
* **Coordinate Mapping (`scale_rect_to_roi`):** Divides the detected `minAreaRect` center and `(w, h)` by `scale` (`0.5`) so the `120x120` crop is taken from the sharp full-res `recognition_gray`, not the blurry `0.5x` image.

### Step 3: `src/vision/die_detector.py` — Classical Die Detection & Upright Warping
* **Local Adaptive Thresholding (`blockSize=51, C=-15`):** Instead of a global threshold (which fails under shadows or uneven desk lamps), `ADAPTIVE_THRESH_GAUSSIAN_C` compares each pixel to a `51x51` neighborhood mean minus `15` (actually `+15` above the local mean since `C=-15` in OpenCV's `mean - C`), cleanly isolating the bright white die from the dark matte tray.
* **Morphological Cleaning (Order Matters):**
  1. **`5x5` elliptical `MORPH_CLOSE` first:** Dark pips near the edge of a white die face can break or dent the white boundary; closing bridges those small dark gaps so the die remains one solid, convex-ish blob.
  2. **`3x3` elliptical `MORPH_OPEN` second:** Eliminates tiny white dust specks or specular glints on the dark rolling tray without shrinking the die body.
* **Geometric Contour Filtering:**
  * Area filter (`900`–`40000` px² in ROI space, scaled by `scale^2` for `detection_gray`) rejects tiny noise and huge background regions.
  * `minAreaRect` **aspect ratio `>= 0.75`** and **rectangularity `area / (w * h) >= 0.78`** reject elongated hands, sleeves, or irregular shadows.
* **Single-Die Ambiguity Guard (`len(candidates) != 1 -> None`):** If 0 or >1 valid candidates appear (e.g., a hand or second object enters the ROI), the frame is skipped rather than guessing which object is the die.
* **Upright Perspective Warp (`crop_upright_face`):**
  * `_order_box_points` sorts the 4 `boxPoints` clockwise (`[TL, TR, BR, BL]`) using polar angles around the centroid and `argmin(x + y)` for top-left, ensuring consistent corner ordering at any rotation.
  * **`margin_ratio=0.08` inward inset:** Pulls all 4 corners 8% toward the center before `cv2.warpPerspective(..., (120, 120))`. This **trims off the die's rounded/beveled edges and dark tray border**, which would otherwise create false dark blobs along the patch perimeter.

### Step 4: `src/vision/roll_tracker.py` — Temporal Roll-Event State Machine
* **Why an FSM:** Prevents reading motion-blurred frames mid-bounce and prevents double-counting a stationary die on every subsequent frame.
* **Hysteresis Thresholds:**
  * `settle_px=2.0` & `settle_frames=10`: The die centroid must stay within `2.0` px for `10` consecutive frames before transitioning `MOVING -> SETTLED`. Only in `SETTLED` do Steps 5 & 6 execute.
  * `move_px=6.0` on `DONE`: Once `RollVoter` finishes (`mark_done()`), the tracker latches `DONE` and ignores minor 1–2 px camera jitter; only a real throw (`> 6.0` px) or picking up the die (`missing_reset_frames=5` consecutive `None` frames -> `IDLE`) starts a new roll.

### Step 5: `src/vision/pip_detector.py` — Pip Segmentation & Dual-Method Counting
* **Low-Contrast Guard (`min_contrast=30`):** If `face_gray.max() - face_gray.min() < 30` (e.g., a washed-out or blank glare patch), returns an empty mask immediately instead of letting Otsu amplify noise.
* **Otsu + Morphology + Border Clearing (`segment_pips`):**
  * `THRESH_BINARY_INV | THRESH_OTSU` automatically picks the optimal threshold separating dark pips from the white face, turning pips white (`255`).
  * `3x3` `MORPH_OPEN` removes pinpoint noise; `3x3` `MORPH_CLOSE` fills tiny specular highlights inside a pip.
  * **`_clear_border()`:** Flood-fills (`cv2.floodFill`) from every white pixel touching the `120x120` boundary. Any leftover shadow or beveled edge touching the border is erased so it can't be counted as a pip.
* **Dual-Method Counting (`detect_pips`):**
  * **`SimpleBlobDetector` (`detect_pips_blob`):** Filters by area (`40`–`900`), circularity (`>= 0.65`), convexity (`>= 0.80`), and inertia (`>= 0.50`).
  * **8-Connected Components (`detect_pips_cc`):** Filters by area (`40`–`900`), bounding-box aspect ratio (`0.65`–`1.45`), and contour circularity `4πA / P² >= 0.65`.
  * Running **two independent shape analyzers** catches borderline blobs where one detector's criteria fail.

### Step 6: `src/vision/verifier.py` — 3-Layer Verification & Reject Gate
1. **Layer 1 — Dual-Method Consensus (`verify_frame`):** Rejects immediately if `blob_count != cc_count` (`COUNT_MISMATCH`) or if count is outside `1..6` (`OUT_OF_RANGE`).
2. **Layer 2 — Canonical `3x3` Grid Layout (`verify_layout`):**
   * Maps each pip center into an inset `3x3` grid (`inner_margin=0.12`). The 12% margin ensures pips near corners/edges map cleanly into their intended cell rather than clipping outside.
   * Rejects if two detections land in the same cell (`CELL_COLLISION`) or if the occupied cell set doesn't match `CANONICAL_PATTERNS` across all 90° rotations (`INVALID_LAYOUT`—e.g., 2 real pips + 1 glare spot forming an impossible L-shape).








































<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>

---- 
1. **Layer 3 — Multi-Frame Majority Voting (`RollVoter` / `vote_roll`):**
   * Collects `window_size=12` `FrameVerdict`s while `SETTLED`.
   * Computes `confidence = top_count / 12` (**invalid/rejected frames stay in the denominator**, so noisy windows naturally drop confidence).
   * Accepts only if there is no tie and `confidence >= 0.70` (at least 9/12 frames agree); otherwise emits `accepted=False` (`UNCERTAIN`) so the game prompts a re-roll instead of corrupting the board state.

---