# Demo Guide & CV Pipeline (Steps 1–6)

## 1. Demo Runbook

Run from the repository root using the virtual environment Python:

* **Live Demo** (reads `config/calibration.json`):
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
* **Top-right inset** with `3×3` grid overlay: shows the perspective-warped upright die face.
* **Color-coded die bounding box** (`_box_color` in `src/ui/app.py`):
  * **Yellow:** `MOVING`
  * **Cyan:** `SETTLED` / settling
  * **Green:** `DONE` & accepted roll (advances game)
  * **Red:** `DONE` & rejected (`Uncertain Read -> Please Re-Roll`)
* **Keyboard Controls:** `1`–`6` manual roll override, `Space` pause/resume vision, `U` undo last move, `R` reset game, `Q`/`Esc` quit.

---

## 2. Computer Vision Pipeline (Steps 1–6)

```mermaid
flowchart TD
    subgraph S1["Step 1: Video Input & Calibration"]
        A1["Camera / Video Stream"] --> A2["Load Calibrated ROI"]
    end

    subgraph S2["Step 2: Dual-Resolution Preprocessing"]
        B0["Crop to Play-Area ROI"] --> B1["Convert to Grayscale"]
        B1 --> B2["Full-Res + Light Blur (Pip Stream)"]
        B1 --> B3["Downscale + Stronger Blur (Die Stream)"]
    end

    subgraph S3["Step 3: Die Detection & Upright Warp"]
        C1["Adaptive Threshold"] --> C2["Morph Close & Open"]
        C2 --> C3["Contour & Shape Filter"]
        C3 --> C4["Single-Die Guard"]
        C4 --> C5["Perspective Warp to Upright Face"]
    end

    subgraph S4["Step 4: Motion Gate"]
        D1["Track Die Center"] --> D2["Wait Until Stationary (SETTLED)"]
    end

    subgraph S5["Step 5: Pip Segmentation & Counting"]
        E1["Otsu Threshold"] --> E2["Morph Clean & Clear Border"]
        E2 --> E3["Blob Detector"]
        E2 --> E4["Connected Components"]
    end

    subgraph S6["Step 6: Verification & Vote"]
        F1["Dual-Count Agreement"] --> F2["3×3 Grid Layout Check"]
        F2 --> F3["Multi-Frame Majority Vote"]
    end

    A2 --> B0
    B3 --> C1
    B2 --> C5
    C5 --> D1
    D2 -->|When SETTLED| E1
    E3 --> F1
    E4 --> F1
    F3 -->|Accepted| OUT1["Roll Value (1–6)"]
    F3 -->|Rejected| OUT2["Uncertain -> Re-Roll"]
```

---

## 3. Selective Defense Reference (What & Where in Code)

| Step | Where in Code | What It Does (Plain-English Summary) |
| :--- | :--- | :--- |
| **Step 1: Input & Calibration** *(non-CV)* | `src/acquisition/camera.py` (`VideoStream`), `src/config.py` (`ROIConfig`) | Reads video frames and provides the calibrated play-area ROI coordinates. |
| **Step 2: Dual-Res Preprocessing** | `src/vision/preprocessing.py` (`preprocess_frame`) | Crops the frame to the ROI, converts to grayscale, and builds two views: a downscaled blurred image for fast die localization, and a full-resolution lightly blurred image to keep small pips sharp. |
| **Step 3: Die Detection & Warp** | `src/vision/die_detector.py` (`detect_die`, `crop_upright_face`) | Isolates the white die from the dark surface with adaptive thresholding, cleans edges/noise with morphology, filters contours by size and square-like shape (requiring a single die), and perspective-warps the rotated die into an upright square patch. |
| **Step 4: Motion Gate** *(non-CV)* | `src/vision/roll_tracker.py` (`RollTracker.update`) | Tracks the die center across frames and waits until it stops moving (`SETTLED`) before reading pips, then latches (`DONE`) so a resting die is not counted twice. |
| **Step 5: Pip Segmentation & Counting** | `src/vision/pip_detector.py` (`segment_pips`, `detect_pips`) | Separates dark pips using Otsu thresholding, cleans noise and clears border artifacts, then counts pips independently with Blob Detection and Connected Components. |
| **Step 6: Verification & Vote** | `src/vision/verifier.py` (`verify_frame`, `verify_layout`, `RollVoter`) | Requires both pip counters to agree, checks that pip positions match a valid `3×3` die-face pattern, and takes a multi-frame majority vote before accepting the roll. |

---

## 4. Step-by-Step Explanation (Steps 1–6)

### Step 1: Video Input & ROI (`src/acquisition/camera.py`, `src/config.py`) *(non-CV)*
* **Video Input (`VideoStream.open`):** Reads live camera/stream frames (or `.mp4` backup) and optionally locks auto-exposure, autofocus, and white balance (`lock_camera_controls`) so lighting doesn't shift mid-roll.
* **ROI Clamping (`ROIConfig.clamp`):** Crops frames to the calibrated play-area rectangle so the surrounding table and game board are ignored.

### Step 2: Dual-Resolution Preprocessing (`src/vision/preprocessing.py` — `preprocess_frame`)
* **ROI Cropping First:** Cropping before blurring/resizing avoids wasting CPU on the rest of the frame.
* **Pip Stream (`recognition_gray`):** Keeps full **`1.0x`** resolution with a light **`3×3` Gaussian blur** — removes single-pixel sensor noise while keeping small pips sharp for thresholding.
* **Die Stream (`detection_gray`):** Downscales to **`0.5x`** (`INTER_AREA`) with a heavier **`5×5` Gaussian blur** — smooths out surface grain and cuts pixel count by 4× for fast die localization.
* **Coordinate Mapping (`scale_rect_to_roi`):** Scales the detected `minAreaRect` back up by `1 / 0.5` (`2×`) so the final die crop comes from the sharp `1.0x` `recognition_gray` stream, not the blurry `0.5x` image.

### Step 3: Die Detection & Upright Warp (`src/vision/die_detector.py` — `detect_die`, `crop_upright_face`)
* **Adaptive Thresholding (`cv2.adaptiveThreshold`):** Compares each pixel to its local neighborhood (`ADAPTIVE_THRESH_GAUSSIAN_C`) instead of a global threshold, handling uneven lighting and shadows.
* **Morphological Cleaning (Order Matters):**
  1. **`5×5` `MORPH_CLOSE` first:** Bridges small dark gaps (like pips near the die edge) so the die stays one solid white blob.
  2. **`3×3` `MORPH_OPEN` second:** Removes tiny white dust specks or glare dots on the dark surface without shrinking the die.
* **Contour & Shape Filtering (`cv2.findContours`, `cv2.minAreaRect`):** Filters external contours by size, aspect ratio, and rectangularity to reject noise, hands, or sleeves.
* **Single-Die Guard:** Returns `None` if `0` or `>1` valid candidates are found so ambiguous frames are skipped instead of guessing.
* **Upright Perspective Warp (`_order_box_points`, `crop_upright_face`):** Orders the 4 `boxPoints` clockwise (`[TL, TR, BR, BL]`), pulls them inward slightly (`margin_ratio=0.08`) to trim beveled die edges, and warps `recognition_gray` into a **`120×120`** upright patch (`cv2.warpPerspective`).

### Step 4: Motion Gate (`src/vision/roll_tracker.py` — `RollTracker.update`) *(non-CV)*
* **FSM (`IDLE` → `MOVING` → `SETTLED` → `DONE`):** Tracks the die center across frames and waits until it stays still for `10` frames (`SETTLED`) before running Steps 5–6.
* **Latching (`mark_done`):** Locks into `DONE` after a roll is read so a resting die isn't double-counted until it moves or is picked up (`5` missing frames → `IDLE`).

### Step 5: Pip Segmentation & Counting (`src/vision/pip_detector.py` — `segment_pips`, `detect_pips`)
* **Low-Contrast Guard:** Skips washed-out/blank patches before thresholding so Otsu doesn't amplify noise.
* **Otsu + Morphology (`segment_pips`):** Uses `THRESH_BINARY_INV | THRESH_OTSU` to turn dark pips white (`255`), then applies `3×3` `MORPH_OPEN` (removes pinpoint noise) and `3×3` `MORPH_CLOSE` (fills tiny glare spots inside pips).
* **Border Clearing (`_clear_border`):** Flood-fills (`cv2.floodFill`) away any white component touching the `120×120` border so leftover edge shadows aren't counted as pips.
* **Dual-Method Counting (`detect_pips_blob` + `detect_pips_cc`):** Runs both **`SimpleBlobDetector`** and **8-Connected Components** (`connectedComponentsWithStats`) on `pip_mask` to catch edge cases where one detector misses or over-counts.

### Step 6: Verification & Vote (`src/vision/verifier.py` — `verify_frame`, `verify_layout`, `RollVoter`)
* **Layer 1 — Dual-Count Agreement (`verify_frame`):** Rejects the frame if `blob_count != cc_count` or if the count is outside `1`–`6`.
* **Layer 2 — Canonical `3×3` Grid (`verify_layout`):** Maps pip centers onto an inset `3×3` grid, rejecting cell collisions and checking against `CANONICAL_PATTERNS` (all valid `1`–`6` faces across 90° rotations) to filter out glare/artifacts.
* **Layer 3 — Multi-Frame Vote (`RollVoter` / `vote_roll`) *(non-CV)*:** Collects `12` settled frame verdicts and requires a unique majority with `>= 70%` confidence (`9/12` frames) before accepting; otherwise emits `Uncertain Read -> Please Re-Roll`.
