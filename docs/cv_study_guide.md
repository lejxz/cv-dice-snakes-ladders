# Computer Vision Study Guide (Steps 2–6)

A detailed reference of every CV technique used in `src/vision/`, organized as a **TECH | WHAT | WHY** table followed by deep-dive explanations and common Q&A points.

---

## 1. Master Reference Table (`TECH | WHAT | WHY`)

| Step & Code Location | TECH | WHAT (How It Works Here) | WHY (Why We Use It) |
| :--- | :--- | :--- | :--- |
| **Step 2**<br>`src/vision/preprocessing.py`<br>(`preprocess_frame`) | **ROI Cropping & BGR → Grayscale** (`cv2.cvtColor`) | Crops the frame to `ROIConfig` first, then converts 3-channel BGR to 1-channel grayscale (`Y = 0.299R + 0.587G + 0.114B`). | Cuts out irrelevant table/board background immediately and reduces data 3× before any filtering runs. |
| **Step 2**<br>`src/vision/preprocessing.py`<br>(`preprocess_frame`) | **Area Downscaling** (`cv2.resize`, `INTER_AREA`, `scale=0.5`) | Shrinks the ROI to `0.5×` width and `0.5×` height (`4×` fewer pixels) by averaging pixel blocks into each output pixel. | Speeds up die contour detection without creating jagged moiré/aliasing artifacts (unlike nearest-neighbor or bilinear shrinking). |
| **Step 2**<br>`src/vision/preprocessing.py`<br>(`preprocess_frame`) | **Gaussian Blur `3×3` (`σ = 0.8`)** (`cv2.GaussianBlur`) | Convolves the full-res (`1.0×`) ROI with a small `3×3` bell-curve kernel to produce `recognition_gray` (Pip Stream). | Removes single-pixel camera sensor noise while preserving crisp, sharp pip edges on a small 16 mm die. |
| **Step 2**<br>`src/vision/preprocessing.py`<br>(`preprocess_frame`) | **Gaussian Blur `5×5` (`σ = 1.2`)** (`cv2.GaussianBlur`) | Convolves the `0.5×` downscaled ROI with a wider `5×5` kernel to produce `detection_gray` (Die Stream). | Smooths out rolling-tray fabric/surface grain and minor pip texture so the die produces one clean outer contour. |
| **Step 3**<br>`src/vision/die_detector.py`<br>(`detect_die`) | **Gaussian Adaptive Thresholding** (`cv2.adaptiveThreshold`, `blockSize=51`, `C=-15`) | Computes a weighted local mean over a `51×51` neighborhood for every pixel and marks it white (`255`) if `pixel > local_mean + 15`. | Handles uneven room lighting, desk-lamp glare, and shadows where a single global threshold would fail. |
| **Step 3**<br>`src/vision/die_detector.py`<br>(`detect_die`) | **Morphological Closing (`5×5` ellipse)** (`cv2.morphologyEx`, `MORPH_CLOSE`) | Dilation followed by erosion on the binary die mask (runs **first**). | Bridges small dark gaps—such as dark pips sitting near the die's edge—so the die stays a single solid white blob. |
| **Step 3**<br>`src/vision/die_detector.py`<br>(`detect_die`) | **Morphological Opening (`3×3` ellipse)** (`cv2.morphologyEx`, `MORPH_OPEN`) | Erosion followed by dilation on the binary die mask (runs **second**). | Deletes isolated tiny white dust specks or glints on the dark tray without shrinking the die body. |
| **Step 3**<br>`src/vision/die_detector.py`<br>(`detect_die`) | **External Contour & `minAreaRect` Filtering** (`cv2.findContours`, `RETR_EXTERNAL`) | Finds outer contours and filters by scaled area (`900–40000` ROI px²), aspect ratio (`min(w,h)/max(w,h) ≥ 0.75`), and rectangularity (`area / (w·h) ≥ 0.78`). | Rejects dust, shadows, and elongated objects (like hands or sleeves) while finding the tightest rotated bounding box around the die. |
| **Step 3**<br>`src/vision/die_detector.py`<br>(`_order_box_points`, `crop_upright_face`) | **Perspective Transform / Upright Warp** (`cv2.getPerspectiveTransform`, `cv2.warpPerspective`) | Orders the 4 rotated box corners `[TL, TR, BR, BL]`, insets them by `8%` (`margin_ratio=0.08`), and warps `recognition_gray` to `120×120`. | Normalizes any die rotation to an upright square and trims rounded/beveled die edges so borders don't create false dark blobs. |
| **Step 5**<br>`src/vision/pip_detector.py`<br>(`segment_pips`) | **Otsu's Global Thresholding** (`THRESH_BINARY_INV \| THRESH_OTSU`) | Automatically finds the intensity threshold that minimizes intra-class variance between dark pips and the white face, inverting pips to white (`255`). | Adapts automatically to the local brightness of the cropped `120×120` die face without manual threshold tuning. |
| **Step 5**<br>`src/vision/pip_detector.py`<br>(`segment_pips`) | **Morph Open + Close (`3×3` ellipse)** (`cv2.morphologyEx`) | Runs `3×3` `MORPH_OPEN` then `3×3` `MORPH_CLOSE` on the segmented pip mask. | `OPEN` removes pinpoint noise specks; `CLOSE` fills tiny specular glare highlights inside dark pips. |
| **Step 5**<br>`src/vision/pip_detector.py`<br>(`_clear_border`) | **Flood-Fill Border Clearing** (`cv2.floodFill`) | Walks all 4 edges of the `120×120` pip mask and flood-fills any white component touching the border to black (`0`). | Eliminates leftover beveled-edge shadows at the patch perimeter so they are never mistaken for pips. |
| **Step 5**<br>`src/vision/pip_detector.py`<br>(`detect_pips_blob`) | **SimpleBlobDetector** (`cv2.SimpleBlobDetector`) | Detects circular white blobs on `pip_mask` filtered by area (`40–900`), circularity (`≥ 0.65`), convexity (`≥ 0.80`), and inertia (`≥ 0.50`). | Specialized in round-region detection; convexity and inertia strongly reject elongated scratches or merged shadows. |
| **Step 5**<br>`src/vision/pip_detector.py`<br>(`detect_pips_cc`) | **8-Connected Components Analysis (CCA)** (`cv2.connectedComponentsWithStats`) | Labels every 8-connected foreground island and filters by area (`40–900`), bounding-box aspect ratio (`0.65–1.45`), and contour circularity (`4πA / P² ≥ 0.65`). | Exact pixel-level region labeling with explicit bounding-box and perimeter-based circularity checks. |
| **Step 5 & 6**<br>`src/vision/pip_detector.py`, `verifier.py`<br>(`detect_pips`, `verify_frame`) | **Dual-Method Consensus (Blob + CC)** | Requires `len(blob_centers) == len(cc_centers)` and count in `1..6`. | Cross-checks two independent shape analyzers; borderline noise/merged blobs rarely pass both with the exact same count. |
| **Step 6**<br>`src/vision/verifier.py`<br>(`verify_layout`) | **Canonical `3×3` Grid Layout Matching** | Maps pip centers into an inset `3×3` grid (`inner_margin=0.12`), rejects cell collisions, and checks against `CANONICAL_PATTERNS` (all 90° rotations). | Catches false positives that happen to have a valid count (`1–6`)—e.g., 2 real pips + 1 glare dot forming an impossible L-shape. |

---

## 2. Deep-Dive Explanations

### A. Dual-Resolution Gaussian Blurring (`3×3` vs `5×5`)
* **How Gaussian Blur works:** Every pixel is replaced by a weighted average of its neighbors, where weights follow a 2D bell curve (`G(x, y) = (1 / 2πσ²) · exp(-(x² + y²) / 2σ²)`). Closer pixels get higher weights; farther pixels get lower weights.
* **Why two different sizes?**
  * **Pip Stream (`recognition_gray`, `1.0×` + `3×3`, `σ = 0.8`):** A 16 mm die at 720p/1080p has small pips (often only ~10–15 px wide). A large blur would smear pips into the white face or merge adjacent pips on a `5` or `6`. A `3×3` kernel only smooths single-pixel sensor grain while keeping pip edges sharp.
  * **Die Stream (`detection_gray`, `0.5×` + `5×5`, `σ = 1.2`):** When finding the die itself, we *want* to ignore small surface texture and pip details so the die forms one clean silhouette. Downscaling by `0.5×` (`INTER_AREA`) + a `5×5` blur makes contour extraction fast and stable.

### B. Adaptive Thresholding vs. Otsu Thresholding
Why do we use **Adaptive Thresholding** in Step 3, but **Otsu's Thresholding** in Step 5?
* **Step 3 (Full ROI → `adaptiveThreshold`):** Across a wide `727×527` rolling tray, one side might be near a desk lamp and the other in shadow. A single global threshold fails because a "dark" part of the white die in shadow might be darker than a "bright" glare spot on the tray. `ADAPTIVE_THRESH_GAUSSIAN_C` solves this by giving every pixel its own local threshold based on its `51×51` neighborhood (`T(x, y) = local_mean - C`, where `C = -15` means `local_mean + 15`).
* **Step 5 (`120×120` Die Face → Otsu):** Once the die is cropped and warped into a small `120×120` patch, lighting across that tiny face is nearly uniform and the histogram is strongly **bimodal** (dark pips + bright white face). Otsu's method automatically finds the single threshold `t` that minimizes **within-class variance** (`σ²_w(t) = w₀(t)σ²₀(t) + w₁(t)σ²₁(t)`), cleanly separating pips from the face without any hardcoded brightness cutoff.
* **Low-Contrast Guard:** Before running Otsu, `segment_pips` checks `max(face_gray) - min(face_gray) >= 30`. Because Otsu *always* splits an image into two classes, a blank or washed-out frame would otherwise be split into random noise.

### C. Morphological Operations (Order Matters)
Morphology uses a small structuring element (`cv2.MORPH_ELLIPSE`) to probe shapes:
* **Dilation** expands white regions (fills small dark holes).
* **Erosion** shrinks white regions (removes small white specks).
* **Closing (`MORPH_CLOSE` = Dilate → Erode):** Fills dark holes inside white regions without changing the overall size of the object.
* **Opening (`MORPH_OPEN` = Erode → Dilate):** Deletes small white specks outside objects without changing the overall size of large objects.

**Why Step 3 runs `CLOSE` (5×5) then `OPEN` (3×3):**
1. First, `CLOSE` heals any dark pips touching the die's edge so they don't dent the contour.
2. Second, `OPEN` removes tiny white dust specks on the dark tray. *(If you ran `OPEN` first, a thin white edge around a corner pip could get eroded away before `CLOSE` could bridge it!)*

**Why Step 5 runs `OPEN` (3×3) then `CLOSE` (3×3):**
In `pip_mask`, pips are white (`255`) on black (`0`).
1. First, `OPEN` removes tiny white noise dots on the die face.
2. Second, `CLOSE` fills tiny dark specular glints inside a pip.

### D. Shape Filtering & Perspective Warping (Step 3)
* **Aspect Ratio & Rectangularity:** A square die viewed from overhead has `min(w, h) / max(w, h)` close to `1.0` (we require `≥ 0.75` to allow slight camera tilt) and fills most of its `minAreaRect` (`area / (w · h) ≥ 0.78`). Hands, sleeves, or long shadows fail these checks.
* **Why `crop_upright_face` insets by `8%` (`margin_ratio = 0.08`):** Real dice have rounded/beveled edges that catch dark shadows. Pulling the 4 corners 8% inward toward the center before `cv2.warpPerspective` trims off the beveled rim so `segment_pips` sees a clean white face.

### E. `SimpleBlobDetector` vs. `ConnectedComponents` vs. `Blob + CC` (Step 5)
| Detector | How It Measures Shapes | Strengths | Weaknesses |
| :--- | :--- | :--- | :--- |
| **`SimpleBlobDetector`** | Extracts connected blobs and filters by **Area**, **Circularity** (`4πA / P²`), **Convexity** (`Area / ConvexHullArea ≥ 0.80`), and **Inertia** (elongation ratio `≥ 0.50`). | Very strong at rejecting irregular/concave shapes (like two touching shadows or a scratch) thanks to convexity & inertia. | Internal thresholding/keypoint logic is more opaque if a pip is slightly clipped. |
| **8-Connected Components (`connectedComponentsWithStats`)** | Labels every 8-connected white island, reads exact pixel `CC_STAT_AREA` and bounding box (`w/h`), and computes contour **Circularity** (`4πA / P² ≥ 0.65`). | Deterministic, fast, exact pixel stats and bounding-box aspect ratio (`0.65–1.45`). | Has no convexity check, so a crescent/L-shaped artifact with decent aspect ratio could slip through if circularity is borderline. |
| **Dual Consensus (`Blob + CC`)** | Runs **both** on `pip_mask` and requires `blob_count == cc_count` (and `1 ≤ count ≤ 6`). | Any borderline artifact that fools one detector but fails the other causes a mismatch and is safely rejected. | Slightly stricter—which is intentional, because a false roll corrupts the game state. |

### F. Canonical `3×3` Grid Layout Verification (Step 6)
* Even if `Blob + CC` both count `3` white blobs, **3 blobs ≠ a valid `3`**. For example, `2` real pips + `1` glare spot could form a triangle or L-shape instead of a diagonal.
* `verify_layout` maps each pip center `(x, y)` into an inset `3×3` grid (`inner_margin = 0.12`, so edge pips don't clip outside) and checks two things:
  1. **No Cell Collision:** Two pips cannot occupy the same grid cell.
  2. **Canonical Pattern Match:** The set of occupied `(row, col)` cells must exactly match one of the valid die patterns in `CANONICAL_PATTERNS` across all 90° rotations (e.g., `2` has two diagonals; `3` has two diagonals; `6` has two parallel columns or rows).

---

## 3. Quick Prof Q&A Cheat Sheet

* **"Why classical CV instead of YOLO / CNN?"**
  White die on a dark surface is high-contrast and structured, so classical CV runs in real time on CPU with zero training data, zero GPU overhead, and deterministic failure modes (we can inspect `pip_mask` and the `3×3` grid directly).
* **"Why two Gaussian blurs (`3×3` and `5×5`)?"**
  `5×5` on the `0.5×` stream suppresses surface grain for fast die localization; `3×3` on the `1.0×` stream preserves sharp pip edges for accurate Otsu segmentation.
* **"Why both Blob Detector and Connected Components?"**
  Redundancy as a precision gate: `SimpleBlobDetector` checks convexity and inertia, while `CCA` checks bounding-box aspect ratio and contour circularity. Requiring both to agree catches segmentation edge cases.
* **"What happens if glare or a hand gets in the way?"**
  Three safety nets catch it: (1) Single-die guard in `detect_die` rejects `>1` object, (2) `Blob + CC` disagreement or `verify_layout` rejects non-canonical pip patterns, and (3) `RollVoter` rejects windows under `70%` confidence (`Uncertain Read -> Please Re-Roll`).
