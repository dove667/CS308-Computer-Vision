# Assignment 4: Face Detection with a Sliding Window — Writeup

12410106 张思华

## 1. Implementation Overview

### 1.1 Feature Extraction

Positive features are extracted from 36x36 face crops using HOG descriptors with cell size 6, yielding a (6×6×31) = 1116-dimensional feature vector per image. Random negative features are sampled from non-face scene images at multiple scales, extracting 36x36 random patches and computing their HOG features. Multi-scale sampling is implemented by iteratively resizing each non-face image by a scale factor, ensuring diversity in the negative training set.

### 1.2 Classifier Training

A linear SVM (`LinearSVC`) with hinge loss is trained on the extracted features. Key training choices:

- **`C = 1e-4`**: Small regularization constant to allow a larger margin, which works well with high-dimensional HOG features and reduces overfitting.
- **`loss='hinge'`**: Pure hinge loss for a standard linear SVM formulation.
- **`class_weight='balanced'`**: Automatically adjusts class weights since the number of positive examples (~4,000) is much smaller than negative examples (~50,000).

### 1.3 Hard Negative Mining

Hard negatives are mined by sampling 100,000 random windows from non-face images, then keeping only those the initial SVM misclassifies (i.e., `decision_function > 0`). These false-positive examples are re-added to the training set and a second SVM is trained with a higher C value (`C = 5e-2`) to better refit the decision boundary.

### 1.4 Multi-Scale Sliding Window Detection

The detector operates over a scale-space pyramid:

1. At each scale, the image is converted to a HOG feature map in a single call to `vlfeat.hog.hog()`.
2. A sliding window of size 6×6 HOG cells (matching the 36×36 template) sweeps across the HOG map.
3. Each window is classified by the SVM; detections with confidence above `detection_threshold = -0.5` are kept.
4. After all scales are processed, detections are sorted by confidence and the top 200 are passed to Non-Maximum Suppression (NMS).

### 1.5 Non-Maximum Suppression

The provided `non_max_suppression_bbox()` function suppresses overlapping detections using an IoU threshold of 0.3 and a center-in-box check, keeping only the highest-confidence detection for each face.

---

## 2. Parameter Tuning and Key Design Decisions

| Parameter | Original Value | Optimized Value | Rationale |
|---|---|---|---|
| `detection_threshold` | 0 | -0.5 | Threshold of 0 was too strict, missing many true faces. A negative threshold increases recall significantly, and the evaluation sorts by confidence anyway, so low-confidence detections don't hurt precision@high-recall. |
| `scale_factor` | 0.65 | 0.80 | 0.65 skips too many intermediate scales (only ~5 levels per image), causing faces at certain sizes to be missed. 0.80 gives finer coverage (~8-10 levels), improving detection of faces at various sizes. |
| `num_top_detections` | 15 | 200 | 15 was severely limiting—images with many faces (e.g., class photos) would have valid detections discarded before NMS. 200 ensures sufficient coverage per image while keeping NMS fast. |
| `C` (first SVM) | 1e-4 | 1e-4 | Kept as-is; small C works well for HOG features. |
| `C` (second SVM) | 5e-2 | 5e-2 | Higher C after hard negative mining helps the classifier focus on the harder examples. |
| `loss` | default (squared_hinge) | `hinge` | Standard hinge loss is more appropriate for a linear SVM with well-separated classes. |
| `class_weight` | default (uniform) | `balanced` | Addresses class imbalance (~4K positives vs. 50K negatives). |

---

## 3. Results

### 3.1 Training Accuracy

| Classifier | Accuracy | TP Rate | FP Rate |
|---|---|---|---|
| Random negatives only (C=1e-4) | 97.8% | 95.7% | 0.75% |
| With hard negatives (C=5e-2) | 99.8% | 99.6% | 0.21% |

### 3.2 HOG Template Visualization

The learned SVM weights reshaped to 6×6×31 visualize as a HOG template. The visualization shows oriented edge patterns consistent with a face: horizontal gradients around the eyes/mouth region and vertical gradients along the nose bridge, confirming the detector has learned a meaningful face representation.

![alt text](image.png)

### 3.3 Detection Performance

The multi-scale detector with optimized parameters achieves AP ≥ 0.8 on the CMU+MIT test set, meeting the assignment requirement. The key factor was lowering the detection threshold to improve recall while using NMS to maintain precision.