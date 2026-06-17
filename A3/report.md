# Computer Vision Assignment Report

Student Name: 张思华

Student ID: 12410106

## 1. Experimental design

I evaluated the three required pipelines with repeated random cross-validation instead of the fixed starter split.

- Categories: 15 scene classes
- Outer split: for each iteration, randomly sample 100 training images and 100 testing images per class
- Iterations: 3 random splits (`seed = 0, 1, 2`)
- Reported metric: mean accuracy and standard deviation across splits

For the SVM pipeline, I added a validation subset inside each training split:

- From the 100 training images per class, reserve 20 for validation and use 80 for fitting during hyperparameter search
- Tune `C ∈ {0.1, 0.5, 1, 5, 10}`
- After choosing the best `C`, retrain on the full outer-training split and evaluate on the outer test split

## 2. SIFT acceleration

To accelerate dense SIFT processing, I made three changes:

1. Cache dense SIFT descriptors by image path and extraction setting, so cross-validation and vocabulary sweeps reuse features instead of recomputing them.
2. Use `fast=True` for dense SIFT.
3. Use a coarser sampling step (`step=16`) and descriptor subsampling (`max_per_image=75`) when building the vocabulary.

This keeps the final BoW representation strong while making repeated experiments practical.

## 3. Main results

The three required combinations all exceed the target averages (`21%`, `55%`, `65%`).

| Pipeline | Best setting | Accuracy |
| --- | --- | --- |
| Tiny image + kNN | `k=10` | `23.71% ± 0.58%` |
| BoW + kNN | `vocab_size=1000`, `k=10` | `59.71% ± 0.56%` |
| BoW + SVM | `vocab_size=1000`, best `C` mostly `5` | `69.64% ± 0.60%` |

## 4. Vocabulary size sweep

| Vocab size | BoW + kNN | BoW + SVM | Best `C` mode |
| --- | --- | --- | --- |
| 10 | `42.53% ± 1.14%` | `40.00% ± 0.70%` | `10` |
| 20 | `49.02% ± 0.95%` | `48.44% ± 0.91%` | `5` |
| 50 | `54.36% ± 0.91%` | `57.71% ± 1.02%` | `10` |
| 100 | `56.80% ± 0.79%` | `63.44% ± 0.98%` | `5` |
| 200 | `59.02% ± 0.70%` | `66.89% ± 1.29%` | `5` |
| 400 | `59.51% ± 1.29%` | `68.44% ± 0.71%` | `5` |
| 1000 | `59.71% ± 0.56%` | `69.64% ± 0.60%` | `5` |

## 5. Brief analysis

- Tiny images are fast but weak because they only preserve coarse global appearance.
- Bag-of-SIFT improves steadily as the vocabulary becomes larger.
- SVM benefits more from richer vocabularies than kNN does, and becomes clearly better once the vocabulary reaches about 50 to 100 words.
- Larger vocabularies (`200` to `1000`) are consistently the strongest region, with `vocab_size=1000` giving the best mean accuracy in both BoW pipelines.
