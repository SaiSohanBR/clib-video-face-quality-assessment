# CLIB-FIQA: Face Image Quality Assessment with Video Face Clustering

A PyTorch notebook that trains a CLIP-based face image quality assessment (FIQA) model in the style of **CLIB-FIQA**, evaluates it on the LFW face dataset, and then applies the same idea to a video: it extracts frames, detects and clusters faces by identity, and picks the best-quality frame for each person.

## Table of Contents

- [Overview](#overview)
- [Pipeline](#pipeline)
- [Method](#method)
- [Inputs and Outputs](#inputs-and-outputs)
- [Results](#results)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Known Issues and Limitations](#known-issues-and-limitations)
- [Possible Improvements](#possible-improvements)

## Overview

Face recognition accuracy depends heavily on image quality. This notebook:

1. Annotates LFW images with quality factors (blur, pose, occlusion, expression, lighting).
2. Builds pseudo ground-truth quality labels from ArcFace embeddings (a CR-FIQA-style class-center ratio).
3. Trains a lightweight model on top of a frozen CLIP RN50 image encoder to predict a quality score.
4. Evaluates the scores with an Error-vs-Reject Curve (EVRC) at a fixed False Match Rate.
5. Runs a video demo: frame extraction, face encoding, DBSCAN identity clustering, and best-frame selection per person.

## Pipeline

**Part 1: Training and evaluation on LFW**

1. **Setup** — install CLIP, InsightFace, and ONNX Runtime; set seeds and a central `CFG` config dictionary.
2. **Data** — upload `lfw_funneled.zip` and download `pairs.txt`.
3. **Factor annotation** — heuristic labels for blur (Laplacian variance), pose (left/right brightness asymmetry as a yaw proxy), lighting (mean/std intensity), occlusion (edge density), and expression (mouth-region variance).
4. **ArcFace embeddings** — extract 512-d normalized embeddings with InsightFace `buffalo_l`.
5. **Quality anchors** — for each image, compute the ratio of its similarity to its own identity center vs. the nearest other center, then percentile-normalize to [0, 1].
6. **Soft labels** — map each scalar quality to a distribution over five levels (`bad`, `poor`, `fair`, `good`, `perfect`) with anchors at 0.1, 0.3, 0.5, 0.7, 0.9.
7. **Training** — two stages (see below), 90/10 train/validation split.
8. **Inference and evaluation** — predict quality scores, build genuine/imposter pairs from LFW `pairs.txt`, and compute EVRC, pAUC, and AUC.
9. **Visualization** — training loss curves, the EVRC plot, and quality score distributions (NQF vs. M-F vs. C-C).

**Part 2: Video demo**

1. **Frame extraction** — roughly one frame per second from `Footage.mp4`, resized to fit within 500 px tall and 700 px wide.
2. **Face encoding** — `face_recognition` (HOG detector) produces a 128-d encoding and bounding box per detected face.
3. **Identity clustering** — DBSCAN (`eps=0.5`) groups encodings into persons; noise is labeled `-1`.
4. **Quality scoring and best frame** — compute a quality score per cluster and keep the highest-scoring frame for each person, drawn with its face box.

## Method

The model keeps CLIP RN50 **frozen** and trains small heads on top of its normalized image features (about 294k trainable parameters):

| Component | Description |
| --- | --- |
| Quality head | MLP (1024 → 256 → 5) predicting a distribution over the five quality levels |
| Factor heads | One linear head each for blur (3), pose (3), occlusion (2), expression (2), and lighting (2) |
| Factor MLP | Combines the joint factor distribution (3×3×2×2×2 = 72) into a merged 5-level quality distribution |
| Confidence | A divergence between the quality distribution and the merged factor distribution, turned into a confidence value ρ |

The final quality score is the expected value of the predicted quality distribution over the anchors.

**Training stages**

- **Stage 1 — joint learning (5 epochs):** loss = focal loss on the five factor marginals + `lambda_bal` × EMD loss against the fixed soft quality label.
- **Stage 2 — confidence-calibrated refinement (20 epochs):** the same loss, but the softness of the target quality distribution is scaled per sample by the confidence ρ.

**Key hyperparameters** (`CFG`): `beta=32`, `lambda_bal=10`, `gamma_focal=2`, `epsilon=0.5`, learning rate `1e-5`, weight decay `1e-3`, batch size 64, AdamW with cosine annealing.

**Evaluation settings:** FMR = 1e-3, pAUC bound 0.30, AUC bound 0.95. Lower pAUC/AUC is better.

## Inputs and Outputs

**Inputs (you provide; none are included in this repo)**

| File | Used for |
| --- | --- |
| `lfw_funneled.zip` | LFW images (uploaded through the Colab file picker) |
| `Footage.mp4` | Any video with visible faces for the demo, expected at `/content/Footage.mp4` |
| `pairs.txt` | LFW verification pairs; downloaded automatically if missing |

**Outputs (generated when you run the notebook; not committed to the repo)**

| Path | Contents |
| --- | --- |
| `checkpoints/clib_fiqa_stage1.pt`, `clib_fiqa_final.pt` | Model weights after each stage |
| `results/training_loss.png` | Stage 1 and Stage 2 loss curves |
| `results/clib_fiqa_scores.npy` | Predicted quality score per image |
| `results/EVRC_LFW_CLIBFIQA_ArcFace.png` | Error-vs-reject curve |
| `results/quality_distributions_fig5.png` | Distribution and scatter comparison of NQF, M-F, and C-C scores |
| `results/best_person_<id>.png` | Best frame per detected person in the video |
| `lfw_annotations.npy`, `lfw_arcface_embeddings.npy`, `lfw_cr_fiqa_anchors.npy`, `face_encodings.pickle` | Cached intermediate results |

## Results

Numbers below come from the run saved in the notebook's cell outputs (Colab, T4 GPU). Since no result files are committed, open the notebook on GitHub to see the saved plots, or re-run it to regenerate them.

| Item | Value |
| --- | --- |
| LFW images used / embedded by ArcFace | 1,167 / 1,161 (87 identities) |
| Train / validation split | 1,044 / 117 |
| Evaluation pairs (genuine / imposter) | 136 / 137 |
| Mean ArcFace similarity (genuine / imposter) | 0.628 / 0.005 |
| **pAUC (↓) / AUC (↓)** | **0.448 / 0.903** |
| Video: frames extracted | 51 (from 1,596 frames at 30 fps) |
| Video: faces detected / persons found | 186 / 4 |

Training loss decreased only slightly (total loss about 13.07 → 12.80, EMD about 1.276 → 1.251), so read the metrics below together with the limitations section.

## Getting Started

### Prerequisites

- Google Colab with a GPU runtime (the notebook uses `google.colab.files` and `/content/` paths), or a local setup adapted as described below
- NumPy 2.0 or newer (the evaluation uses `np.trapezoid`)

### Installation

The notebook installs most dependencies in its first cell. To install manually:

```bash
pip install git+https://github.com/openai/CLIP.git
pip install torch torchvision insightface onnxruntime face_recognition
pip install opencv-python scikit-learn scipy pandas matplotlib tqdm pillow
```

`face_recognition` depends on `dlib`, which needs CMake and a C++ compiler to build. For GPU-accelerated InsightFace, install `onnxruntime-gpu` instead of `onnxruntime`.

### Running on Colab

1. Open `CLIB_VIDEO.ipynb` in Colab and select a GPU runtime.
2. Run Part 1 in order. When prompted, upload `lfw_funneled.zip`.
3. Upload your video to `/content/Footage.mp4`.
4. Run Part 2 (starting from the second install cell) to extract frames, cluster faces, and view the best frame per person.

### Running locally

- Remove or replace the `files.upload()` cell and place the LFW folder where `CFG["lfw_root"]` points.
- Change the hard-coded `/content/...` paths in `CFG` (`lfw_root`, `pairs_file`, `video_path`, `frames_dir`).

## Repository Structure

```
.
├── CLIB_VIDEO.ipynb      # Training, evaluation, and video demo
└── README.md
```

This repository contains only the notebook. Model checkpoints, result plots, cached embeddings, the LFW dataset, and the demo video are **not included**. The `checkpoints/` and `results/` folders and the cache files listed above are created when you run the notebook. The plots and printed metrics from the author's run are saved inside the notebook's cell outputs, so you can view them directly on GitHub without re-running anything.

## Known Issues and Limitations

Worth knowing before drawing conclusions from the results.

- **Predicted scores are almost constant.** Across all images the scores range only from about 0.484 to 0.497 (std about 0.003). The model is barely discriminating between high- and low-quality faces, which is consistent with the small drop in training loss.
- **EVRC results are unreliable.** The curve is non-monotonic and FNMR falls to exactly 0 at 65% rejection and above, because only about 48 or fewer pairs remain and the FMR = 1e-3 threshold is estimated from very few imposter pairs. There is also no baseline method in the notebook to compare against.
- **Small and non-standard evaluation set.** Only 1,167 LFW images (87 identities) and about 273 pairs are used, and evaluation scores are computed on all images, including those used for training.
- **Weak split.** The 90/10 split follows file order rather than identity, so the same people appear in both sets.
- **The video demo does not use the trained model.** Frame paths are not in the LFW score dictionary, so cluster and best-frame scores fall back to an average of simple heuristics (blur, lighting, occlusion, expression, pose) computed on the **whole frame**, not the face crop. The plot titles still say "CLIB-FIQA Quality", and several persons share the same best frame and score for this reason.
- **Text prompts are not used.** The 360 CLIP text embeddings are computed but never enter the forward pass; predictions come from heads on image features only.
- **Heuristic factor labels are crude.** The thresholds label nearly every LFW image as `hazy` or `blurry` (677 hazy, 484 blurry, 6 clear), and the "yaw" is a brightness-asymmetry proxy rather than a real pose estimate.
- **Circular supervision and evaluation.** Quality targets and evaluation similarities both come from ArcFace.
- **InsightFace ran on CPU** in the saved run because `onnxruntime` (not the GPU build) was installed.
- **Stale and duplicated cells.** The setup/config cells appear twice, and there is a cell that deletes the cached pickle and a debug cell that prints evaluation details.

## Possible Improvements

- Use the CLIP text encoder (image-text similarity) as in the original CLIB-FIQA design.
- Use the full LFW dataset (or a larger one), split by identity, and evaluate on held-out images only.
- Score the cropped face rather than the whole frame in the video demo, and use the trained model there.
- Replace heuristic factor labels with real estimators for pose, blur, occlusion, and illumination.
- Compare against baselines such as SER-FIQ, FaceQnet, or CR-FIQA, and report EVRC at several FMR values.
- Normalize `CFG` paths with environment variables so the notebook runs outside Colab.

## Acknowledgements

- Models and libraries: OpenAI CLIP, InsightFace (ArcFace, `buffalo_l`), `face_recognition`/dlib, PyTorch, scikit-learn, OpenCV
- Data: [Labeled Faces in the Wild (LFW)](http://vis-www.cs.umass.edu/lfw/)
