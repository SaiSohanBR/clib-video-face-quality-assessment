# CLIB-FIQA: Face Image Quality Assessment on LFW and Video

`CLIB_VIDEO.ipynb` is a Google Colab notebook with two parts:

1. **Quality model:** trains a face image quality assessment (FIQA) model on frozen CLIP features, inspired by CLIB-FIQA, and evaluates it on a subset of LFW.
2. **Video analysis:** samples frames from a video, groups the detected faces by person, and picks a best frame for each person.

> **Note:** Part 2 does not currently use the model trained in Part 1. It scores frames with handcrafted image statistics. See [Known limitations](#known-limitations).

## Pipeline

### Part 1: training and evaluation

1. **Pseudo-labels.** OpenCV heuristics label each image for blur, pose, occlusion, expression and lighting.
2. **Quality targets.** InsightFace (`buffalo_l`) ArcFace embeddings are compared with identity centres. The ratio of own-identity similarity to nearest-other similarity is rescaled to 0–1, in the spirit of CR-FIQA.
3. **Model.** A frozen CLIP RN50 image encoder feeds a 5-level quality head (bad, poor, fair, good, perfect) and five factor heads. About 294k parameters are trainable.
4. **Stage 1 (5 epochs).** Focal loss on the factors plus Earth Mover’s Distance (EMD) loss on the quality distribution.
5. **Stage 2 (20 epochs).** The soft quality labels are sharpened or softened according to a confidence value.
6. **Evaluation.** Error-versus-reject curve: false non-match rate (FNMR) as low-quality pairs are discarded, at a false match rate (FMR) of 0.001.

The predicted score is the expected value of the quality distribution over the anchors 0.1, 0.3, 0.5, 0.7 and 0.9.

### Part 2: video

1. Saves every 31st frame of a 30 fps video (about one per second), resized to at most 700 × 500.
2. Detects and encodes faces with `face_recognition` (HOG detector).
3. Clusters the encodings with DBSCAN (`eps=0.5`, default `min_samples=5`).
4. Scores the frames, then shows the highest-scoring one for each person with the face boxed.

## Requirements

- Google Colab (the notebook uses `google.colab.files`), GPU runtime recommended (saved run: T4)
- Python 3.12 in the saved run
- PyTorch, torchvision, [OpenAI CLIP](https://github.com/openai/CLIP)
- `insightface`, `onnxruntime`, `face_recognition`, `scikit-learn`
- OpenCV, NumPy 2.0 or later, pandas, SciPy, Matplotlib, Pillow, tqdm

The notebook installs CLIP, InsightFace, ONNX Runtime, `face_recognition` and scikit-learn itself. It installs the CPU build of ONNX Runtime, so ArcFace embedding extraction runs on the CPU.

## Input data

| Input | Where it goes | Notes |
|---|---|---|
| `lfw_funneled.zip` | Upload when the notebook prompts | Layout: `lfw_funneled/<Name>/<Name>_0001.jpg` |
| `pairs.txt` | `/content/lfw_funneled/pairs.txt` | Downloaded automatically; upload manually if that fails |
| `Footage.mp4` | `/content/Footage.mp4` | Upload manually before running Part 2 |

The data is not included with the notebook.

## How to run

1. Open `CLIB_VIDEO.ipynb` in Colab and select **Runtime → Change runtime type → GPU**.
2. Run the cells in order, uploading the LFW ZIP when asked.
3. Upload `Footage.mp4` to `/content/` before the video cells.

Annotations, embeddings, quality targets and face encodings are cached to disk. Delete the cache files after changing the data. The face encoding cache is deleted automatically by one of the cells.

**Warning:** `/content/Frames` is erased and recreated each time frames are extracted.

## Main settings

Settings live in the `CFG` dictionary, which is redefined at the start of Part 2.

| Setting | Value |
|---|---|
| Batch size | 64 |
| Learning rate / weight decay | 1e-5 / 1e-3 (AdamW, cosine schedule) |
| Epochs (stage 1 / stage 2) | 5 / 20 |
| `beta` (soft label sharpness) | 32 |
| `lambda_bal` (EMD weight) | 10 |
| `gamma_focal` | 2 |
| Random seed | 42 |

## Outputs

| Path | Contents |
|---|---|
| `checkpoints/clib_fiqa_stage1.pt`, `clib_fiqa_final.pt` | Model weights |
| `results/clib_fiqa_scores.npy` | Predicted LFW quality scores |
| `results/training_loss.png` | Loss curves |
| `results/EVRC_LFW_CLIBFIQA_ArcFace.png` | Error-versus-reject curve |
| `results/quality_distributions_fig5.png` | Score distributions |
| `results/best_person_<id>.png` | Best frame for each person |

## Results from the saved run

**LFW subset**

| Measure | Value |
|---|---|
| Images / identities | 1,167 / 87 |
| Images with ArcFace embeddings | 1,161 |
| Training / validation split | 1,044 / 117 |
| Genuine / impostor pairs evaluated | 136 / 137 |
| FNMR with nothing rejected | 0.0147 |
| pAUC, 0–30% rejected (area × 100, lower is better) | 0.448 |
| AUC, 0–95% rejected (area × 100, lower is better) | 0.903 |
| Predicted score range | 0.484–0.497 (std 0.0027) |

**Video:** 1,596 frames gave 51 sampled frames, 186 face detections and 4 identities.

These numbers show that the pipeline runs. They are not evidence that the model ranks image quality well (see below).

## Known limitations

- **The video scores are not model predictions.** Scores are looked up by LFW file path, so video frames never match and fall back to a heuristic average. The plot titles still say “CLIB-FIQA Quality”.
- **Video scores describe the whole frame, not the face.** People in the same frame get the same score.
- **The model output is nearly constant.** All predictions fall between 0.484 and 0.497, and training loss changes very little.
- **Text prompts are not used in prediction.** The 360 prompts are encoded, but the forward pass uses only image features and linear or MLP heads.
- **The factor MLP is never trained.** It receives no gradient, so the Stage 2 confidence value and the “M-F” scores come from random weights.
- **The evaluation is small.** An FMR of 0.001 cannot be measured reliably with 137 impostor pairs.
- **The evaluation is not held out.** It includes training images, and the validation split is never used.
- **Factor labels are rough heuristics.** For example, only 6 images were labelled “clear”, and pose is estimated from left–right brightness difference.

## References

- Ou et al., *CLIB-FIQA: Face Image Quality Assessment with Confidence Calibration*, CVPR 2024
- Boutros et al., *CR-FIQA: Face Image Quality Assessment by Learning Sample Relative Classifiability*, CVPR 2023
