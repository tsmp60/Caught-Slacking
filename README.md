# Caught Slacking — Week 2 CPU-first research baseline (feature v2)

This repository is a **local research/training scaffold**, not a finished Haggle submission adapter. The competition page currently says shipping opens soon and that the runtime/interface details will come with shipping. When Hack Club publishes the actual runner contract, adapt `predict.py` to that exact interface rather than guessing it.

## What is included

- `extract_features.py`: downloads a chosen subset of the provided `video_url` files and extracts spatial screen descriptors at 1–4 FPS using FFmpeg. FFmpeg can come from the system or the `imageio-ffmpeg` wheel.
- `train.py`: the primary CPU-first LightGBM temporal baseline, trained on fractional time-bin labels with person-grouped OOF predictions and decoder tuning against Haggle's duration-weighted F1.
- `validate_nested.py`: nested person-grouped validation; calibrates the interval decoder using only inner-fold people, then evaluates on untouched outer-fold people.
- `train_tcn.py`: optional MS-TCN-inspired experiment, trained from random initialization. It is forced to batch one video at a time so variable-length padding does not change the temporal boundary context.
- `predict.py` and `predict_tcn.py`: local JSON-in/JSON-out inference scripts. They are **not** claimed to match the unpublished Haggle ship API.
- `audit_dataset.py`: re-checks the training metadata statistics.
- `benchmark_runtime.py`: measures local video decoding/feature extraction throughput and estimates hidden-set runtime from a duration-scaled projection.
- `RUNTIME_REVIEW.md`: what the official Week 2 page does and does not publish about the runner.
- `MODEL_DECISION.md`: why LightGBM is the current primary candidate and what evidence is still missing.

No pretrained visual checkpoints, external datasets, OCR model weights, web lookups or person-identification features are used. The current rules say to use only the data on the competition Data page, so this project takes the conservative interpretation and trains all learned weights from scratch using only the supplied timelapse videos and labels.

## Setup on Linux Mint

Install FFmpeg first:

```bash
sudo apt update
sudo apt install ffmpeg
```

Create a virtual environment (do not install packages into the system Python):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the PyTorch temporal model, use:

```bash
python -m pip install -r requirements-tcn.txt
```

Put the provided `train.json` at `data/train.json`. Do not add the JSON or downloaded videos to Git. `.gitignore` excludes local datasets, caches and model artifacts.

## Step 1 — audit the labels

```bash
python audit_dataset.py --train-json data/train.json
```

## Step 2 — start with a few hundred videos

The official Data page recommends beginning with a few hundred because the full video collection is tens of gigabytes. This chooses a reproducible, approximately label-prevalence-preserving sample while rotating across people so one prolific contributor does not dominate the first subset:

```bash
python extract_features.py --train-json data/train.json --limit 300 --fps 1
```

It downloads only the selected records into `cache/videos/` and writes compressed features to `cache/features/`. Keep both folders private and out of the public repository.

If the video host cannot be reached from your network, the downloader records the failure; do not replace the URLs with scraped or third-party copies.

## Step 3 — train and validate the baseline

```bash
python train.py --train-json data/train.json --fps 1 --folds 4 --trees 700
```

For a more honest estimate, run nested validation. This requires more training runs, but the outer validation people are not used to tune the interval decoder:

```bash
python validate_nested.py --train-json data/train.json --fps 1 --outer-folds 4 --inner-folds 3 --trees 700
```

The primary candidate is the LightGBM model; the TCN is optional and should not be shipped unless it beats LightGBM on nested validation. The split is made at the **video/person level**, before frame rows are created. A person's videos cannot appear in both sides of a fold. The model learns fractional target coverage per sampled time bin, and training weights reflect the actual duration of each bin.

The printed OOF duration-F1 is a local cross-validation score, **not** a hidden leaderboard score.

## Step 4 — optional temporal-network experiment

```bash
python train_tcn.py --train-json data/train.json --fps 1 --folds 4 --epochs 12 --batch-size 1
```

This uses a multi-stage temporal convolution network inspired by MS-TCN. It is trained from random initialization and is an experiment only. It can be much slower than LightGBM on CPU. Batch size is fixed at 1 because different-length padded batches caused boundary-context mismatch in the earlier prototype. Keep it only if nested person-held-out validation shows a material gain and the real ship runner can execute it comfortably.

To compare fairly, run both models on the same cached videos, FPS, and folds. Do not assume the TCN is better merely because it is more sophisticated.

## Step 5 — scale up and test sampling rate

Once the pipeline works, process the full training set:

```bash
python extract_features.py --train-json data/train.json --limit 0 --fps 1
python train.py --train-json data/train.json --fps 1 --folds 4 --trees 700
python train_tcn.py --train-json data/train.json --fps 1 --folds 4 --epochs 12 --batch-size 1
```

Then test 2 FPS as a separate experiment (it creates separate cache filenames). The data audit shows a median annotated interval of about 2.15 seconds; 2 FPS may improve boundary resolution, but keep it only if validation and the runtime benchmark justify the extra work:

```bash
python extract_features.py --train-json data/train.json --limit 0 --fps 2
python train.py --train-json data/train.json --fps 2 --folds 4 --trees 700
python train_tcn.py --train-json data/train.json --fps 2 --folds 4 --epochs 12 --batch-size 1
```

One FPS is the cheaper starting point, not a claim that it is optimal. A substantial fraction of annotated intervals are shorter than one second, so compare 2 FPS using the exact grouped validation metric. Do not change FPS between training and inference.

## Local inference format

Create a private test JSON list containing `id`, `duration`, and either `video_url` or `video_path` for each item. For example:

```json
[
  {"id": "example-1", "duration": 42.5, "video_path": "private/test/example-1.mp4"}
]
```

For the LightGBM model:

```bash
python predict.py --input private/test.json --model-dir artifacts --output predictions.json
```

For the TCN model:

```bash
python predict_tcn.py --input private/test.json --model-dir artifacts_tcn --output predictions_tcn.json
```

Outputs are lists of `{ "id": ..., "segments": [[start, end], ...] }`. All intervals are clipped to the supplied video duration.

## Important validation rules

1. Never split frames or videos randomly. Split by `person`.
2. Use the official duration-weighted F1, not accuracy or event-count F1.
3. Tune threshold, gap merging, minimum interval and smoothing only from grouped out-of-fold predictions.
4. Report fold-to-fold variation, not only one pooled score.
5. Keep an experiment log. A change is an improvement only if it raises grouped OOF F1 consistently.
6. The data has one reviewer per video, so annotations are noisy. Do not interpret every very short boundary as perfectly objective ground truth.
7. The code intentionally does not use `person` as a model feature; it is used only for group splitting.

## Project and competition hygiene

- The official rules require Hackatime; code locally in VS Code with Hackatime enabled.
- Commit frequently (the overview says every 30 minutes; the Rules page says at least every 60 minutes and that every 30 is safer).
- Do not upload `train.json`, videos, or derived per-video feature caches to the public repository.
- Do not try to identify the people in the videos.
- Follow the final published `predict.py` contract and runtime/resource limits once shipping opens.

## Runtime benchmark before shipping

The Caught Slacking Week 2 pages do not yet publish the actual CPU/GPU, RAM, timeout or input contract. A general Haggle guide for the earlier tabular challenge mentions CPU-only/10 minutes, but that is not a confirmed Week 2 rule. Read `RUNTIME_REVIEW.md`.

After downloading a duration-stratified sample of videos, benchmark on the actual computer that you use for development:

```bash
python benchmark_runtime.py --train-json data/train.json --video-dir cache/videos --limit 100 --fps 1
python benchmark_runtime.py --train-json data/train.json --video-dir cache/videos --limit 100 --fps 2
```

This estimates video decode + feature extraction time. It is not the organizer's benchmark. The final prediction interface must be adapted to the exact Week 2 `predict.py` contract when published. The current JSON CLI is for local experiments only.

## Feature version 2

The v2 extractor preserves more screen layout than v1: 10x6 grayscale map, spatial HSV histograms, local texture/edge occupancy, spatial gradient histograms, global image statistics and frame-to-frame changes. `make_model_features` adds previous/next grayscale-map deltas and video position. This is still a hand-crafted visual representation, not a pretrained semantic encoder; evaluate it on real grouped validation before accepting it.
