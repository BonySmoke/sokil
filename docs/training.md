# Training and publishing models

Sokil uses two trained models:
- Shuttle detector
- Court segmenter

This document covers the process of training them and publishing.

## Lifecycle

```mermaid
flowchart LR
    footage[(Footage)] --> annotate[Annotate in CVAT]
    annotate --> export[Export a dataset]
    export --> train[Train]
    train --> evaluate[Evaluate]
    evaluate --> publish[Publish a release]
    publish --> pin[Pin in models.yaml]
```

## 1. Annotate

We use [CVAT](https://www.cvat.ai/) for annotation. To bring it up, run this:

```bash
make cvat-up
make cvat-superuser        # first time only
```

Then, create a task from your videos:

```bash
uv run sokil create-cvat-task --video-path clip.mp4 --model shuttle # run --help to see available options
```

See [../infra/README.md](../infra/README.md) for running CVAT itself.

## 2. Export a dataset

Once the tasks are marked complete in CVAT:

```bash
uv run sokil export-cvat-dataset --model shuttle
```

This pulls the completed tasks and writes a dataset under `training/<model>/`, splitting it into train, validation and test. Frames are converted to the expected model format, e.g. `grayscale`.

### Motion Shuttle Detector

Optionally, you can train a shuttle detector that sees motion by looking at multiple frames.

> [!NOTE]  
> A motion shuttle detector reads three grey frames stacked into one image: frames `t - 2g`, `t - g` and `t`.
> The time between the frames is the *frame spacing*, in milliseconds.
> It is converted to a frame gap at each video's frame rate, so footage at different rates shows trails of the same lengths.

Add each exported dataset, once per source:

```bash
uv run sokil create-motion-dataset training/shuttle/datasets --name own \
    --frames-from dataset/videos
uv run sokil create-motion-dataset training/pretrain/shuttle/datasets --name katowice \
    --frames-from tools/datasets/katowice/source.yaml
```

The frame spacings are derived from the frame rates of all the footage in the dataset.

Trained weights remember their dataset, so `review` and `evaluate` read the spacing from its `motion.yaml` and convert it at each video's frame rate.

## 3. Train

```bash
# single-frame detector
uv run sokil train-model --model shuttle
# motion detector
SOKIL_TRAINING_ROOT=training/motion uv run sokil train-model --model shuttle
```

Per-model defaults come from `sokil/training/training.yaml`.

## 4. Evaluate

For now, the evaluation dataset is not published. Therefore, the best you can do is run a review using the trained model.

```bash
uv run sokil review --video-path clip.mp4 --output-path new.mp4 \
    --shuttle-detector-model-path runs/detect/train8/weights/best.pt
```

---

> [!NOTE]  
> The following steps are for project maintainers.

## 5. Publish and pin

**Publish the release.** The weights are uploaded under the asset names the manifest expects:

```bash
make models-release MODELS_TAG=models-2026-09-06 \
    SHUTTLE_WEIGHTS=training/shuttle/models/train.pt \
    COURT_WEIGHTS=training/court/models/train.pt
```

**Commit the pin.** The command also updates `sokil/models.yaml` with the new release and checksums.
Review the change and commit it: from then on, this version of Sokil uses the new weights, while earlier versions keep theirs.

## 6. Compile for an accelerator (optional)

See [accelerators.md](accelerators.md), e.g. to compile for Hailo.

## Versioning

`sokil/models.yaml` is the single source of truth for which weights a given commit expects.

| Field | Meaning |
|---|---|
| `release_tag` | The release carrying the asset, `models-<YYYY-MM-DD>` by convention. |
| `asset` | The published file name. |
| `sha256` | The checksum. |
| `expects` | What the weights were trained to be fed: image size, grayscale, class names. |

## Model Precedence Order

1. Command line argument.
2. `SOKIL_MODELS_DIR`, if set.
3. The checkout's own `models/` directory — useful for trying weights you have just trained, before publishing anything.
4. The download cache, keyed by release.
5. Otherwise the pinned release is downloaded. If that fails, the run fails.

```bash
uv run sokil models path     # reports what each model currently resolves to
uv run sokil models download # pre-fetches all models
```
