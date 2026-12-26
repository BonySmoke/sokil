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

An export holds only the labelled frames, so `--frames-from` says where to read the frames before them: a folder of videos, or the `source.yaml` of a dataset that comes as images.

The frame spacings are derived from the frame rates of all the footage in the dataset, so there is nothing to choose:

| Spacing | Rule | 120 + 190 fps footage |
|---|---|---|
| Shortest in training | 1 frame of the fastest camera | 5.3 ms |
| Longest in training | 2 frames of the slowest camera | 16.7 ms |
| Validation and inference | 1 frame of the slowest camera, the shortest every camera can produce | 8.3 ms |

They are recorded in `motion.yaml` beside the dataset, together with how each source was built. A source with a new frame rate can change them; the command then rebuilds the other sources itself, so all of them are validated at the same spacing. It prints the spacings each split actually got. The result lands in `training/motion/shuttle/datasets/`, with `train_overrides.yaml` turning colour augmentation off.

Trained weights remember their dataset, so `review` and `evaluate` read the spacing from its `motion.yaml` and convert it at each video's frame rate. They warn when a video's frame rate can't reach the range the model was trained on, e.g. a 30 fps video on a model trained up to 17 ms. `--frame-spacing-ms` overrides it, e.g. for weights copied away from their dataset. `sokil models pin` writes the spacing into `sokil/models.yaml` from the weights, so published weights carry it too.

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
    SHUTTLE_WEIGHTS=runs/detect/train/weights/best.pt \
    COURT_WEIGHTS=runs/segment/train/weights/best.pt
```

**Pin them in the manifest.** This computes the checksums and prints the
manifest entries:

```bash
uv run sokil models pin --tag models-2026-09-06 \
    --weights shuttle=runs/detect/train/weights/best.pt \
    --weights court=runs/segment/train/weights/best.pt
```

Paste the output into `sokil/models.yaml`, keeping its comments, and commit it.

## 6. Compile for an accelerator (optional)

See [accelerators.md](accelerators.md), e.g. to compile for Hailo.

## Versioning

`sokil/models.yaml` is the single source of truth for which weights a given
commit expects. Nothing discovers a version at runtime.

| Field | Meaning |
|---|---|
| `version` | Human-facing label, dated `YYYY-MM-DD`. Make sure to quote it so that YAML parses it as a string. |
| `release_tag` | The release carrying the asset, `models-<version>` by convention. |
| `asset` | The published file name. |
| `sha256` | The checksum. |
| `expects` | What the weights were trained to be fed: image size, grayscale, class names. |

## Model Precedence Order

1. Command line argument.
2. `SOKIL_MODELS_DIR`, if set.
3. The checkout's own `models/` directory — useful for trying weights you have just trained, before publishing anything.
4. The download cache, keyed by version.
5. Otherwise the pinned release is downloaded. If that fails, the run fails.

```bash
uv run sokil models path     # reports what each model currently resolves to
uv run sokil models download # pre-fetches all models
```
