"""
Build a three-frame shuttle dataset from an exported one.

Each exported image becomes a stack of frames t - 2g, t - g and t of its clip
(see sokil.motion), so the detector sees motion as well as appearance.

The export holds only the labelled frames, so the two earlier frames of each
stack are read from where the export came from:

* VideoFrames: a folder of videos, each named like its clip.
  The frame rate is each video's own.
* ImageFrames: a dataset that comes as images, prepared by tools/datasets
  (its points.csv maps clip and frame number to an image).
  The frame rate is the one its source.yaml states.

Exported images are named <clip>_<frame:06d>.jpg, the frame being the number
in the source the clip came from.

The spacing is a time. Each training image draws one from a range and
converts it at its source's frame rate, so footage at different rates shows
trails of the same range of lengths and the model does not learn one camera's.
Validation and test use one fixed spacing, the one to run the weights at.
Nobody picks them: they follow from the frame rates of all the footage in the
dataset (sokil.motion.Spacing.for_frame_rates).

motion.yaml beside the combined data.yaml records the spacings and, per
source, how it was stacked (its export and where its frames came from). A new
source whose frame rate changes the spacings rebuilds the others from those
records, so every source is always validated at the same spacing. Weights
trained on the dataset find motion.yaml through their data.yaml, so
inference needs no setting either.

Each source is written to <out>/<name>/ with its own data.yaml, and the
combined <out>/data.yaml lists every source present, with train_overrides.yaml
beside it (colour augmentation off: hue and saturation shifts would mix the
frames).
"""

import csv
import logging
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import yaml

from sokil.motion import MOTION_FILE, Spacing, gap_frames, stack, stack_indices

logger = logging.getLogger(__name__)

SPLITS = ("train", "valid", "test")
JPEG_QUALITY = 95

# Hue and saturation shifts treat the channels as colour and would mix the
# frames; even a brightness-only shift goes through HSV and back, which bends
# the differences between channels. With three grey frames there is no colour
# to augment anyway.
OVERRIDES = {"hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "bgr": 0.0}


@dataclass(frozen=True)
class Sample:
    split: str
    image: Path  # the exported image
    label: Path
    clip: str
    frames: tuple[int, int, int]  # source frame numbers, oldest first
    gap: int
    spacing_ms: float  # what the gap is at this source's rate


def exported_frame(image: Path) -> tuple[str, int]:
    """clip_000123.jpg -> (clip, 123)."""
    clip, index = image.stem.rsplit("_", 1)
    return clip, int(index)


class VideoFrames:
    """Frames read from the recordings an export's clips were cut from."""

    def __init__(self, videos: Path):
        self.path = Path(videos)
        self.videos = {path.stem: path for path in sorted(self.path.glob("*.mp4"))}
        self.by_recording = defaultdict(list)
        for stem, path in self.videos.items():
            if key := self.recording_key(stem):
                self.by_recording[key].append(path)
        self._fps: dict[str, float] = {}

    @staticmethod
    def recording_key(name: str) -> str | None:
        """A name from its YYYYMMDD_HHMMSS timestamp on, if it has one."""
        match = re.search(r"\d{8}_\d{6}.*$", name)
        return match.group() if match else None

    def video(self, clip: str) -> Path:
        """The video named like the clip, or the only one of the same recording."""
        if clip in self.videos:
            return self.videos[clip]
        # a video renamed in front of its timestamp is still the same recording
        matches = self.by_recording.get(self.recording_key(clip), [])
        if len(matches) == 1:
            return matches[0]
        problem = "Several videos match" if matches else "No video for"
        raise FileNotFoundError(f"{problem} clip {clip} in {self.path}")

    def fps(self, clip: str) -> float:
        if clip not in self._fps:
            capture = cv2.VideoCapture(str(self.video(clip)))
            self._fps[clip] = capture.get(cv2.CAP_PROP_FPS)
            capture.release()
        return self._fps[clip]

    def read(self, clip: str, wanted: set[int]) -> dict:
        video = self.video(clip)
        frames, capture, index, last = {}, cv2.VideoCapture(str(video)), 0, max(wanted)
        try:
            while index <= last:
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"{video.name} ends at frame {index}, need {last}")
                if index in wanted:
                    frames[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                index += 1
        finally:
            capture.release()
        return frames


class ImageFrames:
    """Frames of a dataset that comes as images, described by its source.yaml."""

    def __init__(self, source_yaml: Path):
        self.path = Path(source_yaml)
        source = yaml.safe_load(Path(source_yaml).read_text())
        self.root = Path(source["frames_dir"])
        self._fps = float(source["fps"])
        self.images: dict[tuple[str, int], Path] = {}

        with open(self.root / "points.csv", newline="") as f:
            for row in csv.DictReader(f):
                self.images[row["clip_id"], int(row["frame"])] = row["image"]

    def fps(self, clip: str) -> float:
        return self._fps

    def read(self, clip: str, wanted: set[int]) -> dict:
        frames = {}
        for index in wanted:
            image = self.images.get((clip, index))
            if image is None:
                raise FileNotFoundError(f"No frame {index} of {clip} in points.csv")
            frames[index] = cv2.imread(str(self.root / image), cv2.IMREAD_GRAYSCALE)
            if frames[index] is None:
                raise FileNotFoundError(f"Cannot read {self.root / image}")
        return frames


def frames_from(path: Path) -> VideoFrames | ImageFrames:
    """The full footage at a path: a folder of videos, or a source.yaml."""
    path = Path(path)
    if path.is_dir():
        return VideoFrames(path)
    if path.is_file() and path.suffix in (".yaml", ".yml"):
        return ImageFrames(path)
    raise ValueError(
        f"Cannot read frames from {path}: give a folder of videos, or the "
        "source.yaml of a dataset that comes as images"
    )


def exported_clips(export: Path) -> set[str]:
    return {
        exported_frame(image)[0]
        for split in SPLITS
        for image in (export / "images" / split).glob("*.jpg")
    }


def frame_rates(export: Path, source) -> list[float]:
    """The frame rate of every clip in an export."""
    return [source.fps(clip) for clip in sorted(exported_clips(export))]


def plan(export: Path, source, spacing: Spacing, rng: random.Random):
    """The samples of every exported image, by clip."""
    clips = defaultdict(list)
    for split in SPLITS:
        for image in sorted((export / "images" / split).glob("*.jpg")):
            clip, index = exported_frame(image)
            wanted = (
                rng.uniform(*spacing.train_range_ms)
                if split == "train"
                else spacing.eval_ms
            )
            fps = source.fps(clip)
            gap = gap_frames(wanted, fps)
            clips[clip].append(
                Sample(
                    split=split,
                    image=image,
                    label=export / "labels" / split / f"{image.stem}.txt",
                    clip=clip,
                    frames=stack_indices(index, gap),
                    gap=gap,
                    spacing_ms=round(gap * 1000 / fps, 1),
                )
            )
    return clips


def stack_source(
    name: str, export: Path, source, out: Path, spacing: Spacing, seed: int
) -> Counter:
    """Write <out>/<name>/ from one export at these spacings."""
    target = out / name
    if target.exists():
        shutil.rmtree(target)

    stats = Counter()
    for clip, samples in plan(export, source, spacing, random.Random(seed)).items():
        frames = source.read(clip, {i for sample in samples for i in sample.frames})
        for sample in samples:
            images = target / "images" / sample.split
            labels = target / "labels" / sample.split
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(images / sample.image.name),
                stack(*(frames[i] for i in sample.frames)),
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
            )
            if sample.label.exists():
                shutil.copy2(sample.label, labels / sample.label.name)
            stats[sample.split, sample.spacing_ms] += 1

    write_data_yaml(target / "data.yaml", [target])
    return stats


def build(
    name: str, export: Path, source, out: Path, seed: int = 0
) -> tuple[Spacing, dict[str, Counter]]:
    """
    Stack one export into <out>/<name>/, at spacings derived from the frame
    rates of every source in the dataset.

    When this source changes them, every other source is rebuilt from its
    record in motion.yaml, so that all are validated at the same spacing.

    :returns: the spacings, and per source stacked by this call the images
        written by (split, actual spacing in ms).
    """
    recorded = _read_records(out)
    unknown = sorted(
        folder.parent.name
        for folder in out.glob("*/data.yaml")
        if folder.parent.name not in recorded["sources"] and folder.parent.name != name
    )
    if unknown:
        raise ValueError(
            f"{out} holds {', '.join(unknown)} with no record in {MOTION_FILE} of how "
            "it was built, so it could not be rebuilt if the frame spacing changes; "
            "add every source to a new --out"
        )
    records = {other: r for other, r in recorded["sources"].items() if other != name}
    records[name] = {
        "export": str(export),
        "frames_from": str(source.path),
        "seed": seed,
    }

    sources = {
        other: (source if other == name else frames_from(record["frames_from"]))
        for other, record in records.items()
    }
    rates = {
        other: frame_rates(Path(record["export"]), sources[other])
        for other, record in records.items()
    }
    spacing = Spacing.for_frame_rates(
        rate for values in rates.values() for rate in values
    )

    previous = recorded["spacing"]
    to_stack = [name] if spacing.same_as(previous) else list(records)
    if previous is not None and not spacing.same_as(previous):
        logger.warning(
            "%s changes the frame spacing from %s to %s; rebuilding %s",
            name,
            _describe(previous),
            _describe(spacing),
            ", ".join(other for other in records if other != name) or "nothing",
        )

    stats = {
        other: stack_source(
            other,
            Path(records[other]["export"]),
            sources[other],
            out,
            spacing,
            records[other].get("seed", 0),
        )
        for other in to_stack
    }

    for other, values in rates.items():
        records[other]["frame_rates"] = [round(min(values), 3), round(max(values), 3)]
    (out / MOTION_FILE).write_text(
        yaml.safe_dump(
            {
                "frame_spacing_ms": spacing.eval_ms,
                "frame_spacing_range_ms": list(spacing.train_range_ms),
                "sources": records,
            },
            sort_keys=False,
        )
    )
    write_combined(out)
    return spacing, stats


def _describe(spacing: Spacing) -> str:
    text = f"{spacing.eval_ms:g} ms"
    if spacing.train_range_ms is not None:
        low, high = spacing.train_range_ms
        text += f" (training {low:g}-{high:g} ms)"
    return text


def _read_records(out: Path) -> dict:
    from sokil.motion import read_spacing

    path = out / MOTION_FILE
    recorded = yaml.safe_load(path.read_text()) if path.is_file() else {}
    return {
        "spacing": read_spacing(out),
        "sources": (recorded or {}).get("sources") or {},
    }


def write_combined(out: Path) -> None:
    """The data.yaml over every source in <out>, and the training overrides."""
    sources = sorted(path.parent for path in out.glob("*/data.yaml"))
    write_data_yaml(out / "data.yaml", sources)
    (out / "train_overrides.yaml").write_text(yaml.safe_dump(OVERRIDES))


def write_data_yaml(path: Path, sources: list[Path]) -> None:
    def dirs(split):
        return [
            str((source / "images" / split).resolve())
            for source in sources
            if (source / "images" / split).is_dir()
        ]

    path.write_text(
        yaml.safe_dump(
            {
                "train": dirs("train"),
                "val": dirs("valid"),
                "test": dirs("test"),
                "nc": 1,
                "names": {0: "Shuttlecock"},
            },
            sort_keys=False,
        )
    )
