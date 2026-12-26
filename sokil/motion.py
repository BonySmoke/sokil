"""
Three-frame stacks: the input of a shuttle detector that sees motion.

A stack is one image whose three channels are grey frames t - 2g, t - g and t
of the same video, in that order (BGR file order: Ultralytics reads the file
with cv2 and flips it to RGB, so inference hands the model the same BGR stack
to see what training saw). Anything still is identical in all three channels
and comes out grey; a moving shuttle leaves a three-step trail. The box marks
the shuttle in frame t, the newest.

The spacing between the frames is a time, frame_spacing_ms, not a frame count:
the trail's length depends on how much time passes, so footage at different
frame rates shows trails of the same lengths only if the gap g is converted at
each video's rate. Training (sokil.training.motion) and inference
(sokil.models.StackedShuttleDetector) both build stacks here, so the two
cannot drift apart.

Nobody chooses the spacing. Training derives it from the frame rates of its
footage (Spacing.for_frame_rates) and records it in motion.yaml beside the
dataset; inference reads it back through the weights (weights_spacing), and
each video's own frame rate turns it into a frame count.
"""

import logging
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

logger = logging.getLogger(__name__)

# Written beside a motion dataset's data.yaml. Its frame_spacing_ms and
# frame_spacing_range_ms mean the same as in sokil/models.yaml.
MOTION_FILE = "motion.yaml"


@dataclass(frozen=True)
class Spacing:
    """
    The frame spacings of a stacked dataset and of weights trained on it.

    :param eval_ms: the spacing validation used, so the one to run the weights
        at.
    :param train_range_ms: the range training drew from; a video whose frame
        rate cannot get inside it shows trails the weights never saw.
    """

    eval_ms: float
    train_range_ms: tuple[float, float] | None = None

    @classmethod
    def for_frame_rates(cls, frame_rates: Iterable[float]) -> "Spacing":
        """
        The spacings for footage at these frame rates.

        * shortest training spacing: one frame of the fastest camera, the
          shortest trail any of the footage can show;
        * longest: two frames of the slowest camera, so even it shows more
          than one trail length;
        * validation and inference: one frame of the slowest camera, the
          shortest spacing every camera can produce, so all of them are run
          at a trail they were trained on.
        """
        rates = [rate for rate in frame_rates if rate and rate > 0]
        if not rates:
            raise ValueError("No frame rates to derive a spacing from")
        fastest, slowest = max(rates), min(rates)
        return cls(
            eval_ms=round(1000 / slowest, 2),
            train_range_ms=(round(1000 / fastest, 2), round(2000 / slowest, 2)),
        )

    def same_as(self, other: "Spacing | None") -> bool:
        if other is None or other.train_range_ms is None:
            return False
        return abs(self.eval_ms - other.eval_ms) < 0.01 and all(
            abs(a - b) < 0.01
            for a, b in zip(self.train_range_ms, other.train_range_ms, strict=True)
        )


def read_spacing(dataset_dir: Path) -> Spacing | None:
    """The spacing recorded beside a stacked dataset, if it is one."""
    path = Path(dataset_dir) / MOTION_FILE
    if not path.is_file():
        return None
    recorded = yaml.safe_load(path.read_text()) or {}
    if "frame_spacing_ms" not in recorded:
        return None
    low_high = recorded.get("frame_spacing_range_ms")
    return Spacing(
        eval_ms=float(recorded["frame_spacing_ms"]),
        train_range_ms=tuple(float(v) for v in low_high) if low_high else None,
    )


def weights_spacing(model_path: str | Path) -> Spacing | None:
    """
    The spacing a set of Ultralytics weights was trained with, or None for
    weights trained on single frames.

    The weights remember the data.yaml they were trained on, and a stacked
    dataset keeps its motion.yaml beside it. Weights moved away from that
    dataset cannot tell; their spacing has to be given or published.
    """
    path = Path(model_path)
    if path.suffix != ".pt" or not path.is_file():
        return None
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:  # noqa: BLE001 - unreadable weights just carry nothing
        logger.debug("Cannot read %s: %s", path, error)
        return None
    data = (checkpoint.get("train_args") or {}).get("data")
    if not data:
        return None
    dataset_dir = Path(data).parent
    spacing = read_spacing(dataset_dir)
    if spacing is None and not dataset_dir.is_dir():
        logger.info(
            "%s was trained on %s, which is not here; if it was trained on "
            "stacked frames, give its frame spacing",
            path,
            data,
        )
    return spacing


def gap_frames(frame_spacing_ms: float, fps: float) -> int:
    """The frame gap closest to frame_spacing_ms at this frame rate, at least 1."""
    if not fps or fps <= 0:
        raise ValueError(f"A frame rate is needed to space frames, got {fps!r}")
    return max(1, round(frame_spacing_ms * fps / 1000))


def stack_indices(index: int, gap: int) -> tuple[int, int, int]:
    """
    The frames a stack for frame `index` is built from: (index - 2 * gap,
    index - gap, index), clamped at 0, so the first frames of a clip repeat
    its first frame instead of reaching before it.
    """
    return max(0, index - 2 * gap), max(0, index - gap), index


def stack(oldest: np.ndarray, middle: np.ndarray, newest: np.ndarray) -> np.ndarray:
    """One three-channel image from three frames, each turned grey first."""
    return cv2.merge([_grey(oldest), _grey(middle), _grey(newest)])


def _grey(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


class FrameStacker:
    """
    Builds the stack for each frame of a video as it is decoded.

    The frame rate has to be set (set_fps) before the first frame, since it
    turns frame_spacing_ms into a gap. Given the range the weights trained on,
    a frame rate that cannot reach it is warned about: the detector still runs,
    on trails longer or shorter than any it learned. Frames must come one after another: a
    frame number that does not follow the last one starts the history again,
    and until there is enough history the oldest frame stands in for the
    missing ones, as stack_indices does at the start of a clip.
    """

    def __init__(
        self,
        frame_spacing_ms: float,
        train_range_ms: tuple[float, float] | None = None,
    ):
        if frame_spacing_ms <= 0:
            raise ValueError("frame_spacing_ms must be above 0")
        self.frame_spacing_ms = frame_spacing_ms
        self.train_range_ms = train_range_ms
        self.gap: int | None = None
        self._history: deque[np.ndarray] = deque()
        self._last_frame: int | None = None

    def set_fps(self, fps: float) -> None:
        """Convert the spacing at this video's rate and forget earlier frames."""
        self.gap = gap_frames(self.frame_spacing_ms, fps)
        self._history = deque(maxlen=2 * self.gap + 1)
        self._last_frame = None

        actual = self.gap * 1000 / fps
        if self.train_range_ms is not None:
            low, high = self.train_range_ms
            # a little slack: the range ends are themselves whole frames
            if not low * 0.95 <= actual <= high * 1.05:
                logger.warning(
                    "At %.4g fps the frames are stacked %.1f ms apart, outside "
                    "the %.1f-%.1f ms the shuttle model was trained on; "
                    "detection may be worse on this video",
                    fps,
                    actual,
                    low,
                    high,
                )

    def reset(self) -> None:
        self._history.clear()
        self._last_frame = None

    def push(self, image: np.ndarray, frame: int | None = None) -> np.ndarray:
        """Add this frame to the history and return its stack."""
        if self.gap is None:
            raise RuntimeError("Call set_fps with the video's frame rate first")

        if frame is not None and (
            self._last_frame is None or frame != self._last_frame + 1
        ):
            self._history.clear()
        self._last_frame = frame

        self._history.append(_grey(image))
        oldest, middle, newest = stack_indices(len(self._history) - 1, self.gap)
        return stack(
            self._history[oldest], self._history[middle], self._history[newest]
        )
