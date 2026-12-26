"""
Shuttle tracking: the per-frame detection pass over a video.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Self

import cv2
import numpy as np
from rich.progress import Progress

from .frame import ShuttleTrack
from .models import (
    HailoShuttleDetector,
    Model,
    ShuttleDetector,
    StackedShuttleDetector,
    is_hailo_model,
)
from .shuttle import DirectionTracker, estimate_cork_position
from .util import laplacian_blur_metric, signed_angle_change
from .video import VideoSource

logger = logging.getLogger(__name__)


@dataclass
class TrackerConfig:
    """Knobs for the shuttle detection pass (see ShuttleTracker)."""

    device: str = "cpu"  # torch device the detector runs on
    confidence: float = 0.5  # minimum detection confidence
    kalman_process_noise: float = 0.03  # smoothing of the speed estimate
    ema_alpha: float = 0.8  # direction EMA: 1.0 = no smoothing, 0.5 = ~2 frames
    # the number of frames to keep in history.
    # useful for background subtraction, cork detection, etc.
    frame_history: int = 8
    # frames per detector call, for detectors that batch (the Hailo one): a
    # multi-context network reloads the chip once per batch, not per frame.
    # On a Pi with a Hailo-8, 16 gave ~120 fps detection against ~93 at 2; an
    # offline review loses nothing by holding 16 frames (133 ms) back.
    batch_size: int = 16
    # time between the frames of a three-frame stack, for a detector trained
    # on stacks (see sokil.motion); 0 is a single-frame detector. Read from
    # the weights by the commands, not chosen.
    frame_spacing_ms: float = 0.0
    # the spacings the detector was trained on, to warn about a video whose
    # frame rate cannot reach them
    frame_spacing_range_ms: tuple[float, float] | None = None


class ShuttleTracker:
    """
    Detects the shuttle and measures its motion.
    """

    def __init__(
        self,
        detector_kwargs: dict | None = None,
        config: TrackerConfig | None = None,
        detector: ShuttleDetector | None = None,
    ):
        """
        :param detector_kwargs: the weights to detect with, when no detector is
            given.
        :param detector: anything answering best_box(image, frame=...). The
            trained detector by default; a ground-truth source (see
            sokil.dataset.boxes.ShuttleBoxSource) puts annotated boxes through
            the same pass, so what the tracker derives can be measured without
            a model in it.
        """
        self.config = config or TrackerConfig()

        if detector is None:
            if detector_kwargs is None:
                raise ValueError("Give either detector_kwargs or a detector")
            detector = shuttle_detector(
                detector_kwargs["model"],
                self.config,
                imgsz=detector_kwargs.get("imgsz", 640),
            )

        self.detector = detector
        # how many frames the last track() went through, shuttle or not
        self.frames_processed = 0

    def __enter__(self) -> Self:
        """
        Load the detector before the first frame; see sokil.models. A
        ground-truth source in its place has nothing to load.
        """
        if isinstance(self.detector, Model):
            self.detector.load()
        return self

    def __exit__(self, *exc_info) -> None:
        if isinstance(self.detector, Model):
            self.detector.release()

    def _detect(self, batch: list) -> list:
        """
        The best box on each decoded frame, in one call where the detector
        batches.

        The frame number travels with the image: a detector ignores it, while
        a source that already knows where the shuttle is needs it to look the
        frame up rather than predict on it.
        """
        images = [decoded.model_input for decoded in batch]
        frames = [decoded.number for decoded in batch]

        if hasattr(self.detector, "best_boxes"):
            return self.detector.best_boxes(images, frames=frames)
        return [
            self.detector.best_box(image, frame=frame)
            for image, frame in zip(images, frames, strict=True)
        ]

    def _new_kalman(self) -> cv2.KalmanFilter:
        # 4 dynamic params (x, y, dx, dy), 2 measured (x, y)
        kalman = cv2.KalmanFilter(4, 2)
        kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kalman.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
        )
        kalman.processNoiseCov = (
            np.eye(4, dtype=np.float32) * self.config.kalman_process_noise
        )
        return kalman

    def track(self, source: VideoSource) -> list[ShuttleTrack]:
        """
        Run the detector over the whole video.

        :param source: the video to decode; its grayscale flag decides whether
            the detector sees the colour frame or the grayscale conversion.
        :returns: one ShuttleTrack per frame the shuttle was detected on,
            in decode order.
        """
        logger.info("Preprocessing %s", source.describe())

        # A detector that stacks frames turns its spacing into a frame gap at
        # this video's rate.
        set_fps = getattr(self.detector, "set_fps", None)
        if set_fps is not None:
            set_fps(source.fps)

        kalman = self._new_kalman()
        direction_tracker = DirectionTracker(alpha=self.config.ema_alpha)

        tracks: list[ShuttleTrack] = []
        frame_count = 0
        execution_times = []

        progress = Progress()
        progress_task = progress.add_task(
            "Detecting shuttle", total=source.frame_count or None
        )
        progress.start()

        recent_frames = deque(maxlen=self.config.frame_history)

        try:
            for batch in _batches(source, getattr(self.detector, "batch_size", 1)):
                start_time = time.perf_counter()
                detections = self._detect(batch)

                for decoded, detection in zip(batch, detections, strict=True):
                    progress.advance(progress_task)
                    frame_count += 1

                    gray = cv2.cvtColor(decoded.image, cv2.COLOR_BGR2GRAY)
                    previous_frames = list(recent_frames)
                    recent_frames.append(gray)

                    # the shuttle has not been found
                    if detection is None:
                        continue

                    (
                        (
                            top_left_x,
                            top_left_y,
                            bottom_right_x,
                            bottom_right_y,
                        ),
                        _,
                    ) = detection

                    center_x = (top_left_x + bottom_right_x) / 2
                    center_y = (top_left_y + bottom_right_y) / 2

                    angle_degree_change = 0.0
                    previous_centers = [track.bbox_center for track in tracks[-2:]]
                    if len(previous_centers) == 2:
                        angle_degree_change = signed_angle_change(
                            p1=previous_centers[0],
                            p2=previous_centers[1],
                            p3=(center_x, center_y),
                        )

                    measurement = np.array(
                        [[np.float32(center_x)], [np.float32(center_y)]]
                    )
                    kalman.predict()
                    kalman.correct(measurement)

                    velocity_x, velocity_y = (
                        kalman.statePost[2, 0],
                        kalman.statePost[3, 0],
                    )
                    kalman_speed = float(np.sqrt(velocity_x**2 + velocity_y**2))

                    ema_vx, ema_vy = direction_tracker.update(center_x, center_y)

                    xyxy = (
                        int(top_left_x),
                        int(top_left_y),
                        int(bottom_right_x),
                        int(bottom_right_y),
                    )

                    measured_cork = estimate_cork_position(
                        gray,
                        previous_frames,
                        xyxy,
                        (ema_vx, ema_vy),
                    )

                    tracks.append(
                        ShuttleTrack(
                            number=decoded.number,
                            xyxy=xyxy,
                            speed=kalman_speed,
                            angle_change=angle_degree_change,
                            velocity=(ema_vx, ema_vy),
                            timestamp=decoded.timestamp,
                            blur=laplacian_blur_metric(decoded.image, xyxy),
                            measured_cork=measured_cork,
                        )
                    )

                execution_times.append((time.perf_counter() - start_time) / len(batch))
        finally:
            progress.stop()
            self.frames_processed = frame_count

        logger.info(
            "Shuttle detection done: %d/%d frames have a shuttle "
            "(per-frame time avg %.3fs, min %.3fs, max %.3fs)",
            len(tracks),
            frame_count,
            float(np.mean(execution_times)) if execution_times else 0.0,
            min(execution_times, default=0.0),
            max(execution_times, default=0.0),
        )

        return tracks


def shuttle_detector(
    model_path: str, config: TrackerConfig, imgsz: int = 640
) -> ShuttleDetector:
    """The detector for a model path: HailoRT for a HEF, Ultralytics otherwise."""
    if config.frame_spacing_ms:
        if is_hailo_model(model_path):
            raise NotImplementedError("Three-frame stacks do not run on a Hailo yet")

        return StackedShuttleDetector(
            model_path,
            frame_spacing_ms=config.frame_spacing_ms,
            train_range_ms=config.frame_spacing_range_ms,
            confidence=config.confidence,
            device=config.device,
            imgsz=imgsz,
        )

    if is_hailo_model(model_path):
        return HailoShuttleDetector(
            model_path,
            confidence=config.confidence,
            imgsz=imgsz,
            batch_size=config.batch_size,
        )

    return ShuttleDetector(
        model_path,
        confidence=config.confidence,
        device=config.device,
        imgsz=imgsz,
    )


def _batches(source, size: int):
    """Decoded frames in lists of up to `size`, in decode order."""
    batch = []
    for decoded in source:
        batch.append(decoded)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch
