"""
Running the pipeline over a clip and scoring what comes out.

The stages are composed here rather than through Review, because what the
evaluation varies is precisely which stage gets ground truth instead of a
model.
Naming the substitution in one place keeps that visible instead of hidden
behind a flag.
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..court import CourtCameraMode, CourtConfig, CourtModelType, CourtSolver
from ..dataset.boxes import ShuttleBoxSource
from ..dataset.court import (
    court_coordinates,
    court_from_points,
    image_to_court_homography,
    reprojection_residuals,
)
from ..dataset.landing import CM_PER_M, court_keyframe
from ..hits import HitDetectionConfig, HitDetector, HitJudge
from ..tracker import ShuttleTracker, TrackerConfig, shuttle_detector
from ..video import VideoSource
from .metrics import (
    MATCH_WINDOW_FRAMES,
    PROXIMITY_BINS,
    by_proximity,
    detection_counts,
    match_landings,
    position_error_cm,
    position_errors,
    proximity_ranks,
    strip_of,
    verdict_counts,
)

logger = logging.getLogger(__name__)

# What the configurations are called, and what each substitutes.
CONFIGURATIONS = {
    "manual": "annotated boxes, annotated court",
    "shuttle-detector": "model boxes, annotated court",
    "automatic": "model boxes, solved court",
}


@dataclass
class ClipResult:
    """One clip, one configuration."""

    clip_id: str
    configuration: str
    detection: dict
    position_error: dict
    verdict_correctness: dict
    court_error: dict = field(default_factory=dict)
    frames_tracked: int = 0
    # False only where the court was solved from the video and the solve
    # failed, which makes every figure below it meaningless rather than bad.
    court_solved: bool = True
    # One row per labelled landing, found or not, so figures that cut across
    # clips — such as by distance from the camera — are pooled from landings
    # rather than from per-clip summaries.
    landings: list[dict] = field(default_factory=list)


def _landings(tracks) -> dict[int, object]:
    """Frame -> the hit detected on it."""
    return {track.number: track for track in tracks if track.hit is not None}


def ground_truth_court(clip_id: str, clip: pd.Series, court_points: pd.DataFrame):
    """The court the annotator placed, for the configurations that are given it."""
    return court_from_points(
        court_points,
        clip_id,
        court_config=_court_config(clip),
    )


def _court_config(clip: pd.Series) -> CourtConfig:
    return CourtConfig(
        court_camera_mode=CourtCameraMode(clip["camera_mode"]),
        court_model_type=CourtModelType(clip["court_type"]),
    )


def run_clip(
    clip_id: str,
    video_path,
    clip: pd.Series,
    events: pd.DataFrame,
    court_points: pd.DataFrame,
    configuration: str,
    detector,
    court=None,
    court_solver=None,
    grayscale: bool = True,
    hit_config: HitDetectionConfig | None = None,
    tracker_config: TrackerConfig | None = None,
    window: int = MATCH_WINDOW_FRAMES,
) -> ClipResult:
    """
    Track, detect and judge one clip, then score it.

    :param detector: where the shuttle's box comes from — the trained model, or
        a ShuttleBoxSource reading the annotations.
    :param court: the court to adjudicate against, when it is given rather than
        solved.
    :param court_solver: used only when no court is given, which is the one
        configuration that measures the solver too.

    The stages are composed here rather than through Review because what the
    configurations vary is precisely which of them gets ground truth, and a
    substitution hidden behind a flag is a substitution nobody checks.
    """
    source = VideoSource(str(video_path), grayscale=grayscale)

    # Each stage holds its model only while it runs, so a device that serves
    # one model at a time, such as a Hailo-8, has each to itself.
    with ShuttleTracker(detector=detector, config=tracker_config) as tracker:
        shuttle_tracks = tracker.track(source)

    if court is None:
        if court_solver is None:
            raise ValueError("Give either a court or a solver to find one with")
        with court_solver:
            court = court_solver.solve(source)

    if court is None:
        logger.warning("%s: no court was solved; nothing can be judged", clip_id)

    HitDetector(hit_config or HitDetectionConfig()).detect(
        shuttle_tracks,
        court,
        float(clip["fps"]),
        frame_width=int(clip["width"]),
    )
    HitJudge().judge(shuttle_tracks, court)

    return _score(
        clip_id,
        configuration,
        shuttle_tracks,
        events,
        court_points,
        window,
        court,
        frames_tracked=len(shuttle_tracks),
        strip_ranks=strip_proximity(court_points, clip_id),
    )


def run_manual(
    clip_id: str,
    video_path,
    clip: pd.Series,
    events: pd.DataFrame,
    court_points: pd.DataFrame,
    tracks: pd.DataFrame,
    **kwargs,
) -> ClipResult:
    """
    Everything the hit detection needs, supplied by hand.

    Whatever the hit detection gets wrong here is its own, which is what makes
    this the figure to tune against — it does not move when a model is
    retrained.
    """
    return run_clip(
        clip_id,
        video_path,
        clip,
        events,
        court_points,
        configuration="manual",
        detector=ShuttleBoxSource(tracks, clip_id),
        court=ground_truth_court(clip_id, clip, court_points),
        **kwargs,
    )


def run_shuttle_detector(
    clip_id: str,
    video_path,
    clip: pd.Series,
    events: pd.DataFrame,
    court_points: pd.DataFrame,
    shuttle_detector_kwargs: dict,
    **kwargs,
) -> ClipResult:
    """
    The shuttle detector in place of the annotated boxes, court still by hand.

    The difference from the manual configuration is the detector and nothing
    else, so whatever moves between them is the detector's doing.
    """
    return run_clip(
        clip_id,
        video_path,
        clip,
        events,
        court_points,
        configuration="shuttle-detector",
        detector=shuttle_detector(
            shuttle_detector_kwargs["model"],
            kwargs.get("tracker_config") or TrackerConfig(),
            imgsz=shuttle_detector_kwargs.get("imgsz", 640),
        ),
        court=ground_truth_court(clip_id, clip, court_points),
        **kwargs,
    )


def run_automatic(
    clip_id: str,
    video_path,
    clip: pd.Series,
    events: pd.DataFrame,
    court_points: pd.DataFrame,
    shuttle_detector_kwargs: dict,
    court_detector_kwargs: dict,
    court_solver_config=None,
    **kwargs,
) -> ClipResult:
    """
    The system as it ships: both models, and the court solved from the video.

    This is the figure a user would get, and the only one that moves when
    either model changes. On clips the models trained on it is optimistic,
    which belongs in the datasheet rather than in a caveat nobody reads.
    """
    return run_clip(
        clip_id,
        video_path,
        clip,
        events,
        court_points,
        configuration="automatic",
        detector=shuttle_detector(
            shuttle_detector_kwargs["model"],
            kwargs.get("tracker_config") or TrackerConfig(),
            imgsz=shuttle_detector_kwargs.get("imgsz", 640),
        ),
        court_solver=CourtSolver(
            {**court_detector_kwargs, "court_config": _court_config(clip)},
            court_solver_config,
        ),
        **kwargs,
    )


def _score(
    clip_id: str,
    configuration: str,
    shuttle_tracks,
    events: pd.DataFrame,
    court_points: pd.DataFrame,
    window: int,
    court,
    frames_tracked: int,
    strip_ranks: list[int] | None = None,
) -> ClipResult:
    """
    Compare what the pipeline produced against what was labelled.

    :param court: the court this run used, and so the one its landings are read
        back through. Using the annotated court here instead would quietly
        excuse a solve that was wrong — or, where the solve failed outright,
        report distances for a court the run never had.
    :param strip_ranks: each court strip's closeness to the camera, from the
        annotated court; None leaves this clip's landings unranked.
    """
    labelled = events[events["clip_id"] == clip_id].set_index("frame")
    found = _landings(shuttle_tracks)

    matches, missed, false_positives = match_landings(
        sorted(found), sorted(labelled.index), window
    )
    counts = detection_counts(sorted(found), sorted(labelled.index), window)

    # Read back through the court this configuration ran with, so the figure
    # is the claim the configuration actually makes.
    to_court = _court_reader(court)

    positions, verdicts, errors = [], [], {}
    for match in matches:
        track = found[match.detected_frame]
        truth = labelled.loc[match.labelled_frame]

        if to_court is not None and track.hit.position is not None:
            placed = to_court(*track.hit.position)
            if placed is not None and not pd.isna(truth["x_m"]):
                positions.append((placed, (truth["x_m"], truth["y_m"])))
                errors[match.labelled_frame] = round(
                    position_error_cm(placed, (truth["x_m"], truth["y_m"])), 1
                )

        if track.hit.is_in is not None:
            verdicts.append(("in" if track.hit.is_in else "out", truth["call"]))

    return ClipResult(
        clip_id=clip_id,
        configuration=configuration,
        detection={
            "labelled": counts.labelled,
            "detected": counts.detected,
            "matched": counts.matched,
            "missed": counts.missed,
            "false_positives": counts.false_positives,
            "precision": None
            if counts.precision is None
            else round(counts.precision, 4),
            "recall": None if counts.recall is None else round(counts.recall, 4),
            "f1": None if counts.f1 is None else round(counts.f1, 4),
            "missed_frames": missed,
            "false_positive_frames": false_positives,
            "frame_error": [m.frame_error for m in matches],
        },
        position_error=position_errors(positions),
        verdict_correctness=verdict_counts(verdicts),
        court_error=_court_error(court_points, clip_id, court),
        frames_tracked=frames_tracked,
        court_solved=court is not None,
        landings=_landing_rows(labelled, matches, errors, strip_ranks),
    )


def _landing_rows(labelled, matches, errors, strip_ranks) -> list[dict]:
    """One row per labelled landing: where it fell, and what became of it."""
    matched = {match.labelled_frame for match in matches}
    length_m = _court_length_m()

    rows = []
    for frame, truth in labelled.iterrows():
        proximity = None
        if strip_ranks is not None and not pd.isna(truth["y_m"]):
            proximity = strip_ranks[strip_of(truth["y_m"], length_m, len(strip_ranks))]
        rows.append(
            {
                "frame": int(frame),
                "proximity": proximity,
                "matched": frame in matched,
                "error_cm": errors.get(frame),
            }
        )
    return rows


def strip_proximity(
    court_points: pd.DataFrame, clip_id: str, bins: int = PROXIMITY_BINS
) -> list[int] | None:
    """
    Each court strip's rank by closeness to the camera, from the annotated court.

    The annotated court rather than the run's own, so every configuration
    sorts a landing into the same strip and a bad solve moves errors, never
    landings between strips.

    None where the keypoints place no court, or where a strip's centre lies
    behind the camera, where a homography's image row no longer orders the
    floor by distance.
    """
    from ..court import CourtModel

    keyframe = court_keyframe(court_points, clip_id, 0)
    if keyframe is None:
        return None
    visible = keyframe[keyframe["visible"]]
    pixels = visible[["x_px", "y_px"]].to_numpy(dtype=float)

    image_to_court = image_to_court_homography(list(visible["vertex"]), pixels)
    if image_to_court is None:
        return None

    court_to_image = np.linalg.inv(image_to_court)

    model = CourtModel()
    centres = np.array(
        [
            [model.width / 2, (strip + 0.5) * model.length / bins, 1.0]
            for strip in range(bins)
        ]
    )
    projected = centres @ court_to_image.T

    # Ground the camera sees projects with one sign of the homogeneous scale;
    # a strip with the other sign is behind the camera.
    seen = np.sign((image_to_court @ np.array([*pixels[0], 1.0]))[2])
    if np.any(np.sign(projected[:, 2]) != seen):
        logger.warning(
            "%s: part of the court lies behind the camera; not ranked by distance",
            clip_id,
        )
        return None

    return proximity_ranks(list(projected[:, 1] / projected[:, 2]))


def _court_reader(court):
    """
    A function putting an image pixel into court metres, through one court.

    None where there is no court, so a run whose solve failed reports no
    landing positions rather than positions measured against a court it never
    had.
    """
    if court is None:
        return None

    transformer = court.get_view_transformer()
    if transformer is None:
        return None

    def to_court(x_px: float, y_px: float) -> tuple[float, float] | None:
        placed = transformer.transform_points(np.array([[x_px, y_px]]))
        if placed is None or not len(placed):
            return None
        return float(placed[0][0]) / CM_PER_M, float(placed[0][1]) / CM_PER_M

    return to_court


def _court_error(court_points: pd.DataFrame, clip_id: str, court) -> dict:
    """
    Two different things about the court, kept apart.

    `annotation_px` is how well the annotated keypoints fit the court model —
    the same in every configuration, because it is a property of the
    annotation. It bounds how well any landing can be placed, whoever placed
    the court.

    `vertex_cm` is how far this run's court places the annotated vertices from
    where they truly sit on a court, in centimetres. It is not zero even when
    the court *is* the annotated one: it then measures how precisely the
    vertices were clicked, which is the floor under every landing position.
    Where the court was solved it carries the solver's error on top of that
    floor, so the two configurations read together say how much the solver
    added.
    """
    clip_points = court_points[
        (court_points["clip_id"] == clip_id) & court_points["visible"]
    ]
    if clip_points.empty:
        return {}

    vertices = list(clip_points["vertex"])
    pixels = clip_points[["x_px", "y_px"]].to_numpy()

    error = {}
    residuals = reprojection_residuals(vertices, pixels)
    if residuals is not None:
        error["vertices"] = len(residuals)
        error["annotation_px"] = {
            "median": round(float(np.median(residuals)), 2),
            "max": round(float(residuals.max()), 2),
        }

    to_court = _court_reader(court)
    if to_court is not None:
        truth = court_coordinates(vertices) / CM_PER_M
        placed = [to_court(x_px, y_px) for x_px, y_px in pixels]

        if all(point is not None for point in placed):
            placed = np.array(placed)
            direct = np.linalg.norm(placed - truth, axis=1) * CM_PER_M

            # A badminton court is almost symmetric end to end, so a solver
            # matching lines by mask area cannot tell which baseline is which,
            # and may place a court of the right shape the wrong way round.
            # In/out survives that because the boundary is symmetric; a
            # reported landing coordinate does not. Named as a flip rather
            # than left as a distance, because a court's own length is not an
            # error anybody can act on.
            mirrored_truth = truth.copy()
            mirrored_truth[:, 1] = _court_length_m() - mirrored_truth[:, 1]
            mirrored = np.linalg.norm(placed - mirrored_truth, axis=1) * CM_PER_M

            flipped = bool(np.median(mirrored) < np.median(direct))
            distances = mirrored if flipped else direct

            error["vertex_cm"] = {
                "median": round(float(np.median(distances)), 1),
                "max": round(float(distances.max()), 1),
            }
            error["flipped_end_for_end"] = flipped

    return error


def _court_length_m() -> float:
    """The court's length in metres, the axis a flip mirrors about."""
    from ..court import CourtModel

    return CourtModel().length / CM_PER_M


def summarise(results: list[ClipResult]) -> dict:
    """
    One set of figures over every clip.

    Counts are pooled rather than averaged over clips: a clip with 39 landings
    and one with 3 are not equal evidence, and averaging their rates would
    pretend they were.
    """
    matched = sum(result.detection["matched"] for result in results)
    missed = sum(result.detection["missed"] for result in results)
    false_positives = sum(result.detection["false_positives"] for result in results)

    labelled = matched + missed
    detected = matched + false_positives
    precision = matched / detected if detected else None
    recall = matched / labelled if labelled else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None

    verdicts = sum(result.verdict_correctness["count"] for result in results)
    right = sum(
        round(
            (result.verdict_correctness["accuracy"] or 0)
            * result.verdict_correctness["count"]
        )
        for result in results
    )

    return {
        "clips": len(results),
        "detection": {
            "labelled": labelled,
            "detected": detected,
            "matched": matched,
            "missed": missed,
            "false_positives": false_positives,
            "precision": None if precision is None else round(precision, 4),
            "recall": None if recall is None else round(recall, 4),
            "f1": None if f1 is None else round(f1, 4),
        },
        "verdict_correctness": {
            "count": verdicts,
            "accuracy": None if not verdicts else round(right / verdicts, 4),
            "called_in_was_out": sum(
                result.verdict_correctness["called_in_was_out"] for result in results
            ),
            "called_out_was_in": sum(
                result.verdict_correctness["called_out_was_in"] for result in results
            ),
        },
        "position_error": {
            "count": sum(result.position_error["count"] for result in results),
            "median_cm": _pooled_median(
                [result.position_error["median_cm"] for result in results]
            ),
        },
        "court_error": _pooled_court_error(results),
        "by_proximity": by_proximity(
            [landing for result in results for landing in result.landings]
        ),
    }


def _pooled_court_error(results: list[ClipResult]) -> dict:
    """
    How well the courts placed the annotated vertices, over every clip.

    Flipped and unsolved clips are counted rather than folded in. A flipped
    court's error is measured after unflipping, so averaging it into one figure
    would report a court that is centimetres out when it is the length of the
    court out; and a clip with no court has no error to contribute, only an
    absence.
    """
    return {
        "clips": sum(1 for result in results if result.court_error.get("vertex_cm")),
        "median_cm": _pooled_median(
            [
                result.court_error["vertex_cm"]["median"]
                for result in results
                if result.court_error.get("vertex_cm")
                and not result.court_error.get("flipped_end_for_end")
            ]
        ),
        "flipped": sum(
            1 for result in results if result.court_error.get("flipped_end_for_end")
        ),
        "unsolved": sum(1 for result in results if not result.court_solved),
    }


def _pooled_median(medians: list[float | None]) -> float | None:
    """
    The median of the per-clip medians, since the errors themselves are not
    kept.

    An approximation, and labelled as one: a true pooled median would need
    every error retained, which the record does not carry.
    """
    present = [median for median in medians if median is not None]
    return None if not present else round(float(np.median(present)), 1)


class SplitUnavailable(RuntimeError):
    """The split asked for has no clips in it yet."""


def clips_to_measure(
    dataset,
    events,
    tracks,
    split: str,
    *,
    need_tracks: bool = True,
    clips: pd.DataFrame | None = None,
    court_points: pd.DataFrame | None = None,
) -> tuple[list[str], dict[str, list[str]]]:
    """
    The clips a run can be measured on, honouring the split.

    Every clip needs landings to be measured against. A ground-truth track is
    only needed when the run includes the manual configuration, which replays
    it in place of the detector; the clip list is shared by every configuration
    of one run so their figures stay comparable. Given the clip rows and the
    court keypoints, clips that would only fail later are left out too: one
    with no camera mode or court type cannot configure a court, and one whose
    keypoints place no court — a single visible line — has nothing to judge a
    landing against.

    :returns: the clips to measure, and the clips left out keyed by reason.
    """
    from ..dataset.store import SPLITS

    wanted = set(events["clip_id"])

    if split != "all":
        if split not in SPLITS:
            raise ValueError(
                f"{split!r} is not a split; expected {sorted(SPLITS)} or 'all'"
            )

        in_split = set(dataset.read_splits()[split])
        if not in_split:
            raise SplitUnavailable(
                f"The {split} split is empty — run 'sokil dataset split' first"
            )
        wanted &= in_split

    skipped: dict[str, list[str]] = {}

    def leave_out(reason: str, clip_ids) -> None:
        nonlocal wanted
        dropped = sorted(set(clip_ids) & wanted)
        if dropped:
            skipped[reason] = dropped
            wanted -= set(dropped)

    if need_tracks:
        leave_out(
            "no ground-truth track (the manual configuration replays one)",
            wanted - set(tracks["clip_id"]),
        )

    if clips is not None:
        undescribed = [
            clip_id
            for clip_id in wanted
            if clip_id not in clips.index
            or pd.isna(clips.loc[clip_id, "camera_mode"])
            or pd.isna(clips.loc[clip_id, "court_type"])
        ]
        leave_out("no camera_mode or court_type in clips.csv", undescribed)

    if court_points is not None:
        leave_out(
            "court keypoints that place no court",
            [c for c in wanted if not _keypoints_place_court(court_points, c)],
        )

    if not wanted:
        raise SplitUnavailable("No clip is left to measure")

    return sorted(wanted), skipped


def _keypoints_place_court(court_points: pd.DataFrame, clip_id: str) -> bool:
    """Whether the clip's first court keyframe determines a homography."""
    keyframe = court_keyframe(court_points, clip_id, 0)
    if keyframe is None:
        return False
    visible = keyframe[keyframe["visible"]]
    matrix = image_to_court_homography(
        list(visible["vertex"]), visible[["x_px", "y_px"]].to_numpy()
    )
    return matrix is not None


def models_for(
    shuttle_path: str | None, court_path: str | None, need_court: bool
) -> tuple[bool, dict, dict | None]:
    """
    The weights the model-backed configurations run, and what they expect.

    Taken from the published manifest rather than assumed: the weights declare
    the frames they were trained on, and feeding them anything else measures
    the mismatch instead of the model.

    :returns: whether to feed grayscale, the shuttle detector's arguments, and
        the court detector's — the last only when a court has to be solved.
    """
    from ..models import Segmenter
    from ..settings import ModelFormat, ModelName, ensure_model_path, model_spec

    shuttle_expects = model_spec(ModelName.SHUTTLE, ModelFormat.PT).expects
    shuttle_kwargs = {
        "model": shuttle_path or str(ensure_model_path(ModelName.SHUTTLE)),
        "imgsz": shuttle_expects.get("imgsz", 640),
    }

    court_kwargs = None
    if need_court:
        court_expects = model_spec(ModelName.COURT, ModelFormat.PT).expects
        court_kwargs = {
            "segmentation_model": Segmenter(
                court_path or str(ensure_model_path(ModelName.COURT)),
                imgsz=court_expects.get("imgsz", 640),
            ),
            "keypoint_model": None,
        }

    return shuttle_expects.get("grayscale", True), shuttle_kwargs, court_kwargs
