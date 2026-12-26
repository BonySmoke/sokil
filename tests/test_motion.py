"""
Three-frame stacks: the convention training and inference share.

The point of keeping it in one module is that a training image and the stack
the detector builds at inference are the same image; the last test holds the
two together.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from sokil.motion import (
    FrameStacker,
    Spacing,
    gap_frames,
    read_spacing,
    stack,
    stack_indices,
    weights_spacing,
)
from sokil.training.motion import (
    ImageFrames,
    VideoFrames,
    build,
    exported_frame,
    frames_from,
)


def grey(value, size=(4, 6)):
    """A colour frame whose grey conversion is `value` everywhere."""
    return np.full((*size, 3), value, np.uint8)


class TestGapFrames:
    @pytest.mark.parametrize(
        ("spacing_ms", "fps", "gap"),
        [(9, 120, 1), (9, 190, 2), (17, 120, 2), (5, 190, 1), (33, 30, 1)],
    )
    def test_the_spacing_is_rounded_to_whole_frames(self, spacing_ms, fps, gap):
        assert gap_frames(spacing_ms, fps) == gap

    def test_never_below_one_frame(self):
        # 5 ms at 30 fps is a sixth of a frame: the nearest a camera can do is 1.
        assert gap_frames(5, 30) == 1

    def test_a_missing_frame_rate_is_refused(self):
        with pytest.raises(ValueError, match="frame rate"):
            gap_frames(9, 0)


class TestStackIndices:
    def test_frames_g_and_2g_back(self):
        assert stack_indices(10, 2) == (6, 8, 10)

    def test_the_start_of_a_clip_repeats_its_first_frame(self):
        assert stack_indices(1, 2) == (0, 0, 1)


class TestStack:
    def test_channels_are_oldest_to_newest_in_file_order(self):
        image = stack(grey(10), grey(20), grey(30))

        assert image[0, 0].tolist() == [10, 20, 30]

    def test_grey_frames_are_taken_as_they_are(self):
        frame = np.full((4, 6), 7, np.uint8)

        assert stack(frame, frame, frame)[0, 0].tolist() == [7, 7, 7]


class TestFrameStacker:
    def channels(self, stacker, values, numbers=None):
        """The (t-2g, t-g, t) values of the stack built for the last frame."""
        numbers = numbers or list(range(len(values)))
        for value, number in zip(values, numbers, strict=True):
            image = stacker.push(grey(value), number)
        return tuple(int(image[0, 0, c]) for c in range(3))

    def stacker(self, gap):
        stacker = FrameStacker(frame_spacing_ms=gap * 10)
        stacker.set_fps(100)  # 10 ms a frame, so the gap is spacing / 10
        return stacker

    def test_channels_are_the_frames_2g_and_g_before_and_this_one(self):
        assert self.channels(self.stacker(2), [10, 20, 30, 40, 50, 60]) == (20, 40, 60)

    def test_until_there_is_enough_history_the_oldest_frame_fills_in(self):
        assert self.channels(self.stacker(2), [10, 20, 30]) == (10, 10, 30)

    def test_a_skipped_frame_starts_the_history_again(self):
        assert self.channels(self.stacker(1), [10, 20, 30], [0, 1, 5]) == (30, 30, 30)

    def test_a_new_frame_rate_starts_the_history_again(self):
        stacker = self.stacker(1)
        self.channels(stacker, [10, 20])

        stacker.set_fps(100)

        assert self.channels(stacker, [30], [2]) == (30, 30, 30)

    def test_frames_before_the_rate_is_known_are_refused(self):
        with pytest.raises(RuntimeError, match="set_fps"):
            FrameStacker(frame_spacing_ms=9).push(grey(10), 0)

    def test_a_spacing_of_zero_is_refused(self):
        with pytest.raises(ValueError, match="frame_spacing_ms"):
            FrameStacker(frame_spacing_ms=0)


class FakeFrames:
    """A source of numbered frames whose grey value is 10 * frame number."""

    def __init__(self, fps):
        self._fps = fps
        self.path = Path(f"fake-{fps}")

    def fps(self, clip):
        return self._fps

    def frame(self, index):
        return grey(10 * index % 250)

    def read(self, clip, wanted):
        return {
            i: cv2.cvtColor(self.frame(i), cv2.COLOR_BGR2GRAY) for i in sorted(wanted)
        }


@pytest.fixture(autouse=True)
def fake_records(monkeypatch):
    """Records of FakeFrames give FakeFrames back when rebuilding."""
    from sokil.training import motion

    monkeypatch.setattr(
        motion,
        "frames_from",
        lambda path: FakeFrames(int(str(path).split("-")[1])),
    )


def export(root: Path, frames: dict[str, list[int]]) -> Path:
    """An exported dataset with an empty label per frame, by split."""
    for split, indices in frames.items():
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for index in indices:
            name = f"clip_a_{index:06d}"
            cv2.imwrite(str(root / "images" / split / f"{name}.jpg"), grey(0))
            (root / "labels" / split / f"{name}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    return root


def first_pixel(path: Path) -> list[int]:
    return cv2.imread(str(path))[0, 0].tolist()


class TestSpacingRule:
    """The spacings follow from the frame rates; nobody picks them."""

    def test_one_camera(self):
        spacing = Spacing.for_frame_rates([100])

        # shortest: 1 frame, longest: 2 frames, run at 1 frame
        assert spacing == Spacing(eval_ms=10.0, train_range_ms=(10.0, 20.0))

    def test_mixed_cameras_span_the_fastest_and_the_slowest(self):
        spacing = Spacing.for_frame_rates([120, 190, 120])

        assert spacing.train_range_ms == (5.26, 16.67)
        # one frame of the slowest camera: the shortest every camera can do
        assert spacing.eval_ms == 8.33

    def test_a_slow_camera_widens_the_range(self):
        assert Spacing.for_frame_rates([120, 190, 30]).train_range_ms == (5.26, 66.67)

    def test_no_frame_rate_is_refused(self):
        with pytest.raises(ValueError, match="frame rates"):
            Spacing.for_frame_rates([0])


class TestBuild:
    def test_exported_names_carry_the_clip_and_frame(self):
        assert exported_frame(Path("clip_x_000123.jpg")) == ("clip_x", 123)

    def test_each_source_gets_a_folder_and_the_combined_yaml_lists_them(self, tmp_path):
        import yaml

        data = export(tmp_path / "export", {"train": [5], "valid": [6]})
        out = tmp_path / "out"

        build("one", data, FakeFrames(100), out)
        build("two", data, FakeFrames(100), out)

        combined = yaml.safe_load((out / "data.yaml").read_text())
        assert len(combined["train"]) == 2
        assert len(combined["val"]) == 2
        assert combined["test"] == []
        assert (out / "train_overrides.yaml").is_file()
        assert (out / "one" / "labels" / "train" / "clip_a_000005.txt").is_file()

    def test_motion_yaml_records_the_spacings_and_each_record(self, tmp_path):
        import yaml

        data = export(tmp_path / "export", {"valid": [6]})
        out = tmp_path / "out"

        build("one", data, FakeFrames(100), out, seed=3)

        recorded = yaml.safe_load((out / "motion.yaml").read_text())
        assert recorded["frame_spacing_range_ms"] == [10.0, 20.0]
        assert recorded["frame_spacing_ms"] == 10.0
        assert recorded["sources"]["one"] == {
            "export": str(data),
            "frames_from": "fake-100",
            "seed": 3,
            "frame_rates": [100, 100],
        }
        assert read_spacing(out) == Spacing(10.0, (10.0, 20.0))

    def test_validation_is_one_frame_of_the_slowest_camera(self, tmp_path):
        data = export(tmp_path / "export", {"valid": [20]})

        spacing, stacked = build("one", data, FakeFrames(100), tmp_path / "out")

        assert spacing.eval_ms == 10.0
        assert first_pixel(
            tmp_path / "out" / "one" / "images" / "valid" / "clip_a_000020.jpg"
        ) == pytest.approx([180, 190, 200], abs=2)
        assert stacked["one"] == {("valid", 10.0): 1}

    def test_a_slower_source_rebuilds_the_others(self, tmp_path):
        data = export(tmp_path / "export", {"valid": [20]})
        out = tmp_path / "out"
        build("fast", data, FakeFrames(100), out)

        # 50 fps: validation becomes 20 ms, 2 frames of the 100 fps source
        spacing, stacked = build("slow", data, FakeFrames(50), out)

        assert spacing.eval_ms == 20.0
        assert set(stacked) == {"fast", "slow"}
        assert first_pixel(
            out / "fast" / "images" / "valid" / "clip_a_000020.jpg"
        ) == pytest.approx([160, 180, 200], abs=2)

    def test_a_source_at_known_rates_leaves_the_others_alone(self, tmp_path):
        data = export(tmp_path / "export", {"valid": [20]})
        out = tmp_path / "out"
        build("one", data, FakeFrames(100), out)

        _, stacked = build("two", data, FakeFrames(100), out)

        assert set(stacked) == {"two"}

    def test_a_source_without_a_record_is_refused(self, tmp_path):
        data = export(tmp_path / "export", {"valid": [20]})
        out = tmp_path / "out"
        (out / "old").mkdir(parents=True)
        (out / "old" / "data.yaml").write_text("train: []\n")

        with pytest.raises(ValueError, match="new --out"):
            build("one", data, FakeFrames(100), out)

    def test_a_training_image_is_the_stack_the_detector_builds(self, tmp_path):
        # Training writes stacks to files; inference builds them frame by
        # frame. Same spacing, same frames: the same image, up to JPEG.
        frames = FakeFrames(120)
        data = export(tmp_path / "export", {"valid": [12]})
        spacing, _ = build("one", data, frames, tmp_path / "out")

        stacker = FrameStacker(spacing.eval_ms)
        stacker.set_fps(120)
        for index in range(13):
            live = stacker.push(frames.frame(index), index)

        written = cv2.imread(
            str(tmp_path / "out" / "one" / "images" / "valid" / "clip_a_000012.jpg")
        )
        assert np.abs(written.astype(int) - live.astype(int)).max() <= 2


class TestVideoOfAClip:
    def videos(self, tmp_path, *names):
        for name in names:
            (tmp_path / f"{name}.mp4").write_bytes(b"")
        return VideoFrames(tmp_path)

    def test_the_video_is_named_like_the_clip(self, tmp_path):
        frames = self.videos(tmp_path, "rally", "other")

        assert frames.video("rally").name == "rally.mp4"

    def test_a_renamed_video_is_found_by_its_recording_time(self, tmp_path):
        frames = self.videos(tmp_path, "court_2_20260102_030405-cut")

        assert (
            frames.video("camera_20260102_030405-cut").stem
            == "court_2_20260102_030405-cut"
        )

    def test_no_guess_between_two_videos_of_one_recording(self, tmp_path):
        frames = self.videos(tmp_path, "a_20260102_030405", "b_20260102_030405")

        with pytest.raises(FileNotFoundError, match="Several"):
            frames.video("c_20260102_030405")

    def test_a_clip_without_a_video_is_refused(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No video"):
            self.videos(tmp_path, "rally").video("other")


class TestFramesFrom:
    """One path says where the full footage is; its kind says how to read it."""

    def test_a_folder_is_videos(self, tmp_path):
        assert isinstance(frames_from(tmp_path), VideoFrames)

    def test_a_yaml_is_a_dataset_of_images(self, tmp_path):
        (tmp_path / "points.csv").write_text("image,clip_id,frame\n")
        source = tmp_path / "source.yaml"
        source.write_text(f"frames_dir: {tmp_path}\nfps: 190\n")

        frames = frames_from(source)

        assert isinstance(frames, ImageFrames)
        assert frames.fps("any") == 190

    def test_anything_else_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="folder of videos"):
            frames_from(tmp_path / "missing")


class TestWeightsSpacing:
    """Inference reads the spacing through the weights, so nobody sets it."""

    def checkpoint(self, tmp_path, data):
        import torch

        path = tmp_path / "best.pt"
        torch.save({"train_args": {"data": str(data)}}, path)
        return path

    def test_weights_find_the_spacing_beside_their_dataset(self, tmp_path):
        dataset = tmp_path / "datasets"
        dataset.mkdir()
        (dataset / "motion.yaml").write_text(
            "frame_spacing_ms: 8.33\nframe_spacing_range_ms: [5.26, 16.67]\n"
        )

        spacing = weights_spacing(self.checkpoint(tmp_path, dataset / "data.yaml"))

        assert spacing == Spacing(8.33, (5.26, 16.67))

    def test_single_frame_weights_have_none(self, tmp_path):
        dataset = tmp_path / "datasets"
        dataset.mkdir()

        assert weights_spacing(self.checkpoint(tmp_path, dataset / "data.yaml")) is None

    def test_a_hailo_model_has_none(self, tmp_path):
        assert weights_spacing(tmp_path / "shuttle_hailo_model") is None


class TestOutsideTheTrainedRange:
    def test_a_frame_rate_that_cannot_reach_the_range_is_warned_about(self, caplog):
        stacker = FrameStacker(8.33, train_range_ms=(5.26, 16.67))

        stacker.set_fps(30)  # one frame is 33 ms, twice the longest trained

        assert "outside" in caplog.text

    def test_a_frame_rate_inside_the_range_is_quiet(self, caplog):
        stacker = FrameStacker(8.33, train_range_ms=(5.26, 16.67))

        stacker.set_fps(190)

        assert "outside" not in caplog.text


class TestCommandsResolveTheSpacing:
    """review and evaluate: an override, else the weights, else the manifest."""

    @pytest.fixture
    def weights(self, monkeypatch):
        import sokil.motion

        found = {}
        monkeypatch.setattr(
            sokil.motion, "weights_spacing", lambda path: found.get(path)
        )
        return found

    def test_an_override_wins(self, weights):
        from sokil.cli import _shuttle_spacing

        weights["best.pt"] = Spacing(8.33, (5.26, 16.67))

        assert _shuttle_spacing(9.0, "best.pt", False, {}) == (9.0, None)

    def test_the_weights_are_read_when_nothing_is_given(self, weights):
        from sokil.cli import _shuttle_spacing

        weights["best.pt"] = Spacing(8.33, (5.26, 16.67))

        assert _shuttle_spacing(None, "best.pt", False, {}) == (8.33, (5.26, 16.67))

    def test_the_manifest_speaks_only_for_the_published_weights(self, weights):
        from sokil.cli import _shuttle_spacing

        expects = {"frame_spacing_ms": 8.33, "frame_spacing_range_ms": [5.26, 16.67]}

        assert _shuttle_spacing(None, "shuttle.pt", True, expects) == (
            8.33,
            (5.26, 16.67),
        )
        assert _shuttle_spacing(None, "mine.pt", False, expects) == (0.0, None)

    def test_single_frame_weights_get_no_stacking(self, weights):
        from sokil.cli import _shuttle_spacing

        assert _shuttle_spacing(None, "best.pt", True, {}) == (0.0, None)
