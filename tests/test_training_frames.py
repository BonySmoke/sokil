"""
Choosing the single frame a static clip's court is annotated on.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from sokil.training.frames import extract_court_frame, frame_list_boxes, list_frames

WIDTH, HEIGHT, FRAMES = 160, 120, 30


@pytest.fixture
def clip(tmp_path) -> Path:
    """An empty court with one moving object crossing it."""
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (WIDTH, HEIGHT)
    )
    court = np.full((HEIGHT, WIDTH, 3), 30, np.uint8)
    cv2.rectangle(court, (20, 20), (140, 100), (255, 255, 255), 1)

    for index in range(FRAMES):
        frame = court.copy()
        cv2.circle(frame, (10 + index * 5, 60), 8, (0, 0, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def red_pixels(image) -> int:
    return int(((image[:, :, 2] > 150) & (image[:, :, 0] < 100)).sum())


class TestCourtFrame:
    def test_is_named_as_the_clip_s_first_frame(self, clip, tmp_path):
        path = extract_court_frame(clip, tmp_path / "out")

        assert path.name == "clip_000000.jpg"

    def test_the_median_leaves_an_empty_court(self, clip, tmp_path):
        # The point of the median: whoever was standing on the line is gone,
        # so the intersection under them can be clicked.
        path = extract_court_frame(clip, tmp_path / "out")

        assert red_pixels(cv2.imread(str(path))) == 0

    def test_the_first_frame_keeps_whoever_was_on_court(self, clip, tmp_path):
        path = extract_court_frame(clip, tmp_path / "out", median=False)

        assert red_pixels(cv2.imread(str(path))) > 0

    def test_the_court_itself_survives_the_median(self, clip, tmp_path):
        path = extract_court_frame(clip, tmp_path / "out")

        image = cv2.imread(str(path))
        assert int((image > 200).sum()) > 100

    def test_an_unreadable_video_says_so(self, tmp_path):
        (tmp_path / "broken.mp4").write_bytes(b"not a video")

        with pytest.raises(ValueError, match="Could not open video"):
            extract_court_frame(tmp_path / "broken.mp4", tmp_path / "out")


class TestListFrames:
    @pytest.fixture
    def frames_dir(self, tmp_path) -> Path:
        root = tmp_path / "frames"
        for clip, frame in [("a", 0), ("a", 5), ("b", 0)]:
            (root / clip).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(root / clip / f"{clip}_{frame:06d}.jpg"), np.zeros((4, 4), np.uint8)
            )
        (root / "notes.txt").write_text("not a frame")
        return root

    def write_list(self, tmp_path, *images) -> Path:
        path = tmp_path / "selection.csv"
        path.write_text("image,visible\n" + "".join(f"{i},1\n" for i in images))
        return path

    def test_takes_every_image_in_name_order(self, frames_dir):
        names = [p.name for p in list_frames(frames_dir)]
        assert names == ["a_000000.jpg", "a_000005.jpg", "b_000000.jpg"]

    def test_narrows_to_the_listed_frames(self, frames_dir, tmp_path):
        listed = self.write_list(tmp_path, "b/b_000000.jpg", "a/a_000005.jpg")
        names = [p.name for p in list_frames(frames_dir, listed)]
        assert names == ["b_000000.jpg", "a_000005.jpg"]

    def test_refuses_a_listed_frame_that_does_not_exist(self, frames_dir, tmp_path):
        with pytest.raises(ValueError, match="does not exist"):
            list_frames(frames_dir, self.write_list(tmp_path, "a/a_000001.jpg"))

    def test_refuses_a_path_outside_the_folder(self, frames_dir, tmp_path):
        cv2.imwrite(str(tmp_path / "x_000000.jpg"), np.zeros((4, 4), np.uint8))
        with pytest.raises(ValueError, match="outside"):
            list_frames(frames_dir, self.write_list(tmp_path, "../x_000000.jpg"))

    def test_refuses_a_list_without_an_image_column(self, frames_dir, tmp_path):
        path = tmp_path / "bad.csv"
        path.write_text("frame\n1\n")
        with pytest.raises(ValueError, match="'image' column"):
            list_frames(frames_dir, path)

    def test_refuses_two_frames_with_one_name(self, frames_dir):
        (frames_dir / "c").mkdir()
        cv2.imwrite(str(frames_dir / "c" / "a_000000.jpg"), np.zeros((4, 4), np.uint8))
        with pytest.raises(ValueError, match="both named"):
            list_frames(frames_dir)


class TestFrameListBoxes:
    def write(self, tmp_path, text):
        path = tmp_path / "list.csv"
        path.write_text(text)
        return path

    def test_reads_boxes_by_frame_name(self, tmp_path):
        path = self.write(
            tmp_path, "image,x1,y1,x2,y2\nclip/clip_000001.jpg,1,2,11,12\n"
        )
        assert frame_list_boxes(path) == {"clip_000001.jpg": (1.0, 2.0, 11.0, 12.0)}

    def test_a_blank_row_has_no_box(self, tmp_path):
        path = self.write(tmp_path, "image,x1,y1,x2,y2\nclip_000001.jpg,,,,\n")
        assert frame_list_boxes(path) == {}

    def test_a_list_without_box_columns_has_no_boxes(self, tmp_path):
        path = self.write(tmp_path, "image\nclip_000001.jpg\n")
        assert frame_list_boxes(path) == {}

    def test_refuses_an_empty_box(self, tmp_path):
        path = self.write(tmp_path, "image,x1,y1,x2,y2\nclip_000001.jpg,5,5,5,9\n")
        with pytest.raises(ValueError, match="Empty box"):
            frame_list_boxes(path)
