"""
Write a converted dataset's clips as videos, for the landing dataset.

    uv run python tools/datasets/make_videos.py tools/datasets/katowice/source.yaml

The landing dataset is built from videos (see docs/dataset.md): court keypoints,
landing labels and evaluation all open dataset/videos/<clip_id>.mp4. A source
that came as frames is stitched back together at the rate it was recorded
(source.yaml ``fps``), near-lossless, turned by ``rotate`` so up in the world
is up in the video: the hit detector reads image y as down.

Which clips: those with a row where ``videos.only_clips_with`` is 1 (Katowice: a
ground touch), or every clip when it is not set.

Frames are ordered by the ``frame`` column and found through the ``image``
column, so nothing depends on how the files are named. Video frame 0 is a
clip's first frame on disk; video_frames.csv, written next to points.csv, maps
every source frame to its video frame, so labels made on either side can be
carried to the other. A clip with a gap in its frame numbers is refused: its
video would run fast through the gap.

Runs on the host: it reads only the frames the sandboxed conversion re-encoded,
and ffmpeg is handed them as an image sequence, never as a container to parse.
"""

import argparse
import csv
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

from source import REPO, load, read_points

# ffmpeg transpose filter values
ROTATIONS = {"clockwise": ["-vf", "transpose=1"], "none": []}


def write_video(images: list[Path], fps: float, out: Path, rotate: str):
    """Encode the images in order, through numbered links so names don't matter."""
    suffix = images[0].suffix
    with tempfile.TemporaryDirectory() as tmp:
        for index, image in enumerate(images):
            (Path(tmp) / f"{index:06d}{suffix}").symlink_to(image.resolve())
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(Path(tmp) / f"%06d{suffix}"),
                *ROTATIONS[rotate],
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "10",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out),
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="the dataset's source.yaml")
    parser.add_argument(
        "--frames-dir",
        type=Path,
        help="folder of converted images (default: source.yaml frames_dir)",
    )
    parser.add_argument("--out", type=Path, default=REPO / "dataset/videos")
    parser.add_argument(
        "--override", action="store_true", help="Replace videos already written"
    )
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is not installed")

    source = load(args.source)
    root = args.frames_dir or source["frames_dir"]
    fps = float(source["fps"])
    rotate = source.get("rotate", "none")
    if rotate not in ROTATIONS:
        raise SystemExit(f"rotate {rotate!r} is not one of {sorted(ROTATIONS)}")
    only_clips_with = source.get("videos", {}).get("only_clips_with")

    by_clip = defaultdict(list)
    for row in read_points(root):
        by_clip[row["clip_id"]].append(row)
    if only_clips_with:
        by_clip = {
            clip: rows
            for clip, rows in by_clip.items()
            if any(row[only_clips_with] == "1" for row in rows)
        }

    args.out.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    frame_map = []
    marked = f"{only_clips_with} at video frame" if only_clips_with else ""
    print(f"{'clip':24} {'frames':>6} {marked:>24}")
    for clip in sorted(by_clip):
        rows = sorted(by_clip[clip], key=lambda row: int(row["frame"]))
        first, last = int(rows[0]["frame"]), int(rows[-1]["frame"])
        if len(rows) != last - first + 1:
            raise SystemExit(f"{clip} has missing frames between {first} and {last}")

        for video_frame, row in enumerate(rows):
            frame_map.append(
                {"clip_id": clip, "frame": row["frame"], "video_frame": video_frame}
            )

        out = args.out / f"{clip}.mp4"
        if out.exists() and not args.override:
            skipped += 1
        else:
            write_video([root / row["image"] for row in rows], fps, out, rotate)
            written += 1

        at = (
            ", ".join(
                str(i) for i, row in enumerate(rows) if row[only_clips_with] == "1"
            )
            if only_clips_with
            else ""
        )
        note = f"  (frames start at {first})" if first else ""
        print(f"{clip:24} {len(rows):6} {at:>24}{note}")

    with open(root / "video_frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["clip_id", "frame", "video_frame"])
        writer.writeheader()
        writer.writerows(frame_map)

    print(
        f"\n{written} written, {skipped} already there (--override to rewrite) "
        f"-> {args.out}; frame map -> {root / 'video_frames.csv'}"
    )


if __name__ == "__main__":
    main()
