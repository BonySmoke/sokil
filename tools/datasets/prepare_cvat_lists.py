"""
Split a converted dataset by viewpoint and draft a box for every labelled frame.

    uv run python tools/datasets/prepare_cvat_lists.py tools/datasets/katowice/source.yaml \
        --hand-boxes training/pretrain/shuttle/datasets/labels

Writes one frame list per split (<name>_train.csv, <name>_validation.csv,
<name>_test.csv) next to points.csv, for

    uv run sokil create-cvat-task --model shuttle --project-name "Shuttle Pretrain" \
        --frames-dir training/pretrain/katowice \
        --frame-list training/pretrain/katowice/katowice_test.csv \
        --subset Test --task-name katowice-test

Whole viewpoint groups are held out (source.yaml ``groups`` and ``splits``),
so the validation and test splits are viewpoints training never saw. Every
frame with a visible point is listed. A frame already boxed by hand
(``--hand-boxes``) keeps its box; the rest get a draft box centred
on the point, sized from the hand boxes of the same camera.

Runs on the host: it reads only files the sandboxed conversion re-encoded.
"""

import argparse
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from source import group_of, load, read_points, split_of

SPLITS = ("train", "validation", "test")


def read_user_boxes(labels_dir: Path, frames: dict[str, dict]) -> dict[str, tuple]:
    """Boxes from an earlier export of these frames, in frame pixels."""
    boxes = {}
    for label in labels_dir.rglob("*.txt"):
        row = frames.get(label.stem)
        lines = label.read_text().split()
        if row is None or not lines:
            continue
        _, cx, cy, w, h = (float(v) for v in lines[:5])
        width, height = row["size"]
        boxes[label.stem] = (
            (cx - w / 2) * width,
            (cy - h / 2) * height,
            (cx + w / 2) * width,
            (cy + h / 2) * height,
        )
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="the dataset's source.yaml")
    parser.add_argument(
        "--frames-dir",
        type=Path,
        help="folder of converted images (default: source.yaml frames_dir)",
    )
    parser.add_argument(
        "--hand-boxes",
        type=Path,
        required=True,
        help="YOLO labels of frames already boxed by hand, e.g. an earlier "
        "export; they set the size of the draft boxes",
    )
    args = parser.parse_args()

    source = load(args.source)
    root = args.frames_dir or source["frames_dir"]
    hand_boxes = args.hand_boxes
    held_out = source.get("splits", {})

    overlap = set(held_out.get("validation", [])) & set(held_out.get("test", []))
    if overlap:
        parser.error(f"In both validation and test: {', '.join(sorted(overlap))}")

    rows = read_points(root)
    camera = source["groups"]["column"]
    known = {group_of(source, row) for row in rows}
    unknown = (
        set(held_out.get("validation", [])) | set(held_out.get("test", []))
    ) - known
    if unknown:
        parser.error(f"Unknown groups {sorted(unknown)}; known: {sorted(known)}")

    frames = {}
    for row in rows:
        with Image.open(root / row["image"]) as image:
            row["size"] = image.size
        frames[Path(row["image"]).stem] = row

    user = read_user_boxes(hand_boxes, frames)

    sizes = defaultdict(list)
    for stem, (x1, y1, x2, y2) in user.items():
        sizes[frames[stem][camera]].append((x2 - x1, y2 - y1))
    everything = [size for camera in sizes.values() for size in camera]
    if not everything:
        parser.error(f"No hand-drawn boxes found under {hand_boxes}")

    def median_size(camera):
        # a camera with too few boxes to trust borrows the overall median
        pool = sizes[camera] if len(sizes[camera]) >= 5 else everything
        return (
            statistics.median(w for w, _ in pool),
            statistics.median(h for _, h in pool),
        )

    out = {split: [] for split in SPLITS}
    sources = Counter()
    for stem, row in frames.items():
        if stem in user:
            box, box_source = user[stem], "hand"
        elif row["visible"] == "1" and row["x"]:
            width, height = row["size"]
            w, h = median_size(row[camera])
            x, y = float(row["x"]), float(row["y"])
            box = (
                max(0.0, x - w / 2),
                max(0.0, y - h / 2),
                min(width, x + w / 2),
                min(height, y + h / 2),
            )
            box_source = "point"
        else:
            continue
        split = split_of(source, group_of(source, row))
        sources[split, box_source] += 1
        out[split].append(
            {
                "image": row["image"],
                "clip_id": row["clip_id"],
                camera: row[camera],
                **dict(zip(("x1", "y1", "x2", "y2"), (f"{v:.1f}" for v in box))),
                "box_source": box_source,
            }
        )

    for split in SPLITS:
        path = root / f"{source['name']}_{split}.csv"
        listed = sorted(out[split], key=lambda r: r["image"])
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "image",
                    "clip_id",
                    camera,
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "box_source",
                ],
            )
            writer.writeheader()
            writer.writerows(listed)
        cameras = sorted({r[camera] for r in listed})
        print(
            f"{split:10} {len(listed):4} frames "
            f"({sources[split, 'hand']} hand, {sources[split, 'point']} drafts), "
            f"{len({r['clip_id'] for r in listed})} clips -> {path.name}"
        )
        print(f"           cameras: {', '.join(cameras)}")


if __name__ == "__main__":
    main()
