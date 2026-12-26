"""
Select the frames worth annotating, leaving out near-identical ones.

    uv run python tools/datasets/select_frames.py tools/datasets/katowice/source.yaml

Runs on the host against the sandboxed conversion's re-encoded output (needs
OpenCV), so not inside the sandbox. It reads ``points.csv`` and writes ``selection.csv``
next to it: the kept rows plus why each was kept. No frames are deleted.

At high frame rates consecutive frames are the same scene, but the lighting is not:
mains flicker and rolling-shutter banding change brightness and contrast
unevenly from frame to frame, so a plain pixel difference counts every frame
as new. The comparison therefore uses normalised cross-correlation per grid
cell, which ignores gain and offset, and counts the share of textured cells
whose content actually changed.

Walking each clip in order, a frame is kept when:

* it is a ground-touch frame (always: those are the in/out benchmark);
* it is the first frame of its clip;
* the shuttle is visible and has moved at least ``--min-shuttle-movement-px`` since the
  last kept shuttle frame (a shuttle is too small to move the grid score);
* at least ``--scene-change`` of the cells changed since the last kept frame,
  and that frame is at least ``--min-gap-ms`` back (converted to frames
  with source.yaml ``fps``). At 190 fps a player
  barely moves in a few frames, and crowd motion in the stands pushes the
  score over the threshold all the time, so the gap stops a moving scene
  from being kept at nearly the full frame rate.
"""

import argparse
import collections
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from source import load, read_points

GRID_W, GRID_H, CELL = 20, 15, 8  # 160x120 thumbnail in 8x8 cells
MIN_TEXTURE = 20.0  # flat cells correlate as noise; skip them
SAME_CELL_NCC = 0.8


def features(path: Path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"cannot read {path}")
    small = cv2.resize(
        gray, (GRID_W * CELL, GRID_H * CELL), interpolation=cv2.INTER_AREA
    )
    small = cv2.GaussianBlur(small, (0, 0), 0.8).astype(np.float32)
    cells = small.reshape(GRID_H, CELL, GRID_W, CELL).transpose(0, 2, 1, 3)
    cells = cells.reshape(GRID_H, GRID_W, CELL * CELL)
    cells = cells - cells.mean(-1, keepdims=True)
    norm = np.linalg.norm(cells, axis=-1)
    return cells / np.maximum(norm, 1e-3)[..., None], norm


def scene_change(a, b) -> float:
    """Share of cells whose content changed, ignoring brightness and contrast."""
    (cells_a, norm_a), (cells_b, norm_b) = a, b
    ncc = (cells_a * cells_b).sum(-1)
    textured = (norm_a > MIN_TEXTURE) | (norm_b > MIN_TEXTURE)
    return float(((ncc < SAME_CELL_NCC) & textured).mean())


def select_clip(job):
    root, rows, scene_threshold, shuttle_px, min_gap = job
    rows = sorted(rows, key=lambda r: int(r["frame"]))
    kept = []
    last_features = None
    last_shuttle = None
    last_frame = None

    for row in rows:
        feats = features(root / row["image"])
        visible = row["visible"] == "1"
        change = 0.0 if last_features is None else scene_change(last_features, feats)

        reason = None
        if row["ground_touch"] == "1":
            reason = "ground_touch"
        elif last_features is None:
            reason = "first"
        elif visible and (
            last_shuttle is None
            or np.hypot(
                float(row["x"]) - last_shuttle[0], float(row["y"]) - last_shuttle[1]
            )
            >= shuttle_px
        ):
            reason = "shuttle_moved"
        elif change >= scene_threshold and int(row["frame"]) - last_frame >= min_gap:
            reason = "scene_changed"

        if reason:
            kept.append({**row, "keep_reason": reason, "scene_change": f"{change:.3f}"})
            last_features = feats
            last_frame = int(row["frame"])
            if visible:
                last_shuttle = (float(row["x"]), float(row["y"]))

    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="the dataset's source.yaml")
    parser.add_argument(
        "--frames-dir",
        type=Path,
        help="folder of converted images (default: source.yaml frames_dir)",
    )
    parser.add_argument(
        "--scene-change",
        type=float,
        default=0.05,
        help="share of grid cells that must change to keep a frame",
    )
    parser.add_argument(
        "--min-shuttle-movement-px",
        type=float,
        default=24.0,
        help="keep a frame once the shuttle has moved this many pixels",
    )
    parser.add_argument(
        "--min-gap-ms",
        type=float,
        default=50.0,
        help="time between keeps for a scene change",
    )
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    source = load(args.source)
    root = args.frames_dir or source["frames_dir"]
    min_gap = round(args.min_gap_ms * float(source["fps"]) / 1000)
    rows = read_points(root)
    by_clip = collections.defaultdict(list)
    for row in rows:
        by_clip[row["clip_id"]].append(row)

    jobs = [
        (root, clip_rows, args.scene_change, args.min_shuttle_movement_px, min_gap)
        for _, clip_rows in sorted(by_clip.items())
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        kept = [row for clip in pool.map(select_clip, jobs) for row in clip]

    out = root / "selection.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(kept[0]))
        writer.writeheader()
        writer.writerows(kept)

    reasons = collections.Counter(r["keep_reason"] for r in kept)
    visible = sum(r["visible"] == "1" for r in rows)
    kept_visible = sum(r["visible"] == "1" for r in kept)
    print(f"kept {len(kept)} of {len(rows)} frames -> {out}")
    print(
        f"  shuttle visible: {kept_visible} of {visible}; empty: "
        f"{len(kept) - kept_visible} of {len(rows) - visible}"
    )
    print(f"  reasons: {dict(reasons)}")


if __name__ == "__main__":
    main()
