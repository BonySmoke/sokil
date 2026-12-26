"""
Read a dataset's source.yaml and its converted points table.

Every external dataset is converted, inside the sandbox, into the same shape:

* ``frames/<clip_id>/...``: the frames, one folder per clip
* ``points.csv``: a row per frame with at least ``image`` (path under the
  converted folder), ``clip_id`` and ``frame``, plus whatever labels the
  source has (``visible``, ``x``, ``y``, ``ground_touch``) and the column its
  viewpoints are grouped by

The facts that differ between sources (frame rate, rotation, how viewpoints
group, which groups are held out) live in source.yaml rather than in code, so
the tools beside this module work on any converted dataset.
"""

import csv
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def load(path: Path) -> dict:
    """The source description, with ``frames_dir`` resolved against the repo."""
    source = yaml.safe_load(Path(path).read_text())
    if "frames_dir" in source:
        source["frames_dir"] = REPO / source["frames_dir"]
    return source


def read_points(root: Path) -> list[dict]:
    with open(Path(root) / "points.csv", newline="") as f:
        return list(csv.DictReader(f))


def group_of(source: dict, row: dict) -> str:
    """
    The viewpoint group a row belongs to.

    ``groups.pattern`` is matched against ``groups.column``; its ``group``
    capture (or the whole value, without a pattern) is the group. A value that
    does not match is an error, not a group of its own: it would otherwise
    land in train silently.
    """
    groups = source["groups"]
    value = row[groups["column"]]
    pattern = groups.get("pattern")
    if pattern is None:
        return value
    match = re.fullmatch(pattern, value)
    if match is None:
        raise ValueError(f"{groups['column']} {value!r} does not match {pattern!r}")
    return match["group"]


def split_of(source: dict, group: str) -> str:
    """train, validation or test, from the held-out groups in source.yaml."""
    splits = source.get("splits", {})
    if group in splits.get("test", []):
        return "test"
    if group in splits.get("validation", []):
        return "validation"
    return "train"
