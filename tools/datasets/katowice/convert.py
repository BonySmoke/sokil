"""
Convert the Katowice instant-review dataset (Sensors 2022, PMC9655598, CC BY
4.0) into clean frames and a point-label table: the common format the generic
tools in tools/datasets/ read.

Run it only through the sandbox:

    tools/sandbox/run.sh tools/datasets/katowice/convert.py \
        training/pretrain/katowice-download/Artyku_IRS_Sensors \
        training/pretrain/katowice

The file names, checksums and license come from source.yaml next to this
script. Nothing from the archive is extracted to disk or trusted as-is:

* Both downloaded files must match the SHA-256 in source.yaml, so a changed
  or swapped download is refused before it is opened.

* Before anything is decoded, every tar member must be a regular file whose
  path matches the dataset's layout and is within the size limits.
* Every PNG is decoded with a pixel limit, resized to 640 px wide and saved as
  a new JPEG built from raw pixels, so metadata or appended bytes go nowhere.
* The spreadsheet is read with the stdlib XML parser after a DTD/entity check.
  Each cell is parsed strictly, and any row that doesn't validate is dropped
  and counted.

Output in /out:

* ``frames/<clip_id>/<clip_id>_<frame:06d>.jpg``: one folder per clip, named
  the way sokil's CVAT export expects
* ``points.csv``: one row per frame: its image path, clip, frame number and
  camera position, shuttle visibility, its x/y in output pixels and the
  ground-touch flag. The ``image`` and ``frame`` columns are the map between
  files and frame numbers, so later steps never parse file names.
* ``manifest.json``: source, license, archive SHA-256, counts and
  rejections
"""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import tarfile
import warnings
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

import yaml
from PIL import Image

SRC = Path("/src")
OUT = Path("/out")
SOURCE = yaml.safe_load((Path(__file__).parent / "source.yaml").read_text())

ARCHIVE = SOURCE["files"]["archive"]["name"]
ANNOTATIONS_ZIP = SOURCE["files"]["annotations"]["name"]
ANNOTATIONS_XLSX = "katowice_annotation_data.xlsx"

MEMBER = re.compile(
    r"set_katowice_(?P<set>\d{1,24})/2_generated_frames_by_referee_modified_by_annotation/"
    r"(?P<camera>SIDE_[AB]_[A-Z_]{1,40})/(?P<clip>\d{16})_(?P<frame>\d{5})_image\.png"
)

MAX_MEMBERS = 30_000
MAX_MEMBER_BYTES = 10 * 2**20
MAX_TOTAL_BYTES = 8 * 2**30
MAX_XLSX_PART_BYTES = 64 * 2**20
MAX_PIXELS = 4_000_000
OUT_WIDTH = 640
JPEG_QUALITY = 95

Image.MAX_IMAGE_PIXELS = MAX_PIXELS
warnings.simplefilter("error", Image.DecompressionBombWarning)


class Rejected(Exception):
    pass


# --- annotations --------------------------------------------------------------
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _safe_xml(data: bytes):
    head = data[:4096].lower()
    if b"<!doctype" in head or b"<!entity" in head or b"<!entity" in data.lower():
        raise Rejected("XML with a DTD or entity declaration")
    return ET.fromstring(data)


def _read_part(z: zipfile.ZipFile, name: str, limit: int) -> bytes:
    info = z.getinfo(name)
    if info.file_size > limit:
        raise Rejected(f"{name} is {info.file_size} bytes uncompressed")
    data = z.read(info)
    if len(data) > limit:
        raise Rejected(f"{name} grew past its declared size")
    return data


def _bool(value: str) -> bool:
    v = value.strip().lower()
    if v in ("true", "1"):
        return True
    if v in ("false", "0"):
        return False
    raise ValueError(f"not a boolean: {value!r}")


def _coord(value: str, bound: int) -> float:
    v = float(value)
    if not 0 <= v <= bound:
        raise ValueError(f"coordinate {v} outside 0..{bound}")
    return v


def read_annotations(src_w: int = 800, src_h: int = 600) -> tuple[dict, list]:
    """image path -> parsed row, plus the rejected rows."""
    with zipfile.ZipFile(SRC / ANNOTATIONS_ZIP) as outer:
        if outer.namelist() != [ANNOTATIONS_XLSX]:
            raise Rejected(f"unexpected annotation zip contents: {outer.namelist()}")
        xlsx = _read_part(outer, ANNOTATIONS_XLSX, MAX_XLSX_PART_BYTES)

    with zipfile.ZipFile(io.BytesIO(xlsx)) as x:
        shared = []
        if "xl/sharedStrings.xml" in x.namelist():
            for si in _safe_xml(
                _read_part(x, "xl/sharedStrings.xml", MAX_XLSX_PART_BYTES)
            ).iter(f"{NS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{NS}t")))
        sheet = _safe_xml(
            _read_part(x, "xl/worksheets/sheet1.xml", MAX_XLSX_PART_BYTES)
        )

    def cell_value(c) -> str:
        v = c.find(f"{NS}v")
        if v is None or v.text is None:
            return ""
        return shared[int(v.text)] if c.get("t") == "s" else v.text

    rows = sheet.find(f"{NS}sheetData").findall(f"{NS}row")
    columns = {}
    for c in rows[0].findall(f"{NS}c"):
        columns[cell_value(c)] = re.sub(r"\d", "", c.get("r"))
    expected = [
        "set_id",
        "image",
        "timestamp",
        "ground_truth_detected",
        "coordinate_x_ground_truth",
        "coordinate_y_ground_truth",
        "ground_truth_ground_touch",
    ]
    if sorted(columns) != sorted(expected):
        raise Rejected(f"unexpected columns {sorted(columns)}")
    letter = {name: columns[name] for name in expected}

    by_image, rejected = {}, []
    for row in rows[1:]:
        raw = {
            re.sub(r"\d", "", c.get("r")): cell_value(c) for c in row.findall(f"{NS}c")
        }
        get = lambda name, raw=raw: raw.get(letter[name], "")
        try:
            image = get("image")
            m = MEMBER.fullmatch(image)
            if not m:
                raise ValueError("image path does not match the dataset layout")
            set_id = get("set_id")
            if not set_id.isdigit() or int(set_id) != int(m["clip"]):
                raise ValueError("set_id does not match the image name")
            visible = _bool(get("ground_truth_detected"))
            parsed = {
                "set_id": int(set_id),
                "timestamp": float(get("timestamp")),
                "visible": visible,
                "x": _coord(get("coordinate_x_ground_truth"), src_w)
                if visible
                else None,
                "y": _coord(get("coordinate_y_ground_truth"), src_h)
                if visible
                else None,
                "ground_touch": _bool(get("ground_truth_ground_touch") or "false"),
            }
            if image in by_image:
                raise ValueError("duplicate row")
            by_image[image] = parsed
        except (ValueError, IndexError) as error:
            rejected.append({"row": row.get("r"), "reason": str(error)})

    return by_image, rejected


# --- images -------------------------------------------------------------------
def convert(job):
    """Decode one PNG and write it back out as a new JPEG. Returns (w, h, scale)."""
    data, out_path = job
    with Image.open(io.BytesIO(data), formats=["PNG"]) as img:
        if img.width * img.height > MAX_PIXELS:
            raise Rejected(f"{img.width}x{img.height} exceeds the pixel limit")
        img.load()
        mode = "L" if img.mode in ("L", "I;16", "I") else "RGB"
        img = img.convert(mode)
    scale = OUT_WIDTH / img.width
    size = (OUT_WIDTH, round(img.height * scale))
    resized = img.resize(size, Image.Resampling.LANCZOS)
    # fresh image from raw pixels: nothing from the source file's chunks survives
    clean = Image.frombytes(mode, size, resized.tobytes())
    path = OUT / out_path
    path.parent.mkdir(parents=True, exist_ok=True)
    clean.save(path, "JPEG", quality=JPEG_QUALITY)
    return img.width, img.height, scale


def safe_members(tar: tarfile.TarFile):
    count = total = 0
    for member in tar:
        count += 1
        if count > MAX_MEMBERS:
            raise Rejected(f"more than {MAX_MEMBERS} members")
        if member.isdir():
            continue
        if not member.isfile():
            raise Rejected(
                f"{member.name!r} is not a regular file (type {member.type!r})"
            )
        path = PurePosixPath(member.name)
        if path.is_absolute() or ".." in path.parts:
            raise Rejected(f"{member.name!r} escapes the archive")
        if member.size > MAX_MEMBER_BYTES:
            raise Rejected(f"{member.name!r} is {member.size} bytes")
        total += member.size
        if total > MAX_TOTAL_BYTES:
            raise Rejected("archive larger than the total size limit")
        m = MEMBER.fullmatch(member.name)
        if not m:
            raise Rejected(f"{member.name!r} does not match the dataset layout")
        yield member, m


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(2**22):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N frames"
    )
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    print("[katowice] checking the downloaded files", flush=True)
    for entry in SOURCE["files"].values():
        actual = sha256(SRC / entry["name"])
        if actual != entry["sha256"]:
            raise Rejected(
                f"{entry['name']} has SHA-256 {actual}, not the {entry['sha256']} "
                "in source.yaml"
            )

    annotations, rejected_rows = read_annotations()
    print(
        f"[katowice] {len(annotations)} annotation rows, {len(rejected_rows)} rejected",
        flush=True,
    )

    rows, unannotated, failed = [], [], []
    pending = []

    def flush(pool):
        for meta, fut in [(m, pool.submit(convert, j)) for m, j in pending]:
            try:
                src_w, src_h, scale = fut.result()
            except Exception as error:  # noqa: BLE001 - every decode failure is a rejection
                failed.append(
                    {
                        "member": meta["member"],
                        "reason": f"{type(error).__name__}: {error}",
                    }
                )
                continue
            a = meta["annotation"]
            rows.append(
                {
                    "image": meta["out"],
                    "clip_id": meta["clip_id"],
                    "frame": meta["frame"],
                    "camera_position": meta["camera"],
                    "timestamp": a["timestamp"],
                    "visible": int(a["visible"]),
                    "x": f"{a['x'] * scale:.2f}" if a["visible"] else "",
                    "y": f"{a['y'] * scale:.2f}" if a["visible"] else "",
                    "ground_touch": int(a["ground_touch"]),
                    "source_member": meta["member"],
                    "source_size": f"{src_w}x{src_h}",
                }
            )
        pending.clear()
        print(f"[katowice] {len(rows)} frames written", flush=True)

    seen = set()
    with tarfile.open(SRC / ARCHIVE) as tar, ProcessPoolExecutor(args.workers) as pool:
        for member, m in safe_members(tar):
            if args.limit is not None and len(seen) >= args.limit:
                break
            seen.add(member.name)
            annotation = annotations.get(member.name)
            if annotation is None:
                unannotated.append(member.name)
                continue
            clip_id = f"katowice_{int(m['clip'])}"
            frame = int(m["frame"])
            out = f"frames/{clip_id}/{clip_id}_{frame:06d}.jpg"
            data = tar.extractfile(member).read(MAX_MEMBER_BYTES + 1)
            if len(data) != member.size:
                failed.append({"member": member.name, "reason": "size mismatch"})
                continue
            pending.append(
                (
                    {
                        "member": member.name,
                        "out": out,
                        "clip_id": clip_id,
                        "frame": frame,
                        "camera": m["camera"],
                        "annotation": annotation,
                    },
                    (data, out),
                )
            )
            if len(pending) >= 512:
                flush(pool)
        flush(pool)

    rows.sort(key=lambda r: (r["clip_id"], r["frame"]))
    with open(OUT / "points.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["image"])
        writer.writeheader()
        writer.writerows(rows)

    missing = sorted(set(annotations) - seen) if args.limit is None else []
    manifest = {
        "dataset": SOURCE["title"],
        "license": {**SOURCE["license"], "source": SOURCE["url"]},
        "citation": SOURCE["citation"],
        "archive": SOURCE["files"]["archive"],
        "annotations": SOURCE["files"]["annotations"],
        "output": {
            "width": OUT_WIDTH,
            "jpeg_quality": JPEG_QUALITY,
            "coordinates": "pixels of the output frame",
        },
        "counts": {
            "frames": len(rows),
            "visible": sum(r["visible"] for r in rows),
            "ground_touch": sum(r["ground_touch"] for r in rows),
            "clips": len({r["clip_id"] for r in rows}),
            "rejected_rows": len(rejected_rows),
            "unannotated_members": len(unannotated),
            "annotations_without_image": len(missing),
            "failed_images": len(failed),
        },
        "rejected_rows": rejected_rows[:200],
        "unannotated_members": unannotated[:200],
        "annotations_without_image": missing[:200],
        "failed_images": failed[:200],
        "limit": args.limit,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[katowice] done: {json.dumps(manifest['counts'])}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Rejected as error:
        print(f"[katowice] REJECTED: {error}", file=sys.stderr)
        sys.exit(1)
