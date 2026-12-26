"""
Degrade clean synthetic renders into camera-like frames and write a YOLO-seg
dataset.

    uv run python tools/synth/court/degrade.py \
        --renders training/synthetic/renders \
        --out training/synthetic/court/datasets

Per frame, each step seeded from (seed, render index, variant):

1. lens distortion (real calibration, random strength); labels warped too
2. defocus and resolution loss
3. grayscale, exactly as ``sokil.video`` / ``sokil.training.dataset`` do
4. auto-exposure to the real footage's brightness, vignetting, gain + noise
5. mains flicker: frame brightness and rolling-shutter banding
6. H.264 (ffmpeg, libx264) or JPEG compression

The output mirrors ``training/court/datasets``: ``images|labels/{train,valid}``
plus ``data.yaml``. There is no synthetic test split, since the test set
stays real. All variants of one render land in the same split.

The default ``--out`` sits under ``training/synthetic/<model>/datasets`` so the
regular trainer can pretrain on it by swapping the training root:

    SOKIL_TRAINING_ROOT=training/synthetic uv run sokil train-model --model court
"""

import argparse
import hashlib
import json
import random
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# Distortion measured on a 640x480 Raspberry Pi global-shutter camera
# (fx ~= 720 px), as `sokil calibrate` reports it.
REAL_DISTORTION = np.array([-0.466, 0.827, 0.0, -0.001, -1.296])

VALID_FRACTION = 0.1

# How hard each step hits: what the court dataset was built with.
DEGRADATION = {
    "defocus": (0.4, (0.4, 1.5)),
    "resolution": (0.3, (0.5, 0.85)),
    "vignette": (0.5, (0.1, 0.4)),
    "gain": (1.0, 2.5),
    "shot_noise": (0.0, 0.25),
    "read_noise": (0.3, 1.5),
    "banding": 0.25,
    "h264": 0.7,
    "crf": (20, 38),
    "jpeg": (35, 90),
}
JPEG_OUT_QUALITY = 95  # cv2.imwrite default, as the real dataset export


# --- geometry ----------------------------------------------------------------
def label_to_mask(label_path, size):
    w, h = size
    mask = np.zeros((h, w), np.uint8)
    for line in label_path.read_text().splitlines():
        values = list(map(float, line.split()[1:]))
        pts = (np.array(values).reshape(-1, 2) * [w, h]).round().astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask


def mask_to_label(mask):
    """Largest outer contour as a YOLO-seg polygon line, or None."""
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    contour = cv2.approxPolyDP(contour, 0.7, True).reshape(-1, 2)
    if len(contour) < 3:
        return None
    coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in contour)
    return f"0 {coords}\n"


def distortion_maps(size, focal_px, dist):
    """
    remap() maps that turn a pinhole render into a distorted frame.

    Barrel distortion pulls the frame corners from outside the render, so the
    output focal length is zoomed in until every border pixel samples inside it.
    """
    w, h = size
    k_src = np.array([[focal_px, 0, w / 2], [0, focal_px, h / 2], [0, 0, 1]])
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    grid = np.stack([xs.ravel(), ys.ravel()], axis=1).reshape(-1, 1, 2)
    border = (
        np.concatenate(
            [
                np.stack([np.arange(w), np.zeros(w)], 1),
                np.stack([np.arange(w), np.full(w, h - 1)], 1),
                np.stack([np.zeros(h), np.arange(h)], 1),
                np.stack([np.full(h, w - 1), np.arange(h)], 1),
            ]
        )
        .astype(np.float32)
        .reshape(-1, 1, 2)
    )

    zoom = 1.0
    while zoom < 2.0:
        k_out = k_src.copy()
        k_out[0, 0] = k_out[1, 1] = focal_px * zoom
        src = cv2.undistortPoints(border, k_out, dist, P=k_src).reshape(-1, 2)
        if (
            (src[:, 0] >= 0).all()
            and (src[:, 0] <= w - 1).all()
            and (src[:, 1] >= 0).all()
            and (src[:, 1] <= h - 1).all()
        ):
            break
        zoom += 0.02
    src = cv2.undistortPoints(grid, k_out, dist, P=k_src).reshape(h, w, 2)
    return src[..., 0].copy(), src[..., 1].copy(), zoom


# --- photometric -------------------------------------------------------------
def h264_roundtrip(gray, crf, preset):
    h, w = gray.shape
    encode = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            f"{w}x{h}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-f",
            "h264",
            "-",
        ],
        input=gray.tobytes(),
        capture_output=True,
        check=True,
    )
    decode = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "h264",
            "-i",
            "-",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        input=encode.stdout,
        capture_output=True,
        check=True,
    )
    return np.frombuffer(decode.stdout, np.uint8)[: w * h].reshape(h, w)


def degrade(img, masks, focal_px, rng, nrng):
    """
    Return (degraded BGR uint8 image, masks, params).

    masks are the label regions (the court polygon); geometric steps move
    them with the image.
    """
    p = {}
    cfg = DEGRADATION
    h, w = img.shape[:2]

    if rng.random() < 0.5:
        p["distortion"] = rng.uniform(0.3, 1.0)
        map_x, map_y, p["zoom"] = distortion_maps(
            (w, h), focal_px, REAL_DISTORTION * p["distortion"]
        )
        img = cv2.remap(
            img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        masks = [
            np.where(
                cv2.remap(m, map_x, map_y, cv2.INTER_LINEAR) >= 128, 255, 0
            ).astype(np.uint8)
            for m in masks
        ]

    chance, sigma = cfg["defocus"]
    if rng.random() < chance:
        p["defocus_sigma"] = rng.uniform(*sigma)
        img = cv2.GaussianBlur(img, (0, 0), p["defocus_sigma"])
    chance, scale = cfg["resolution"]
    if rng.random() < chance:
        p["resolution_scale"] = rng.uniform(*scale)
        small = cv2.resize(
            img,
            None,
            fx=p["resolution_scale"],
            fy=p["resolution_scale"],
            interpolation=cv2.INTER_AREA,
        )
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # auto-exposure: real frames average ~110-122 grey (p10-p90); renders are darker
    p["ae_target"] = rng.uniform(80.0, 150.0)
    gray *= min(p["ae_target"] / max(float(gray.mean()), 1.0), 6.0)

    chance, strength = cfg["vignette"]
    if rng.random() < chance:
        p["vignette"] = rng.uniform(*strength)
        ys, xs = np.mgrid[0:h, 0:w]
        r2 = ((xs - w / 2) ** 2 + (ys - h / 2) ** 2) / ((w / 2) ** 2 + (h / 2) ** 2)
        gray *= 1.0 - p["vignette"] * r2

    # underexposed sensor + analogue gain: noise grows with the gain
    p["gain"] = rng.uniform(*cfg["gain"])
    p["shot_noise"] = rng.uniform(*cfg["shot_noise"])
    p["read_noise"] = rng.uniform(*cfg["read_noise"])
    signal = gray / p["gain"]
    sigma = np.sqrt(p["shot_noise"] * signal + p["read_noise"] ** 2)
    gray = (signal + nrng.standard_normal(gray.shape).astype(np.float32) * sigma) * p[
        "gain"
    ]

    # 100 Hz flicker at high fps: per-frame brightness, banding on rolling shutters
    p["flicker_gain"] = rng.uniform(0.88, 1.1)
    gray *= p["flicker_gain"]
    if rng.random() < cfg["banding"]:
        p["banding"] = (
            rng.uniform(0.02, 0.08),
            rng.uniform(40, 300),
            rng.uniform(0, 2 * np.pi),
        )
        amp, period, phase = p["banding"]
        rows = 1.0 + amp * np.sin(2 * np.pi * np.arange(h) / period + phase)
        gray *= rows[:, None].astype(np.float32)

    gray = np.clip(gray, 0, 255).round().astype(np.uint8)

    if rng.random() < cfg["h264"]:
        p["h264_crf"] = rng.randint(*cfg["crf"])
        preset = rng.choice(["ultrafast", "veryfast", "medium"])
        p["h264_preset"] = preset
        gray = h264_roundtrip(gray, p["h264_crf"], preset)
    else:
        p["jpeg_quality"] = rng.randint(*cfg["jpeg"])
        _ok, buf = cv2.imencode(
            ".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, p["jpeg_quality"]]
        )
        gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), masks, p


# --- dataset -------------------------------------------------------------------
def split_of(name):
    digest = hashlib.sha1(name.encode()).digest()
    return "valid" if digest[0] / 256 < VALID_FRACTION else "train"


def process(job):
    renders, out, name, variant, seed = job
    meta = json.loads((renders / "meta" / f"{name}.json").read_text())
    rng = random.Random(f"{seed}/{meta['index']}/{variant}")
    nrng = np.random.default_rng(rng.getrandbits(64))

    img = cv2.imread(str(renders / "images" / f"{name}.png"), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    label_path = renders / "labels" / f"{name}.txt"
    masks = [label_to_mask(label_path, (w, h))]
    img, masks, params = degrade(img, masks, meta["camera"]["focal_px"], rng, nrng)

    label = mask_to_label(masks[0])
    if label is None:
        return None
    split = split_of(name)
    stem = f"{name}_v{variant}"
    cv2.imwrite(
        str(out / "images" / split / f"{stem}.jpg"),
        img,
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_OUT_QUALITY],
    )
    (out / "labels" / split / f"{stem}.txt").write_text(label)
    return {"image": stem, "split": split, "render": name, "variant": variant, **params}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--renders", type=Path, default=Path("training/synthetic/renders")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("training/synthetic/court/datasets")
    )
    parser.add_argument(
        "--variants", type=int, default=1, help="degraded copies per render"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N renders"
    )
    parser.add_argument(
        "--include",
        type=Path,
        action="append",
        default=[],
        help="another YOLO dataset (with images/train, images/valid) to list in "
        "data.yaml beside the synthetic frames, e.g. real pretraining data",
    )
    args = parser.parse_args()

    for kind in ("images", "labels"):
        for split in ("train", "valid"):
            (args.out / kind / split).mkdir(parents=True, exist_ok=True)

    names = sorted(p.stem for p in (args.renders / "labels").glob("synth_*.txt"))[
        : args.limit
    ]
    jobs = [
        (args.renders, args.out, n, v, args.seed)
        for n in names
        for v in range(args.variants)
    ]

    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, record in enumerate(pool.map(process, jobs, chunksize=8), 1):
            if record is not None:
                records.append(record)
            if i % 100 == 0 or i == len(jobs):
                print(f"[degrade] {i}/{len(jobs)}", flush=True)

    with open(args.out / "degrade.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    train = ["images/train"] + [
        str((d / "images" / "train").resolve()) for d in args.include
    ]
    val = ["images/valid"] + [
        str((d / "images" / "valid").resolve()) for d in args.include
    ]
    (args.out / "data.yaml").write_text(
        f"path: {args.out.resolve()}\n"
        f"train: {json.dumps(train)}\n"
        f"val: {json.dumps(val)}\n"
        "nc: 1\n"
        "names:\n"
        "  0: Court\n"
    )
    counts = {s: sum(r["split"] == s for r in records) for s in ("train", "valid")}
    print(
        f"[degrade] wrote {counts} ({len(jobs) - len(records)} dropped) to {args.out}"
    )


if __name__ == "__main__":
    main()
