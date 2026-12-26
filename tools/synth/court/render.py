"""
Render randomized frames of the synthetic hall with court-segmentation labels.

Run headless on the scene produced by ``build_scene.py``:

    blender -b training/synthetic/court_scene.blend -P tools/synth/court/render.py -- \
        --out training/synthetic/renders --count 1000 --seed 1

Each frame ``synth_<index>`` writes:

- ``images/synth_<index>.png``  clean render (degradation is a later pass)
- ``labels/synth_<index>.txt``  YOLO-seg polygon, class 0 = Court
- ``meta/synth_<index>.json``   camera pose, intrinsics and sampled scene params

Every frame is seeded from ``(seed, index)``, so ``--start`` / ``--count`` can split
a run across processes or resume it without changing any frame.

The label is the full doubles court (outer edge of the doubles lines) wherever
it is inside the image, computed analytically by projecting the court outline
through the camera, so it is exact and ignores occluders such as the net and
players, matching the real annotations.
"""

import argparse
import colorsys
import json
import math
import random
import sys
import time
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

W, L = 6.10, 13.40
MAT_THICKNESS = 0.0045
COURT_OUTLINE = [(0.0, 0.0), (W, 0.0), (W, L), (0.0, L)]

# share of each viewpoint family in the dataset
VIEW_WEIGHTS = {
    "side_corridor": 0.40,
    "back_corridor": 0.25,
    "diagonal": 0.25,
    "wide": 0.10,
}
MIN_COURT_FRACTION = 0.08  # resample the camera if the court covers less
MAX_CAMERA_TRIES = 200

# canonical-frame court lines (outer measuring edges) each view must show
SIDE = 0.46
BACK = 0.76
DOUBLES_SIDELINE = ((0.0, 0.0), (0.0, L))
SINGLES_SIDELINE = ((SIDE, 0.0), (SIDE, L))
BASELINE = ((0.0, 0.0), (W, 0.0))
LONG_SERVICE = ((0.0, BACK), (W, BACK))
REQUIRED_LINES = {  # view -> [(segment, minimum visible metres)]
    "side_corridor": [(DOUBLES_SIDELINE, 3.0), (SINGLES_SIDELINE, 3.0)],
    "back_corridor": [(BASELINE, 2.5), (LONG_SERVICE, 2.5)],
    "diagonal": [
        (DOUBLES_SIDELINE, 1.5),
        (SINGLES_SIDELINE, 1.0),
        (BASELINE, 1.5),
        (LONG_SERVICE, 1.0),
    ],
    "wide": [],
}


# --- sampling helpers --------------------------------------------------------
def srgb_to_linear(c):
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


def hsv(rng, h, s, v):
    """Sample an sRGB colour from (lo, hi) HSV ranges, return linear RGB."""
    rgb = colorsys.hsv_to_rgb(rng.uniform(*h) % 1.0, rng.uniform(*s), rng.uniform(*v))
    return srgb_to_linear(rgb)


def pick(rng, weighted):
    keys = list(weighted)
    return rng.choices(keys, weights=[weighted[k] for k in keys])[0]


MAT_FAMILIES = {  # (weight, h, s, v)
    "green": (0.35, (0.33, 0.45), (0.35, 0.70), (0.25, 0.55)),
    "blue": (0.20, (0.55, 0.65), (0.35, 0.70), (0.25, 0.55)),
    "grey": (0.15, (0.00, 1.00), (0.00, 0.10), (0.20, 0.50)),
    "red": (0.20, (-0.03, 0.06), (0.40, 0.75), (0.30, 0.60)),
    "any": (0.10, (0.00, 1.00), (0.20, 0.80), (0.20, 0.60)),
}
FLOOR_FAMILIES = {
    "grey": (0.40, (0.00, 1.00), (0.00, 0.08), (0.40, 0.75)),
    "orange": (0.25, (0.04, 0.09), (0.50, 0.80), (0.50, 0.80)),
    "blue": (0.10, (0.55, 0.65), (0.30, 0.60), (0.35, 0.65)),
    "beige": (0.25, (0.08, 0.13), (0.15, 0.40), (0.55, 0.85)),
}


def sample_family(rng, families):
    name = pick(rng, {k: v[0] for k, v in families.items()})
    _, h, s, v = families[name]
    return name, hsv(rng, h, s, v)


# --- scene randomization -----------------------------------------------------
def node(material, name):
    return bpy.data.materials[material].node_tree.nodes[name].outputs[0]


def set_color(material, name, rgb):
    node(material, name).default_value = (*rgb, 1.0)


def set_value(material, name, v):
    node(material, name).default_value = v


def set_hidden(obj, hidden):
    for o in [obj, *obj.children_recursive]:
        o.hide_render = hidden


def set_mat_margins(side, end):
    """Rewrite each mat slab's footprint (8 box vertices, see build_scene.box)."""
    xs = {
        0: -side,
        3: -side,
        4: -side,
        7: -side,
        1: W + side,
        2: W + side,
        5: W + side,
        6: W + side,
    }
    ys = {
        0: -end,
        1: -end,
        4: -end,
        5: -end,
        2: L + end,
        3: L + end,
        6: L + end,
        7: L + end,
    }
    for obj in bpy.data.objects:
        if obj.name.endswith("_mat") and obj.type == "MESH":
            for i, v in enumerate(obj.data.vertices):
                v.co.x, v.co.y = xs[i], ys[i]
            obj.data.update()


def randomize_scene(rng):
    p = {}

    p["mat_family"], mat_rgb = sample_family(rng, MAT_FAMILIES)
    set_color("Mat", "mat_color", mat_rgb)
    set_value("Mat", "mat_dirt", rng.uniform(0.05, 0.6))
    set_value("Mat", "mat_roughness", rng.uniform(0.25, 0.85))

    line_rgb = hsv(rng, (0.10, 0.16), (0.0, 0.25), (0.70, 0.97))
    set_color("Lines", "line_color", line_rgb)
    p["line_wear"] = rng.choice([0.0, rng.uniform(0.0, 0.35)])
    set_value("Lines", "line_wear", p["line_wear"])
    set_value("Lines", "line_dirt", rng.uniform(0.0, 0.4))

    p["floor_family"], floor_rgb = sample_family(rng, FLOOR_FAMILIES)
    set_color("Floor", "floor_color", floor_rgb)
    p["parquet"] = rng.random() < 0.25
    set_value("Floor", "floor_parquet", 1.0 if p["parquet"] else 0.0)
    wood_a = hsv(rng, (0.06, 0.10), (0.45, 0.75), (0.35, 0.75))
    set_color("Floor", "parquet_a", wood_a)
    set_color("Floor", "parquet_b", tuple(c * rng.uniform(0.75, 0.95) for c in wood_a))
    set_value("Floor", "floor_roughness", rng.uniform(0.1, 0.6))
    set_value("Floor", "floor_dirt", rng.uniform(0.05, 0.5))

    set_color("Walls", "wall_color", hsv(rng, (0, 1), (0.0, 0.35), (0.15, 0.80)))

    # painted court straight on the floor, no mat
    p["no_mat"] = rng.random() < 0.15
    side, end = rng.uniform(0.15, 1.2), rng.uniform(0.4, 2.5)
    p["mat_margin"] = (side, end)
    set_mat_margins(side, end)
    for obj in bpy.data.objects:
        if obj.name.endswith("_mat"):
            obj.hide_render = p["no_mat"]

    # neighbouring courts: spacing and presence
    p["court_gap"] = rng.uniform(0.8, 4.0)
    pitch = W + p["court_gap"]
    for name, sign in (("Court_nbr_L", -1), ("Court_nbr_R", 1)):
        root = bpy.data.objects[name]
        root.location.x = sign * pitch
        present = rng.random() < 0.8
        set_hidden(root, not present)
        p[f"{name}_present"] = present

    # other sports' lines under/around the court
    other = bpy.data.objects["OtherSportLines"]
    p["other_lines"] = rng.random() < 0.5
    other.hide_render = not p["other_lines"]
    other.location = (rng.uniform(-4, 4), rng.uniform(-4, 4), 0.0)
    other.rotation_euler.z = rng.choice([0.0, math.pi / 2]) + rng.uniform(-0.03, 0.03)
    if rng.random() < 0.3:
        other_rgb = hsv(rng, (0, 1), (0.0, 0.1), (0.7, 0.95))  # white: hardest
    else:
        other_rgb = hsv(rng, (0, 1), (0.5, 0.9), (0.5, 0.9))
    set_color("OtherLines", "other_lines_color", other_rgb)

    # lighting
    base = rng.uniform(80.0, 450.0)
    warm = rng.uniform(0.0, 0.12)
    for obj in bpy.data.objects:
        if obj.type == "LIGHT":
            on = rng.random() > 0.1
            obj.data.energy = base * rng.uniform(0.7, 1.3) if on else 0.0
            obj.data.color = (1.0, 1.0 - warm * 0.5, 1.0 - warm)
    p["light_energy"] = base
    bpy.context.scene.view_settings.exposure = rng.uniform(-1.0, 0.5)
    p["exposure"] = bpy.context.scene.view_settings.exposure
    return p


# --- camera sampling -----------------------------------------------------------
def sample_view(rng, view):
    """
    Camera position, look-at target and up-roll in a canonical frame: camera
    near the y=0 end, on the x<=W/2 side. ``mirror_view`` then flips it to any
    of the four corners.
    """
    h = rng.uniform(0.2, 1.5)
    if view == "side_corridor":
        x = rng.uniform(-0.8, 0.9)
        if rng.random() < 0.7:  # behind the baseline, looking along the line
            y = rng.uniform(-3.0, -0.2)
        else:  # from mid-court towards the far baseline
            y = rng.uniform(0.0, 6.0)
        target = (rng.uniform(-0.2, 0.9), y + rng.uniform(3.0, 12.0), 0.0)
        pos = (x, y, h)
    elif view == "back_corridor":
        x = rng.uniform(-3.5, -0.3)
        y = rng.uniform(-0.8, 1.4)
        target = (x + rng.uniform(3.0, 9.0), rng.uniform(-0.2, 1.0), 0.0)
        pos = (x, y, h)
    elif view == "diagonal":
        x, y = rng.uniform(-3.0, 0.5), rng.uniform(-3.0, 0.5)
        target = (rng.uniform(0.3, 3.0), rng.uniform(0.8, 6.0), 0.0)
        pos = (x, y, h)
    else:  # wide: elevated, sees most of the court
        h = rng.uniform(1.0, 2.5)
        if rng.random() < 0.5:
            pos = (rng.uniform(0.0, W / 2), rng.uniform(-5.0, -1.5), h)
        else:
            pos = (rng.uniform(-4.0, -1.5), rng.uniform(0.0, L / 2), h)
        target = (
            W / 2 + rng.uniform(-1, 1),
            L / 2 + rng.uniform(-2, 2),
            rng.uniform(0, 0.5),
        )
    return pos, target


def mirror_view(rng, pos, target, lines):
    flip_x, flip_y = rng.random() < 0.5, rng.random() < 0.5

    def f(p):
        x, y, *z = p
        return (W - x if flip_x else x, L - y if flip_y else y, *z)

    lines = [((f(a), f(b)), m) for (a, b), m in lines]
    return f(pos), f(target), lines, flip_x, flip_y


def place_camera(cam, pos, target, roll, focal_px, size):
    w, h = size
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = w, h
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.lens = focal_px * cam.data.sensor_width / w
    cam.data.shift_x = cam.data.shift_y = 0.0
    cam.location = pos
    quat = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y")
    cam.rotation_euler = (
        quat.to_matrix().to_4x4() @ Matrix.Rotation(roll, 4, "Z")
    ).to_euler()
    bpy.context.view_layer.update()


# --- analytic mask -----------------------------------------------------------
def clip_polygon(poly, inside, intersect):
    """One Sutherland-Hodgman pass."""
    out = []
    for i, cur in enumerate(poly):
        prev = poly[i - 1]
        if inside(cur):
            if not inside(prev):
                out.append(intersect(prev, cur))
            out.append(cur)
        elif inside(prev):
            out.append(intersect(prev, cur))
    return out


def project_court(cam, focal_px, size, near=0.05):
    """Court outline in pixels, clipped to the near plane and the image."""
    w, h = size
    to_cam = cam.matrix_world.inverted()
    poly = [tuple(to_cam @ Vector((x, y, 0.0))) for x, y in COURT_OUTLINE]

    # Blender cameras look down -Z; keep points in front of the near plane
    def lerp(a, b, t):
        return tuple(a[k] + (b[k] - a[k]) * t for k in range(len(a)))

    poly = clip_polygon(
        poly,
        lambda p: p[2] <= -near,
        lambda a, b: lerp(a, b, (-near - a[2]) / (b[2] - a[2])),
    )
    pix = [(w / 2 + focal_px * x / -z, h / 2 - focal_px * y / -z) for x, y, z in poly]

    for axis, bound, keep_less in (
        (0, 0.0, False),
        (0, w, True),
        (1, 0.0, False),
        (1, h, True),
    ):
        if not pix:
            break

        def inside(p, axis=axis, bound=bound, keep_less=keep_less):
            return p[axis] <= bound if keep_less else p[axis] >= bound

        def intersect(a, b, axis=axis, bound=bound):
            return lerp(a, b, (bound - a[axis]) / (b[axis] - a[axis]))

        pix = clip_polygon(pix, inside, intersect)
    return pix


def visible_length(cam, focal_px, size, segment, near=0.05, samples=60):
    """Metres of a floor segment that land inside the image, in front of the camera."""
    w, h = size
    to_cam = cam.matrix_world.inverted()
    (x0, y0), (x1, y1) = segment
    inside = 0
    for i in range(samples):
        t = (i + 0.5) / samples
        x, y, z = to_cam @ Vector((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, 0.0))
        if z <= -near:
            u, v = w / 2 + focal_px * x / -z, h / 2 - focal_px * y / -z
            inside += 0 <= u < w and 0 <= v < h
    return inside / samples * math.hypot(x1 - x0, y1 - y0)


def polygon_area(pts):
    return 0.5 * abs(
        sum(
            pts[i][0] * pts[(i + 1) % len(pts)][1]
            - pts[(i + 1) % len(pts)][0] * pts[i][1]
            for i in range(len(pts))
        )
    )


def sample_camera(rng, cam):
    # draw the view once, retry only its pose, so rejections keep VIEW_WEIGHTS
    view = pick(rng, VIEW_WEIGHTS)
    for attempt in range(1, MAX_CAMERA_TRIES + 1):
        pos, target = sample_view(rng, view)
        pos, target, lines, flip_x, flip_y = mirror_view(
            rng, pos, target, REQUIRED_LINES[view]
        )
        roll = math.radians(rng.gauss(0.0, 2.0))
        focal_px = math.exp(rng.uniform(math.log(600), math.log(1700)))
        portrait = view == "wide" and rng.random() < 0.5
        size = (480, 640) if portrait else (640, 480)
        if portrait:
            focal_px *= 0.75  # same field of view across the short side
        place_camera(cam, pos, target, roll, focal_px, size)
        if any(visible_length(cam, focal_px, size, seg) < m for seg, m in lines):
            continue
        pix = project_court(cam, focal_px, size)
        if (
            len(pix) >= 3
            and polygon_area(pix) >= MIN_COURT_FRACTION * size[0] * size[1]
        ):
            return {
                "view": view,
                "position": pos,
                "target": target,
                "roll_deg": math.degrees(roll),
                "focal_px": focal_px,
                "size": size,
                "flip_x": flip_x,
                "flip_y": flip_y,
                "camera_tries": attempt,
            }, pix
    raise RuntimeError(f"no {view} camera pose shows the required court lines")


# --- entry point ------------------------------------------------------------
def render_frame(index, seed, cam, out):
    rng = random.Random(seed * 1_000_003 + index)
    name = f"synth_{index:06d}"
    params = randomize_scene(rng)
    camera, pix = sample_camera(rng, cam)

    scene = bpy.context.scene
    scene.render.filepath = str((out / "images" / f"{name}.png").resolve())
    bpy.ops.render.render(write_still=True)

    w, h = camera["size"]
    coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in pix)
    (out / "labels" / f"{name}.txt").write_text(f"0 {coords}\n")

    cam_to_world = [list(row) for row in cam.matrix_world]
    meta = {
        "name": name,
        "index": index,
        "seed": seed,
        "camera": {
            **camera,
            "cam_to_world": cam_to_world,
            "K": [
                [camera["focal_px"], 0, w / 2],
                [0, camera["focal_px"], h / 2],
                [0, 0, 1],
            ],
        },
        "court_polygon_px": pix,
        "scene": params,
    }
    (out / "meta" / f"{name}.json").write_text(json.dumps(meta, indent=1))
    return camera["view"]


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("training/synthetic/renders"))
    parser.add_argument("--count", type=int, default=10, help="frames to render")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--samples", type=int, default=32, help="EEVEE samples per pixel"
    )
    args = parser.parse_args(argv)

    for sub in ("images", "labels", "meta"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    scene.eevee.taa_render_samples = args.samples
    cam = bpy.data.objects["cam_corridor_left"]
    scene.camera = cam

    t0 = time.time()
    for i in range(args.start, args.start + args.count):
        view = render_frame(i, args.seed, cam, args.out)
        done = i - args.start + 1
        rate = (time.time() - t0) / done
        print(
            f"[synth] {done}/{args.count} synth_{i:06d} {view} {rate:.2f}s/frame",
            flush=True,
        )


if __name__ == "__main__":
    main()
