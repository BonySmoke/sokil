"""
Build the synthetic badminton hall used to render court-segmentation data.

Run headless (Blender >= 5.1):

    blender -b -P tools/synth/court/build_scene.py -- \
        --out training/synthetic/court_scene.blend \
        --preview training/synthetic/preview

World units are metres in the sokil court frame (see ``sokil/court.py``):
origin at court vertex 1, x across the width (0..6.10), y along the length
(0..13.40), z up. Each painted stripe lies inside the area it bounds, exactly
as ``Court.stripe_center_offset`` assumes, so geometry and labels agree.

The scene is deterministic. Everything a renderer randomizes per frame is
exposed as named nodes / objects:

- materials ``Mat``, ``Lines``, ``Floor``, ``Walls``, ``OtherLines`` carry
  named input nodes (e.g. ``nodes["mat_color"]``, ``nodes["line_wear"]``)
- courts are parented to empties ``Court_main``, ``Court_nbr_L``,
  ``Court_nbr_R`` so neighbours can be moved or hidden
- ``scene["sokil"]`` stores court dimensions and the main court outline used
  to derive masks analytically
"""

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

# --- court geometry (metres), mirrors sokil.court.Court -------------------
W = 6.10  # doubles width
L = 13.40  # length
LW = 0.04  # line width
SIDE = 0.46  # side corridor (doubles -> singles sideline)
BACK = 0.76  # back corridor (baseline -> doubles long service line)
SHORT = BACK + 3.96  # short service line boundary coord from baseline (4.72)
NET_Y = L / 2

MAT_THICKNESS = 0.0045
MAT_MARGIN_SIDE = 0.5
MAT_MARGIN_END = 1.0
NEIGHBOUR_GAP = 2.0  # between doubles sidelines of adjacent courts

NET_DEPTH = 0.76
NET_TOP_CENTRE = 1.524
POST_HEIGHT = 1.55

HALL_X = (-14.0, 20.1)
HALL_Y = (-10.0, 23.4)
HALL_HEIGHT = 9.0

# 640x480 Raspberry Pi global-shutter calibration: fx ~= 720 px
IMAGE_W, IMAGE_H = 640, 480
FOCAL_PX = 720.0


# --- generic helpers -------------------------------------------------------
def collection(name: str) -> bpy.types.Collection:
    coll = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(coll)
    return coll


def mesh_object(name, verts, faces, coll, material=None, parent=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in verts], [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    if material is not None:
        obj.data.materials.append(material)
    if parent is not None:
        obj.parent = parent
    return obj


def quads(rects, z):
    """Axis-aligned rectangles (x0, x1, y0, y1) -> verts/faces at height z."""
    verts, faces = [], []
    for x0, x1, y0, y1 in rects:
        i = len(verts)
        verts += [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        faces.append((i, i + 1, i + 2, i + 3))
    return verts, faces


def box(x0, x1, y0, y1, z0, z1):
    verts = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    faces = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]
    return verts, faces


def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


# --- materials -------------------------------------------------------------
class Nodes:
    """Small wrapper to keep node-graph construction readable."""

    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        if hasattr(self.mat, "use_nodes"):
            try:
                self.mat.use_nodes = True
            except (AttributeError, TypeError):
                pass
        self.tree = self.mat.node_tree
        self.tree.nodes.clear()
        self.out = self.add("ShaderNodeOutputMaterial")
        self.bsdf = self.add("ShaderNodeBsdfPrincipled")
        self.link(self.bsdf.outputs["BSDF"], self.out.inputs["Surface"])

    def add(self, kind, name=None, **props):
        node = self.tree.nodes.new(kind)
        if name:
            node.name = node.label = name
        for key, value in props.items():
            setattr(node, key, value)
        return node

    def link(self, a, b):
        self.tree.links.new(a, b)

    def rgb(self, name, color):
        node = self.add("ShaderNodeRGB", name)
        node.outputs[0].default_value = (*color, 1.0)
        return node.outputs[0]

    def value(self, name, v):
        node = self.add("ShaderNodeValue", name)
        node.outputs[0].default_value = v
        return node.outputs[0]

    def math(self, op, a, b=None):
        node = self.add("ShaderNodeMath", operation=op)
        for sock, v in zip(node.inputs, (a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                sock.default_value = v
            else:
                self.link(v, sock)
        return node.outputs[0]

    def mix_rgb(self, fac, a, b):
        node = self.add("ShaderNodeMix", data_type="RGBA")
        for name, v in (("Factor", fac), ("A", a), ("B", b)):
            sock = next(
                s
                for s in node.inputs
                if s.name == name
                and s.enabled
                and (name == "Factor" or s.type == "RGBA")
            )
            if isinstance(v, (int, float)):
                sock.default_value = v
            else:
                self.link(v, sock)
        return next(s for s in node.outputs if s.type == "RGBA" and s.enabled)

    def noise(self, scale, detail=4.0, coords=None):
        node = self.add("ShaderNodeTexNoise")
        node.inputs["Scale"].default_value = scale
        node.inputs["Detail"].default_value = detail
        if coords is not None:
            self.link(coords, node.inputs["Vector"])
        return node.outputs["Fac"]

    def coords(self, kind="Object"):
        return self.add("ShaderNodeTexCoord").outputs[kind]

    def set_input(self, name, v):
        sock = self.bsdf.inputs[name]
        if isinstance(v, (int, float, tuple)):
            sock.default_value = v
        else:
            self.link(v, sock)


def mottled(n: Nodes, base, strength_name, strength, scale):
    """Base colour with low-frequency brightness variation (scuffs, dirt)."""
    fac = n.math(
        "MULTIPLY", n.noise(scale, 6.0, n.coords()), n.value(strength_name, strength)
    )
    return n.mix_rgb(fac, base, n.rgb(strength_name + "_tint", (0.02, 0.02, 0.02)))


def material_mat():
    n = Nodes("Mat")
    color = mottled(n, n.rgb("mat_color", (0.09, 0.22, 0.12)), "mat_dirt", 0.35, 2.0)
    n.set_input("Base Color", color)
    n.set_input("Roughness", n.value("mat_roughness", 0.45))
    return n.mat


def material_lines():
    n = Nodes("Lines")
    color = mottled(n, n.rgb("line_color", (0.85, 0.85, 0.82)), "line_dirt", 0.25, 8.0)
    n.set_input("Base Color", color)
    n.set_input("Roughness", n.value("line_roughness", 0.5))
    # wear: high-frequency noise thresholded into holes where the mat shows
    wear = n.value("line_wear", 0.0)
    worn = n.math("LESS_THAN", n.noise(60.0, 8.0, n.coords()), wear)
    n.set_input("Alpha", n.math("SUBTRACT", 1.0, worn))
    return n.mat


def material_floor():
    n = Nodes("Floor")
    plain = mottled(n, n.rgb("floor_color", (0.42, 0.42, 0.40)), "floor_dirt", 0.3, 0.6)
    brick = n.add("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Brick Width"].default_value = 0.9
    brick.inputs["Row Height"].default_value = 0.09
    brick.inputs["Mortar Size"].default_value = 0.002
    n.link(n.coords(), brick.inputs["Vector"])
    n.link(n.rgb("parquet_a", (0.45, 0.30, 0.16)), brick.inputs["Color1"])
    n.link(n.rgb("parquet_b", (0.38, 0.24, 0.12)), brick.inputs["Color2"])
    n.link(n.rgb("parquet_gap", (0.2, 0.12, 0.06)), brick.inputs["Mortar"])
    color = n.mix_rgb(n.value("floor_parquet", 0.0), plain, brick.outputs["Color"])
    n.set_input("Base Color", color)
    n.set_input("Roughness", n.value("floor_roughness", 0.35))
    return n.mat


def material_plain(name, color, roughness, prefix):
    n = Nodes(name)
    n.set_input(
        "Base Color",
        mottled(n, n.rgb(f"{prefix}_color", color), f"{prefix}_dirt", 0.3, 0.3),
    )
    n.set_input("Roughness", n.value(f"{prefix}_roughness", roughness))
    return n.mat


def material_net():
    n = Nodes("Net")
    co = n.coords()
    sep = n.add("ShaderNodeSeparateXYZ")
    n.link(co, sep.inputs[0])
    mesh = n.value("net_mesh", 0.019)
    thread = n.value("net_thread", 0.12)

    def strands(axis):
        fract = n.math("FRACT", n.math("DIVIDE", sep.outputs[axis], mesh))
        return n.math("LESS_THAN", fract, thread)

    n.set_input("Alpha", n.math("MAXIMUM", strands("X"), strands("Z")))
    n.set_input("Base Color", n.rgb("net_color", (0.03, 0.03, 0.03)))
    n.set_input("Roughness", 0.8)
    return n.mat


def material_emission(name, strength):
    n = Nodes(name)
    n.set_input("Base Color", (1, 1, 1, 1))
    n.set_input("Emission Color", (1.0, 0.97, 0.92, 1.0))
    n.set_input("Emission Strength", strength)
    return n.mat


# --- scene parts -----------------------------------------------------------
def court_line_rects():
    """Painted stripes as (x0, x1, y0, y1), each inside the area it bounds."""
    c = W / 2
    return [
        (0.0, LW, 0.0, L),  # doubles sidelines
        (W - LW, W, 0.0, L),
        (SIDE, SIDE + LW, 0.0, L),  # singles sidelines
        (W - SIDE - LW, W - SIDE, 0.0, L),
        (0.0, W, 0.0, LW),  # baselines
        (0.0, W, L - LW, L),
        (0.0, W, BACK, BACK + LW),  # doubles long service lines (toward net)
        (0.0, W, L - BACK - LW, L - BACK),
        (0.0, W, SHORT - LW, SHORT),  # short service lines (away from net)
        (0.0, W, L - SHORT, L - SHORT + LW),
        (c - LW / 2, c + LW / 2, 0.0, SHORT),  # centre line, both halves
        (c - LW / 2, c + LW / 2, L - SHORT, L),
    ]


def build_court(name, x_offset, coll, mats):
    root = bpy.data.objects.new(name, None)
    root.location = (x_offset, 0.0, 0.0)
    coll.objects.link(root)

    verts, faces = box(
        -MAT_MARGIN_SIDE,
        W + MAT_MARGIN_SIDE,
        -MAT_MARGIN_END,
        L + MAT_MARGIN_END,
        0.0,
        MAT_THICKNESS,
    )
    mesh_object(f"{name}_mat", verts, faces, coll, mats["Mat"], root)

    verts, faces = quads(court_line_rects(), MAT_THICKNESS + 0.0003)
    mesh_object(f"{name}_lines", verts, faces, coll, mats["Lines"], root)

    build_net(name, coll, mats, root)
    return root


def build_net(name, coll, mats, root):
    # posts stand on the doubles sidelines
    for side, x in (("L", 0.0), ("R", W)):
        bpy.ops.mesh.primitive_cylinder_add(
            radius=0.02, depth=POST_HEIGHT, location=(x, NET_Y, POST_HEIGHT / 2)
        )
        post = bpy.context.active_object
        post.name = f"{name}_post_{side}"
        post.data.materials.append(mats["Post"])
        for c in post.users_collection:
            c.objects.unlink(post)
        coll.objects.link(post)
        post.parent = root

        bx = -0.45 if x == 0.0 else W + 0.05
        verts, faces = box(bx, bx + 0.4, NET_Y - 0.25, NET_Y + 0.25, 0.0, 0.08)
        mesh_object(f"{name}_post_base_{side}", verts, faces, coll, mats["Post"], root)

    # net panel in the xz plane, top sagging from post height to 1.524 m
    segments = 24
    verts, faces = [], []
    tape_verts, tape_faces = [], []
    for i in range(segments + 1):
        t = i / segments
        x = t * W
        top = POST_HEIGHT - (POST_HEIGHT - NET_TOP_CENTRE) * math.sin(math.pi * t)
        verts += [(x, NET_Y, top - NET_DEPTH), (x, NET_Y, top)]
        tape_verts += [(x, NET_Y, top - 0.075), (x, NET_Y, top)]
        if i:
            a = 2 * (i - 1)
            faces.append((a, a + 2, a + 3, a + 1))
            tape_faces.append((a, a + 2, a + 3, a + 1))
    mesh_object(f"{name}_net", verts, faces, coll, mats["Net"], root)
    tape_offset = [(x, y - 0.002, z) for x, y, z in tape_verts]  # avoid z-fight
    mesh_object(f"{name}_net_tape", tape_offset, tape_faces, coll, mats["Tape"], root)


def build_other_sport_lines(coll, mat):
    """Volleyball court + basketball key/arc painted on the hall floor."""
    lw = 0.05
    vx0, vy0 = 3.05 - 4.5, 6.7 - 9.0
    rects = [
        (vx0, vx0 + 9.0, vy0, vy0 + lw),
        (vx0, vx0 + 9.0, vy0 + 18.0 - lw, vy0 + 18.0),
        (vx0, vx0 + lw, vy0, vy0 + 18.0),
        (vx0 + 9.0 - lw, vx0 + 9.0, vy0, vy0 + 18.0),
        (vx0, vx0 + 9.0, 6.7 - lw / 2, 6.7 + lw / 2),
        (vx0, vx0 + 9.0, 6.7 - 3.0 - lw, 6.7 - 3.0),
        (vx0, vx0 + 9.0, 6.7 + 3.0, 6.7 + 3.0 + lw),
    ]
    verts, faces = quads(rects, 0.0002)

    # basketball three-point arc around a point beyond the far baseline
    cx, cy, r, n = 3.05, 15.5, 6.75, 64
    for i in range(n):
        a0 = math.pi + math.pi * i / n
        a1 = math.pi + math.pi * (i + 1) / n
        j = len(verts)
        for a, rr in ((a0, r), (a1, r), (a1, r + lw), (a0, r + lw)):
            verts.append((cx + rr * math.cos(a), cy + rr * math.sin(a), 0.0002))
        faces.append((j, j + 1, j + 2, j + 3))
    return mesh_object("OtherSportLines", verts, faces, coll, mat)


def build_hall(coll, mats):
    (x0, x1), (y0, y1) = HALL_X, HALL_Y
    floor_v, floor_f = quads([(x0, x1, y0, y1)], 0.0)
    mesh_object("Floor", floor_v, floor_f, coll, mats["Floor"])

    # walls + ceiling as an inward-facing box without a bottom face
    verts, faces = box(x0, x1, y0, y1, 0.0, HALL_HEIGHT)
    faces = [tuple(reversed(f)) for f in faces[1:]]
    mesh_object("Walls", verts, faces, coll, mats["Walls"])


def build_lights(coll, mats):
    """Grid of ceiling fixtures: visible emissive strips + area lights."""
    xs = [-8.0, -2.0, 3.05, 8.1, 14.0]
    ys = [-4.0, 2.0, 6.7, 11.4, 17.4]
    z = HALL_HEIGHT - 0.6
    strips = []
    for x in xs:
        for y in ys:
            strips.append((x - 0.08, x + 0.08, y - 1.2, y + 1.2))
            data = bpy.data.lights.new(f"panel_{x}_{y}", "AREA")
            data.shape = "RECTANGLE"
            data.size, data.size_y = 0.3, 2.4
            data.energy = 250.0
            data.color = (1.0, 0.97, 0.92)
            # 25 shadow-casting panels overflow EEVEE's shadow pool at full res
            data.shadow_maximum_resolution = 0.05
            light = bpy.data.objects.new(data.name, data)
            light.location = (x, y, z - 0.02)
            coll.objects.link(light)
    verts, faces = quads(strips, z)
    faces = [tuple(reversed(f)) for f in faces]  # face down
    mesh_object("LightFixtures", verts, faces, coll, mats["Fixture"])


def make_camera(name, location, target, coll):
    data = bpy.data.cameras.new(name)
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 6.4
    data.lens = FOCAL_PX * data.sensor_width / IMAGE_W
    data.clip_start, data.clip_end = 0.05, 200.0
    cam = bpy.data.objects.new(name, data)
    cam.location = location
    coll.objects.link(cam)
    look_at(cam, target)
    return cam


def build_cameras(coll):
    """Preset viewpoints the renderer samples around."""
    presets = {
        # low, just outside a doubles sideline, looking along the side corridor
        "cam_corridor_left": ((-0.45, -1.2, 0.7), (0.3, 10.0, 0.0)),
        "cam_corridor_right": ((W + 0.45, -1.2, 0.7), (W - 0.3, 10.0, 0.0)),
        # low, outside a sideline, looking along the baseline / back corridor
        "cam_back_corridor": ((W + 1.0, -0.4, 0.6), (-1.0, 0.6, 0.0)),
        # outside a back corner, diagonally across corridors (experimental)
        "cam_diagonal": ((-1.3, -1.6, 1.0), (2.2, 4.0, 0.0)),
        # elevated behind the baseline, phone-like
        "cam_behind_baseline": ((W / 2 + 0.8, -3.5, 1.5), (W / 2, 6.0, 0.3)),
    }
    cams = {
        name: make_camera(name, loc, tgt, coll) for name, (loc, tgt) in presets.items()
    }

    # below the ceiling and light fixtures; ortho, so height does not matter
    top = make_camera("cam_top", (W / 2, L / 2, 7.0), (W / 2, L / 2, 0.0), coll)
    top.data.type = "ORTHO"
    top.data.ortho_scale = 17.0
    top.rotation_euler.z = math.pi / 2
    cams["cam_top"] = top
    return cams


def configure_render(scene):
    engines = {
        i.identifier for i in scene.render.bl_rna.properties["engine"].enum_items
    }
    scene.render.engine = (
        "BLENDER_EEVEE" if "BLENDER_EEVEE" in engines else "BLENDER_EEVEE_NEXT"
    )
    scene.render.resolution_x, scene.render.resolution_y = IMAGE_W, IMAGE_H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = 32
        scene.eevee.shadow_pool_size = "1024"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = -0.5
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.color = (0.05, 0.05, 0.05)
    if world.node_tree is not None:
        bg = world.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs["Color"].default_value = (0.05, 0.05, 0.05, 1.0)
            bg.inputs["Strength"].default_value = 1.0


def store_metadata(scene):
    scene["sokil"] = {
        "frame": "sokil court frame, metres: origin vertex 1, x across width, y along length, z up",
        "width": W,
        "length": L,
        "line_width": LW,
        "side_corridor": SIDE,
        "back_corridor": BACK,
        "main_court": "Court_main",
        # mask = full doubles court outline (lines included) wherever visible
        "mask_outline": [(0.0, 0.0), (W, 0.0), (W, L), (0.0, L)],
        "image_size": (IMAGE_W, IMAGE_H),
        "focal_px": FOCAL_PX,
    }


# --- entry point ------------------------------------------------------------
def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"

    mats = {
        "Mat": material_mat(),
        "Lines": material_lines(),
        "Floor": material_floor(),
        "Walls": material_plain("Walls", (0.30, 0.31, 0.32), 0.8, "wall"),
        "OtherLines": material_plain(
            "OtherLines", (0.75, 0.62, 0.10), 0.5, "other_lines"
        ),
        "Post": material_plain("Post", (0.6, 0.6, 0.62), 0.4, "post"),
        "Tape": material_plain("Tape", (0.9, 0.9, 0.9), 0.6, "tape"),
        "Net": material_net(),
        "Fixture": material_emission("Fixture", 25.0),
    }

    courts = collection("Courts")
    pitch = W + NEIGHBOUR_GAP
    build_court("Court_main", 0.0, courts, mats)
    build_court("Court_nbr_L", -pitch, courts, mats)
    build_court("Court_nbr_R", pitch, courts, mats)

    hall = collection("Hall")
    build_hall(hall, mats)
    build_other_sport_lines(collection("Distractors"), mats["OtherLines"])
    build_lights(collection("Lights"), mats)
    cams = build_cameras(collection("Cameras"))

    configure_render(scene)
    store_metadata(scene)
    scene.camera = cams["cam_corridor_left"]
    return scene, cams


def render_previews(scene, cams, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, cam in cams.items():
        scene.camera = cam
        if name == "cam_top":
            scene.render.resolution_x, scene.render.resolution_y = 1280, 640
        else:
            scene.render.resolution_x, scene.render.resolution_y = IMAGE_W, IMAGE_H
        scene.render.filepath = str(out_dir / f"{name}.png")
        bpy.ops.render.render(write_still=True)
    scene.render.resolution_x, scene.render.resolution_y = IMAGE_W, IMAGE_H
    scene.camera = cams["cam_corridor_left"]


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=Path("training/synthetic/court_scene.blend")
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=None,
        help="render every preset camera into this directory",
    )
    args = parser.parse_args(argv)

    scene, cams = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out.resolve()))
    print(f"saved {args.out}")
    if args.preview is not None:
        render_previews(scene, cams, args.preview)
        print(f"previews in {args.preview}")


if __name__ == "__main__":
    main()
