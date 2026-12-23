"""Two fixed oblique RGB views of the Panda's MuJoCo visual geometry."""
from __future__ import annotations

import ctypes as ct
import functools
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np


# Distinguish the free end from the hinge even when the fingers touch it.
_DOOR_COLORS = {
    "door_panel": (51, 113, 233),
    "door_tip": (255, 198, 34),
    "door_post": (73, 91, 114),
    "door_base": (48, 63, 84),
    "door_goal": (18, 181, 113),
}

# Fixed oblique poses (world target, direction to eye, distance, vertical span).
# A more side-on view of the gate keeps the stripe visible past the closed leaf.
CAMERA = np.array([-.216, 0., 1.167, .60, -.82, .375, 2.0, 1.015], dtype=np.float32)
_DOOR_CAMERA = np.array([-.148, -.045, 1.105, .819, -.574, .445, 2., .998], np.float32)
# Turn 90 degrees about world Z and frame the workspace instead of the arm base.
# Both side cameras see the full +/-200 mm table square and the lifted fingers.
_SIDE_CAMERA = np.array([0., 0., .920, .82, .60, .72, 1.7, .660], np.float32)
_DOOR_SIDE_CAMERA = np.array([0., 0., .920, .574, .819, .71, 1.7, .660], np.float32)


@functools.lru_cache(maxsize=1)
def _renderer():
    # The loader retains the image after unlinking. Build in a unique private
    # directory so concurrent processes never share partially written binaries.
    source = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory(prefix="panda-observer-") as build:
        library = Path(build) / "render.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared",
                        str(source), "-o", str(library)], check=True)
        render_frame = ct.CDLL(str(library)).render_frame
    ptr = np.ctypeslib.ndpointer
    f32 = ptr(dtype=np.float32, flags="C_CONTIGUOUS")
    i32 = ptr(dtype=np.int32, flags="C_CONTIGUOUS")
    render_frame.argtypes = (ct.c_int, ct.c_int, ptr(dtype=np.uint8, flags="C_CONTIGUOUS"),
                             f32, ct.c_int, i32, f32, i32, f32, f32, f32)
    render_frame.restype = None
    return render_frame


def _box(size, bevel):
    # Generate a rounded rim within the actual dimensions, leaving the large
    # central face flat. Each side is its own 6x6 vertex grid.
    parts, faces = [], []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        def ticks(w):
            return [-w, -w + bevel * .5, -w + bevel, w - bevel, w - bevel * .5, w]
        for sign in (-1, 1):
            grid = np.empty((6, 6, 3))
            grid[..., axis] = sign * size[axis]
            grid[..., u], grid[..., v] = np.meshgrid(ticks(size[u]), ticks(size[v]))
            xyz = grid.reshape(-1, 3)
            inner = np.clip(xyz, bevel - size, size - bevel)
            normal = xyz - inner
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            for k in range(30):
                if k % 6 != 5:
                    a = 36 * len(parts) + k
                    faces.extend(((a, a+1, a+7), (a, a+7, a+6)))
            parts.append(np.c_[inner + normal * bevel, normal])
    return np.concatenate(parts), np.asarray(faces)


def _leg(size):
    a = np.arange(32) * (2 * np.pi / 32)
    n = np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]
    v = np.concatenate([np.c_[size[0] * n + [0, 0, z], n] for z in (-size[1], size[1])])
    faces = []
    for i in range(32):
        j = (i + 1) % 32
        faces.extend(((i, j, j+32), (i, j+32, i+32)))
    return v, np.asarray(faces)


def _mesh(m, mesh_id):
    def span(start, count):
        return slice(start[mesh_id], start[mesh_id] + count[mesh_id])
    vert = m.mesh_vert[span(m.mesh_vertadr, m.mesh_vertnum)]
    normal = m.mesh_normal[span(m.mesh_normaladr, m.mesh_normalnum)]
    idx = span(m.mesh_faceadr, m.mesh_facenum)
    face = m.mesh_face[idx]
    fn = m.mesh_facenormal[idx]
    if np.array_equal(face, fn):
        return np.c_[vert, normal], face
    return np.c_[vert[face.ravel()], normal[fn.ravel()]], np.arange(face.size).reshape(-1, 3)


@functools.lru_cache(maxsize=2)
def _scene(m):
    # Each range indexes one rigid geometry's vertices, triangles and pose.
    ranges, colors, vertices, triangles = [], [], [], []
    camera = CAMERA
    nv = nf = 0
    for i in range(m.ngeom):
        if m.geom_group[i] != 1:
            continue  # skip all collision proxies
        name = m.geom_id2name(i) or ""
        if name in _DOOR_COLORS:
            camera = _DOOR_CAMERA
            size = m.geom_size[i]
            v, f = _box(size, min(.0025, .45 * size.min()))
            rgb = _DOOR_COLORS[name]
        elif name.startswith("cube"):
            v, f = _box(m.geom_size[i], .0015)
            rgb = (26, 184, 116) if name.startswith("cubeB") else (248, 48, 44)
        elif name == "table_visual":
            v, f = _box(m.geom_size[i], .004)
            rgb = (210, 219, 224)
        elif name.startswith("table_leg"):
            v, f = _leg(m.geom_size[i])
            rgb = (111, 124, 136)
        elif name == "mount0_torso_vis":
            v, f = _box(m.geom_size[i], .003)
            rgb = (58, 69, 83)
        elif m.geom_dataid[i] >= 0 and name.startswith(("robot", "gripper", "mount")):
            v, f = _mesh(m, m.geom_dataid[i])
            mat = m.geom_matid[i]
            c = m.mat_rgba[mat, :3] if mat >= 0 else m.geom_rgba[i, :3]
            if name.startswith("mount"):
                rgb = (78, 89, 102)
            elif c.max() - c.min() > .3:
                rgb = c * 255
            elif c.mean() < .6:
                rgb = (37, 43, 51)
            else:
                rgb = (244, 247, 248)
        else:
            continue
        ranges.append((i, nv, len(v), nf, len(f)))
        colors.append((*rgb, 1 if name == "table_visual" else 2 if name.startswith("cube") else 0))
        vertices.append(v)
        triangles.append(f)
        nv += len(v)
        nf += len(f)
    return (np.asarray(ranges, np.int32), np.ascontiguousarray(np.concatenate(vertices), np.float32),
            np.ascontiguousarray(np.concatenate(triangles), np.int32), np.asarray(colors, np.float32),
            camera)


def render(env, obs, *, camera='main', target=None, radius=None, outer=.035, color=(52, 91, 223)):
    """Render the main or side 800x600 view. Tabletop XY and radii are in metres.

    The inner stroke is centered at the scoring radius. Set outer=0 for
    a single ring. The material only applies to visible tabletop fragments.
    """
    marker = np.zeros(7, np.float32)
    if target is not None:
        if radius is None:
            raise ValueError("Specify the target radius in metres")
        x, y = target
        r, g, b = color
        marker[:] = x, y, radius, outer, r, g, b
        if (not np.isfinite(marker).all() or radius <= 0 or outer < 0
                or np.any(marker[4:] < 0) or np.any(marker[4:] > 255)):
            raise ValueError('Expected finite XY, positive radius, nonnegative outer and RGB 0..255')
    m, d = env.sim.model, env.sim.data
    ranges, verts, faces, colors, pose = _scene(m)
    if camera == 'main':
        width, height = 1600, 1200
    elif camera == 'side':
        pose = _DOOR_SIDE_CAMERA if pose is _DOOR_CAMERA else _SIDE_CAMERA
        width, height = 800, 600
    else:
        raise ValueError("camera must be 'main' or 'side'")
    poses = np.ascontiguousarray(np.c_[d.geom_xpos, d.geom_xmat.reshape(-1, 9)], np.float32)
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    _renderer()(width, height, pixels, pose, len(ranges), ranges, verts, faces, colors, poses, marker)
    if camera == 'side':
        return pixels
    return cv2.resize(pixels, (800, 600), interpolation=cv2.INTER_AREA)
