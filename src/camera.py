"""Synthetic overhead sensor for robosuite 1.4 Panda Lift and Stack.

The renderer uses privileged simulation data. The separate detector accepts
only a rendered RGB image, using the known synthetic palette and calibration.
+X points right, +Y up. Each pixel is 1 mm, with (0, 0) at pixel (300, 300).
"""
from functools import lru_cache
from itertools import product

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

SIDE = 600
CENTER = SIDE // 2
SCALE = 1000
RED = (237, 87, 63)
GREEN = (21, 150, 105)
NAVY = (23, 54, 97)
INK = (80, 101, 117)
AA = cv2.LINE_AA
_VERTICES = np.array(list(product((-1, 1), repeat=3)))


def _pixel(pos):
    return np.rint(CENTER + np.asarray(pos)[..., :2] * [SCALE, -SCALE]).astype(np.int32)


@lru_cache(maxsize=4)
def _font(size):
    for face in ("/System/Library/Fonts/Menlo.ttc", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=1)
def _board():
    board = Image.new("RGB", (SIDE, SIDE), (249, 248, 244))
    draw = ImageDraw.Draw(board)
    for i in range(50, SIDE, 50):
        color = (188, 201, 209) if i == CENTER else (224, 228, 227)
        draw.line((50, i, 550, i), fill=color)
        draw.line((i, 50, i, 550), fill=color)
        draw.line((43, i, 49, i), fill=INK)
        draw.line((i, 551, i, 557), fill=INK)
        if i % 100 == 0:
            draw.text((37, i), str(CENTER - i), fill=INK, font=_font(13), anchor="rm")
            draw.text((i, 574), str(i - CENTER), fill=INK, font=_font(13), anchor="mm")
        for j in range(50, SIDE, 50):
            draw.ellipse((i-1, j-1, i+1, j+1), fill=(173, 187, 191))
    draw.text((48, 23), "XY   /   mm", fill=NAVY, font=_font(15), anchor="lm")
    draw.text((564, 574), "+X", fill=NAVY, font=_font(14), anchor="mm")
    draw.text((24, 50), "+Y", fill=NAVY, font=_font(14), anchor="mm")
    return board


def _cube(frame, pos, quat, half_size, rgb, table_z):
    # robosuite observations store XYZW quaternions and BoxObject half extents.
    corners = Rotation.from_quat(quat).apply(_VERTICES * half_size) + pos
    hull = cv2.convexHull(_pixel(corners))
    rise = max(0, (corners[:, 2].min() - table_z) * SCALE)
    shift = min(12, 3 + round(rise / 12))
    shadow = hull + np.array([shift // 2, shift], np.int32)
    x, y, w, h = cv2.boundingRect(shadow)
    x0, y0, x1, y1 = max(0, x-14), max(0, y-14), min(SIDE, x+w+14), min(SIDE, y+h+14)
    if x1 > x0 and y1 > y0:
        alpha = np.zeros((y1-y0, x1-x0), np.uint8)
        cv2.fillConvexPoly(alpha, shadow - np.array([x0, y0], np.int32), 49, AA)
        alpha = cv2.GaussianBlur(alpha, (21, 21), 2 + shift / 4)
        tile = frame[y0:y1, x0:x1]
        tile[:] = tile * (1 - alpha[..., None] / 255)
    cv2.fillConvexPoly(frame, hull, rgb, AA)
    cv2.polylines(frame, [hull], True, tuple(int(c * .77) for c in rgb), 1, AA)
    p = tuple(_pixel(pos))
    cv2.circle(frame, p, 4, (255, 255, 255), 1, AA)


def overhead(env, obs):
    """Return a fresh uint8 RGB image using synchronized robosuite env/obs."""
    table_z = float(env.table_offset[2])
    eef = obs["robot0_eef_pos"]
    z = round((eef[2] - table_z) * SCALE)
    width = round(abs(np.diff(obs["robot0_gripper_qpos"])[0]) * SCALE)
    image = _board().copy()
    ImageDraw.Draw(image).text((550, 23), f"Z {z:3d}    GAP {width:2d}",
                              fill=NAVY, font=_font(15), anchor="rm")
    frame = np.array(image)
    objects = (("cubeA", RED), ("cubeB", GREEN)) if "cubeA_pos" in obs else (("cube", RED),)
    # A lifted block occludes a lower one.
    for key, rgb in sorted(objects, key=lambda item: obs[item[0] + "_pos"][2]):
        _cube(frame, obs[key + "_pos"], obs[key + "_quat"], getattr(env, key).size,
              rgb, table_z)
    # Physical collision pads give the true aperture and orientation even with
    # a tilted wrist or asymmetric contact, unlike a fixed yaw gripper icon.
    for index in (1, 2):
        name = f"gripper0_finger{index}_pad_collision"
        center = env.sim.data.get_geom_xpos(name)
        pose = env.sim.data.get_geom_xmat(name)
        size = env.sim.model.geom_size[env.sim.model.geom_name2id(name)]
        outline = cv2.convexHull(_pixel((_VERTICES * size) @ pose.T + center))
        cv2.polylines(frame, [outline], True, (255, 255, 255), 3, AA)
        cv2.fillConvexPoly(frame, outline, NAVY, AA)
    c = _pixel(eef)
    for v in (np.array([1, 0]), np.array([0, 1])):
        for sign in (-1, 1):
            cv2.line(frame, tuple(c + 3*sign*v), tuple(c + 9*sign*v), NAVY, 1, AA)
    return frame


def detect(rgb):
    """Return red/green XY centers in metres, or None for an unseen object."""
    if not isinstance(rgb, np.ndarray) or rgb.shape != (SIDE, SIDE, 3) or rgb.dtype != np.uint8:
        raise ValueError("expected a 600x600 uint8 RGB frame from overhead")
    result = {}
    for name, color in (("red", RED), ("green", GREEN)):
        lo = tuple(v - 16 for v in color)
        hi = tuple(v + 16 for v in color)
        pixels = cv2.findNonZero(cv2.inRange(rgb, lo, hi))
        if pixels is None or len(pixels) < 20:
            result[name] = None
            continue
        # A projected square is centrally symmetric. Its oriented box stays
        # centered even with the crosshair or the gripper over its interior.
        (u, v), _, _ = cv2.minAreaRect(pixels)
        result[name] = [(u - CENTER) / SCALE, (CENTER - v) / SCALE]
    return result
