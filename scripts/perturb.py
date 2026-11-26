"""Test-time perturbations with fixed severities. Geometric ones move the boxes with the image.

Each condition has three levels. `inside` says whether a level lies within what RF-DETR saw in training
(horizontal flip and object scale from about 0.5x to 1.95x; no photometric, blur, noise or rotation
augmentation was applied by us).
"""
import zlib

import cv2
import numpy as np

CONDITIONS = {
    "brightness_contrast": {"group": "lighting", "levels": [0.15, 0.30, 0.45], "inside": [False] * 3, "label": "brightness and contrast drop"},
    "gamma": {"group": "lighting", "levels": [1.5, 2.2, 3.0], "inside": [False] * 3, "label": "gamma"},
    "light_gradient": {"group": "lighting", "levels": [0.30, 0.60, 0.85], "inside": [False] * 3, "label": "one-sided light, darkest side dimmed by"},
    "specular_spot": {"group": "lighting", "levels": [40, 70, 110], "inside": [False] * 3, "label": "highlight radius (px)"},
    "perspective": {"group": "camera", "levels": [0.05, 0.10, 0.20], "inside": [False] * 3, "label": "corner shift (fraction of width)"},
    "rotation": {"group": "camera", "levels": [10, 25, 45], "inside": [False] * 3, "label": "rotation (deg)"},
    "scale_further": {"group": "camera", "levels": [0.8, 0.6, 0.4], "inside": [True, True, False], "label": "object scale"},
    "scale_closer": {"group": "camera", "levels": [1.25, 1.6, 2.0], "inside": [True, True, False], "label": "object scale"},
    "defocus_blur": {"group": "quality", "levels": [1.0, 2.0, 4.0], "inside": [False] * 3, "label": "Gaussian blur sigma (px)"},
    "motion_blur": {"group": "quality", "levels": [7, 15, 25], "inside": [False] * 3, "label": "motion blur length (px)"},
    "sensor_noise": {"group": "quality", "levels": [10, 25, 50], "inside": [False] * 3, "label": "noise std (of 255)"},
    "jpeg": {"group": "quality", "levels": [30, 15, 7], "inside": [False] * 3, "label": "JPEG quality"},
}
GEOMETRIC = {"perspective", "rotation", "scale_further", "scale_closer"}


def rng_for(file_name):
    return np.random.default_rng(zlib.crc32(file_name.encode()))


def _matrix(name, v, w, h, rng):
    c = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]], float)
    back = np.linalg.inv(c)
    if name == "rotation":
        a = np.deg2rad(v * rng.choice([-1, 1]))
        r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        return back @ r @ c
    if name in ("scale_further", "scale_closer"):
        return back @ np.diag([v, v, 1.0]) @ c
    # perspective: one edge of the frame pulled in, as when the camera tilts away from that edge
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src.copy()
    d = v * w
    edge = rng.integers(4)
    a, b = edge, (edge + 1) % 4
    along = (src[b] - src[a]) / np.linalg.norm(src[b] - src[a])
    dst[a] += along * d
    dst[b] -= along * d
    return cv2.getPerspectiveTransform(src, dst).astype(float)


def _move_box(box, m, w, h):
    """Box of the transformed ellipse inscribed in the box; returns the clipped box and the share left in frame."""
    x, y, bw, bh = box
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    pts = np.stack([x + bw / 2 + bw / 2 * np.cos(t), y + bh / 2 + bh / 2 * np.sin(t), np.ones_like(t)])
    q = m @ pts
    q = q[:2] / q[2]
    x1, y1, x2, y2 = q[0].min(), q[1].min(), q[0].max(), q[1].max()
    cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    area = (x2 - x1) * (y2 - y1)
    vis = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1) / area if area > 0 else 0.0
    return [cx1, cy1, max(0.0, cx2 - cx1), max(0.0, cy2 - cy1)], vis


def apply(name, v, img, boxes, rng):
    """img: HxWx3 uint8 RGB. boxes: list of [x, y, w, h]. Returns image, boxes and the visible share of each box."""
    h, w = img.shape[:2]
    if name in GEOMETRIC:
        m = _matrix(name, v, w, h, rng)
        edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
        fill = tuple(int(c) for c in np.median(edge, axis=0))
        out = cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_AREA if name == "scale_further" else cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        moved = [_move_box(b, m, w, h) for b in boxes]
        return out, [b for b, _ in moved], [s for _, s in moved]

    f = img.astype(np.float32)
    if name == "brightness_contrast":
        mean = f.mean()
        f = (f - mean) * (1 - v) + mean - v * 255 * 0.5
    elif name == "gamma":
        f = 255 * (f / 255) ** v
    elif name == "light_gradient":
        k = rng.integers(4)
        ramp = np.linspace(1.0, 1.0 - v, w if k % 2 == 0 else h, dtype=np.float32)
        ramp = ramp[::-1] if k >= 2 else ramp
        f = f * (ramp[None, :, None] if k % 2 == 0 else ramp[:, None, None])
    elif name == "specular_spot":
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        yy, xx = np.mgrid[:h, :w]
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (v / 2) ** 2)).astype(np.float32)[..., None]
        f = f + (255 - f) * blob
    elif name == "defocus_blur":
        f = cv2.GaussianBlur(f, (0, 0), v)
    elif name == "motion_blur":
        k = np.zeros((v, v), np.float32)
        k[v // 2] = 1
        rot = cv2.getRotationMatrix2D((v / 2 - 0.5, v / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
        k = cv2.warpAffine(k, rot, (v, v))
        f = cv2.filter2D(f, -1, k / k.sum())
    elif name == "sensor_noise":
        f = f + rng.normal(0, v, f.shape).astype(np.float32)
    elif name == "jpeg":
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(v)])
        f = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32)
    else:
        raise ValueError(name)
    return np.clip(f, 0, 255).astype(np.uint8), [list(b) for b in boxes], [1.0] * len(boxes)
