"""
transformations.py — Transformations géométriques : resize, rotation, flip, crop.

Notebook : partie 13.
Attention : cv2.resize attend (largeur, hauteur), alors que shape donne (hauteur, largeur).
"""

from __future__ import annotations

import cv2
import numpy as np

INTERPOLATIONS = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
}


# ---------------------------------------------------------------------------
# Resize
# ---------------------------------------------------------------------------
def resize(image: np.ndarray, width: int | None = None, height: int | None = None,
           scale: float | None = None, interpolation: str = "auto") -> np.ndarray:
    """
    Redimensionne une image.

    - scale seul            : facteur d'échelle (0.5 = moitié)
    - width ou height seul  : conserve le ratio
    - width et height       : taille forcée (peut déformer)
    - interpolation "auto"  : AREA pour réduire, CUBIC pour agrandir
    """
    h, w = image.shape[:2]
    if scale is not None:
        if scale <= 0:
            raise ValueError("Scale factor must be > 0")
        new_w, new_h = w * scale, h * scale
    elif width and height:
        new_w, new_h = width, height
    elif width:
        new_w, new_h = width, h * width / w
    elif height:
        new_w, new_h = w * height / h, height
    else:
        return image.copy()

    new_w, new_h = max(1, int(round(new_w))), max(1, int(round(new_h)))
    if interpolation == "auto":
        interp = cv2.INTER_AREA if new_w * new_h < w * h else cv2.INTER_CUBIC
    else:
        if interpolation not in INTERPOLATIONS:
            raise ValueError(f"Unknown interpolation: {interpolation}")
        interp = INTERPOLATIONS[interpolation]
    return cv2.resize(image, (new_w, new_h), interpolation=interp)


# ---------------------------------------------------------------------------
# Rotation
# ---------------------------------------------------------------------------
_ROTATE_CODES = {
    90: cv2.ROTATE_90_COUNTERCLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_CLOCKWISE,
}


def rotate90(image: np.ndarray, angle: int = 90) -> np.ndarray:
    """Rotation exacte par multiples de 90° (sens anti-horaire), sans perte."""
    angle = int(angle) % 360
    if angle == 0:
        return image.copy()
    if angle not in _ROTATE_CODES:
        raise ValueError("rotate90 only accepts 0, 90, 180 or 270 degrees")
    return cv2.rotate(image, _ROTATE_CODES[angle])


def rotate(image: np.ndarray, angle: float = 30, keep_full: bool = True,
           border: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """
    Rotation d'un angle quelconque (degrés, sens anti-horaire).

    keep_full=True agrandit le cadre pour ne pas couper les coins.
    """
    if float(angle) % 90 == 0:
        return rotate90(image, int(angle))
    h, w = image.shape[:2]
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, float(angle), 1.0)
    out_w, out_h = w, h
    if keep_full:
        cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
        out_w, out_h = int(h * sin + w * cos), int(h * cos + w * sin)
        matrix[0, 2] += out_w / 2 - center[0]
        matrix[1, 2] += out_h / 2 - center[1]
    border_value = border if image.ndim == 3 else int(np.mean(border))
    return cv2.warpAffine(image, matrix, (out_w, out_h), borderValue=border_value)


# ---------------------------------------------------------------------------
# Flip
# ---------------------------------------------------------------------------
FLIP_CODES = {"horizontal": 1, "vertical": 0, "both": -1}


def flip(image: np.ndarray, direction: str = "horizontal") -> np.ndarray:
    """horizontal = miroir gauche/droite, vertical = haut/bas, both = les deux."""
    if direction not in FLIP_CODES:
        raise ValueError(f"Unknown direction: {direction}. Choices: {', '.join(FLIP_CODES)}")
    return cv2.flip(image, FLIP_CODES[direction])


# ---------------------------------------------------------------------------
# Crop
# ---------------------------------------------------------------------------
def crop(image: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Rogne la zone (x, y, w, h) en pixels. Renvoie une COPIE (pas une vue)."""
    H, W = image.shape[:2]
    x, y = max(0, int(x)), max(0, int(y))
    x2, y2 = min(W, x + int(w)), min(H, y + int(h))
    if x2 <= x or y2 <= y:
        raise ValueError("Crop region is empty or outside the image")
    return image[y:y2, x:x2].copy()


def crop_percent(image: np.ndarray, x_pct: float = 0, y_pct: float = 0,
                 w_pct: float = 100, h_pct: float = 100) -> np.ndarray:
    """Crop exprimé en pourcentages : indépendant de la taille de l'image (pratique pour l'UI)."""
    H, W = image.shape[:2]
    x = int(W * x_pct / 100)
    y = int(H * y_pct / 100)
    w = max(1, int(W * w_pct / 100))
    h = max(1, int(H * h_pct / 100))
    return crop(image, x, y, w, h)


def center_crop(image: np.ndarray, ratio: float = 0.5) -> np.ndarray:
    """Garde la zone centrale (ratio = fraction de la largeur et de la hauteur)."""
    ratio = float(np.clip(ratio, 0.01, 1.0))
    H, W = image.shape[:2]
    cw, ch = max(1, int(W * ratio)), max(1, int(H * ratio))
    return crop(image, (W - cw) // 2, (H - ch) // 2, cw, ch)
