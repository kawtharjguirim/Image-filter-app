"""
color_spaces.py — Espaces de couleurs (BGR/RGB, Gray, HSV, LAB) et masques de couleur.

Notebook : parties 2.3 et 10.
Rappel OpenCV : H est dans [0, 179] (degrés / 2), S et V dans [0, 255].
"""

from __future__ import annotations

import cv2
import numpy as np

from .utils import ensure_bgr, to_gray

COLOR_SPACES = {
    "BGR": {"code": None, "channels": ("B (blue)", "G (green)", "R (red)")},
    "RGB": {"code": cv2.COLOR_BGR2RGB, "channels": ("R (red)", "G (green)", "B (blue)")},
    "HSV": {"code": cv2.COLOR_BGR2HSV, "channels": ("H (hue)", "S (saturation)", "V (value)")},
    "LAB": {"code": cv2.COLOR_BGR2LAB, "channels": ("L (lightness)", "A (green ↔ red)", "B (blue ↔ yellow)")},
    "GRAY": {"code": cv2.COLOR_BGR2GRAY, "channels": ("Gray",)},
}


def convert_color_space(image: np.ndarray, space: str = "HSV") -> np.ndarray:
    """Convertit une image BGR vers l'espace demandé (valeurs brutes)."""
    space = space.upper()
    if space not in COLOR_SPACES:
        raise ValueError(f"Unknown color space: {space}. Available: {', '.join(COLOR_SPACES)}")
    bgr = ensure_bgr(image)
    code = COLOR_SPACES[space]["code"]
    return bgr.copy() if code is None else cv2.cvtColor(bgr, code)


def split_channels(image: np.ndarray, space: str = "BGR") -> list[tuple[str, np.ndarray]]:
    """Renvoie [(nom_du_canal, matrice_2D), ...] dans l'espace demandé."""
    converted = convert_color_space(image, space)
    names = COLOR_SPACES[space.upper()]["channels"]
    if converted.ndim == 2:
        return [(names[0], converted)]
    return list(zip(names, cv2.split(converted)))


def extract_channel(image: np.ndarray, space: str = "HSV", channel: int = 0, normalize: bool = True) -> np.ndarray:
    """
    Isole un canal d'un espace de couleurs sous forme d'image en gris.

    normalize=True étire le canal H (0-179) sur 0-255 pour mieux le voir.
    """
    channels = split_channels(image, space)
    channel = int(np.clip(channel, 0, len(channels) - 1))
    ch = channels[channel][1]
    if normalize and space.upper() == "HSV" and channel == 0:
        ch = cv2.convertScaleAbs(ch, alpha=255 / 179)
    return ch.copy()


def pixel_values(image: np.ndarray, x: int, y: int) -> dict:
    """Valeurs d'un pixel dans tous les espaces (inspecteur de pixel)."""
    bgr = ensure_bgr(image)
    patch = bgr[y:y + 1, x:x + 1]
    return {
        "BGR": bgr[y, x].tolist(),
        "RGB": bgr[y, x][::-1].tolist(),
        "HSV": cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[0, 0].tolist(),
        "LAB": cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)[0, 0].tolist(),
        "GRAY": int(to_gray(patch)[0, 0]),
    }


# ---------------------------------------------------------------------------
# Masques HSV
# ---------------------------------------------------------------------------
# Plages (H, S, V) bas -> haut. Le rouge est à cheval sur 0/179 : deux plages.
COLOR_RANGES = {
    "red": [((0, 80, 60), (8, 255, 255)), ((170, 80, 60), (179, 255, 255))],
    "orange": [((9, 100, 100), (20, 255, 255))],
    "yellow": [((21, 80, 100), (34, 255, 255))],
    "green": [((35, 60, 40), (85, 255, 255))],
    "cyan": [((86, 60, 40), (99, 255, 255))],
    "blue": [((100, 60, 40), (130, 255, 255))],
    "purple": [((131, 50, 40), (160, 255, 255))],
    "pink": [((161, 40, 100), (169, 255, 255))],
    "white": [((0, 0, 200), (179, 40, 255))],
    "black": [((0, 0, 0), (179, 255, 50))],
}

DRAW_COLORS = {  # couleur BGR utilisée pour dessiner les détections
    "red": (0, 0, 255), "orange": (0, 140, 255), "yellow": (0, 230, 255),
    "green": (0, 200, 0), "cyan": (255, 255, 0), "blue": (255, 80, 0),
    "purple": (200, 0, 160), "pink": (180, 105, 255), "white": (255, 255, 255), "black": (60, 60, 60),
}


def clean_mask(mask: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Ouverture puis fermeture : enlève les petits points et bouche les petits trous."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def hsv_range_mask(image: np.ndarray, h_min: int = 0, h_max: int = 179, s_min: int = 0, s_max: int = 255,
                   v_min: int = 0, v_max: int = 255, clean: bool = True) -> np.ndarray:
    """
    Masque d'une plage HSV quelconque.

    Si h_min > h_max, la plage « fait le tour » du cercle (ex. 170 -> 10 = rouge).
    """
    hsv = cv2.cvtColor(ensure_bgr(image), cv2.COLOR_BGR2HSV)
    s_lo, s_hi = sorted((int(s_min), int(s_max)))
    v_lo, v_hi = sorted((int(v_min), int(v_max)))
    if int(h_min) <= int(h_max):
        mask = cv2.inRange(hsv, np.array([h_min, s_lo, v_lo]), np.array([h_max, s_hi, v_hi]))
    else:
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, np.array([h_min, s_lo, v_lo]), np.array([179, s_hi, v_hi])),
            cv2.inRange(hsv, np.array([0, s_lo, v_lo]), np.array([h_max, s_hi, v_hi])),
        )
    return clean_mask(mask) if clean else mask


def color_mask(image: np.ndarray, color: str = "red", clean: bool = True) -> np.ndarray:
    """Masque binaire (255 = pixel de la couleur demandée)."""
    if color not in COLOR_RANGES:
        raise ValueError(f"Unknown color: {color}. Available: {', '.join(COLOR_RANGES)}")
    hsv = cv2.cvtColor(ensure_bgr(image), cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for low, high in COLOR_RANGES[color]:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(low), np.array(high)))
    return clean_mask(mask) if clean else mask


def apply_mask(image: np.ndarray, mask: np.ndarray, invert: bool = False) -> np.ndarray:
    """Garde uniquement les pixels du masque (le reste devient noir)."""
    bgr = ensure_bgr(image)
    if invert:
        mask = cv2.bitwise_not(mask)
    return cv2.bitwise_and(bgr, bgr, mask=mask)


def color_splash(image: np.ndarray, colors: list[str] | tuple[str, ...] = ("red",)) -> np.ndarray:
    """Garde les couleurs choisies, passe le reste en niveaux de gris."""
    bgr = ensure_bgr(image)
    mask = np.zeros(bgr.shape[:2], np.uint8)
    for color in colors:
        mask = cv2.bitwise_or(mask, color_mask(bgr, color))
    gray_bgr = cv2.cvtColor(to_gray(bgr), cv2.COLOR_GRAY2BGR)
    return np.where(mask[:, :, None] == 255, bgr, gray_bgr).astype(np.uint8)


def mask_coverage(mask: np.ndarray) -> float:
    """Pourcentage de l'image couvert par le masque."""
    return float(100 * (mask > 0).mean())


def hue_wheel(width: int = 360, height: int = 30) -> np.ndarray:
    """Barre des teintes OpenCV (H de 0 à 179), en BGR, pour aider à choisir une plage."""
    hues = np.linspace(0, 179, width).astype(np.uint8)
    bar = np.zeros((height, width, 3), np.uint8)
    bar[:, :, 0] = hues
    bar[:, :, 1:] = 255
    return cv2.cvtColor(bar, cv2.COLOR_HSV2BGR)
