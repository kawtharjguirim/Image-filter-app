"""
detection.py — Premiers pas vers la Computer Vision (extensions V3).

- Détection de visages (cascades de Haar, fournies avec OpenCV)
- Détection et classification de formes géométriques
- Détection d'objets par couleur (masque HSV + contours)

Notebook : parties 9 et 10.3.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .color_spaces import DRAW_COLORS, color_mask
from .filters import foreground_mask
from .utils import ensure_bgr, to_gray


def _thickness(image: np.ndarray) -> int:
    return max(2, image.shape[1] // 350)


def _font_scale(image: np.ndarray) -> float:
    return max(0.6, image.shape[1] / 700)


def _label(image: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    """Étiquette lisible : texte noir ou blanc selon la clarté du fond.

    Attention : cv2.putText ne sait pas dessiner les accents (texte ASCII uniquement).
    """
    scale, thick = _font_scale(image), max(1, _thickness(image) - 1)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    y = max(th + base + 2, y)
    cv2.rectangle(image, (x, y - th - base - 4), (x + tw + 6, y), color, -1)
    b, g, r = color
    luminance = 0.299 * r + 0.587 * g + 0.114 * b           # même formule que le grayscale
    text_color = (0, 0, 0) if luminance > 150 else (255, 255, 255)
    cv2.putText(image, text, (x + 3, y - base - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, thick)


# ---------------------------------------------------------------------------
# Visages
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _face_cascade() -> cv2.CascadeClassifier:
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise RuntimeError(f"Could not load the face model: {path}")
    return cascade


def detect_faces(image: np.ndarray, scale_factor: float = 1.1, min_neighbors: int = 5,
                 min_size_ratio: float = 0.05) -> list[tuple[int, int, int, int]]:
    """
    Renvoie les boîtes (x, y, w, h) des visages de face.

    scale_factor  : pas de réduction de l'image entre deux passes (plus petit = plus précis, plus lent)
    min_neighbors : nombre de détections voisines exigées (plus grand = moins de faux positifs)
    """
    gray = cv2.equalizeHist(to_gray(image))
    min_side = max(20, int(min(gray.shape[:2]) * min_size_ratio))
    faces = _face_cascade().detectMultiScale(
        gray, scaleFactor=max(1.01, float(scale_factor)), minNeighbors=int(min_neighbors),
        minSize=(min_side, min_side),
    )
    return [tuple(int(v) for v in f) for f in faces]


def draw_faces(image: np.ndarray, scale_factor: float = 1.1, min_neighbors: int = 5) -> np.ndarray:
    out = ensure_bgr(image).copy()
    faces = detect_faces(out, scale_factor, min_neighbors)
    for i, (x, y, w, h) in enumerate(faces, 1):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 255), _thickness(out))
        _label(out, f"face {i}", x, y, (0, 140, 255))
    if not faces:
        _label(out, "no face detected", 10, 40, (80, 80, 80))
    return out


# ---------------------------------------------------------------------------
# Formes géométriques
# ---------------------------------------------------------------------------
def classify_shape(contour: np.ndarray) -> str:
    """Approxime le contour par un polygone et nomme la forme selon le nombre de sommets."""
    perimeter = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
    n = len(approx)
    if n == 3:
        return "triangle"
    if n == 4:
        _, _, w, h = cv2.boundingRect(approx)
        return "square" if 0.9 <= w / max(h, 1) <= 1.1 else "rectangle"
    if n == 5:
        return "pentagon"
    if n == 6:
        return "hexagon"
    area = cv2.contourArea(contour)
    circularity = 4 * np.pi * area / max(perimeter ** 2, 1e-6)
    return "circle" if circularity > 0.8 else "freeform"


def detect_shapes(image: np.ndarray, min_area_ratio: float = 0.003) -> tuple[np.ndarray, list[dict]]:
    """
    Détecte les formes sur fond uni. Renvoie (image annotée, liste des formes).

    Le masque objets / fond vient de foreground_mask (distance au fond, ou Otsu).
    """
    bgr = ensure_bgr(image)
    binary = foreground_mask(bgr)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_ratio * bgr.shape[0] * bgr.shape[1]

    out = bgr.copy()
    shapes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        moments = cv2.moments(c)
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
        name = classify_shape(c)
        x, y, w, h = cv2.boundingRect(c)
        shapes.append({"shape": name, "area": int(area), "center": (cx, cy), "bbox": (x, y, w, h)})
        cv2.drawContours(out, [c], -1, (0, 0, 0), _thickness(out))
        cv2.circle(out, (cx, cy), _thickness(out) + 2, (255, 255, 255), -1)
        _label(out, name, x, y, (60, 60, 60))
    return out, shapes


# ---------------------------------------------------------------------------
# Objets par couleur
# ---------------------------------------------------------------------------
def detect_color_objects(image: np.ndarray, colors: list[str] | tuple[str, ...] = ("red", "green", "blue"),
                         min_area_ratio: float = 0.01) -> tuple[np.ndarray, list[dict]]:
    """Masque HSV par couleur + contours -> boîtes étiquetées."""
    bgr = ensure_bgr(image)
    out = bgr.copy()
    min_area = min_area_ratio * bgr.shape[0] * bgr.shape[1]
    objects = []
    for color in colors:
        contours, _ = cv2.findContours(color_mask(bgr, color), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            draw = DRAW_COLORS.get(color, (255, 255, 255))
            cv2.rectangle(out, (x, y), (x + w, y + h), draw, _thickness(out))
            _label(out, color, x, y + 2, draw)
            objects.append({"color": color, "area": int(area), "bbox": (x, y, w, h)})
    return out, objects
