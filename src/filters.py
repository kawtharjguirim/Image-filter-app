"""
filters.py — Filtres et traitements d'intensité.

Notebook : parties 3 à 9.
Règle commune : chaque fonction renvoie une NOUVELLE image et ne modifie jamais l'entrée.
"""

from __future__ import annotations

import cv2
import numpy as np

from .utils import ensure_bgr, odd, to_gray

# ---------------------------------------------------------------------------
# Partie 3 — Grayscale
# ---------------------------------------------------------------------------
def grayscale(image: np.ndarray) -> np.ndarray:
    """Gris = 0.299 R + 0.587 G + 0.114 B (luminance perçue par l'œil)."""
    return to_gray(image).copy()


# ---------------------------------------------------------------------------
# Partie 4 — Brightness / Contrast / Gamma
# ---------------------------------------------------------------------------
def adjust_brightness_contrast(image: np.ndarray, brightness: float = 0, contrast: float = 1.0) -> np.ndarray:
    """nouveau = contrast * pixel + brightness, saturé entre 0 et 255."""
    return cv2.convertScaleAbs(image, alpha=float(contrast), beta=float(brightness))


def adjust_gamma(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Correction gamma via une table de correspondance (LUT). gamma > 1 éclaircit."""
    gamma = max(float(gamma), 0.01)
    table = np.clip(255 * (np.arange(256) / 255) ** (1 / gamma), 0, 255).astype(np.uint8)
    return cv2.LUT(image, table)


def invert(image: np.ndarray) -> np.ndarray:
    """Négatif : 255 - pixel."""
    return cv2.bitwise_not(image)


# ---------------------------------------------------------------------------
# Partie 5 — Bruit et flous
# ---------------------------------------------------------------------------
def add_noise(image: np.ndarray, noise_type: str = "gaussian", amount: float = 0.05, seed: int = 0) -> np.ndarray:
    """
    Ajoute du bruit pour tester les filtres de débruitage.

    noise_type = "gaussian"     -> amount * 255 = écart-type du bruit
    noise_type = "salt_pepper"  -> amount = proportion de pixels touchés
    """
    rng = np.random.default_rng(seed)
    if noise_type == "salt_pepper":
        out = image.copy()
        mask = rng.random(image.shape[:2])
        out[mask < amount / 2] = 0
        out[mask > 1 - amount / 2] = 255
        return out
    noise = rng.normal(0, amount * 255, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def gaussian_blur(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Moyenne pondérée en cloche. Efficace contre le bruit gaussien."""
    k = odd(ksize)
    return cv2.GaussianBlur(image, (k, k), 0)


def median_blur(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Médiane des voisins. Idéal contre le bruit sel & poivre."""
    return cv2.medianBlur(image, odd(ksize))


def bilateral_filter(image: np.ndarray, d: int = 9, sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
    """Lisse les zones uniformes tout en préservant les contours."""
    return cv2.bilateralFilter(image, int(d), float(sigma_color), float(sigma_space))


# ---------------------------------------------------------------------------
# Partie 6 — Convolution et Sharpening
# ---------------------------------------------------------------------------
KERNELS = {
    "identity": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], np.float32),
    "box_blur": np.ones((3, 3), np.float32) / 9,
    "sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32),
    "sharpen_strong": np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], np.float32),
    "laplacian": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], np.float32),
    "emboss": np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], np.float32),
}


def apply_kernel(image: np.ndarray, kernel: np.ndarray | str) -> np.ndarray:
    """Convolution (corrélation) d'une image avec un kernel."""
    if isinstance(kernel, str):
        if kernel not in KERNELS:
            raise ValueError(f"Unknown kernel: {kernel}. Available: {', '.join(KERNELS)}")
        kernel = KERNELS[kernel]
    return cv2.filter2D(image, -1, np.asarray(kernel, np.float32), borderType=cv2.BORDER_REPLICATE)


def convolve_manual(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolution écrite à la main avec NumPy (pédagogique, image en gris)."""
    gray = to_gray(image).astype(np.float32)
    kernel = np.asarray(kernel, np.float32)
    k = kernel.shape[0]
    p = k // 2
    padded = np.pad(gray, p, mode="edge")
    out = np.zeros_like(gray)
    h, w = gray.shape
    for i in range(k):
        for j in range(k):
            out += kernel[i, j] * padded[i:i + h, j:j + w]
    return np.clip(out, 0, 255).astype(np.uint8)


def sharpen(image: np.ndarray, strength: float = 1.0, method: str = "unsharp", ksize: int = 5) -> np.ndarray:
    """
    method = "unsharp" : net = original + strength * (original - flou)
    method = "kernel"  : kernel [[0,-1,0],[-1,5,-1],[0,-1,0]] mélangé selon strength
    """
    if method == "kernel":
        sharp = apply_kernel(image, "sharpen")
        s = float(strength)                 # 0 = original, 1 = kernel pur, > 1 = accentué
        return cv2.addWeighted(sharp, s, image, 1 - s, 0)
    blurred = gaussian_blur(image, ksize)
    return cv2.addWeighted(image, 1 + float(strength), blurred, -float(strength), 0)


# ---------------------------------------------------------------------------
# Partie 7 — Gradients et Canny
# ---------------------------------------------------------------------------
def sobel(image: np.ndarray, direction: str = "magnitude", ksize: int = 3) -> np.ndarray:
    """Dérivée de l'intensité. direction : 'x', 'y' ou 'magnitude'."""
    gray = cv2.GaussianBlur(to_gray(image), (3, 3), 0)
    k = min(odd(ksize), 7)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
    grad = {"x": np.abs(gx), "y": np.abs(gy)}.get(direction, np.sqrt(gx ** 2 + gy ** 2))
    return cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def canny(image: np.ndarray, low: int = 50, high: int = 150, blur: int = 5) -> np.ndarray:
    """Contours fins : flou -> gradient -> suppression des non-maxima -> hystérésis."""
    gray = to_gray(image)
    if blur > 1:
        k = odd(blur)
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    low, high = sorted((int(low), int(high)))
    return cv2.Canny(gray, low, high)


def auto_canny_thresholds(image: np.ndarray, sigma: float = 0.33) -> tuple[int, int]:
    """Seuils automatiques autour de la médiane des intensités."""
    med = float(np.median(to_gray(image)))
    return int(max(0, (1 - sigma) * med)), int(min(255, (1 + sigma) * med))


def auto_canny(image: np.ndarray, sigma: float = 0.33, blur: int = 5) -> np.ndarray:
    gray = gaussian_blur(to_gray(image), blur)
    low, high = auto_canny_thresholds(gray, sigma)
    return cv2.Canny(gray, low, high)


# ---------------------------------------------------------------------------
# Partie 8 — Seuillage
# ---------------------------------------------------------------------------
THRESHOLD_METHODS = ("binary", "binary_inv", "otsu", "adaptive")


def threshold(image: np.ndarray, method: str = "binary", thresh: int = 127, block_size: int = 31, c: int = 5) -> np.ndarray:
    """Image binaire (0 ou 255). Otsu et adaptatif choisissent le seuil eux-mêmes."""
    gray = to_gray(image)
    if method == "otsu":
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        return cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if method == "adaptive":
        block = max(3, odd(block_size))
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, block, int(c))
    if method == "binary_inv":
        return cv2.threshold(gray, int(thresh), 255, cv2.THRESH_BINARY_INV)[1]
    if method == "binary":
        return cv2.threshold(gray, int(thresh), 255, cv2.THRESH_BINARY)[1]
    raise ValueError(f"Unknown threshold method: {method}")


def otsu_threshold_value(image: np.ndarray) -> float:
    """Valeur du seuil choisie par Otsu (utile pour l'afficher)."""
    blurred = cv2.GaussianBlur(to_gray(image), (5, 5), 0)
    return float(cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])


# ---------------------------------------------------------------------------
# Partie 9 — Morphologie et contours
# ---------------------------------------------------------------------------
MORPH_OPERATIONS = {
    "erode": cv2.MORPH_ERODE,
    "dilate": cv2.MORPH_DILATE,
    "open": cv2.MORPH_OPEN,
    "close": cv2.MORPH_CLOSE,
    "gradient": cv2.MORPH_GRADIENT,
}


def morphology(image: np.ndarray, operation: str = "open", ksize: int = 5, iterations: int = 1) -> np.ndarray:
    """Érosion, dilatation, ouverture, fermeture (surtout utile sur des masques binaires)."""
    if operation not in MORPH_OPERATIONS:
        raise ValueError(f"Unknown morphological operation: {operation}")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(ksize), odd(ksize)))
    return cv2.morphologyEx(image, MORPH_OPERATIONS[operation], kernel, iterations=int(iterations))


def foreground_mask(image: np.ndarray, tolerance: float = 40) -> np.ndarray:
    """
    Sépare les objets du fond (objets en blanc).

    - Fond uniforme (bords de l'image homogènes) : distance de couleur au fond.
      Plus fiable qu'Otsu pour des objets clairs sur fond clair (ex. jaune sur blanc).
    - Sinon : seuil d'Otsu, en supposant les objets minoritaires.
    """
    bgr = ensure_bgr(image).astype(np.float32)
    border = np.concatenate([bgr[0], bgr[-1], bgr[:, 0], bgr[:, -1]])
    if border.std(axis=0).max() < 25:
        background = np.median(border, axis=0)
        distance = np.linalg.norm(bgr - background, axis=2)
        mask = (distance > tolerance).astype(np.uint8) * 255
        return morphology(mask, "open", 3)
    binary = threshold(image, "otsu")
    return cv2.bitwise_not(binary) if (binary > 0).mean() > 0.5 else binary


def find_contours(image: np.ndarray, source: str = "edges", min_area_ratio: float = 0.005,
                  low: int = 40, high: int = 120) -> list[np.ndarray]:
    """
    Trouve les contours des objets.

    source = "edges"     : Canny + fermeture morphologique (photos)
    source = "threshold" : séparation objets / fond (formes sur fond uni), voir foreground_mask
    """
    if source == "threshold":
        binary = foreground_mask(image)
    else:
        edges = canny(image, low, high, blur=7)
        binary = morphology(cv2.dilate(edges, np.ones((3, 3), np.uint8)), "close", 7, 2)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_ratio * image.shape[0] * image.shape[1]
    return [c for c in contours if cv2.contourArea(c) >= min_area]


def draw_contours(image: np.ndarray, source: str = "edges", min_area_ratio: float = 0.005,
                  show_boxes: bool = True) -> np.ndarray:
    """Dessine les contours (vert) et leurs boîtes englobantes (bleu)."""
    out = ensure_bgr(image).copy()
    contours = find_contours(image, source, min_area_ratio)
    thickness = max(2, out.shape[1] // 400)
    cv2.drawContours(out, contours, -1, (0, 255, 0), thickness)
    if show_boxes:
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 0), thickness)
    return out
