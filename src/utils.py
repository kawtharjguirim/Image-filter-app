"""
utils.py — Fonctions partagées par tous les modules.

Conversions de format, encodage/sauvegarde, métriques et vues de comparaison.
(Notebook : parties 2, 14 et 15.)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------
def is_gray(image: np.ndarray) -> bool:
    """Vrai si l'image n'a qu'un seul canal."""
    return image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1)


def to_gray(image: np.ndarray) -> np.ndarray:
    """Renvoie une image 2D en niveaux de gris (sans copie si déjà grise)."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 1:
        return image[:, :, 0]
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def ensure_bgr(image: np.ndarray) -> np.ndarray:
    """Renvoie une image BGR à 3 canaux (convertit le gris si besoin)."""
    if is_gray(image):
        return cv2.cvtColor(to_gray(image), cv2.COLOR_GRAY2BGR)
    return image


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """BGR (OpenCV) -> RGB (Streamlit, Matplotlib). À utiliser uniquement pour afficher."""
    if is_gray(image):
        return to_gray(image)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def odd(k: int | float) -> int:
    """Force une taille de noyau impaire >= 1 (exigence d'OpenCV pour les flous)."""
    k = max(1, int(round(k)))
    return k if k % 2 == 1 else k + 1


def channels_of(image: np.ndarray) -> int:
    return 1 if image.ndim == 2 else image.shape[2]


def describe(image: np.ndarray) -> str:
    """Résumé lisible : '512×480, 3 channels'."""
    h, w = image.shape[:2]
    c = channels_of(image)
    return f"{w}×{h}, {c} channel" if c == 1 else f"{w}×{h}, {c} channels"


def limit_size(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Réduit l'image si son plus grand côté dépasse max_side. Renvoie (image, échelle)."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image, 1.0
    scale = max_side / longest
    resized = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


# ---------------------------------------------------------------------------
# Encodage et sauvegarde
# ---------------------------------------------------------------------------
EXPORT_FORMATS = {"PNG": ".png", "JPG": ".jpg", "WEBP": ".webp"}
MIME_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def _encode_params(ext: str, quality: int) -> list[int]:
    ext = ext.lower()
    if ext in (".jpg", ".jpeg"):
        return [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    if ext == ".webp":
        return [cv2.IMWRITE_WEBP_QUALITY, max(1, int(quality))]
    if ext == ".png":
        return [cv2.IMWRITE_PNG_COMPRESSION, 3]
    return []


def encode_image(image: np.ndarray, fmt: str = "png", quality: int = 95) -> bytes:
    """
    Encode une image en mémoire (octets du fichier).

    C'est ce qu'on passe à st.download_button : pas besoin d'écrire sur le disque.
    """
    ext = "." + fmt.lower().lstrip(".")
    if ext == ".jpeg":
        ext = ".jpg"
    if ext not in MIME_TYPES:
        raise ValueError(f"Unsupported export format: {fmt}")
    ok, buffer = cv2.imencode(ext, image, _encode_params(ext, quality))
    if not ok:
        raise IOError(f"Could not encode the image as {fmt}")
    return buffer.tobytes()


def save_image(image: np.ndarray, path: str | Path, quality: int = 95) -> Path:
    """Sauvegarde sur le disque (fonctionne avec les chemins Windows accentués)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encode_image(image, path.suffix, quality)
    path.write_bytes(data)
    return path


# ---------------------------------------------------------------------------
# Comparaison Original / Processed
# ---------------------------------------------------------------------------
def align(original: np.ndarray, processed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Met les deux images au même format (BGR, même taille) pour pouvoir les comparer."""
    o = ensure_bgr(original)
    p = ensure_bgr(processed)
    if o.shape[:2] != p.shape[:2]:
        p = cv2.resize(p, (o.shape[1], o.shape[0]), interpolation=cv2.INTER_AREA)
    return o, p


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Erreur quadratique moyenne : 0 = images identiques."""
    a, b = align(a, b)
    return float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR en dB : plus c'est haut, plus les images sont proches (inf = identiques)."""
    err = mse(a, b)
    if err == 0:
        return float("inf")
    return float(10 * np.log10(255.0 ** 2 / err))


def difference_map(a: np.ndarray, b: np.ndarray, amplify: float = 3.0) -> np.ndarray:
    """Carte de chaleur des différences (bleu = identique, rouge = très différent)."""
    a, b = align(a, b)
    diff = cv2.cvtColor(cv2.absdiff(a, b), cv2.COLOR_BGR2GRAY)
    diff = cv2.convertScaleAbs(diff, alpha=amplify)
    return cv2.applyColorMap(diff, cv2.COLORMAP_JET)


def split_view(a: np.ndarray, b: np.ndarray, position: float = 0.5) -> np.ndarray:
    """Moitié gauche = original, moitié droite = résultat, séparées par une ligne."""
    a, b = align(a, b)
    out = a.copy()
    x = int(np.clip(position, 0, 1) * a.shape[1])
    out[:, x:] = b[:, x:]
    thickness = max(2, a.shape[1] // 300)
    cv2.line(out, (x, 0), (x, a.shape[0]), (255, 255, 255), thickness)
    return out


def blend(a: np.ndarray, b: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Superposition : alpha=0 -> original, alpha=1 -> résultat."""
    a, b = align(a, b)
    return cv2.addWeighted(a, 1 - alpha, b, alpha, 0)
