"""
image_loader.py — Chargement, validation et analyse d'images.

Concepts du Jour 1 :
    - Une image est une matrice NumPy de forme (hauteur, largeur, canaux).
    - Chaque pixel est un entier entre 0 et 255 (dtype uint8).
    - OpenCV stocke les couleurs dans l'ordre BGR, pas RGB.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .utils import bgr_to_rgb  # noqa: F401  (ré-export pour compatibilité)

__all__ = [
    "SUPPORTED_EXTENSIONS", "InvalidImageError", "ImageInfo", "check_extension", "decode_image",
    "to_bgr", "get_image_info", "load_image", "load_image_from_path", "bgr_to_rgb",
]

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class InvalidImageError(ValueError):
    """Levée quand un fichier n'est pas une image valide ou supportée."""


@dataclass
class ImageInfo:
    """Informations descriptives d'une image (cahier des charges §3.2)."""

    name: str
    format: str
    width: int
    height: int
    channels: int
    shape: tuple
    dtype: str
    file_size_kb: float | None = None

    def as_dict(self) -> dict:
        return {
            "Name": self.name,
            "Format": self.format,
            "Width (px)": self.width,
            "Height (px)": self.height,
            "Channels": self.channels,
            "Shape": str(self.shape),
            "Pixel type": self.dtype,
            "File size": f"{self.file_size_kb:.1f} KB" if self.file_size_kb else "—",
        }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def check_extension(filename: str) -> str:
    """Vérifie que l'extension du fichier fait partie des formats acceptés."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        accepted = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise InvalidImageError(
            f"Unsupported format '{ext or 'no extension'}'. Accepted formats: {accepted}"
        )
    return ext


# ---------------------------------------------------------------------------
# Décodage
# ---------------------------------------------------------------------------
def decode_image(data: bytes) -> np.ndarray:
    """
    Transforme des octets bruts (contenu d'un fichier) en matrice NumPy.

    On utilise cv2.imdecode plutôt que cv2.imread car :
      - Streamlit nous donne les fichiers uploadés sous forme d'octets, pas de chemin ;
      - cv2.imread échoue silencieusement sous Windows avec les chemins accentués.

    IMREAD_UNCHANGED conserve l'image telle quelle (niveaux de gris, canal alpha…),
    ce qui permet d'afficher le vrai nombre de canaux du fichier.
    """
    if not data:
        raise InvalidImageError("The file is empty.")

    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)

    if image is None:
        raise InvalidImageError("Cannot read the file: it is not a valid image.")
    return image


def to_bgr(image: np.ndarray) -> np.ndarray:
    """
    Normalise n'importe quelle image en BGR 8 bits à 3 canaux.

    Tous les filtres du projet travailleront sur ce format unique,
    ce qui évite de gérer des cas particuliers partout.
    """
    # 1) Profondeur : ramener en 8 bits (0-255)
    if image.dtype == np.uint16:
        image = (image // 257).astype(np.uint8)  # 65535 / 257 = 255
    elif image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # 2) Canaux : ramener à 3 canaux BGR
    if image.ndim == 2:                       # niveaux de gris (H, W)
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 1:                   # (H, W, 1)
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:                   # BGRA (PNG transparent)
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


# ---------------------------------------------------------------------------
# Analyse
# ---------------------------------------------------------------------------
def get_image_info(
    image: np.ndarray, filename: str, file_size_bytes: int | None = None
) -> ImageInfo:
    """Extrait les informations d'une image à partir de sa matrice."""
    height, width = image.shape[:2]          # shape = (lignes, colonnes, canaux)
    channels = 1 if image.ndim == 2 else image.shape[2]

    return ImageInfo(
        name=Path(filename).name,
        format=Path(filename).suffix.lower().lstrip(".").upper(),
        width=int(width),
        height=int(height),
        channels=int(channels),
        shape=tuple(int(s) for s in image.shape),
        dtype=str(image.dtype),
        file_size_kb=file_size_bytes / 1024 if file_size_bytes else None,
    )


# ---------------------------------------------------------------------------
# Points d'entrée
# ---------------------------------------------------------------------------
def load_image(filename: str, data: bytes) -> tuple[np.ndarray, ImageInfo]:
    """
    Charge une image depuis des octets (cas de Streamlit).

    Retourne :
        - l'image normalisée en BGR uint8 (prête pour les filtres) ;
        - les informations de l'image d'origine (vrai nombre de canaux, etc.).
    """
    check_extension(filename)
    raw = decode_image(data)
    info = get_image_info(raw, filename, len(data))
    return to_bgr(raw), info


def load_image_from_path(path: str | Path) -> tuple[np.ndarray, ImageInfo]:
    """Charge une image depuis un chemin sur le disque (scripts, tests)."""
    path = Path(path)
    if not path.is_file():
        raise InvalidImageError(f"File not found: {path}")
    return load_image(path.name, path.read_bytes())
