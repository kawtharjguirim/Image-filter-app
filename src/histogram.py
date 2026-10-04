"""
histogram.py — Histogrammes, égalisation et CLAHE.

Notebook : parties 11 et 12.
"""

from __future__ import annotations

import cv2
import numpy as np
from matplotlib.figure import Figure  # API objet : pas de fenêtre, marche dans Streamlit et Jupyter

from .utils import is_gray, to_gray

CHANNEL_COLORS = {"B": "#2563c9", "G": "#1f9d6b", "R": "#d9485f", "Gray": "#11999E"}


# ---------------------------------------------------------------------------
# Calcul
# ---------------------------------------------------------------------------
def compute_histogram(image: np.ndarray) -> dict[str, np.ndarray]:
    """Renvoie {'Gray': hist} ou {'B': hist, 'G': hist, 'R': hist} (256 valeurs chacun)."""
    if is_gray(image):
        return {"Gray": cv2.calcHist([to_gray(image)], [0], None, [256], [0, 256]).ravel()}
    return {name: cv2.calcHist([image], [i], None, [256], [0, 256]).ravel()
            for i, name in enumerate(("B", "G", "R"))}


def gray_histogram(image: np.ndarray) -> np.ndarray:
    return cv2.calcHist([to_gray(image)], [0], None, [256], [0, 256]).ravel()


def cumulative_histogram(image: np.ndarray, normalize: bool = True) -> np.ndarray:
    """CDF : la fonction de transfert utilisée par l'égalisation."""
    cdf = gray_histogram(image).cumsum()
    return cdf / cdf[-1] if normalize else cdf


def histogram_stats(image: np.ndarray) -> dict[str, float]:
    """Statistiques d'intensité utiles pour diagnostiquer l'exposition."""
    gray = to_gray(image)
    total = gray.size
    return {
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "min": int(gray.min()),
        "max": int(gray.max()),
        "median": float(np.median(gray)),
        "% clipped blacks": float(100 * (gray == 0).sum() / total),
        "% clipped whites": float(100 * (gray == 255).sum() / total),
    }


def diagnose_exposure(image: np.ndarray) -> str:
    """Interprétation simple de l'histogramme (pédagogique)."""
    s = histogram_stats(image)
    if s["% clipped blacks"] > 5:
        return "Many clipped blacks: shadow detail is lost."
    if s["% clipped whites"] > 5:
        return "Many clipped whites: highlight detail is lost."
    if s["mean"] < 70:
        return "Rather dark image (histogram packed to the left)."
    if s["mean"] > 185:
        return "Rather bright image (histogram packed to the right)."
    if s["std"] < 35:
        return "Low contrast (narrow histogram): try equalization or CLAHE."
    return "Well-balanced exposure."


# ---------------------------------------------------------------------------
# Égalisation
# ---------------------------------------------------------------------------
def equalize(image: np.ndarray) -> np.ndarray:
    """
    Égalisation globale.
    En couleur : uniquement sur la luminance (Y de YCrCb) pour ne pas fausser les couleurs.
    """
    if is_gray(image):
        return cv2.equalizeHist(to_gray(image))
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def clahe(image: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    """
    CLAHE : égalisation locale par tuiles, avec limitation du contraste.
    En couleur : uniquement sur le canal L de LAB.
    """
    tiles = max(1, int(tiles))
    op = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(tiles, tiles))
    if is_gray(image):
        return op.apply(to_gray(image))
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = op.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# Graphiques (Matplotlib)
# ---------------------------------------------------------------------------
def _draw_histogram(ax, image: np.ndarray, title: str = "", show_cdf: bool = False) -> None:
    for name, hist in compute_histogram(image).items():
        color = CHANNEL_COLORS[name]
        if name == "Gray":
            ax.fill_between(range(256), hist, color=color, alpha=0.6, label=name)
        else:
            ax.plot(hist, color=color, lw=1.4, label=name)
    if show_cdf:
        ax2 = ax.twinx()
        ax2.plot(cumulative_histogram(image), color="#073B41", lw=1.5, ls="--", label="CDF")
        ax2.set_ylim(0, 1.05)
        ax2.set_yticks([])
    ax.set_xlim(0, 255)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Pixel count")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    ax.set_facecolor("none")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_histogram(image: np.ndarray, title: str = "Histogram", show_cdf: bool = False):
    """Renvoie une figure Matplotlib (à passer à st.pyplot)."""
    fig = Figure(figsize=(6, 3.2))
    ax = fig.subplots()
    _draw_histogram(ax, image, title, show_cdf)
    fig.tight_layout()
    return fig


def plot_histogram_comparison(original: np.ndarray, processed: np.ndarray, show_cdf: bool = False):
    """Deux histogrammes côte à côte : original et résultat."""
    fig = Figure(figsize=(11, 3.2))
    axes = fig.subplots(1, 2)
    _draw_histogram(axes[0], original, "Original", show_cdf)
    _draw_histogram(axes[1], processed, "Result", show_cdf)
    fig.patch.set_alpha(0)
    fig.tight_layout()
    return fig
