"""Fixtures partagées par tous les tests."""

from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "data" / "samples"


@pytest.fixture
def color_image():
    """Image couleur aléatoire mais reproductible (60 x 80)."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)


@pytest.fixture
def gray_image(color_image):
    return cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)


@pytest.fixture
def gradient_image():
    """Dégradé horizontal en gris : utile pour vérifier contraste et histogrammes."""
    row = np.linspace(0, 255, 256, dtype=np.uint8)
    return np.tile(row, (50, 1))


@pytest.fixture
def shapes_image():
    """Trois formes nettes sur fond blanc."""
    img = np.full((300, 450, 3), 255, np.uint8)
    cv2.rectangle(img, (20, 30), (150, 120), (200, 0, 0), -1)
    cv2.circle(img, (300, 80), 55, (0, 0, 220), -1)
    cv2.fillPoly(img, [np.array([[220, 170], [300, 290], [140, 290]])], (0, 160, 0))
    return img


@pytest.fixture
def fruits():
    path = SAMPLES / "fruits.jpg"
    if not path.exists():
        pytest.skip("data/samples/fruits.jpg absent")
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
