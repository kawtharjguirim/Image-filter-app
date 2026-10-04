"""Tests du module image_loader (cahier des charges §12)."""

import cv2
import numpy as np
import pytest

from src.image_loader import (
    InvalidImageError,
    bgr_to_rgb,
    check_extension,
    load_image,
    to_bgr,
)


def encode(image: np.ndarray, ext: str) -> bytes:
    """Encode une matrice en octets, comme un vrai fichier uploadé."""
    ok, buffer = cv2.imencode(ext, image)
    assert ok
    return buffer.tobytes()


@pytest.fixture
def color_image():
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)


# --- Formats valides --------------------------------------------------------
def test_load_jpg(color_image):
    image, info = load_image("photo.jpg", encode(color_image, ".jpg"))
    assert image.shape == (60, 80, 3)
    assert (info.width, info.height, info.channels) == (80, 60, 3)
    assert info.format == "JPG"
    assert info.file_size_kb > 0


def test_load_png_is_lossless(color_image):
    image, _ = load_image("photo.png", encode(color_image, ".png"))
    np.testing.assert_array_equal(image, color_image)


def test_load_grayscale_png():
    gray = np.full((50, 50), 128, dtype=np.uint8)
    image, info = load_image("gris.png", encode(gray, ".png"))
    assert info.channels == 1             # info = fichier d'origine
    assert image.shape == (50, 50, 3)     # image = normalisée en BGR


def test_load_png_with_alpha():
    rgba = np.zeros((20, 20, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    image, info = load_image("transparent.png", encode(rgba, ".png"))
    assert info.channels == 4
    assert image.shape == (20, 20, 3)


def test_very_small_image():
    image, info = load_image("pixel.png", encode(np.zeros((1, 1, 3), np.uint8), ".png"))
    assert image.shape == (1, 1, 3)


def test_very_large_image():
    big = np.zeros((4000, 6000, 3), dtype=np.uint8)
    image, info = load_image("grande.png", encode(big, ".png"))
    assert (info.width, info.height) == (6000, 4000)


# --- Erreurs ----------------------------------------------------------------
def test_non_image_file_raises():
    with pytest.raises(InvalidImageError):
        load_image("faux.png", b"ceci n'est pas une image")


def test_empty_file_raises():
    with pytest.raises(InvalidImageError):
        load_image("vide.jpg", b"")


@pytest.mark.parametrize("name", ["document.pdf", "notes.txt", "sans_extension"])
def test_unsupported_extension_raises(name):
    with pytest.raises(InvalidImageError):
        check_extension(name)


@pytest.mark.parametrize("name", ["a.jpg", "a.JPEG", "a.png", "a.bmp", "a.webp"])
def test_supported_extensions(name):
    assert check_extension(name) in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --- Conversions ------------------------------------------------------------
def test_bgr_to_rgb_swaps_channels():
    pixel = np.array([[[255, 0, 0]]], dtype=np.uint8)  # bleu en BGR
    assert bgr_to_rgb(pixel)[0, 0].tolist() == [0, 0, 255]


def test_to_bgr_16bit():
    img16 = np.full((10, 10, 3), 65535, dtype=np.uint16)
    out = to_bgr(img16)
    assert out.dtype == np.uint8
    assert out.max() == 255
