"""Tests du module utils : conversions, export, comparaison (cahier des charges §3.7)."""

import math

import cv2
import numpy as np
import pytest

from src import utils
from src.image_loader import load_image_from_path


def test_odd():
    assert [utils.odd(k) for k in (0, 1, 2, 3, 4, 7.6)] == [1, 1, 3, 3, 5, 9]


def test_gray_and_bgr_conversions(color_image, gray_image):
    assert utils.to_gray(color_image).ndim == 2
    assert utils.to_gray(gray_image) is gray_image
    assert utils.ensure_bgr(gray_image).shape == (*gray_image.shape, 3)
    assert utils.ensure_bgr(color_image) is color_image
    assert utils.is_gray(gray_image) and not utils.is_gray(color_image)


def test_bgr_to_rgb(color_image):
    np.testing.assert_array_equal(utils.bgr_to_rgb(color_image), color_image[:, :, ::-1])


def test_describe(color_image, gray_image):
    assert utils.describe(color_image) == "80×60, 3 channels"
    assert utils.describe(gray_image) == "80×60, 1 channel"


def test_limit_size():
    big = np.zeros((3000, 4000, 3), np.uint8)
    small, scale = utils.limit_size(big, 1000)
    assert max(small.shape[:2]) == 1000 and scale == 0.25
    same, scale = utils.limit_size(small, 2000)
    assert same is small and scale == 1.0


@pytest.mark.parametrize("fmt", ["png", "jpg", "webp", "PNG", "jpeg"])
def test_encode_produces_readable_file(fmt, color_image):
    """Cahier des charges §12 : l'export produit un fichier lisible."""
    data = utils.encode_image(color_image, fmt, 90)
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == color_image.shape


def test_png_export_is_lossless(color_image):
    data = utils.encode_image(color_image, "png")
    np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), color_image)


def test_jpg_quality_changes_size(color_image):
    assert len(utils.encode_image(color_image, "jpg", 10)) < len(utils.encode_image(color_image, "jpg", 95))


def test_encode_unknown_format(color_image):
    with pytest.raises(ValueError):
        utils.encode_image(color_image, "gif")


def test_save_with_accented_path(tmp_path, color_image):
    path = utils.save_image(color_image, tmp_path / "résultats" / "image éditée.png")
    image, info = load_image_from_path(path)
    np.testing.assert_array_equal(image, color_image)


def test_metrics_identical(color_image):
    assert utils.mse(color_image, color_image) == 0
    assert math.isinf(utils.psnr(color_image, color_image))


def test_metrics_different(color_image):
    other = cv2.GaussianBlur(color_image, (7, 7), 0)
    assert utils.mse(color_image, other) > 0
    assert 0 < utils.psnr(color_image, other) < 100


def test_align_handles_gray_and_size(color_image, gray_image):
    a, b = utils.align(color_image, cv2.resize(gray_image, (20, 10)))
    assert a.shape == b.shape == color_image.shape


def test_comparison_views(color_image):
    other = 255 - color_image
    split = utils.split_view(color_image, other, 0.5)
    assert split.shape == color_image.shape
    np.testing.assert_array_equal(split[:, :30], color_image[:, :30])
    np.testing.assert_array_equal(utils.blend(color_image, other, 0.0), color_image)
    assert utils.difference_map(color_image, other).shape == color_image.shape
