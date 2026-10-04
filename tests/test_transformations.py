"""Tests du module transformations (cahier des charges §3.6)."""

import numpy as np
import pytest

from src import transformations as t


def test_resize_scale(color_image):
    assert t.resize(color_image, scale=0.5).shape == (30, 40, 3)
    assert t.resize(color_image, scale=2).shape == (120, 160, 3)


def test_resize_keeps_ratio_with_width(color_image):
    assert t.resize(color_image, width=40).shape[:2] == (30, 40)


def test_resize_keeps_ratio_with_height(color_image):
    assert t.resize(color_image, height=30).shape[:2] == (30, 40)


def test_resize_forced_size(color_image):
    assert t.resize(color_image, width=100, height=10).shape[:2] == (10, 100)


def test_resize_without_args_returns_copy(color_image):
    out = t.resize(color_image)
    assert out is not color_image
    np.testing.assert_array_equal(out, color_image)


def test_resize_invalid_scale(color_image):
    with pytest.raises(ValueError):
        t.resize(color_image, scale=0)


@pytest.mark.parametrize("interp", list(t.INTERPOLATIONS))
def test_resize_interpolations(interp, color_image):
    assert t.resize(color_image, scale=1.5, interpolation=interp).shape == (90, 120, 3)


def test_resize_gray(gray_image):
    assert t.resize(gray_image, scale=0.5).shape == (30, 40)


def test_rotate90_swaps_dimensions(color_image):
    assert t.rotate90(color_image, 90).shape == (80, 60, 3)
    assert t.rotate90(color_image, 180).shape == (60, 80, 3)


def test_four_rotations_is_identity(color_image):
    out = color_image
    for _ in range(4):
        out = t.rotate90(out, 90)
    np.testing.assert_array_equal(out, color_image)


def test_rotate90_and_270_are_inverse(color_image):
    np.testing.assert_array_equal(t.rotate90(t.rotate90(color_image, 90), 270), color_image)


def test_rotate90_invalid_angle(color_image):
    with pytest.raises(ValueError):
        t.rotate90(color_image, 45)


def test_rotate_free_enlarges_frame(color_image):
    out = t.rotate(color_image, 45, keep_full=True)
    assert out.shape[0] > color_image.shape[0] and out.shape[1] > color_image.shape[1]


def test_rotate_free_keep_size(color_image):
    assert t.rotate(color_image, 30, keep_full=False).shape == color_image.shape


def test_rotate_multiple_of_90_is_exact(color_image):
    np.testing.assert_array_equal(t.rotate(color_image, 90), t.rotate90(color_image, 90))


def test_rotate_gray(gray_image):
    assert t.rotate(gray_image, 20).ndim == 2


@pytest.mark.parametrize("direction", ["horizontal", "vertical", "both"])
def test_flip_twice_is_identity(direction, color_image):
    np.testing.assert_array_equal(t.flip(t.flip(color_image, direction), direction), color_image)


def test_flip_horizontal_mirrors_columns(color_image):
    np.testing.assert_array_equal(t.flip(color_image, "horizontal")[:, 0], color_image[:, -1])


def test_flip_invalid(color_image):
    with pytest.raises(ValueError):
        t.flip(color_image, "diagonal")


def test_crop_region_and_copy(color_image):
    out = t.crop(color_image, 10, 5, 20, 15)
    assert out.shape == (15, 20, 3)
    np.testing.assert_array_equal(out, color_image[5:20, 10:30])
    assert not np.shares_memory(out, color_image)


def test_crop_clamps_to_image(color_image):
    assert t.crop(color_image, 70, 50, 100, 100).shape == (10, 10, 3)


def test_crop_outside_raises(color_image):
    with pytest.raises(ValueError):
        t.crop(color_image, 200, 200, 10, 10)


def test_crop_percent(color_image):
    assert t.crop_percent(color_image, 0, 0, 50, 50).shape == (30, 40, 3)
    assert t.crop_percent(color_image, 0, 0, 100, 100).shape == color_image.shape


def test_center_crop(color_image):
    out = t.center_crop(color_image, 0.5)
    assert out.shape == (30, 40, 3)
    np.testing.assert_array_equal(out, color_image[15:45, 20:60])
