"""Tests du module color_spaces (cahier des charges §3.4)."""

import cv2
import numpy as np
import pytest

from src import color_spaces as cs


def solid(bgr, size=(40, 40)):
    img = np.zeros((*size, 3), np.uint8)
    img[:] = bgr
    return img


@pytest.mark.parametrize("space", list(cs.COLOR_SPACES))
def test_convert_all_spaces(space, color_image):
    out = cs.convert_color_space(color_image, space)
    assert out.shape[:2] == color_image.shape[:2]


def test_convert_from_gray(gray_image):
    assert cs.convert_color_space(gray_image, "HSV").shape == (*gray_image.shape, 3)


def test_unknown_space_raises(color_image):
    with pytest.raises(ValueError):
        cs.convert_color_space(color_image, "CMYK")


def test_rgb_is_reversed_bgr(color_image):
    np.testing.assert_array_equal(cs.convert_color_space(color_image, "RGB"), color_image[:, :, ::-1])


def test_split_channels_names(color_image):
    channels = cs.split_channels(color_image, "HSV")
    assert [name[0] for name, _ in channels] == ["H", "S", "V"]
    assert all(ch.shape == color_image.shape[:2] for _, ch in channels)


def test_hue_range_is_0_179(color_image):
    h = cs.split_channels(color_image, "HSV")[0][1]
    assert h.max() <= 179


def test_pixel_values():
    vals = cs.pixel_values(solid((255, 0, 0)), 5, 5)        # bleu pur en BGR
    assert vals["BGR"] == [255, 0, 0]
    assert vals["RGB"] == [0, 0, 255]
    assert vals["HSV"][0] == 120                            # bleu = 240° / 2


@pytest.mark.parametrize("color,bgr", [
    ("red", (0, 0, 230)), ("green", (0, 200, 0)), ("blue", (230, 0, 0)), ("yellow", (0, 230, 230)),
])
def test_color_mask_detects_pure_colors(color, bgr):
    assert cs.mask_coverage(cs.color_mask(solid(bgr), color)) == 100


def test_color_mask_rejects_other_colors():
    assert cs.mask_coverage(cs.color_mask(solid((230, 0, 0)), "red")) == 0


def test_dark_red_detected_on_both_sides_of_hue_circle():
    # un rouge tirant sur l orange (H proche de 0) et un rouge tirant sur le rose (H proche de 179)
    img = np.concatenate([solid((0, 20, 230), (20, 20)), solid((40, 0, 230), (20, 20))], axis=1)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    assert hsv[0, 0, 0] < 10 and hsv[0, -1, 0] > 165
    assert cs.mask_coverage(cs.color_mask(img, "red", clean=False)) == 100


def test_hsv_range_wraparound():
    red = solid((0, 0, 230))
    assert cs.mask_coverage(cs.hsv_range_mask(red, 170, 10, 50, 255, 50, 255)) == 100
    assert cs.mask_coverage(cs.hsv_range_mask(red, 20, 160, 50, 255, 50, 255)) == 0


def test_unknown_color_raises(color_image):
    with pytest.raises(ValueError):
        cs.color_mask(color_image, "fuchsia")


def test_apply_mask_blackens_outside():
    img = solid((50, 100, 150))
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[:, :20] = 255
    out = cs.apply_mask(img, mask)
    assert out[:, 20:].sum() == 0 and (out[:, :20] == img[:, :20]).all()
    assert cs.apply_mask(img, mask, invert=True)[:, :20].sum() == 0


def test_color_splash_keeps_only_chosen_color():
    img = np.concatenate([solid((0, 0, 230)), solid((230, 0, 0))], axis=1)    # rouge | bleu
    out = cs.color_splash(img, ["red"])
    assert (out[:, :40] == img[:, :40]).all()                                 # rouge gardé
    right = out[:, 40:]
    assert (right[:, :, 0] == right[:, :, 1]).all()                           # bleu devenu gris


def test_extract_channel_normalizes_hue(color_image):
    h = cs.extract_channel(color_image, "HSV", 0, normalize=True)
    assert h.ndim == 2 and h.max() > 179


def test_hue_wheel_shape():
    assert cs.hue_wheel(180, 10).shape == (10, 180, 3)
