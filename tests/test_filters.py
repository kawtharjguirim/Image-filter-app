"""Tests du module filters (cahier des charges §3.3 et §15)."""

import cv2
import numpy as np
import pytest

from src import filters as f


def test_grayscale_reduces_to_one_channel(color_image):
    out = f.grayscale(color_image)
    assert out.shape == color_image.shape[:2]
    np.testing.assert_array_equal(out, cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY))


def test_grayscale_on_gray_returns_copy(gray_image):
    out = f.grayscale(gray_image)
    assert out is not gray_image
    np.testing.assert_array_equal(out, gray_image)


def test_brightness_increases_mean_and_saturates():
    img = np.full((10, 10), 200, np.uint8)
    out = f.adjust_brightness_contrast(img, brightness=100)
    assert out.max() == 255                          # saturation, pas de débordement
    assert out.dtype == np.uint8


def test_brightness_negative_darkens(color_image):
    assert f.adjust_brightness_contrast(color_image, brightness=-50).mean() < color_image.mean()


def test_contrast_stretches_values(gradient_image):
    low = f.adjust_brightness_contrast(gradient_image, contrast=0.5)
    high = f.adjust_brightness_contrast(gradient_image, contrast=1.5)
    assert low.std() < gradient_image.std() < high.std()


def test_neutral_brightness_contrast_is_identity(color_image):
    np.testing.assert_array_equal(f.adjust_brightness_contrast(color_image, 0, 1.0), color_image)


def test_gamma_identity_and_direction(gradient_image):
    np.testing.assert_array_equal(f.adjust_gamma(gradient_image, 1.0), gradient_image)
    assert f.adjust_gamma(gradient_image, 2.0).mean() > gradient_image.mean()
    assert f.adjust_gamma(gradient_image, 0.5).mean() < gradient_image.mean()


def test_invert_twice_is_identity(color_image):
    np.testing.assert_array_equal(f.invert(f.invert(color_image)), color_image)


@pytest.mark.parametrize("blur", [f.gaussian_blur, f.median_blur])
def test_blurs_reduce_variation(blur, color_image):
    out = blur(color_image, 5)
    assert out.shape == color_image.shape
    assert np.abs(np.diff(out.astype(int), axis=1)).mean() < np.abs(np.diff(color_image.astype(int), axis=1)).mean()


def test_even_kernel_size_is_accepted(color_image):
    assert f.gaussian_blur(color_image, 4).shape == color_image.shape    # 4 -> 5
    assert f.median_blur(color_image, 6).shape == color_image.shape


def test_median_removes_salt_and_pepper():
    clean = np.full((50, 50), 128, np.uint8)
    noisy = f.add_noise(clean, "salt_pepper", 0.05)
    assert (noisy != 128).sum() > 0
    assert (f.median_blur(noisy, 3) != 128).sum() < (noisy != 128).sum() * 0.1


def test_bilateral_keeps_shape(color_image):
    assert f.bilateral_filter(color_image).shape == color_image.shape


def test_add_noise_is_reproducible(color_image):
    np.testing.assert_array_equal(f.add_noise(color_image, seed=1), f.add_noise(color_image, seed=1))


def test_manual_convolution_matches_opencv(gray_image):
    kernel = f.KERNELS["sharpen"]
    manual = f.convolve_manual(gray_image, kernel)
    opencv = cv2.filter2D(gray_image, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    assert np.abs(manual.astype(int) - opencv.astype(int)).max() <= 1


def test_identity_kernel(color_image):
    np.testing.assert_array_equal(f.apply_kernel(color_image, "identity"), color_image)


def test_unknown_kernel_raises(color_image):
    with pytest.raises(ValueError):
        f.apply_kernel(color_image, "magique")


@pytest.mark.parametrize("method", ["unsharp", "kernel"])
def test_sharpen_increases_detail(method):
    img = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8), (5, 5), 0)
    lap = lambda im: cv2.Laplacian(im, cv2.CV_64F).var()
    assert lap(f.sharpen(img, 1.5, method)) > lap(img)


def test_canny_is_binary_and_finds_edges(shapes_image):
    edges = f.canny(shapes_image, 50, 150)
    assert set(np.unique(edges)) <= {0, 255}
    assert (edges > 0).sum() > 100


def test_canny_on_uniform_image_has_no_edges():
    assert f.canny(np.full((50, 50, 3), 120, np.uint8)).sum() == 0


def test_canny_swapped_thresholds(shapes_image):
    np.testing.assert_array_equal(f.canny(shapes_image, 150, 50), f.canny(shapes_image, 50, 150))


def test_auto_canny_thresholds_order(color_image):
    low, high = f.auto_canny_thresholds(color_image)
    assert 0 <= low <= high <= 255


@pytest.mark.parametrize("direction", ["x", "y", "magnitude"])
def test_sobel(direction, shapes_image):
    out = f.sobel(shapes_image, direction)
    assert out.ndim == 2 and out.max() == 255


@pytest.mark.parametrize("method", f.THRESHOLD_METHODS)
def test_threshold_outputs_binary(method, color_image):
    out = f.threshold(color_image, method)
    assert out.ndim == 2
    assert set(np.unique(out)) <= {0, 255}


def test_threshold_binary_value(gradient_image):
    out = f.threshold(gradient_image, "binary", 127)
    assert out[0, 100] == 0 and out[0, 200] == 255


def test_otsu_separates_two_levels():
    img = np.zeros((40, 40), np.uint8)
    img[:, 20:] = 200
    t = f.otsu_threshold_value(img)
    assert 0 < t < 200


def test_unknown_threshold_raises(color_image):
    with pytest.raises(ValueError):
        f.threshold(color_image, "magique")


def test_morphology_open_removes_isolated_points():
    mask = np.zeros((50, 50), np.uint8)
    mask[25, 25] = 255
    assert f.morphology(mask, "open", 3).sum() == 0


def test_morphology_dilate_grows():
    mask = np.zeros((50, 50), np.uint8)
    mask[20:30, 20:30] = 255
    assert (f.morphology(mask, "dilate", 5) > 0).sum() > 100


def test_unknown_morphology_raises():
    with pytest.raises(ValueError):
        f.morphology(np.zeros((5, 5), np.uint8), "magique")


def test_foreground_mask_finds_light_objects_on_light_background():
    img = np.full((100, 100, 3), 245, np.uint8)
    cv2.circle(img, (50, 50), 20, (0, 220, 255), -1)          # jaune sur blanc
    assert (f.foreground_mask(img) > 0).sum() > 900


def test_find_contours_counts_shapes(shapes_image):
    assert len(f.find_contours(shapes_image, "threshold")) == 3


def test_draw_contours_returns_color(gray_image):
    assert f.draw_contours(gray_image).ndim == 3


def test_filters_never_modify_input(color_image):
    backup = color_image.copy()
    for func in (f.grayscale, f.invert, f.gaussian_blur, f.median_blur, f.sharpen, f.canny,
                 f.threshold, f.draw_contours):
        func(color_image)
    np.testing.assert_array_equal(color_image, backup)
