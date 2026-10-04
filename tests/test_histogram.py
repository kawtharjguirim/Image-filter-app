"""Tests du module histogram (cahier des charges §3.5)."""

import numpy as np
from matplotlib.figure import Figure

from src import histogram as h


def test_histogram_gray_sums_to_pixel_count(gray_image):
    hist = h.compute_histogram(gray_image)
    assert list(hist) == ["Gray"]
    assert hist["Gray"].sum() == gray_image.size
    assert len(hist["Gray"]) == 256


def test_histogram_color_has_three_channels(color_image):
    hist = h.compute_histogram(color_image)
    assert list(hist) == ["B", "G", "R"]
    assert all(v.sum() == color_image.shape[0] * color_image.shape[1] for v in hist.values())


def test_histogram_matches_numpy(gray_image):
    np.testing.assert_array_equal(h.gray_histogram(gray_image), np.bincount(gray_image.ravel(), minlength=256))


def test_cdf_ends_at_one(gray_image):
    cdf = h.cumulative_histogram(gray_image)
    assert np.isclose(cdf[-1], 1.0) and (np.diff(cdf) >= 0).all()


def test_stats(gradient_image):
    s = h.histogram_stats(gradient_image)
    assert s["min"] == 0 and s["max"] == 255
    assert 120 < s["mean"] < 135


def test_equalize_spreads_low_contrast_gray():
    low = np.tile(np.linspace(100, 140, 200).astype(np.uint8), (50, 1))
    out = h.equalize(low)
    assert out.min() < 20 and out.max() > 235


def test_equalize_color_keeps_shape(color_image):
    assert h.equalize(color_image).shape == color_image.shape


def test_clahe_gray_and_color(gray_image, color_image):
    assert h.clahe(gray_image).shape == gray_image.shape
    assert h.clahe(color_image, 3.0, 4).shape == color_image.shape


def test_clahe_increases_contrast():
    low = np.tile(np.linspace(100, 140, 200).astype(np.uint8), (100, 1))
    assert h.clahe(low, 4.0).std() > low.std()


def test_diagnose_dark_and_low_contrast():
    assert "dark" in h.diagnose_exposure(np.full((20, 20), 30, np.uint8))
    assert "contrast" in h.diagnose_exposure(np.full((20, 20), 128, np.uint8))


def test_plots_return_figures(color_image, gray_image):
    assert isinstance(h.plot_histogram(color_image, show_cdf=True), Figure)
    assert isinstance(h.plot_histogram_comparison(color_image, gray_image), Figure)
