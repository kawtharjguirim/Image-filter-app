"""Tests du module detection (extensions V3)."""

import numpy as np

from src import detection as d


def test_detect_shapes_names(shapes_image):
    _, shapes = d.detect_shapes(shapes_image)
    assert sorted(s["shape"] for s in shapes) == ["circle", "rectangle", "triangle"]


def test_detect_shapes_returns_annotated_copy(shapes_image):
    backup = shapes_image.copy()
    annotated, _ = d.detect_shapes(shapes_image)
    assert annotated.shape == shapes_image.shape
    np.testing.assert_array_equal(shapes_image, backup)


def test_detect_color_objects(shapes_image):
    _, objects = d.detect_color_objects(shapes_image, ["red", "green", "blue"])
    assert sorted(o["color"] for o in objects) == ["blue", "green", "red"]


def test_detect_faces_on_image_without_face(shapes_image):
    assert d.detect_faces(shapes_image) == []


def test_draw_faces_returns_image(gray_image):
    assert d.draw_faces(gray_image).ndim == 3
