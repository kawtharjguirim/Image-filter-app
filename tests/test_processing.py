"""Tests du registre, de process_image() et du pipeline."""

import json

import numpy as np
import pytest

from src.processing import (
    CATEGORIES,
    OPERATIONS,
    get_operation,
    operations_by_category,
    pipeline_from_json,
    pipeline_to_json,
    process_image,
    run_pipeline,
    summarize_params,
)

ALL_OPS = list(OPERATIONS)


def test_registry_is_consistent():
    assert len(OPERATIONS) >= 25
    for op in OPERATIONS.values():
        assert op.category in CATEGORIES
        for p in op.params:
            if p.kind in ("int", "float"):
                assert p.min <= p.default <= p.max, (op.key, p.name)
            if p.kind == "select":
                assert p.default in p.options, (op.key, p.name)


def test_every_category_has_operations():
    assert all(ops for ops in operations_by_category().values())


@pytest.mark.parametrize("op", ALL_OPS)
def test_every_operation_on_color(op, color_image):
    out = process_image(color_image, op)
    assert isinstance(out, np.ndarray) and out.dtype == np.uint8 and out.size > 0


@pytest.mark.parametrize("op", ALL_OPS)
def test_every_operation_on_gray(op, gray_image):
    assert process_image(gray_image, op).dtype == np.uint8


@pytest.mark.parametrize("op", ALL_OPS)
def test_every_operation_on_tiny_image(op):
    tiny = np.random.default_rng(1).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    assert process_image(tiny, op).dtype == np.uint8


@pytest.mark.parametrize("op", ALL_OPS)
def test_no_operation_modifies_input(op, color_image):
    """Garantie du bouton Reset : l'original n'est jamais modifié."""
    backup = color_image.copy()
    process_image(color_image, op)
    np.testing.assert_array_equal(color_image, backup)


def test_params_are_passed(color_image):
    a = process_image(color_image, "gaussian_blur", ksize=3)
    b = process_image(color_image, "gaussian_blur", ksize=21)
    assert not np.array_equal(a, b)


def test_param_named_operation_does_not_collide(color_image):
    assert process_image(color_image, "morphology", operation="close").shape == color_image.shape


def test_params_are_clipped(color_image):
    assert get_operation("gaussian_blur").resolve({"ksize": 999})["ksize"] == 51


def test_unknown_operation(color_image):
    with pytest.raises(ValueError, match="Unknown operation"):
        process_image(color_image, "flou_magique")


def test_unknown_parameter(color_image):
    with pytest.raises(ValueError, match="Unknown parameter"):
        process_image(color_image, "gaussian_blur", taille=5)


def test_invalid_select_value(color_image):
    with pytest.raises(ValueError):
        process_image(color_image, "flip", direction="diagonale")


@pytest.mark.parametrize("bad", [None, np.array([]), "image.jpg"])
def test_invalid_image(bad):
    with pytest.raises(ValueError):
        process_image(bad, "grayscale")


def test_pipeline_chains_operations(color_image):
    steps = [{"op": "grayscale"}, {"op": "gaussian_blur", "params": {"ksize": 5}}, {"op": "canny"}]
    result, history = run_pipeline(color_image, steps)
    assert result.ndim == 2
    assert [h.op for h in history] == ["grayscale", "gaussian_blur", "canny"]
    assert all(h.duration_ms >= 0 for h in history)


def test_empty_pipeline_returns_original(color_image):
    result, history = run_pipeline(color_image, [])
    assert result is color_image and history == []


def test_pipeline_order_matters(color_image):
    a, _ = run_pipeline(color_image, [{"op": "gaussian_blur"}, {"op": "canny"}])
    b, _ = run_pipeline(color_image, [{"op": "canny"}, {"op": "gaussian_blur"}])
    assert not np.array_equal(a, b)


def test_pipeline_error_names_the_step(color_image):
    with pytest.raises(ValueError, match="Step 2"):
        run_pipeline(color_image, [{"op": "grayscale"}, {"op": "inconnue"}])


def test_pipeline_json_roundtrip(color_image):
    steps = [{"op": "clahe", "params": {"clip": 3.0, "tiles": 8}},
             {"op": "color_splash", "params": {"colors": ["red"]}}]
    text = pipeline_to_json(steps)
    assert json.loads(text)["version"] == 1
    reloaded = pipeline_from_json(text)
    np.testing.assert_array_equal(run_pipeline(color_image, steps)[0], run_pipeline(color_image, reloaded)[0])


def test_pipeline_from_json_fills_defaults():
    steps = pipeline_from_json('[{"op": "gaussian_blur"}]')
    assert steps == [{"op": "gaussian_blur", "params": {"ksize": 5}}]


def test_pipeline_from_json_rejects_unknown_op():
    with pytest.raises(ValueError):
        pipeline_from_json('{"steps": [{"op": "inconnue"}]}')


def test_summarize_params():
    text = summarize_params("flip", {"direction": "vertical"})
    assert "vertical" in text.lower()
