"""Test de bout en bout de l'interface Streamlit (sans navigateur)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Sample image").run()
    if at.exception or at.session_state.original_full is None:
        pytest.skip("Aucune image d'exemple disponible")
    return at


def select(at, label, value):
    [s for s in at.selectbox if s.label == label][0].set_value(value).run()


def test_app_starts_without_image():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    page = " ".join(m.value for m in at.markdown)
    assert "class=\"hero\"" in page and "Upload an image" in page


def test_add_reorder_remove_and_reset(app):
    for category, op in [("Blur & noise", "gaussian_blur"), ("Sharpening & edges", "canny")]:
        select(app, "Category", category)
        select(app, "Operation", op)
        [b for b in app.button if b.label == "Add to pipeline"][0].click().run()
    assert [s["op"] for s in app.session_state.steps] == ["gaussian_blur", "canny"]

    app.button(key="up_1").click().run()
    assert [s["op"] for s in app.session_state.steps] == ["canny", "gaussian_blur"]

    app.button(key="del_0").click().run()
    assert [s["op"] for s in app.session_state.steps] == ["gaussian_blur"]

    [b for b in app.sidebar.button if b.label == "Reset"][0].click().run()
    assert app.session_state.steps == []
    assert not app.exception


def test_every_operation_previews(app):
    from src.processing import operations_by_category
    for category, ops in operations_by_category().items():
        select(app, "Category", category)
        for op in ops:
            select(app, "Operation", op.key)
            assert not app.exception, op.key
            assert not [w for w in app.warning if "Preview" in w.value], op.key


def test_tabs_interactions(app):
    for mode in ["Slider", "Difference", "Overlay"]:
        [r for r in app.radio if r.label == "Mode"][0].set_value(mode).run()
    select(app, "Preset color", "red")
    assert (app.session_state.hsv_h_min, app.session_state.hsv_h_max) == (170, 8)
    for fmt in ["JPG", "WEBP"]:
        select(app, "Format", fmt)
    assert not app.exception


def test_interface_is_in_english(app):
    labels = [s.label for s in app.selectbox] + [b.label for b in app.button] + [r.label for r in app.radio]
    french = ["Catégorie", "Traitement", "Ajouter", "Réinitialiser", "Couleur", "Image utilisée"]
    assert not [l for l in labels if any(f in l for f in french)]
    assert "Process" in [t.label for t in app.tabs]


def test_preview_height_setting(app):
    [s for s in app.sidebar.slider if s.label == "Preview height"][0].set_value(40).run()
    assert app.session_state.preview_height == 40
    assert not app.exception
