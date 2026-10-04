"""
Image Filters App — interface Streamlit (en anglais).

    streamlit run app.py

Flux (cahier des charges §5) :
    Upload -> Analyse -> Sélection des traitements -> OpenCV/NumPy -> Image traitée -> Comparaison -> Export
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src import color_spaces as cs
from src import histogram as hist
from src import utils
from src.image_loader import InvalidImageError, load_image
from src.processing import (
    CATEGORIES,
    OPERATIONS,
    Operation,
    operations_by_category,
    pipeline_from_json,
    pipeline_to_json,
    run_pipeline,
    summarize_params,
)

ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = ROOT / "data" / "samples"
ACCEPTED_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]
MAX_WORKING_SIDE = 1600          # au-delà, on propose de travailler sur une copie réduite

st.set_page_config(page_title="Image Filters App", page_icon="🖼️", layout="wide")


# =============================================================================
# Identité visuelle : palette turquoise, en-tête animé, révélation des images
# =============================================================================
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&display=swap');

:root {
  --ink:   #06343A;   /* texte principal       */
  --deep:  #073B41;   /* pétrole profond       */
  --teal:  #0E7C82;   /* turquoise foncé       */
  --turq:  #22B5AE;   /* turquoise             */
  --aqua:  #7BE6DA;   /* aqua lumineux         */
  --mist:  #F3FBFA;   /* fond                  */
  --line:  #CBEAE6;   /* bordures              */
  --muted: #4F6F72;   /* texte secondaire      */
}

.block-container { padding-top: 1.6rem; padding-bottom: 3rem; }
h1, h2, h3 { font-family: 'Sora', 'Source Sans Pro', sans-serif; color: var(--ink); letter-spacing: -0.01em; }
h2, h3 { font-weight: 600; }

/* ---------- En-tête : dégradé qui circule + grille de pixels + balayage ---------- */
.hero {
  position: relative; overflow: hidden; isolation: isolate;
  border-radius: 20px; padding: 2.1rem 2.4rem 1.9rem; margin-bottom: 1.4rem; color: #fff;
  background: linear-gradient(120deg, var(--deep), var(--teal), var(--turq), var(--aqua),
                                      var(--turq), var(--teal), var(--deep));
  background-size: 320% 320%;
  animation: hero-flow 16s ease-in-out infinite;
  box-shadow: 0 18px 40px -24px rgba(7, 59, 65, 0.55);
}
.hero::before {                     /* grille de pixels qui « émerge » vers la droite */
  content: ""; position: absolute; inset: 0; z-index: -1;
  background-image:
    linear-gradient(rgba(255,255,255,0.10) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,0.10) 1px, transparent 1px);
  background-size: 16px 16px;
  -webkit-mask-image: linear-gradient(90deg, transparent 35%, #000 100%);
          mask-image: linear-gradient(90deg, transparent 35%, #000 100%);
}
.hero::after {                      /* bande lumineuse qui balaie comme un scanner */
  content: ""; position: absolute; top: 0; bottom: 0; left: -30%; width: 22%; z-index: -1;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,0.32), transparent);
  transform: skewX(-12deg);
  animation: hero-scan 6.5s cubic-bezier(.55,0,.35,1) infinite;
}
.hero h1 {
  font-family: 'Sora', sans-serif; font-weight: 700; color: #fff;
  font-size: clamp(2rem, 3.6vw, 2.9rem); line-height: 1.05; margin: 0 0 .5rem; padding: 0;
  letter-spacing: -0.025em;
}
.hero p { margin: 0; max-width: 60ch; font-size: 1.05rem; color: rgba(255,255,255,0.88); }
.chips { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1.1rem; }
.chip {
  font-size: .85rem; padding: .28rem .75rem; border-radius: 999px;
  background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.35);
  backdrop-filter: blur(4px);
}
@keyframes hero-flow { 0%, 100% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } }
@keyframes hero-scan { 0% { left: -30%; } 55%, 100% { left: 115%; } }

/* ---------- Images : hauteur limitée + effet « développement photo » ---------- */
[data-testid="stImage"] img {
  max-height: var(--preview-h, 55vh);
  width: auto !important; max-width: 100%; object-fit: contain;
  display: block; margin: 0 auto; border-radius: 12px;
  animation: develop .55s ease-out both;
}
[data-testid="stImageCaption"] { text-align: center; color: var(--muted); font-size: .88rem; }
@keyframes develop {
  from { opacity: 0; filter: blur(8px) saturate(0) brightness(1.15); transform: scale(.985); }
  to   { opacity: 1; filter: none; transform: none; }
}

/* ---------- Barre latérale ---------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #DDF4F1 0%, #EEF9F7 45%, var(--mist) 100%);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] h2 { font-size: 1.15rem; margin-top: .4rem; }

/* ---------- Boutons principaux en dégradé ---------- */
[data-testid="stBaseButton-primary"], button[kind="primary"] {
  background: linear-gradient(120deg, var(--teal), var(--turq), var(--teal)) !important;
  background-size: 220% 100% !important; border: none !important; color: #fff !important;
  transition: background-position .5s ease, transform .15s ease, box-shadow .3s ease;
}
[data-testid="stBaseButton-primary"]:hover, button[kind="primary"]:hover {
  background-position: 100% 0 !important; transform: translateY(-1px);
  box-shadow: 0 8px 18px -10px rgba(14, 124, 130, 0.8);
}

/* ---------- Onglets ---------- */
button[data-baseweb="tab"] p { font-size: 1rem; }
button[data-baseweb="tab"][aria-selected="true"] p { color: var(--teal); font-weight: 600; }
[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, var(--teal), var(--aqua)) !important; height: 3px; }

/* ---------- Indicateurs ---------- */
[data-testid="stMetric"] {
  background: #fff; border: 1px solid var(--line); border-left: 4px solid var(--turq);
  border-radius: 10px; padding: .6rem .9rem;
}
[data-testid="stMetricValue"] { color: var(--ink); font-family: 'Sora', sans-serif; font-size: 1.35rem; }

/* ---------- Étapes du pipeline ---------- */
.step { display: flex; gap: .7rem; align-items: flex-start; }
.step-n {
  flex: 0 0 auto; width: 1.7rem; height: 1.7rem; border-radius: 50%;
  display: grid; place-items: center; font-size: .85rem; font-weight: 700; color: #fff;
  background: linear-gradient(135deg, var(--teal), var(--turq));
}
.step-title { font-weight: 600; color: var(--ink); line-height: 1.2; }
.step-summary { color: var(--muted); font-size: .84rem; margin-top: .1rem; }
/* Boutons ↑ ↓ ✕ : colonnes étroites, on réduit la marge intérieure pour laisser la place à l'icône */
[class*="st-key-up_"], [class*="st-key-down_"], [class*="st-key-del_"],
[class*="st-key-up_"] > div, [class*="st-key-down_"] > div, [class*="st-key-del_"] > div { width: 100% !important; }
[class*="st-key-up_"] button, [class*="st-key-down_"] button, [class*="st-key-del_"] button {
  padding: .25rem 0 !important; min-height: 2.1rem; width: 100%;
  border-color: var(--line); color: var(--teal);
}
[class*="st-key-del_"] button:hover { color: #c2410c; border-color: #f0b49a; }

/* ---------- État vide ---------- */
.how { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: .9rem; margin-top: .4rem; }
.how div { background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: .9rem 1rem; }
.how b { display: block; font-family: 'Sora', sans-serif; color: var(--teal); margin-bottom: .2rem; }
.how span { color: var(--muted); font-size: .92rem; }

@media (prefers-reduced-motion: reduce) {
  .hero, .hero::after, [data-testid="stImage"] img { animation: none !important; }
}
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)


# =============================================================================
# État de session
# =============================================================================
def init_state() -> None:
    defaults = {
        "source_id": None,      # identifie l'image chargée (pour détecter un changement)
        "original_full": None,  # image en pleine résolution (BGR)
        "info": None,           # ImageInfo du fichier d'origine
        "file_stem": "image",
        "steps": [],            # pipeline : [{"op": ..., "params": {...}}, ...]
        "brightness": 0,
        "contrast": 1.0,
        "preview_height": 55,
        "load_error": None,
        "recipe_error": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def reset_processing() -> None:
    """Bouton Reset : vide le pipeline et remet les réglages rapides à zéro."""
    st.session_state.steps = []
    st.session_state.brightness = 0
    st.session_state.contrast = 1.0


def add_step(op_key: str, params: dict) -> None:
    st.session_state.steps.append({"op": op_key, "params": dict(params)})
    st.toast(f"{OPERATIONS[op_key].label} added to the pipeline", icon=":material/auto_awesome:")


def move_step(index: int, delta: int) -> None:
    steps = st.session_state.steps
    target = index + delta
    if 0 <= target < len(steps):
        steps[index], steps[target] = steps[target], steps[index]


def remove_step(index: int) -> None:
    st.session_state.steps.pop(index)


def load_recipe(text: str) -> None:
    try:
        st.session_state.steps = pipeline_from_json(text)
        # Les réglages rapides font déjà partie de la recette exportée : on les remet à zéro
        st.session_state.brightness = 0
        st.session_state.contrast = 1.0
        st.session_state.recipe_error = None
        st.toast(f"Recipe loaded: {len(st.session_state.steps)} steps", icon=":material/receipt_long:")
    except Exception as exc:  # JSON invalide, opération inconnue...
        st.session_state.recipe_error = f"Invalid recipe: {exc}"


def quick_step() -> list[dict]:
    """Les réglages rapides de la barre latérale, sous forme d'étape de pipeline."""
    b, c = st.session_state.brightness, st.session_state.contrast
    if b == 0 and c == 1.0:
        return []
    return [{"op": "brightness_contrast", "params": {"brightness": b, "contrast": c}}]


# =============================================================================
# Calculs (mis en cache : rejouer le même pipeline sur la même image est instantané)
# =============================================================================
@st.cache_data(max_entries=48, show_spinner=False)
def compute(image: np.ndarray, steps_json: str):
    result, history = run_pipeline(image, json.loads(steps_json))
    return result, [(h.op, h.params, h.image, h.duration_ms) for h in history]


def apply_steps(image: np.ndarray, steps: list[dict]):
    return compute(image, json.dumps(steps, sort_keys=True, default=str))


# =============================================================================
# Affichage
# =============================================================================
def show_image(image: np.ndarray, caption: str = "") -> None:
    st.image(utils.bgr_to_rgb(image), caption=caption, width="stretch")


def option_label(param, value) -> str:
    """Libellé affiché pour une option (labels du registre, sinon valeur en majuscule initiale)."""
    return str(param.option_labels.get(value, str(value).capitalize()))


def render_params(op: Operation) -> dict:
    """Génère les widgets d'une opération à partir de la description de ses paramètres."""
    values = {}
    for p in op.params:
        key = f"param_{op.key}_{p.name}"
        tip = p.help or None
        if p.kind == "int":
            values[p.name] = st.slider(p.label, int(p.min), int(p.max), int(p.default), int(p.step or 1),
                                       key=key, help=tip)
        elif p.kind == "float":
            step = float(p.step or 0.1)
            fmt = "%.4f" if step < 0.01 else "%.2f"
            values[p.name] = st.slider(p.label, float(p.min), float(p.max), float(p.default), step,
                                       format=fmt, key=key, help=tip)
        elif p.kind == "select":
            values[p.name] = st.selectbox(p.label, p.options, index=p.options.index(p.default),
                                          format_func=lambda v, p=p: option_label(p, v), key=key, help=tip)
        elif p.kind == "multiselect":
            values[p.name] = st.multiselect(p.label, p.options, default=p.default,
                                            format_func=lambda v, p=p: option_label(p, v), key=key, help=tip)
        elif p.kind == "bool":
            values[p.name] = st.checkbox(p.label, value=p.default, key=key, help=tip)
    return values


def hero(subtitle: str, chips: list[str]) -> None:
    chips_html = "".join(f"<span class='chip'>{html.escape(c)}</span>" for c in chips)
    st.markdown(
        f"""
        <div class="hero">
          <h1>Image Filters App</h1>
          <p>{html.escape(subtitle)}</p>
          <div class="chips">{chips_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_psnr(value: float) -> str:
    return "∞ (identical)" if math.isinf(value) else f"{value:.1f} dB"


def file_size_label(n_bytes: int) -> str:
    return f"{n_bytes / 1024:.1f} KB" if n_bytes < 1024 ** 2 else f"{n_bytes / 1024 ** 2:.2f} MB"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


# =============================================================================
# Barre latérale : chargement, informations, réglages rapides, affichage, reset
# =============================================================================
init_state()

with st.sidebar:
    st.header("Image")
    source = st.radio("Source", ["Upload a file", "Sample image"], label_visibility="collapsed")

    name, data, source_id = None, None, None
    if source == "Upload a file":
        uploaded = st.file_uploader("Choose an image", type=ACCEPTED_TYPES,
                                    help="Accepted formats: JPG, JPEG, PNG, BMP, WEBP")
        if uploaded is not None:
            name, data = uploaded.name, uploaded.getvalue()
            source_id = f"upload:{uploaded.name}:{uploaded.size}"
    else:
        samples = sorted(p.name for p in SAMPLES_DIR.glob("*") if p.suffix.lower().lstrip(".") in ACCEPTED_TYPES)
        if samples:
            choice = st.selectbox("Sample", samples,
                                  index=samples.index("fruits.jpg") if "fruits.jpg" in samples else 0)
            name, data = choice, (SAMPLES_DIR / choice).read_bytes()
            source_id = f"sample:{choice}"
        else:
            st.warning("No images in data/samples. Run: python scripts/generate_samples.py")

    # Nouvelle image -> chargement + remise à zéro du pipeline
    if source_id and source_id != st.session_state.source_id:
        st.session_state.source_id = source_id
        try:
            image, info = load_image(name, data)
            st.session_state.original_full = image
            st.session_state.info = info
            st.session_state.file_stem = Path(name).stem
            st.session_state.load_error = None
            reset_processing()
        except InvalidImageError as exc:
            st.session_state.original_full = None
            st.session_state.info = None
            st.session_state.load_error = str(exc)

    if st.session_state.load_error:
        st.error(st.session_state.load_error)

    original_full = st.session_state.original_full
    info = st.session_state.info

    if original_full is not None:
        downscale = False
        if max(original_full.shape[:2]) > MAX_WORKING_SIDE:
            downscale = st.checkbox(
                f"Work on a reduced copy ({MAX_WORKING_SIDE} px)", value=True,
                help="Processing is much faster. Export can still use full resolution.",
            )
        original = utils.limit_size(original_full, MAX_WORKING_SIDE)[0] if downscale else original_full

        st.header("Details")
        details = info.as_dict()
        st.markdown("\n".join(f"- **{k}**: {html.escape(str(v))}" for k, v in details.items() if k != "Name"))
        st.caption(f"File: {details['Name']}")

        st.header("Quick adjustments")
        st.slider("Brightness", -150, 150, step=5, key="brightness")
        st.slider("Contrast", 0.0, 3.0, step=0.05, key="contrast")

        st.header("Display")
        st.slider("Preview height", 30, 90, step=2, key="preview_height", format="%d%% of screen",
                  help="Limits the height of displayed images. Processing and export are not affected.")

        st.button("Reset", on_click=reset_processing, width="stretch", icon=":material/restart_alt:",
                  help="Clears the pipeline and quick adjustments: back to the original image.")
    else:
        original = None

# Hauteur maximale des images (variable CSS lue par la règle [data-testid="stImage"] img)
st.markdown(f"<style>:root {{ --preview-h: {int(st.session_state.preview_height)}vh; }}</style>",
            unsafe_allow_html=True)


# =============================================================================
# En-tête et état vide
# =============================================================================
if original is None:
    hero("Load an image, stack OpenCV operations, compare against the original and export the result.",
         ["31 operations", "8 categories", "JPG, PNG, BMP, WEBP"])
    st.markdown(
        """
        <div class="how">
          <div><b>1. Load</b><span>Upload an image or pick a sample from the sidebar.</span></div>
          <div><b>2. Process</b><span>Preview any filter live, then stack it in a pipeline.</span></div>
          <div><b>3. Inspect</b><span>Read pixel values, channels and histograms.</span></div>
          <div><b>4. Compare</b><span>Slider, difference map and PSNR against the original.</span></div>
          <div><b>5. Export</b><span>Download the image and the pipeline recipe.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# Résultat « validé » : pipeline + réglages rapides
committed_steps = st.session_state.steps + quick_step()
try:
    final, final_history = apply_steps(original, committed_steps)
except ValueError as exc:
    st.error(f"The pipeline could not be applied: {exc}")
    final, final_history = original, []

h0, w0 = original.shape[:2]
hero("Stack OpenCV operations, compare against the original and export the result.",
     [f"{w0} × {h0} px", plural(utils.channels_of(original), "channel"),
      f"{plural(len(st.session_state.steps), 'step')} in pipeline"])

tab_process, tab_analysis, tab_colors, tab_compare, tab_export = st.tabs(
    ["Process", "Analyze", "Colors", "Compare", "Export"]
)

# =============================================================================
# Onglet 1 : Traitement
# =============================================================================
with tab_process:
    col_ctrl, col_view = st.columns([1, 2], gap="large")

    with col_ctrl:
        st.subheader("Add an operation")
        grouped = operations_by_category()
        category = st.selectbox("Category", CATEGORIES)
        op_key = st.selectbox("Operation", [o.key for o in grouped[category]],
                              format_func=lambda k: OPERATIONS[k].label)
        operation = OPERATIONS[op_key]
        st.caption(operation.description)
        params = render_params(operation)

        preview = st.toggle("Live preview", value=True,
                            help="Shows the result with this operation before you add it to the pipeline.")
        st.button("Add to pipeline", type="primary", width="stretch", icon=":material/add:",
                  on_click=add_step, args=(op_key, params))

        st.divider()
        steps = st.session_state.steps
        st.subheader(f"Pipeline ({plural(len(steps), 'step')})")
        if not steps:
            st.caption("No operations yet: the result is identical to the original.")
        for i, step in enumerate(steps):
            c_txt, c_up, c_down, c_del = st.columns([4, 1, 1, 1], vertical_alignment="center", gap="small")
            summary = html.escape(summarize_params(step["op"], step["params"]))
            c_txt.markdown(
                f"<div class='step'><span class='step-n'>{i + 1}</span><div>"
                f"<div class='step-title'>{html.escape(OPERATIONS[step['op']].label)}</div>"
                f"{f'<div class=step-summary>{summary}</div>' if summary else ''}</div></div>",
                unsafe_allow_html=True,
            )
            # Icônes Material (fournies par Streamlit) : affichées même si la police n'a pas les flèches
            c_up.button(":material/arrow_upward:", key=f"up_{i}", on_click=move_step, args=(i, -1),
                        disabled=i == 0, help="Move up")
            c_down.button(":material/arrow_downward:", key=f"down_{i}", on_click=move_step, args=(i, 1),
                          disabled=i == len(steps) - 1, help="Move down")
            c_del.button(":material/close:", key=f"del_{i}", on_click=remove_step, args=(i,), help="Remove")
        if quick_step():
            st.caption(f"Quick adjustments applied last: brightness {st.session_state.brightness}, "
                       f"contrast {st.session_state.contrast:.2f}")

    with col_view:
        if preview:
            candidate_steps = st.session_state.steps + [{"op": op_key, "params": params}] + quick_step()
            try:
                shown, shown_history = apply_steps(original, candidate_steps)
                result_caption = f"Preview with {operation.label}"
            except ValueError as exc:
                st.warning(f"Preview unavailable: {exc}")
                shown, shown_history, result_caption = final, final_history, "Result"
        else:
            shown, shown_history, result_caption = final, final_history, "Result"

        c1, c2 = st.columns(2)
        with c1:
            show_image(original, f"Original ({utils.describe(original)})")
        with c2:
            show_image(shown, f"{result_caption} ({utils.describe(shown)})")

        m1, m2, m3 = st.columns(3)
        m1.metric("Steps applied", len(shown_history))
        m2.metric("Processing time", f"{sum(h[3] for h in shown_history):.1f} ms")
        m3.metric("PSNR vs original", format_psnr(utils.psnr(original, shown)))

        if shown_history:
            with st.expander("Show every step of the pipeline"):
                thumbs = [("Original", original)] + [
                    (f"{i}. {OPERATIONS[op].label}", img) for i, (op, _, img, _) in enumerate(shown_history, 1)
                ]
                for row_start in range(0, len(thumbs), 4):
                    cols = st.columns(4)
                    for col, (label, img) in zip(cols, thumbs[row_start:row_start + 4]):
                        with col:
                            show_image(img, label)
                st.dataframe(
                    pd.DataFrame(
                        [{"Step": f"{i}. {OPERATIONS[op].label}", "Output": utils.describe(img),
                          "Time (ms)": round(ms, 2)} for i, (op, _, img, ms) in enumerate(shown_history, 1)]
                    ),
                    hide_index=True, width="stretch",
                )

# =============================================================================
# Onglet 2 : Analyse
# =============================================================================
with tab_analysis:
    target_name = st.radio("Image to analyze", ["Original", "Result"], horizontal=True, key="analysis_target")
    target = original if target_name == "Original" else final
    h, w = target.shape[:2]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Width", f"{w} px")
    m2.metric("Height", f"{h} px")
    m3.metric("Channels", utils.channels_of(target))
    m4.metric("Pixels", f"{h * w:,}")
    st.code(f"image.shape = {target.shape}    image.dtype = {target.dtype}    "
            f"memory = {target.nbytes / 1024:.1f} KB", language="python")

    st.subheader("Pixel inspector")
    c_ctrl, c_zoom, c_vals = st.columns([1.2, 1, 1.3], gap="medium")
    with c_ctrl:
        px = st.slider("x (column)", 0, w - 1, w // 2, key="px_x")
        py = st.slider("y (row)", 0, h - 1, h // 2, key="px_y")
        st.caption("A pixel is accessed as image[y, x]: row first, then column.")
    with c_zoom:
        r = 7
        bgr_target = utils.ensure_bgr(target)
        padded = cv2.copyMakeBorder(bgr_target, r, r, r, r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        patch = padded[py:py + 2 * r + 1, px:px + 2 * r + 1]
        zoom = cv2.resize(patch, None, fx=16, fy=16, interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(zoom, (r * 16, r * 16), (r * 16 + 15, r * 16 + 15), (255, 255, 255), 2)
        show_image(zoom, f"15×15 neighbourhood of ({px}, {py})")
    with c_vals:
        values = cs.pixel_values(target, px, py)
        st.dataframe(
            pd.DataFrame([{"Space": k, "Values": str(v)} for k, v in values.items()]),
            hide_index=True, width="stretch",
        )
        st.caption("OpenCV stores colors as BGR: the RGB value is simply reversed.")

    st.subheader("Channels")
    channels = cs.split_channels(target, "BGR") if not utils.is_gray(target) else [("Gray", utils.to_gray(target))]
    cols = st.columns(len(channels))
    for col, (ch_name, ch) in zip(cols, channels):
        with col:
            show_image(ch, f"{ch_name}, mean {ch.mean():.0f}")

    st.subheader("Histograms")
    show_cdf = st.checkbox("Show cumulative histogram (CDF)", value=False)
    st.pyplot(hist.plot_histogram_comparison(original, final, show_cdf), width="stretch")

    stats = pd.DataFrame({"Original": hist.histogram_stats(original), "Result": hist.histogram_stats(final)}).round(1)
    c_stats, c_diag = st.columns([1, 1])
    c_stats.dataframe(stats, width="stretch")
    with c_diag:
        st.markdown(f"**Original**: {hist.diagnose_exposure(original)}")
        st.markdown(f"**Result**: {hist.diagnose_exposure(final)}")

# =============================================================================
# Onglet 3 : Couleurs
# =============================================================================
def apply_hsv_preset() -> None:
    """Remplit les sliders HSV à partir d'une couleur prédéfinie."""
    preset = st.session_state.hsv_preset
    if preset not in cs.COLOR_RANGES:
        return
    ranges = cs.COLOR_RANGES[preset]
    if len(ranges) == 2:                         # rouge : plage qui fait le tour du cercle
        (lo2, _), (lo1, hi1) = ranges[1], ranges[0]
        h_min, h_max = lo2[0], hi1[0]
        s, v = (lo1[1], hi1[1]), (lo1[2], hi1[2])
    else:
        lo, hi = ranges[0]
        h_min, h_max, s, v = lo[0], hi[0], (lo[1], hi[1]), (lo[2], hi[2])
    st.session_state.hsv_h_min = int(h_min)
    st.session_state.hsv_h_max = int(h_max)
    st.session_state.hsv_s = (int(s[0]), int(s[1]))
    st.session_state.hsv_v = (int(v[0]), int(v[1]))


with tab_colors:
    color_source = st.radio("Image used", ["Original", "Result"], horizontal=True, key="color_target")
    color_img = utils.ensure_bgr(original if color_source == "Original" else final)

    st.subheader("Color spaces")
    space = st.selectbox("Space", list(cs.COLOR_SPACES), index=2,
                         help="HSV separates hue from brightness; LAB separates lightness from color.")
    space_channels = cs.split_channels(color_img, space)
    cols = st.columns(len(space_channels))
    for col, (ch_name, ch) in zip(cols, space_channels):
        with col:
            show_image(ch, f"{ch_name}: {int(ch.min())} to {int(ch.max())}")
    if space == "HSV":
        st.caption("In OpenCV, H ranges from 0 to 179 (degrees are halved to fit in a uint8).")

    st.divider()
    st.subheader("HSV color mask")
    st.session_state.setdefault("hsv_h_min", 0)
    st.session_state.setdefault("hsv_h_max", 179)
    st.session_state.setdefault("hsv_s", (50, 255))
    st.session_state.setdefault("hsv_v", (50, 255))

    c_set, c_res = st.columns([1, 2], gap="large")
    with c_set:
        st.selectbox("Preset color", ["custom"] + list(cs.COLOR_RANGES), key="hsv_preset",
                     format_func=str.capitalize, on_change=apply_hsv_preset)
        st.image(utils.bgr_to_rgb(cs.hue_wheel(360, 24)), caption="Hue H from 0 to 179", width="stretch")
        h_min = st.slider("H min", 0, 179, key="hsv_h_min")
        h_max = st.slider("H max", 0, 179, key="hsv_h_max")
        s_range = st.slider("Saturation S", 0, 255, key="hsv_s")
        v_range = st.slider("Value V", 0, 255, key="hsv_v")
        if h_min > h_max:
            st.caption("H min > H max: the range wraps around the hue circle (useful for reds).")
        mask_params = {"h_min": h_min, "h_max": h_max, "s_min": s_range[0], "s_max": s_range[1],
                       "v_min": v_range[0], "v_max": v_range[1]}
        st.button("Add this mask to the pipeline", width="stretch", icon=":material/add:",
                  on_click=add_step, args=("hsv_range", mask_params))

    with c_res:
        mask = cs.hsv_range_mask(color_img, **mask_params)
        st.metric("Selected area", f"{cs.mask_coverage(mask):.1f}% of the image")
        m1, m2 = st.columns(2)
        with m1:
            show_image(mask, "Mask (white = selected)")
        with m2:
            show_image(cs.apply_mask(color_img, mask), "Kept pixels")

# =============================================================================
# Onglet 4 : Comparaison
# =============================================================================
with tab_compare:
    mode = st.radio("Mode", ["Side by side", "Slider", "Difference", "Overlay"], horizontal=True)
    if original.shape[:2] != final.shape[:2]:
        st.caption("The result does not have the same size as the original: it is resized for comparison.")

    if mode == "Side by side":
        c1, c2 = st.columns(2)
        with c1:
            show_image(original, "Original")
        with c2:
            show_image(final, "Result")
    elif mode == "Slider":
        position = st.slider("Slider position", 0, 100, 50, format="%d%%")
        show_image(utils.split_view(original, final, position / 100), "Left: original, right: result")
    elif mode == "Difference":
        amplify = st.slider("Amplification", 1.0, 10.0, 3.0, 0.5)
        show_image(utils.difference_map(original, final, amplify), "Blue = unchanged, red = heavily modified")
    else:
        alpha = st.slider("Result opacity", 0.0, 1.0, 0.5, 0.05)
        show_image(utils.blend(original, final, alpha), f"Overlay ({alpha:.0%} result)")

    m1, m2, m3 = st.columns(3)
    m1.metric("MSE", f"{utils.mse(original, final):.1f}", help="Mean squared error: 0 = identical.")
    m2.metric("PSNR", format_psnr(utils.psnr(original, final)),
              help="Above 30 dB, the two images are very close.")
    m3.metric("Size", utils.describe(final), delta=None if final.shape == original.shape else "changed",
              delta_color="off")

# =============================================================================
# Onglet 5 : Export
# =============================================================================
with tab_export:
    st.subheader("Download the processed image")
    c_opts, c_prev = st.columns([1, 1], gap="large")
    with c_opts:
        fmt = st.selectbox("Format", list(utils.EXPORT_FORMATS))
        quality = st.slider("Quality", 5, 100, 95, disabled=fmt == "PNG",
                            help="PNG is lossless: quality only applies to JPG and WEBP.")
        file_name = st.text_input("File name", f"{st.session_state.file_stem}_processed")

        export_image = final
        if original is not original_full:
            full_res = st.checkbox("Export at full resolution", value=True,
                                   help="Replays the pipeline on the original image (slower).")
            if full_res:
                with st.spinner("Applying the pipeline at full resolution…"):
                    export_image, _ = apply_steps(original_full, committed_steps)

        try:
            payload = utils.encode_image(export_image, fmt, quality)
            ext = utils.EXPORT_FORMATS[fmt]
            st.download_button(f"Download {file_name}{ext}", payload, file_name=f"{file_name}{ext}",
                               mime=utils.MIME_TYPES[ext], type="primary", width="stretch", icon=":material/download:")
            st.caption(f"{utils.describe(export_image)}, {file_size_label(len(payload))} file")
        except (ValueError, IOError) as exc:
            st.error(str(exc))
    with c_prev:
        show_image(export_image, "Exported image")

    st.divider()
    st.subheader("Pipeline recipe")
    st.caption("The JSON recipe describes every step: load it later to replay exactly the same processing.")
    c_dl, c_ul = st.columns(2, gap="large")
    with c_dl:
        recipe = pipeline_to_json(committed_steps)
        st.code(recipe, language="json")
        st.download_button("Download recipe", recipe, file_name=f"{file_name}_pipeline.json",
                           mime="application/json", width="stretch", disabled=not committed_steps)
    with c_ul:
        recipe_file = st.file_uploader("Load a recipe", type=["json"])
        if recipe_file is not None:
            st.button("Apply this recipe", width="stretch", on_click=load_recipe,
                      args=(recipe_file.getvalue().decode("utf-8"),),
                      help="Replaces the current pipeline. Quick adjustments are reset.")
        if st.session_state.recipe_error:
            st.error(st.session_state.recipe_error)
