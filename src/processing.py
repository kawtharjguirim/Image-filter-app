"""
processing.py — Le cœur de l'application : registre des opérations, process_image() et pipeline.

Notebook : parties 16 et 17.

Chaque opération est décrite par un objet `Operation` qui contient :
  - la fonction à appeler ;
  - la liste de ses paramètres (`Param`) avec bornes et valeurs par défaut.

Grâce à ces descriptions, l'interface Streamlit génère AUTOMATIQUEMENT les sliders
et menus de chaque filtre : ajouter un filtre = ajouter une entrée au registre.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from . import color_spaces as cs
from . import detection as det
from . import filters as flt
from . import histogram as hist
from . import transformations as tr


# ---------------------------------------------------------------------------
# Description des paramètres et des opérations
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Param:
    name: str
    label: str
    kind: str                       # "int" | "float" | "select" | "multiselect" | "bool"
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: tuple = ()
    option_labels: dict = field(default_factory=dict)
    help: str = ""

    def validate(self, value: Any) -> Any:
        """Convertit et borne une valeur reçue (UI, JSON...)."""
        if self.kind == "int":
            value = int(round(float(value)))
            return int(np.clip(value, self.min, self.max)) if self.min is not None else value
        if self.kind == "float":
            value = float(value)
            return float(np.clip(value, self.min, self.max)) if self.min is not None else value
        if self.kind == "bool":
            return bool(value)
        if self.kind == "select":
            if value not in self.options:
                raise ValueError(f"Invalid value '{value}' for {self.name}. Choices: {list(self.options)}")
            return value
        if self.kind == "multiselect":
            value = list(value)
            bad = [v for v in value if v not in self.options]
            if bad:
                raise ValueError(f"Invalid values for {self.name}: {bad}")
            return value
        raise ValueError(f"Unknown parameter type: {self.kind}")


@dataclass(frozen=True)
class Operation:
    key: str
    label: str
    category: str
    func: Callable[..., np.ndarray]
    description: str
    params: tuple[Param, ...] = ()

    def defaults(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}

    def resolve(self, params: dict[str, Any] | None) -> dict[str, Any]:
        """Complète avec les valeurs par défaut et valide chaque paramètre."""
        params = dict(params or {})
        known = {p.name for p in self.params}
        unknown = set(params) - known
        if unknown:
            raise ValueError(f"Unknown parameter(s) for '{self.key}': {', '.join(sorted(unknown))}. "
                             f"Expected: {', '.join(sorted(known)) or 'none'}")
        return {p.name: p.validate(params.get(p.name, p.default)) for p in self.params}


# ---------------------------------------------------------------------------
# Raccourcis pour déclarer les paramètres
# ---------------------------------------------------------------------------
def _int(name, label, default, lo, hi, step=1, help=""):
    return Param(name, label, "int", default, lo, hi, step, help=help)


def _float(name, label, default, lo, hi, step=0.1, help=""):
    return Param(name, label, "float", default, lo, hi, step, help=help)


def _select(name, label, default, options, labels=None, help=""):
    return Param(name, label, "select", default, options=tuple(options), option_labels=labels or {}, help=help)


def _multi(name, label, default, options, help=""):
    return Param(name, label, "multiselect", list(default), options=tuple(options), help=help)


def _bool(name, label, default, help=""):
    return Param(name, label, "bool", default, help=help)


KSIZE_HELP = "Size of the neighbourhood window. Always odd: an even value is rounded up to the next odd number."
COLOR_NAMES = tuple(cs.COLOR_RANGES)

# Catégories dans l'ordre d'affichage (textes de l'interface en anglais)
CATEGORIES = (
    "Intensity",
    "Blur & noise",
    "Sharpening & edges",
    "Thresholding & segmentation",
    "Colors",
    "Histogram",
    "Geometry",
    "Detection",
)

# ---------------------------------------------------------------------------
# Le registre
# ---------------------------------------------------------------------------
_OPERATION_LIST: list[Operation] = [
    # ---- Intensité -------------------------------------------------------
    Operation("grayscale", "Grayscale", "Intensity", flt.grayscale,
              "Reduces 3 channels to 1: Gray = 0.299 R + 0.587 G + 0.114 B."),
    Operation("brightness_contrast", "Brightness & contrast", "Intensity", flt.adjust_brightness_contrast,
              "Affine transform: new = contrast × pixel + brightness, clipped to 0–255.",
              (_int("brightness", "Brightness", 0, -150, 150, 5, "Shifts every intensity up or down."),
               _float("contrast", "Contrast", 1.0, 0.0, 3.0, 0.05, "Stretches (> 1) or compresses (< 1) differences."))),
    Operation("gamma", "Gamma correction", "Intensity", flt.adjust_gamma,
              "Brightens (> 1) or darkens (< 1) mostly the mid-tones, without clipping.",
              (_float("gamma", "Gamma", 1.0, 0.1, 4.0, 0.05),)),
    Operation("invert", "Negative", "Intensity", flt.invert, "Every pixel becomes 255 − pixel."),

    # ---- Flou et bruit ---------------------------------------------------
    Operation("add_noise", "Add noise", "Blur & noise", flt.add_noise,
              "Simulates a noisy sensor so you can test denoising filters.",
              (_select("noise_type", "Noise type", "gaussian", ("gaussian", "salt_pepper"),
                       {"gaussian": "Gaussian", "salt_pepper": "Salt & pepper"}),
               _float("amount", "Amount", 0.08, 0.01, 0.5, 0.01))),
    Operation("gaussian_blur", "Gaussian blur", "Blur & noise", flt.gaussian_blur,
              "Bell-shaped weighted average. Removes Gaussian noise but also softens edges.",
              (_int("ksize", "Kernel size", 5, 1, 51, 2, KSIZE_HELP),)),
    Operation("median_blur", "Median blur", "Blur & noise", flt.median_blur,
              "Replaces each pixel with the median of its neighbours. Best against salt & pepper noise.",
              (_int("ksize", "Kernel size", 5, 1, 31, 2, KSIZE_HELP),)),
    Operation("bilateral", "Bilateral filter", "Blur & noise", flt.bilateral_filter,
              "Smooths flat areas while keeping edges sharp. Slower than the other blurs.",
              (_int("d", "Neighbourhood diameter", 9, 1, 25),
               _int("sigma_color", "Sigma color", 75, 1, 250, 5, "How different two colors can be and still be mixed."),
               _int("sigma_space", "Sigma space", 75, 1, 250, 5, "How far apart two pixels can be and still influence each other."))),

    # ---- Netteté et contours --------------------------------------------
    Operation("sharpen", "Sharpen", "Sharpening & edges", flt.sharpen,
              "Enhances fine detail. Unsharp mask: sharp = original + strength × (original − blur).",
              (_float("strength", "Strength", 1.0, 0.0, 5.0, 0.1),
               _select("method", "Method", "unsharp", ("unsharp", "kernel"),
                       {"unsharp": "Unsharp mask", "kernel": "3×3 kernel"}))),
    Operation("kernel", "Convolution kernel", "Sharpening & edges", flt.apply_kernel,
              "Applies a classic 3×3 kernel. Coefficients summing to 1 keep brightness; summing to 0 keeps only edges.",
              (_select("kernel", "Kernel", "emboss", tuple(flt.KERNELS),
                       {"identity": "Identity", "box_blur": "Box blur", "sharpen": "Sharpen",
                        "sharpen_strong": "Strong sharpen", "laplacian": "Laplacian (edges)", "emboss": "Emboss"}),)),
    Operation("sobel", "Sobel gradient", "Sharpening & edges", flt.sobel,
              "Derivative of intensity: highlights abrupt changes.",
              (_select("direction", "Direction", "magnitude", ("x", "y", "magnitude"),
                       {"x": "Horizontal (vertical edges)", "y": "Vertical (horizontal edges)",
                        "magnitude": "Magnitude"}),)),
    Operation("canny", "Canny edges", "Sharpening & edges", flt.canny,
              "Blur → gradient → thinning → double threshold. Rule of thumb: high ≈ 2–3 × low.",
              (_int("low", "Low threshold", 50, 0, 500, 5),
               _int("high", "High threshold", 150, 0, 500, 5),
               _int("blur", "Pre-blur", 5, 1, 15, 2, "1 = no blur."))),
    Operation("auto_canny", "Auto Canny", "Sharpening & edges", flt.auto_canny,
              "Picks Canny thresholds automatically around the median intensity.",
              (_float("sigma", "Sigma", 0.33, 0.05, 1.0, 0.01),)),

    # ---- Seuillage et segmentation --------------------------------------
    Operation("threshold", "Threshold", "Thresholding & segmentation", flt.threshold,
              "Binary image. Otsu picks the threshold itself; adaptive handles uneven lighting.",
              (_select("method", "Method", "otsu", flt.THRESHOLD_METHODS,
                       {"binary": "Binary", "binary_inv": "Binary inverted", "otsu": "Otsu (automatic)",
                        "adaptive": "Adaptive"}),
               _int("thresh", "Threshold (binary)", 127, 0, 255, help="Ignored by Otsu and adaptive."),
               _int("block_size", "Block size (adaptive)", 31, 3, 101, 2))),
    Operation("morphology", "Morphology", "Thresholding & segmentation", flt.morphology,
              "Cleans up a binary mask: erosion, dilation, opening, closing.",
              (_select("operation", "Operation", "open", tuple(flt.MORPH_OPERATIONS),
                       {"erode": "Erosion", "dilate": "Dilation", "open": "Opening",
                        "close": "Closing", "gradient": "Morphological gradient"}),
               _int("ksize", "Kernel size", 5, 1, 31, 2),
               _int("iterations", "Iterations", 1, 1, 10))),
    Operation("contours", "Object contours", "Thresholding & segmentation", flt.draw_contours,
              "findContours on a binary mask, then draws outlines and bounding boxes.",
              (_select("source", "Mask source", "edges", ("edges", "threshold"),
                       {"edges": "Canny edges (photos)", "threshold": "Objects on plain background"}),
               _float("min_area_ratio", "Minimum area (fraction of image)", 0.005, 0.0005, 0.2, 0.0005),
               _bool("show_boxes", "Bounding boxes", True))),

    # ---- Couleurs --------------------------------------------------------
    Operation("color_space", "Color space (raw view)", "Colors", cs.convert_color_space,
              "Shows the converted values as if they were BGR: wrong-looking colors, but very instructive.",
              (_select("space", "Space", "HSV", ("RGB", "HSV", "LAB", "GRAY")),)),
    Operation("channel", "Extract a channel", "Colors", cs.extract_channel,
              "Isolates one channel of a color space as a grayscale image.",
              (_select("space", "Space", "HSV", ("BGR", "HSV", "LAB")),
               _int("channel", "Channel (0, 1 or 2)", 0, 0, 2))),
    Operation("color_mask", "Color mask", "Colors",
              lambda image, color, invert: cs.apply_mask(image, cs.color_mask(image, color), invert),
              "Keeps only the pixels of one color (predefined HSV range).",
              (_select("color", "Color", "red", COLOR_NAMES),
               _bool("invert", "Invert mask", False))),
    Operation("hsv_range", "Custom HSV range", "Colors",
              lambda image, h_min, h_max, s_min, s_max, v_min, v_max:
              cs.apply_mask(image, cs.hsv_range_mask(image, h_min, h_max, s_min, s_max, v_min, v_max)),
              "Mask over any HSV range. If H min > H max, the range wraps around the hue circle (reds).",
              (_int("h_min", "H min", 0, 0, 179), _int("h_max", "H max", 179, 0, 179),
               _int("s_min", "S min", 50, 0, 255), _int("s_max", "S max", 255, 0, 255),
               _int("v_min", "V min", 50, 0, 255), _int("v_max", "V max", 255, 0, 255))),
    Operation("color_splash", "Color splash", "Colors", cs.color_splash,
              "Keeps the chosen colors and turns everything else gray.",
              (_multi("colors", "Colors to keep", ["red", "orange"], COLOR_NAMES),)),

    # ---- Histogramme -----------------------------------------------------
    Operation("equalize", "Histogram equalization", "Histogram", hist.equalize,
              "Spreads the histogram over 0–255. On color images, applied to luminance only."),
    Operation("clahe", "CLAHE", "Histogram", hist.clahe,
              "Local, tile-based equalization with contrast limiting. On color images: L channel of LAB.",
              (_float("clip", "Clip limit", 2.0, 0.5, 10.0, 0.5),
               _int("tiles", "Tiles per side", 8, 1, 32))),

    # ---- Géométrie -------------------------------------------------------
    Operation("resize", "Resize", "Geometry",
              lambda image, scale: tr.resize(image, scale=scale),
              "Changes size while keeping the aspect ratio. AREA to shrink, CUBIC to enlarge.",
              (_float("scale", "Scale", 0.5, 0.05, 4.0, 0.05),)),
    Operation("rotate90", "Rotate 90°", "Geometry", tr.rotate90,
              "Exact, lossless rotation, counter-clockwise.",
              (_select("angle", "Angle", 90, (90, 180, 270), {90: "90°", 180: "180°", 270: "270°"}),)),
    Operation("rotate", "Free rotation", "Geometry", tr.rotate,
              "Rotation by any angle with warpAffine (counter-clockwise).",
              (_int("angle", "Angle (degrees)", 30, -180, 180),
               _bool("keep_full", "Enlarge canvas (don't crop corners)", True))),
    Operation("flip", "Flip", "Geometry", tr.flip, "Mirrors the image.",
              (_select("direction", "Direction", "horizontal", tuple(tr.FLIP_CODES),
                       {"horizontal": "Horizontal", "vertical": "Vertical", "both": "Both"}),)),
    Operation("crop", "Crop", "Geometry", tr.crop_percent,
              "Keeps a region, expressed as a percentage of width and height.",
              (_int("x_pct", "Start X (%)", 10, 0, 99), _int("y_pct", "Start Y (%)", 10, 0, 99),
               _int("w_pct", "Width (%)", 80, 1, 100), _int("h_pct", "Height (%)", 80, 1, 100))),

    # ---- Détection (V3) --------------------------------------------------
    Operation("faces", "Face detection", "Detection", det.draw_faces,
              "Haar cascade shipped with OpenCV (frontal faces).",
              (_float("scale_factor", "Scale factor", 1.1, 1.02, 1.5, 0.01),
               _int("min_neighbors", "Minimum neighbours", 5, 1, 15))),
    Operation("shapes", "Shape detection", "Detection",
              lambda image, min_area_ratio: det.detect_shapes(image, min_area_ratio)[0],
              "Object/background separation + polygon approximation: triangle, rectangle, circle…",
              (_float("min_area_ratio", "Minimum area", 0.003, 0.0005, 0.1, 0.0005),)),
    Operation("color_objects", "Objects by color", "Detection",
              lambda image, colors, min_area_ratio: det.detect_color_objects(image, colors, min_area_ratio)[0],
              "HSV mask + contours: draws a box around each color region.",
              (_multi("colors", "Colors", ["orange", "yellow", "green"], COLOR_NAMES),
               _float("min_area_ratio", "Minimum area", 0.01, 0.001, 0.2, 0.001))),
]

OPERATIONS: dict[str, Operation] = {op.key: op for op in _OPERATION_LIST}


def operations_by_category() -> dict[str, list[Operation]]:
    grouped: dict[str, list[Operation]] = {c: [] for c in CATEGORIES}
    for op in _OPERATION_LIST:
        grouped[op.category].append(op)
    return grouped


def get_operation(key: str) -> Operation:
    if key not in OPERATIONS:
        raise ValueError(f"Unknown operation: '{key}'. Available: {', '.join(OPERATIONS)}")
    return OPERATIONS[key]


# ---------------------------------------------------------------------------
# process_image
# ---------------------------------------------------------------------------
def process_image(image: np.ndarray, operation: str, /, **params) -> np.ndarray:
    """
    Applique UNE opération à une image et renvoie une nouvelle image uint8.

    >>> result = process_image(img, "gaussian_blur", ksize=7)

    Le « / » rend image et operation positionnels : un filtre peut ainsi avoir
    lui-même un paramètre nommé « operation » (c'est le cas de la morphologie).
    """
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Invalid or empty image")
    op = get_operation(operation)
    resolved = op.resolve(params)
    result = op.func(image, **resolved)
    if not isinstance(result, np.ndarray):
        raise TypeError(f"Operation '{operation}' did not return an image")
    if result.dtype != np.uint8:
        result = np.clip(result, 0, 255).astype(np.uint8)
    return result


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
@dataclass
class StepResult:
    op: str
    params: dict
    image: np.ndarray
    duration_ms: float


def run_pipeline(image: np.ndarray, steps: list[dict]) -> tuple[np.ndarray, list[StepResult]]:
    """
    Enchaîne les opérations : la sortie de l'une est l'entrée de la suivante.

    steps = [{"op": "grayscale"}, {"op": "canny", "params": {"low": 40}}]
    Renvoie (image finale, détail de chaque étape).
    """
    current = image
    history: list[StepResult] = []
    for i, step in enumerate(steps, 1):
        if "op" not in step:
            raise ValueError(f"Step {i} has no 'op' key: {step}")
        t0 = time.perf_counter()
        try:
            current = process_image(current, step["op"], **step.get("params", {}))
        except Exception as exc:
            raise ValueError(f"Step {i} ({step['op']}): {exc}") from exc
        history.append(StepResult(step["op"], step.get("params", {}), current,
                                  (time.perf_counter() - t0) * 1000))
    return current, history


def pipeline_to_json(steps: list[dict]) -> str:
    """Sérialise la « recette » d'un pipeline pour pouvoir la rejouer."""
    return json.dumps({"version": 1, "steps": steps}, indent=2, ensure_ascii=False)


def pipeline_from_json(text: str) -> list[dict]:
    """Charge et valide une recette JSON."""
    data = json.loads(text)
    steps = data["steps"] if isinstance(data, dict) else data
    if not isinstance(steps, list):
        raise ValueError("A recipe must contain a list of steps")
    clean = []
    for step in steps:
        op = get_operation(step["op"])
        clean.append({"op": op.key, "params": op.resolve(step.get("params", {}))})
    return clean


def summarize_params(operation: str, params: dict) -> str:
    """Texte court pour afficher une étape : 'Taille du noyau 7, ...'."""
    op = get_operation(operation)
    parts = []
    for p in op.params:
        if p.name not in params:
            continue
        value = params[p.name]
        if p.kind == "select":
            value = p.option_labels.get(value, value)
        elif p.kind == "multiselect":
            value = ", ".join(value)
        elif p.kind == "bool":
            value = "yes" if value else "no"
        parts.append(f"{p.label.lower()} {value}")
    return ", ".join(parts)
