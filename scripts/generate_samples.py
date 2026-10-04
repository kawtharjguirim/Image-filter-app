"""
Génère des images de test dans data/samples/ (cahier des charges §10 et §12).

    python scripts/generate_samples.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.filters import add_noise  # noqa: E402

SAMPLES = ROOT / "data" / "samples"


def shapes() -> np.ndarray:
    """Formes géométriques colorées sur fond clair : contours, formes, masques HSV."""
    img = np.full((480, 720, 3), 245, np.uint8)
    cv2.rectangle(img, (40, 50), (200, 170), (200, 80, 0), -1)            # rectangle bleu
    cv2.rectangle(img, (260, 40), (390, 170), (0, 180, 0), -1)            # carré vert
    cv2.circle(img, (540, 110), 70, (0, 0, 220), -1)                      # cercle rouge
    cv2.fillPoly(img, [np.array([[120, 230], [220, 410], [20, 410]])], (0, 200, 255))  # triangle jaune
    pent = [(370 + 85 * np.cos(a), 330 + 85 * np.sin(a)) for a in np.linspace(-np.pi / 2, 1.5 * np.pi, 6)[:-1]]
    cv2.fillPoly(img, [np.array(pent, np.int32)], (160, 0, 160))          # pentagone violet
    hexa = [(590 + 75 * np.cos(a), 340 + 75 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 7)[:-1]]
    cv2.fillPoly(img, [np.array(hexa, np.int32)], (0, 120, 255))          # hexagone orange
    return img


def document() -> np.ndarray:
    """Faux document avec une ombre : pour le seuillage adaptatif."""
    img = np.full((600, 450), 235, np.uint8)
    cv2.putText(img, "Image Filters App", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 30, 2)
    y = 120
    for i in range(14):
        width = 360 if i % 4 != 3 else 220
        cv2.line(img, (40, y), (40 + width, y), 60, 6)
        y += 32
    shadow = np.tile(np.linspace(0.35, 1.0, img.shape[1]), (img.shape[0], 1))
    shadow *= np.linspace(0.8, 1.0, img.shape[0])[:, None]
    return cv2.cvtColor((img * shadow).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def low_contrast(source: np.ndarray) -> np.ndarray:
    """Image terne : pour l'égalisation et CLAHE."""
    return cv2.convertScaleAbs(source, alpha=0.4, beta=80)


def main() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    outputs = {
        "formes.png": shapes(),
        "document_ombre.png": document(),
    }
    fruits = SAMPLES / "fruits.jpg"
    if fruits.exists():
        base = cv2.imdecode(np.fromfile(str(fruits), np.uint8), cv2.IMREAD_COLOR)
        outputs["fruits_bruit_sel_poivre.png"] = add_noise(base, "salt_pepper", 0.05)
        outputs["fruits_faible_contraste.jpg"] = low_contrast(base)
        outputs["fruits_gris.png"] = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    for name, image in outputs.items():
        ok, buffer = cv2.imencode(Path(name).suffix, image)
        if ok:
            (SAMPLES / name).write_bytes(buffer.tobytes())
            print(f"  {name:<32} {image.shape}")
    print(f"{len(outputs)} images générées dans {SAMPLES}")


if __name__ == "__main__":
    main()
