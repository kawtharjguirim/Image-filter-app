"""
JOUR 1 — Images, pixels, RGB/BGR, grayscale, shape, channels.

Lancer depuis la racine du projet :
    python learn/j1_explore_pixels.py
    python learn/j1_explore_pixels.py data/samples/ma_photo.jpg

Lis le code section par section en même temps que la sortie dans le terminal.
"""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.image_loader import bgr_to_rgb, load_image_from_path  # noqa: E402

SAMPLES = ROOT / "data" / "samples"
OUTPUTS = ROOT / "data" / "outputs"


def titre(texte: str) -> None:
    print("\n" + "=" * 60 + f"\n{texte}\n" + "=" * 60)


# ---------------------------------------------------------------------------
# 1. Une image n'est qu'une matrice de nombres
# ---------------------------------------------------------------------------
titre("1. Une image en niveaux de gris = matrice 2D")

gris = np.array(
    [[0, 128, 255],
     [64, 192, 32],
     [255, 0, 100]],
    dtype=np.uint8,
)
print(gris)
print("shape :", gris.shape, "→ 3 lignes (hauteur) × 3 colonnes (largeur)")
print("dtype :", gris.dtype, "→ entiers de 0 (noir) à 255 (blanc)")
print("Pixel ligne 0, colonne 2 :", gris[0, 2], "(blanc)")

# Attention au piège du uint8 : les valeurs « tournent en boucle »
a = np.array([[250]], dtype=np.uint8)
b10 = np.array([[10]], dtype=np.uint8)
print("\nPiège uint8 : 250 + 10 avec NumPy =", (a + b10)[0, 0], "(débordement : 260 - 256 = 4)")
print("Solution OpenCV : cv2.add(250, 10) =", cv2.add(a, b10)[0, 0], "(saturé à 255)")


# ---------------------------------------------------------------------------
# 2. Une image couleur = matrice 3D (hauteur, largeur, canaux)
# ---------------------------------------------------------------------------
titre("2. Une image couleur = matrice 3D")

couleur = np.zeros((2, 3, 3), dtype=np.uint8)  # 2 lignes, 3 colonnes, 3 canaux
couleur[0, 0] = [255, 0, 0]  # Ordre OpenCV : [B, G, R] → bleu
couleur[0, 1] = [0, 255, 0]  # vert
couleur[0, 2] = [0, 0, 255]  # rouge
couleur[1, :] = [255, 255, 255]  # toute la 2e ligne en blanc
print("shape :", couleur.shape, "→ (hauteur, largeur, canaux)")
print("Pixel (0, 2) en BGR :", couleur[0, 2], "→ c'est du ROUGE pour OpenCV")


# ---------------------------------------------------------------------------
# 3. Le piège BGR vs RGB
# ---------------------------------------------------------------------------
titre("3. BGR (OpenCV) vs RGB (Matplotlib / Streamlit)")

fig, axes = plt.subplots(1, 2, figsize=(8, 3))
axes[0].imshow(couleur)                 # ❌ affiché comme si c'était du RGB
axes[0].set_title("Sans conversion (faux)")
axes[1].imshow(bgr_to_rgb(couleur))     # ✅ converti
axes[1].set_title("Avec bgr_to_rgb (juste)")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
OUTPUTS.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUTS / "j1_bgr_vs_rgb.png", dpi=120)
print("Figure enregistrée : data/outputs/j1_bgr_vs_rgb.png")
print("→ Le bleu et le rouge sont inversés à gauche !")


# ---------------------------------------------------------------------------
# 4. Générer une image d'exemple si aucune n'est fournie
# ---------------------------------------------------------------------------
def creer_image_exemple() -> Path:
    """Dégradé + formes : utile pour tester sans télécharger d'image."""
    h, w = 300, 450
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = np.linspace(255, 50, w, dtype=np.uint8)          # B varie avec x
    img[:, :, 2] = np.linspace(50, 255, h, dtype=np.uint8)[:, None]  # R varie avec y
    cv2.circle(img, (120, 150), 70, (0, 255, 255), -1)   # jaune en BGR
    cv2.rectangle(img, (250, 80), (400, 220), (0, 200, 0), -1)
    cv2.putText(img, "OpenCV", (140, 280), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    chemin = SAMPLES / "exemple_genere.png"
    cv2.imwrite(str(chemin), img)
    return chemin


chemin_image = Path(sys.argv[1]) if len(sys.argv) > 1 else creer_image_exemple()


# ---------------------------------------------------------------------------
# 5. Charger une vraie image et l'analyser
# ---------------------------------------------------------------------------
titre(f"4. Analyse de {chemin_image.name}")

image, info = load_image_from_path(chemin_image)
for cle, valeur in info.as_dict().items():
    print(f"  {cle:<20} {valeur}")

h, w = image.shape[:2]
cy, cx = h // 2, w // 2
print(f"\nPixel au centre ({cy}, {cx}) en BGR : {image[cy, cx]}")
print(f"Nombre total de pixels : {h * w:,}")
print(f"Nombre total de valeurs : {image.size:,} (= pixels × canaux)")
print(f"Mémoire occupée : {image.nbytes / 1024:.1f} Ko")


# ---------------------------------------------------------------------------
# 6. Séparer les canaux B, G, R
# ---------------------------------------------------------------------------
titre("5. Séparation des canaux")

b, g, r = cv2.split(image)
print("Chaque canal est une image 2D :", b.shape)
print(f"Moyenne B={b.mean():.1f}  G={g.mean():.1f}  R={r.mean():.1f}")


# ---------------------------------------------------------------------------
# 7. Grayscale : à la main puis avec OpenCV
# ---------------------------------------------------------------------------
titre("6. Grayscale : formule de luminance")

# L'œil humain est plus sensible au vert, puis au rouge, puis au bleu.
gris_manuel = (0.299 * r + 0.587 * g + 0.114 * b).round().astype(np.uint8)
gris_opencv = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
ecart = np.abs(gris_manuel.astype(int) - gris_opencv.astype(int)).max()
print("Gris = 0.299·R + 0.587·G + 0.114·B")
print("shape grayscale :", gris_opencv.shape, "→ seulement 2 dimensions, 1 seul canal")
print("Écart max manuel vs OpenCV :", ecart, "(0 ou 1 = arrondis)")


# ---------------------------------------------------------------------------
# 8. Figure récapitulative
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(16, 3.5))
vues = [
    (bgr_to_rgb(image), "Original", None),
    (b, "Canal B", "Blues"),
    (g, "Canal G", "Greens"),
    (r, "Canal R", "Reds"),
    (gris_opencv, "Grayscale", "gray"),
]
for ax, (img, nom, cmap) in zip(axes, vues):
    ax.imshow(img, cmap=cmap)
    ax.set_title(nom)
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUTPUTS / "j1_canaux.png", dpi=120)
print("\nFigure enregistrée : data/outputs/j1_canaux.png")
plt.show()
