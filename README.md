# 🖼️ Image Filters App

Application interactive de traitement et de filtrage d'images, construite avec **Python, OpenCV, NumPy, Matplotlib et Streamlit**.

Charge une image, empile des traitements dans un pipeline, inspecte les pixels et les histogrammes, compare avec l'original et exporte le résultat. Le projet est accompagné de deux notebooks qui expliquent chaque concept de Computer Vision utilisé.

> **Objectif pédagogique** : comprendre le passage *Image → Pixels → Matrice → Transformation → Résultat*, avant les projets CNN, ResNet, YOLO et U-Net.

<!-- Ajoute tes captures d'écran dans docs/screenshots/ puis décommente :
![Traitement](docs/screenshots/traitement.png)
![Comparaison](docs/screenshots/comparaison.png)
-->

---

## Fonctionnalités

**31 opérations** réparties en 8 catégories, toutes paramétrables et combinables :

| Catégorie (dans l'app) | Opérations |
|------------------------|------------|
| Intensity | grayscale, brightness & contrast, gamma correction, negative |
| Blur & noise | add noise (Gaussian, salt & pepper), Gaussian blur, median blur, bilateral filter |
| Sharpening & edges | sharpen (unsharp mask or kernel), convolution kernel, Sobel gradient, Canny, auto Canny |
| Thresholding & segmentation | threshold (binary, inverted, Otsu, adaptive), morphology, object contours |
| Colors | RGB/HSV/LAB/Gray spaces, channel extraction, color mask, custom HSV range, color splash |
| Histogram | equalization, CLAHE |
| Geometry | resize, rotate 90°, free rotation, flip, crop |
| Detection | faces (Haar), geometric shapes, objects by color |

**L'interface est en anglais** et organisée en 5 onglets :

- **Process** : choix d'un filtre avec aperçu en direct, pipeline réordonnable (monter, descendre, supprimer), détail et temps de chaque étape.
- **Analyze** : dimensions, `shape`, inspecteur de pixel (valeurs BGR/RGB/HSV/LAB et zoom), canaux, histogrammes avec CDF, statistiques et diagnostic d'exposition.
- **Colors** : canaux de chaque espace de couleurs, masque HSV interactif avec couleurs prédéfinies et gestion du rouge (plage à cheval sur 0/179).
- **Compare** : côte à côte, curseur, carte des différences, superposition, MSE et PSNR.
- **Export** : PNG, JPG ou WEBP avec réglage de qualité, export en pleine résolution, recette du pipeline en JSON (téléchargement et rechargement).

Barre latérale : import (JPG, JPEG, PNG, BMP, WEBP) ou images d'exemple, informations du fichier, réglages rapides luminosité/contraste, hauteur d'affichage des images, bouton **Reset**.

### Identité visuelle

- Palette turquoise en dégradé, du pétrole profond `#073B41` à l'aqua `#7BE6DA`, sur fond blanc menthe.
- En-tête animé : le dégradé circule lentement, une grille de pixels émerge vers la droite et une bande de lumière la balaie comme un scanner.
- Chaque nouveau résultat apparaît avec un effet de « développement photo » (flou et désaturé, puis net).
- Les animations sont désactivées automatiquement si le système demande de réduire les mouvements.
- La hauteur des images est limitée (réglable dans *Display*) : les photos verticales restent entièrement visibles.

---

## Installation (Windows)

```bash
git clone https://github.com/kawtharjguirim/image-filters-app.git
cd image-filters-app

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Sous macOS/Linux, active l'environnement avec `source .venv/bin/activate`. Python 3.11 ou plus récent est recommandé.

## Utilisation

```bash
# Lancer l'application (s'ouvre sur http://localhost:8501)
streamlit run app.py

# Régénérer les images de test dans data/samples/
python scripts/generate_samples.py

# Lancer les tests
python -m pytest

# Ouvrir les notebooks
pip install notebook
jupyter notebook notebooks/
```

---

## Structure du projet

```
image-filters-app/
├── app.py                        # Interface Streamlit
├── requirements.txt
├── pytest.ini
├── README.md
├── .streamlit/config.toml        # Thème de l'interface
├── src/
│   ├── image_loader.py           # Chargement, validation, ImageInfo
│   ├── filters.py                # Intensité, flous, netteté, Canny, seuillage, morphologie, contours
│   ├── color_spaces.py           # RGB/HSV/LAB, masques de couleurs
│   ├── histogram.py              # Histogrammes, égalisation, CLAHE, graphiques
│   ├── transformations.py        # Resize, rotation, flip, crop
│   ├── detection.py              # Visages, formes, objets par couleur (V3)
│   ├── processing.py             # Registre OPERATIONS, process_image(), pipeline, recettes JSON
│   └── utils.py                  # Conversions, export, métriques et vues de comparaison
├── tests/                        # 293 tests pytest (modules + interface Streamlit)
├── notebooks/
│   ├── 01_traitement_image_complet.ipynb   # Comprendre chaque traitement, du pixel au pipeline
│   └── 02_utiliser_les_modules.ipynb       # Utiliser src/ comme une bibliothèque
├── learn/
│   └── j1_explore_pixels.py      # Script d'exploration du jour 1
├── scripts/
│   └── generate_samples.py       # Génère les images de test
└── data/
    ├── samples/                  # Images d'exemple
    └── outputs/                  # Résultats (ignoré par Git)
```

---

## Architecture

```
Upload ─► Analyse ─► Sélection des traitements ─► OpenCV / NumPy ─► Image traitée ─► Comparaison ─► Export
```

```
app.py  ──►  processing.py  ──►  filters, color_spaces, histogram, transformations, detection
                  │
                  └──►  utils.py, image_loader.py
```

Trois choix de conception structurent le code.

**1. Un registre d'opérations décrit chaque filtre et ses paramètres.** Chaque entrée de `OPERATIONS` connaît sa fonction, sa catégorie et ses paramètres (type, bornes, défaut). L'interface lit ce registre pour **générer automatiquement** les sliders et menus : `app.py` ne contient aucune ligne spécifique à un filtre.

```python
from src.processing import process_image, run_pipeline

blurred = process_image(image, "gaussian_blur", ksize=7)

result, history = run_pipeline(image, [
    {"op": "grayscale"},
    {"op": "gaussian_blur", "params": {"ksize": 5}},
    {"op": "canny", "params": {"low": 50, "high": 150}},
])
```

**2. Aucune opération ne modifie l'image d'entrée.** Le pipeline est toujours rejoué depuis l'original, ce qui garantit le bouton Réinitialiser. Un test vérifie cette règle pour chacune des 31 opérations.

**3. Un format interne unique.** Toute image chargée est normalisée en BGR `uint8` à 3 canaux (PNG transparent, gris, 16 bits…), et chaque opération accepte aussi bien le gris que la couleur. La conversion en RGB n'a lieu qu'au moment d'afficher.

### Ajouter un filtre

1. Écrire la fonction dans le module adapté, par exemple `src/filters.py`.
2. Ajouter une entrée dans `_OPERATION_LIST` de `src/processing.py` :

```python
Operation("sepia", "Sepia", "Colors", flt.sepia, "Old-photo tone.",
          (_float("intensity", "Intensity", 1.0, 0.0, 1.0, 0.05),)),
```

3. Relancer l'application : le filtre apparaît avec son slider. Les tests génériques de `test_processing.py` le couvrent automatiquement.

---

## Notebooks

| Notebook | Contenu |
|----------|---------|
| `01_traitement_image_complet` | 18 parties : chargement, pixels et BGR/RGB, grayscale, brightness/contrast, flous, convolution et sharpening, Canny, thresholding et Otsu, contours, HSV et masques, histogrammes, égalisation et CLAHE, géométrie, comparaison, sauvegarde, `process_image()`, pipeline complet. Convolution et grayscale recodés à la main, pièges démontrés, exercices. |
| `02_utiliser_les_modules` | Utilisation de `src/` : registre, `process_image()`, modules directs, pipelines, recettes JSON, traitement par lots, comparaison, détection, ajout d'un filtre, lancement des tests. |

Les notebooks sont livrés exécutés : on peut les lire avec toutes les figures avant de les relancer.

---

## Tests

```bash
python -m pytest            # 293 tests
python -m pytest -v tests/test_filters.py
```

Les cas de la section 12 du cahier des charges sont couverts : images JPG et PNG, très grande (6000×4000) et très petite (1×1), niveaux de gris, PNG transparent, fichier non-image ou vide, extension refusée, Reset (non-modification de l'original), export lisible dans les trois formats. `test_app.py` exécute l'interface Streamlit sans navigateur, prévisualise chacune des opérations et vérifie qu'aucun libellé français ne subsiste.

---

## Correspondance avec le cahier des charges

| Exigence | Implémentation |
|----------|----------------|
| §3.1 Importation et fichiers invalides | `image_loader.py`, barre latérale de `app.py` |
| §3.2 Analyse de l'image | `ImageInfo`, onglet Analyze |
| §3.3 Filtres et traitements | `filters.py` |
| §3.4 Espaces de couleurs | `color_spaces.py`, onglet Colors |
| §3.5 Histogrammes, égalisation, CLAHE | `histogram.py`, onglet Analyze |
| §3.6 Transformations géométriques | `transformations.py` |
| §3.7 Comparaison, Reset, export | `utils.py`, onglets Compare et Export |
| §8 MVP | ✅ complet |
| §9 V2 | ✅ complet |
| §9 V3 | ✅ visages, formes, objets par couleur ; webcam, object detection et segmentation à venir |
| §12 Tests | `tests/` |

---

## Concepts de Computer Vision abordés

Image numérique et pixel, matrice et `shape (H, W, C)`, type `uint8` et saturation, canaux et BGR vs RGB, luminance, transformation affine et gamma, bruit gaussien et sel et poivre, kernel et convolution, gradient et Sobel, Canny et hystérésis, seuillage et Otsu, morphologie mathématique, contours et approximation polygonale, HSV et LAB, histogramme et CDF, égalisation et CLAHE, interpolation, matrices de rotation, MSE et PSNR, compression avec et sans perte.

## Évolutions possibles

- Webcam et filtres en temps réel (`streamlit-webrtc`).
- Détection d'objets avec YOLO et segmentation avec U-Net.
- Backend FastAPI et frontend Next.js, traitement asynchrone (cahier des charges §16).

## Crédits

Les images `fruits.jpg`, `baboon.jpg` et `building.jpg` proviennent des exemples officiels d'OpenCV (`samples/data`). Les autres images de `data/samples/` sont générées par `scripts/generate_samples.py`.

---

Projet réalisé par **Kawthar Jguirim**, élève ingénieure en Data Science et IA à ESPRIM.
[GitHub](https://github.com/kawtharjguirim) | [LinkedIn](https://linkedin.com/in/kawthar-jguirim-585355347) | [Portfolio](https://kawthar-jguirim-portfolio.netlify.app)
