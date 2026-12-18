"""Image preprocessing and species/disease prediction.

Shared by the training notebook and the Streamlit app so both use exactly the
same preprocessing.
"""
from pathlib import Path

import cv2
import numpy as np

IMG_SIZE = 128
MODEL_DIR = Path(__file__).resolve().parent.parent / "Model"
# Use the improved model (TrainModel_Augmented.ipynb) when it exists, otherwise the basic one.
MODEL_PATH = next(
    (p for p in (MODEL_DIR / "Plant_Model_v2.keras", MODEL_DIR / "Plant_Model.keras") if p.exists()),
    MODEL_DIR / "Plant_Model.keras",
)

# Folder names in Datasets/, in sorted order (this order is the model's output order).
CLASS_NAMES = [
    "grape_anthracnose",
    "grape_guignardia_bidwellii",
    "grape_healthy",
    "grape_insect_eating",
    "grape_mineral_dificiency",
    "grape_plasmopara_viticola",
    "grape_plasmopara_viticola_guignardia_bidwellii",
    "grape_plasmopara_viticola_insect_eating",
    "grape_powdery_mildew_insect_eating",
    "groundnut_cercospora_arachidicola",
    "groundnut_cercospora_arachidicola_chlorosis",
    "groundnut_cercospora_arachidicola_insect_eating",
    "groundnut_cercospora_arachidicola_millibug",
    "groundnut_cercospora_personata",
    "groundnut_cercospora_personata_chlorosis",
    "groundnut_cercospora_personata_insect_eating",
    "groundnut_cercospora_personata_millibug",
    "groundnut_chlorosis",
    "groundnut_chlorosis_insect_eating",
    "groundnut_healthy",
    "groundnut_inseact_eating_mineral_deficiency",
    "groundnut_mineral_deficiency",
    "guava_cephaleuros_parasiticus",
    "guava_chlorosis",
    "guava_chlorosis_scab",
    "guava_cholrophyl_sucking_insect",
    "guava_healthy",
    "guava_leaf_eating_insect",
    "guava_manganese_dificiency",
    "guava_scab",
    "guava_scab_insect_eating",
    "guava_scab_manganese_dificiency",
    "soyabean_cercospora_sojina",
    "soyabean_cercospora_sojina_insect_eating",
    "soyabean_cercospora_sojina_mineral_dificiency",
    "soyabean_healthy",
    "soyabean_insect_eating_leaf_decay",
    "soyabean_insect_eating_mineral_dificiency",
    "soyabean_leaf_eating_caterpillar",
    "soyabean_leaf_eating_caterpillar_mineral_dificiency",
    "soyabean_mineral_dificiency",
]

# Readable label for each class: (species, list of conditions).
# Spelling mistakes in the dataset folder names are corrected here.
LABELS = {
    "grape_anthracnose": ("Grape", ["Anthracnose"]),
    "grape_guignardia_bidwellii": ("Grape", ["Black Rot (Guignardia bidwellii)"]),
    "grape_healthy": ("Grape", []),
    "grape_insect_eating": ("Grape", ["Insect Damage"]),
    "grape_mineral_dificiency": ("Grape", ["Mineral Deficiency"]),
    "grape_plasmopara_viticola": ("Grape", ["Downy Mildew (Plasmopara viticola)"]),
    "grape_plasmopara_viticola_guignardia_bidwellii": (
        "Grape", ["Downy Mildew (Plasmopara viticola)", "Black Rot (Guignardia bidwellii)"]),
    "grape_plasmopara_viticola_insect_eating": (
        "Grape", ["Downy Mildew (Plasmopara viticola)", "Insect Damage"]),
    "grape_powdery_mildew_insect_eating": ("Grape", ["Powdery Mildew", "Insect Damage"]),
    "groundnut_cercospora_arachidicola": ("Groundnut", ["Early Leaf Spot (Cercospora arachidicola)"]),
    "groundnut_cercospora_arachidicola_chlorosis": (
        "Groundnut", ["Early Leaf Spot (Cercospora arachidicola)", "Chlorosis"]),
    "groundnut_cercospora_arachidicola_insect_eating": (
        "Groundnut", ["Early Leaf Spot (Cercospora arachidicola)", "Insect Damage"]),
    "groundnut_cercospora_arachidicola_millibug": (
        "Groundnut", ["Early Leaf Spot (Cercospora arachidicola)", "Mealybug"]),
    "groundnut_cercospora_personata": ("Groundnut", ["Late Leaf Spot (Cercospora personata)"]),
    "groundnut_cercospora_personata_chlorosis": (
        "Groundnut", ["Late Leaf Spot (Cercospora personata)", "Chlorosis"]),
    "groundnut_cercospora_personata_insect_eating": (
        "Groundnut", ["Late Leaf Spot (Cercospora personata)", "Insect Damage"]),
    "groundnut_cercospora_personata_millibug": (
        "Groundnut", ["Late Leaf Spot (Cercospora personata)", "Mealybug"]),
    "groundnut_chlorosis": ("Groundnut", ["Chlorosis"]),
    "groundnut_chlorosis_insect_eating": ("Groundnut", ["Chlorosis", "Insect Damage"]),
    "groundnut_healthy": ("Groundnut", []),
    "groundnut_inseact_eating_mineral_deficiency": ("Groundnut", ["Insect Damage", "Mineral Deficiency"]),
    "groundnut_mineral_deficiency": ("Groundnut", ["Mineral Deficiency"]),
    "guava_cephaleuros_parasiticus": ("Guava", ["Algal Leaf Spot (Cephaleuros parasiticus)"]),
    "guava_chlorosis": ("Guava", ["Chlorosis"]),
    "guava_chlorosis_scab": ("Guava", ["Chlorosis", "Scab"]),
    "guava_cholrophyl_sucking_insect": ("Guava", ["Chlorophyll-Sucking Insect"]),
    "guava_healthy": ("Guava", []),
    "guava_leaf_eating_insect": ("Guava", ["Leaf-Eating Insect"]),
    "guava_manganese_dificiency": ("Guava", ["Manganese Deficiency"]),
    "guava_scab": ("Guava", ["Scab"]),
    "guava_scab_insect_eating": ("Guava", ["Scab", "Insect Damage"]),
    "guava_scab_manganese_dificiency": ("Guava", ["Scab", "Manganese Deficiency"]),
    "soyabean_cercospora_sojina": ("Soybean", ["Frogeye Leaf Spot (Cercospora sojina)"]),
    "soyabean_cercospora_sojina_insect_eating": (
        "Soybean", ["Frogeye Leaf Spot (Cercospora sojina)", "Insect Damage"]),
    "soyabean_cercospora_sojina_mineral_dificiency": (
        "Soybean", ["Frogeye Leaf Spot (Cercospora sojina)", "Mineral Deficiency"]),
    "soyabean_healthy": ("Soybean", []),
    "soyabean_insect_eating_leaf_decay": ("Soybean", ["Insect Damage", "Leaf Decay"]),
    "soyabean_insect_eating_mineral_dificiency": ("Soybean", ["Insect Damage", "Mineral Deficiency"]),
    "soyabean_leaf_eating_caterpillar": ("Soybean", ["Leaf-Eating Caterpillar"]),
    "soyabean_leaf_eating_caterpillar_mineral_dificiency": (
        "Soybean", ["Leaf-Eating Caterpillar", "Mineral Deficiency"]),
    "soyabean_mineral_dificiency": ("Soybean", ["Mineral Deficiency"]),
}


def preprocess_bgr(img_bgr, size=IMG_SIZE):
    """Resize a BGR OpenCV image and return an RGB uint8 array (size, size, 3).

    Bilinear resizing matches image_dataset_from_directory's default used in
    training. Pixel normalization (x / 255) is done inside the model by a
    Rescaling layer, so raw 0-255 values are passed in.
    """
    img = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def describe(class_name):
    """Return (species, condition text, is_healthy) for a class folder name."""
    species, conditions = LABELS[class_name]
    if not conditions:
        return species, "Healthy", True
    return species, " + ".join(conditions), False


def load_model(path=MODEL_PATH):
    import tensorflow as tf

    return tf.keras.models.load_model(str(path))


def predict(model, img_bgr):
    """Predict one image.

    Returns a dict with species, condition, healthy, confidence, a list of
    (class_name, probability) for all classes sorted high to low, and the
    total probability for each species.
    """
    probs = model.predict(preprocess_bgr(img_bgr)[None], verbose=0)[0]
    order = np.argsort(probs)[::-1]
    best = CLASS_NAMES[order[0]]
    species, condition, healthy = describe(best)

    species_probs = {}
    for name, p in zip(CLASS_NAMES, probs):
        s = LABELS[name][0]
        species_probs[s] = species_probs.get(s, 0.0) + float(p)

    return {
        "class_name": best,
        "species": species,
        "condition": condition,
        "healthy": healthy,
        "confidence": float(probs[order[0]]),
        "ranking": [(CLASS_NAMES[i], float(probs[i])) for i in order],
        "species_probs": dict(sorted(species_probs.items(), key=lambda kv: -kv[1])),
    }


def annotate(img_bgr, result):
    """Return a copy of the image with the prediction written on a banner."""
    h, w = img_bgr.shape[:2]
    scale = max(w, 640) / 640
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, max(1, int(2 * scale))
    lines = [
        f"{result['species']} - {result['confidence']:.0%}",
        result["condition"],
    ]
    line_h = int(34 * scale)
    banner_h = line_h * len(lines) + int(12 * scale)
    out = cv2.copyMakeBorder(img_bgr, banner_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    color = (80, 200, 80) if result["healthy"] else (60, 120, 255)
    for i, text in enumerate(lines):
        fs = 0.9 * scale
        # Shrink the text if it is wider than the image.
        tw = cv2.getTextSize(text, font, fs, thick)[0][0]
        if tw > w - 20:
            fs *= (w - 20) / tw
        cv2.putText(out, text, (10, line_h * (i + 1)), font, fs,
                    color if i == 1 else (255, 255, 255), thick, cv2.LINE_AA)
    return out
