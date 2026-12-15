
import os
import joblib
import pandas as pd
import numpy as np
import xgboost as xgb

from ml_config import DISEASES


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_cache = {}


# ==========================================
# LOAD MODELS
# ==========================================

def load_model(slug, model_type="binary"):

    config = DISEASES[slug]

    cache_key = f"{slug}_{model_type}"

    if cache_key not in _cache:

        model_dir = os.path.join(
            BASE_DIR,
            "models",
            config["model_dir"]
        )

        # BINARY MODEL
        if model_type == "binary":

            model_path = os.path.join(
                model_dir,
                config["model_file"]
            )

            _cache[cache_key] = joblib.load(model_path)

        # MULTICLASS MODEL
        elif model_type == "level":

            preprocessor_path = os.path.join(
                model_dir,
                "liver_preprocessor.joblib"
            )

            preprocessor = joblib.load(preprocessor_path)

            xgboost_path = os.path.join(
                model_dir,
                "liver_xgboost.json"
            )

            classifier = xgb.XGBClassifier()
            classifier.load_model(xgboost_path)

            _cache[cache_key] = {
                "prep": preprocessor,
                "clf": classifier
            }

        # SEGMENTATION MODEL
        elif model_type == "segmentation":

            kmeans_path = os.path.join(
                model_dir,
                "kmeans_segmentation.joblib"
            )

            scaler_path = os.path.join(
                model_dir,
                "scaler_segmentation.joblib"
            )

            _cache[cache_key] = {
                "kmeans": joblib.load(kmeans_path),
                "scaler": joblib.load(scaler_path)
            }

        else:
            raise ValueError("Unknown model type.")

    return _cache[cache_key]


# ==========================================
# FEATURE ENGINEERING FOR BINARY MODEL
# ==========================================

def add_features(d):

    d = d.copy()

    d["de_ritis"] = d["Sgot"] / d["Sgpt"]
    d["globuline"] = d["TP"] - d["ALB"]

    d["bili_high"] = (d["TB"] > 1.2).astype(int)
    d["alb_low"] = (d["ALB"] < 3.5).astype(int)
    d["alt_high"] = (d["Sgpt"] > 56).astype(int)
    d["ast_high"] = (d["Sgot"] > 40).astype(int)

    return d


# ==========================================
# PREPARE DATA FOR CLASSIFICATION MODELS
# ==========================================

def prepare_liver(values):

    if values["TP"] <= values["ALB"]:
        raise ValueError(
            "Total proteins must be greater than albumin."
        )

    if values["Sgpt"] <= 0:
        raise ValueError("SGPT must be greater than zero.")

    values = values.copy()

    values["A/G Ratio"] = (
        values["ALB"] / (values["TP"] - values["ALB"])
    )

    binary_columns = [
        "Age", "Gender", "TB", "Alkphos",
        "Sgpt", "Sgot", "TP", "ALB", "A/G Ratio"
    ]

    X_binary = pd.DataFrame(
        [values],
        columns=binary_columns
    )

    X_binary = add_features(X_binary)

    level_columns = [
        "Age", "Gender", "TB", "Alkphos",
        "Sgpt", "Sgot", "TP", "ALB", "A/G Ratio",
        "GGT", "CHE", "CHOL", "CREA"
    ]

    X_level = pd.DataFrame(
        [values],
        columns=level_columns
    )

    return X_binary, X_level


PREPARE = {
    "liver": prepare_liver
}


# ==========================================
# LIVER DISEASE SEGMENTATION
# ==========================================

def segment_liver(values):

    segmentation_model = load_model(
        "liver",
        "segmentation"
    )

    features = [
        "Alkphos",
        "Sgpt",
        "Sgot"
    ]

    X = pd.DataFrame(
        [[values[col] for col in features]],
        columns=features
    )

    if (X <= 0).any().any():
        raise ValueError(
            "Alkphos, SGPT and SGOT must be greater than zero."
        )

    # Apply logarithmic transformation
    X_log = np.log(X)

    # Apply the already fitted StandardScaler
    X_scaled = segmentation_model["scaler"].transform(X_log)

    # Predict patient cluster
    group = int(
        segmentation_model["kmeans"].predict(X_scaled)[0]
    )

    return group


# ==========================================
# MAIN PREDICTION FUNCTION
# ==========================================

def predict(slug, form):

    config = DISEASES[slug]

    # Read form values
    values = {
        field["name"]: float(
            form[field["name"]].strip().replace(",", ".")
        )
        for field in config["fields"]
    }

    # Prepare data
    X_binary, X_level = PREPARE[slug](values)

    # ======================================
    # MODEL 1: BINARY CLASSIFICATION
    # ======================================

    binary_model = load_model(slug, "binary")

    binary_pred = int(
        binary_model.predict(X_binary)[0]
    )

    binary_probability = None

    if hasattr(binary_model, "predict_proba"):

        probabilities = binary_model.predict_proba(X_binary)[0]

        class_index = list(binary_model.classes_).index(1)

        binary_probability = round(
            float(probabilities[class_index]) * 100,
            1
        )

    binary_result = config["labels"].get(
        binary_pred,
        str(binary_pred)
    )

    # ======================================
    # MODEL 2: MULTICLASS CLASSIFICATION
    # ======================================

    level_model = load_model(slug, "level")

    X_level_prepared = level_model["prep"].transform(X_level)

    level_pred = int(
        level_model["clf"].predict(X_level_prepared)[0]
    )

    level_probabilities = {}

    if hasattr(level_model["clf"], "predict_proba"):

        probabilities = level_model["clf"].predict_proba(
            X_level_prepared
        )[0]

        for class_value, probability in zip(
            level_model["clf"].classes_,
            probabilities
        ):

            class_value = int(class_value)

            level_probabilities[
                config["level_labels"][class_value]
            ] = round(
                float(probability) * 100,
                1
            )

    level_result = config["level_labels"].get(
        level_pred,
        str(level_pred)
    )

    # ======================================
    # MODEL 3: SEGMENTATION
    # ======================================

    segmentation_group = None

    if slug == "liver":

        segmentation_group = segment_liver(values)

    # ======================================
    # RETURN ALL RESULTS
    # ======================================

    return {
        "binary_result": binary_result,
        "binary_probability": binary_probability,
        "level_result": level_result,
        "level_probabilities": level_probabilities,
        "segmentation_group": segmentation_group
    }
