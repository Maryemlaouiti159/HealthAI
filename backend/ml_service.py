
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

    if slug not in DISEASES:
        raise ValueError("Unknown disease.")

    config = DISEASES[slug]
    cache_key = f"{slug}_{model_type}"

    if cache_key not in _cache:

        model_dir = os.path.join(
            BASE_DIR,
            "models",
            config["model_dir"]
        )

        # ----------------------------------
        # BINARY MODEL
        # ----------------------------------

        if model_type == "binary":

            if slug == "kidney":

                xgb_model = xgb.XGBClassifier()

                xgb_model.load_model(
                    os.path.join(
                        model_dir,
                        "ckd_binary_xgb.json"
                    )
                )

                _cache[cache_key] = {

                    "preprocessor": joblib.load(
                        os.path.join(
                            model_dir,
                            "ckd_binary_preprocessor.joblib"
                        )
                    ),

                    "selector": joblib.load(
                        os.path.join(
                            model_dir,
                            "ckd_binary_selector.joblib"
                        )
                    ),

                    "rf": joblib.load(
                        os.path.join(
                            model_dir,
                            "ckd_binary_rf.joblib"
                        )
                    ),

                    "xgb": xgb_model,

                    "final": joblib.load(
                        os.path.join(
                            model_dir,
                            "ckd_binary_final.joblib"
                        )
                    ),

                    "columns": joblib.load(
                        os.path.join(
                            model_dir,
                            "ckd_binary_columns.joblib"
                        )
                    )
                }

            else:

                model_path = os.path.join(
                    model_dir,
                    config["model_file"]
                )

                _cache[cache_key] = joblib.load(model_path)

        # ----------------------------------
        # MULTICLASS MODEL
        # ----------------------------------

        elif model_type == "level":

            if slug in ["heart", "kidney"]:

                model_path = os.path.join(
                    model_dir,
                    config["level_model_file"]
                )

                _cache[cache_key] = joblib.load(model_path)

            elif slug == "liver":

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

        # ----------------------------------
        # SEGMENTATION MODEL
        # ----------------------------------

        elif model_type == "segmentation":

            if slug in ["heart", "kidney"]:

                model_path = os.path.join(
                    model_dir,
                    config["segmentation_model_file"]
                )

                _cache[cache_key] = joblib.load(model_path)

            elif slug == "liver":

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
# LIVER FEATURE ENGINEERING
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
# PREPARE LIVER DATA
# ==========================================

def prepare_liver(values):

    if values["TP"] <= values["ALB"]:
        raise ValueError(
            "Total proteins must be greater than albumin."
        )

    if values["Sgpt"] <= 0:
        raise ValueError(
            "SGPT must be greater than zero."
        )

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


# ==========================================
# PREPARE HEART DATA
# ==========================================

def prepare_heart(values):

    heart_columns = [
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal"
    ]

    X_heart = pd.DataFrame(
        [[values[col] for col in heart_columns]],
        columns=heart_columns
    )

    return X_heart


# ==========================================
# PREPARE KIDNEY DATA
# ==========================================

def prepare_kidney(values):

    metadata_path = os.path.join(
        BASE_DIR,
        "models",
        DISEASES["kidney"]["model_dir"],
        DISEASES["kidney"]["metadata_file"]
    )

    metadata = joblib.load(metadata_path)

    values = values.copy()

    # Feature engineering
    if values["age"] <= 40:
        values["age_cat"] = "Jeune"

    elif values["age"] <= 60:
        values["age_cat"] = "Adulte"

    else:
        values["age_cat"] = "Senior"

    values["ratio_uree_creat"] = (
        values["bu"] / (values["sc"] + 0.1)
    )

    # BINARY INPUTS
    binary_columns = metadata["binary_input_columns"]

    X_binary = pd.DataFrame(
        [[values[col] for col in binary_columns]],
        columns=binary_columns
    )

    # MULTICLASS INPUTS
    multiclass_columns = metadata["multiclass_input_columns"]

    X_level = pd.DataFrame(
        [[values[col] for col in multiclass_columns]],
        columns=multiclass_columns
    )

    # SEGMENTATION INPUTS
    numeric_columns = metadata[
        "segmentation_numeric_columns"
    ]

    categorical_columns = metadata[
        "segmentation_categorical_columns"
    ]

    segmentation_columns = (
        numeric_columns + categorical_columns
    )

    X_segmentation = pd.DataFrame(
        [[values[col] for col in segmentation_columns]],
        columns=segmentation_columns
    )

    return X_binary, X_level, X_segmentation


# ==========================================
# LIVER SEGMENTATION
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

    X_log = np.log(X)

    X_scaled = segmentation_model["scaler"].transform(X_log)

    group = int(
        segmentation_model["kmeans"].predict(X_scaled)[0]
    )

    return group


# ==========================================
# HEART SEGMENTATION
# ==========================================

def segment_heart(X_heart):

    segmentation_model = load_model(
        "heart",
        "segmentation"
    )

    group = int(
        segmentation_model.predict(X_heart)[0]
    )

    return group


# ==========================================
# KIDNEY SEGMENTATION
# ==========================================

def segment_kidney(X_segmentation):

    segmentation_model = load_model(
        "kidney",
        "segmentation"
    )

    group = int(
        segmentation_model.predict(X_segmentation)[0]
    )

    return group


# ==========================================
# KIDNEY BINARY PREDICTION
# ==========================================

def predict_kidney_binary(binary_model, X_binary):

    X_binary = X_binary.reindex(
        columns=binary_model["columns"]
    )

    X_prepared = binary_model["preprocessor"].transform(
        X_binary
    )

    X_selected = binary_model["selector"].transform(
        X_prepared
    )

    # Random Forest probability
    rf_classes = list(binary_model["rf"].classes_)

    if 1 not in rf_classes:
        raise ValueError(
            "Positive class 1 not found in Random Forest."
        )

    rf_index = rf_classes.index(1)

    rf_probability = binary_model["rf"].predict_proba(
        X_selected
    )[:, rf_index]

    # XGBoost probability
    xgb_classes = list(binary_model["xgb"].classes_)

    if 1 not in xgb_classes:
        raise ValueError(
            "Positive class 1 not found in XGBoost."
        )

    xgb_index = xgb_classes.index(1)

    xgb_probability = binary_model["xgb"].predict_proba(
        X_selected
    )[:, xgb_index]

    # Stacking input
    X_final = np.column_stack([
        rf_probability,
        xgb_probability
    ])

    final_model = binary_model["final"]

    binary_pred = int(
        final_model.predict(X_final)[0]
    )

    final_classes = list(final_model.classes_)

    binary_probability = None

    if 1 in final_classes:

        positive_index = final_classes.index(1)

        probabilities = final_model.predict_proba(
            X_final
        )[0]

        binary_probability = round(
            float(probabilities[positive_index]) * 100,
            1
        )

    return binary_pred, binary_probability


# ==========================================
# MAIN PREDICTION FUNCTION
# ==========================================

def predict(slug, form):

    if slug not in DISEASES:
        raise ValueError("Unknown disease.")

    config = DISEASES[slug]

    # ======================================
    # READ FORM VALUES
    # ======================================

    values = {}

    for field in config["fields"]:

        name = field["name"]
        raw_value = form.get(name)

        if raw_value is None or str(raw_value).strip() == "":
            raise ValueError(
                f"Missing value: {field['label']}"
            )

        raw_value = str(raw_value).strip()

        try:

            if slug == "kidney" and field["type"] == "select":

                values[name] = raw_value.lower()

            else:

                values[name] = float(
                    raw_value.replace(",", ".")
                )

        except ValueError:

            raise ValueError(
                f"Invalid value: {field['label']}"
            )

    # ======================================
    # PREPARE DATA
    # ======================================

    if slug == "liver":

        X_binary, X_level = prepare_liver(values)
        X_segmentation = None

    elif slug == "heart":

        X_binary = prepare_heart(values)
        X_level = X_binary
        X_segmentation = None

    elif slug == "kidney":

        (
            X_binary,
            X_level,
            X_segmentation
        ) = prepare_kidney(values)

    else:

        raise ValueError("Disease not configured.")

    # ======================================
    # MODEL 1: BINARY CLASSIFICATION
    # ======================================

    binary_model = load_model(
        slug,
        "binary"
    )

    if slug == "kidney":

        binary_pred, binary_probability = predict_kidney_binary(
            binary_model,
            X_binary
        )

    else:

        binary_pred = int(
            binary_model.predict(X_binary)[0]
        )

        binary_probability = None

        if hasattr(binary_model, "predict_proba"):

            probabilities = binary_model.predict_proba(
                X_binary
            )[0]

            classes = list(binary_model.classes_)

            if 1 in classes:

                class_index = classes.index(1)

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

    level_model = load_model(
        slug,
        "level"
    )

    level_probabilities = {}

    # --------------------------------------
    # HEART
    # --------------------------------------

    if slug == "heart":

        level_pred = int(
            level_model.predict(X_level)[0]
        )

        if hasattr(level_model, "predict_proba"):

            probabilities = level_model.predict_proba(
                X_level
            )[0]

            for class_value, probability in zip(
                level_model.classes_,
                probabilities
            ):

                class_value = int(class_value)

                label = config["level_labels"].get(
                    class_value,
                    str(class_value)
                )

                level_probabilities[label] = round(
                    float(probability) * 100,
                    1
                )

    # --------------------------------------
    # KIDNEY
    # --------------------------------------

    elif slug == "kidney":

        level_pred = str(
            level_model.predict(X_level)[0]
        ).strip().lower()

        if hasattr(level_model, "predict_proba"):

            probabilities = level_model.predict_proba(
                X_level
            )[0]

            for class_value, probability in zip(
                level_model.classes_,
                probabilities
            ):

                class_value = str(class_value).strip().lower()

                label = config["level_labels"].get(
                    class_value,
                    class_value
                )

                level_probabilities[label] = round(
                    float(probability) * 100,
                    1
                )

    # --------------------------------------
    # LIVER
    # --------------------------------------

    elif slug == "liver":

        X_level_prepared = level_model["prep"].transform(
            X_level
        )

        level_pred = int(
            level_model["clf"].predict(
                X_level_prepared
            )[0]
        )

        if hasattr(level_model["clf"], "predict_proba"):

            probabilities = level_model["clf"].predict_proba(
                X_level_prepared
            )[0]

            for class_value, probability in zip(
                level_model["clf"].classes_,
                probabilities
            ):

                class_value = int(class_value)

                label = config["level_labels"].get(
                    class_value,
                    str(class_value)
                )

                level_probabilities[label] = round(
                    float(probability) * 100,
                    1
                )

    # ======================================
    # LEVEL RESULT
    # ======================================

    if slug == "kidney":

        if binary_pred == 0:

            level_result = "Not Applicable"
            level_probabilities = {}

        else:

            level_result = config["level_labels"].get(
                str(level_pred),
                str(level_pred)
            )

    else:

        level_result = config["level_labels"].get(
            int(level_pred),
            str(level_pred)
        )

    # ======================================
    # MODEL 3: SEGMENTATION
    # ======================================

    segmentation_group = None

    if slug == "liver":

        segmentation_group = segment_liver(values)

    elif slug == "heart":

        segmentation_group = segment_heart(X_binary)

    elif slug == "kidney":

        segmentation_group = segment_kidney(
            X_segmentation
        )

    # ======================================
    # RETURN RESULTS
    # ======================================

    return {
        "binary_result": binary_result,
        "binary_probability": binary_probability,

        "level_result": level_result,
        "level_probabilities": level_probabilities,

        "segmentation_group": segmentation_group
    }
