
import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils import Bunch


# ==========================================
# 1. PATHS
# ==========================================

MODEL_DIR = os.path.join(
    "models",
    "heart_disease"
)


# ==========================================
# 2. LOAD TRAINED COMPONENTS
# ==========================================

print("Loading trained components...")

preprocessor = joblib.load(
    os.path.join(MODEL_DIR, "heart_preprocessor.joblib")
)

rf = joblib.load(
    os.path.join(MODEL_DIR, "heart_rf.joblib")
)

ada = joblib.load(
    os.path.join(MODEL_DIR, "heart_ada.joblib")
)

lr = joblib.load(
    os.path.join(MODEL_DIR, "heart_lr.joblib")
)

final_estimator = joblib.load(
    os.path.join(MODEL_DIR, "heart_final_estimator.joblib")
)

print("Sklearn components loaded.")


# ==========================================
# 3. LOAD XGBOOST MODEL
# ==========================================

xgb = XGBClassifier(
    objective="binary:logistic",
    colsample_bytree=0.8,
    enable_categorical=True,
    eval_metric="logloss",
    learning_rate=0.01,
    max_depth=2,
    n_estimators=200,
    n_jobs=1,
    random_state=42,
    reg_lambda=1,
    subsample=0.8
)

xgb.load_model(
    os.path.join(MODEL_DIR, "heart_xgb_model.json")
)

print("XGBoost model loaded.")


# ==========================================
# 4. LOAD STACKING METADATA
# ==========================================

with open(
    os.path.join(MODEL_DIR, "heart_stack_metadata.json"),
    "r"
) as f:
    metadata = json.load(f)


# ==========================================
# 5. RECONSTRUCT STACKING CLASSIFIER
# ==========================================

estimators = [
    ("rf", rf),
    ("ada", ada),
    ("xgb", xgb),
    ("lr", lr)
]

stack = StackingClassifier(
    estimators=estimators,
    final_estimator=final_estimator,
    stack_method="predict_proba",
    cv=5,
    passthrough=False
)

# Restore the already-trained attributes.
stack.estimators_ = [rf, ada, xgb, lr]

stack.named_estimators_ = Bunch(
    rf=rf,
    ada=ada,
    xgb=xgb,
    lr=lr
)

stack.final_estimator_ = final_estimator

stack.classes_ = np.array(metadata["classes"])
stack._label_encoder = LabelEncoder()
stack._label_encoder.fit(metadata["classes"])

stack.stack_method_ = metadata["stack_method"]

stack._n_feature_outs = metadata["n_feature_outs"]



# ==========================================
# 6. RECONSTRUCT COMPLETE PIPELINE
# ==========================================

heart_model = Pipeline([
    ("prep", preprocessor),
    ("model", stack)
])


# ==========================================
# 7. TEST WITH SAMPLE DATA
# ==========================================

columns = [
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

sample = pd.DataFrame(
    [[63, 1, 3, 145, 233, 1, 0,
      150, 0, 2.3, 0, 0, 1]],
    columns=columns
)

print("\nTesting preprocessor...")

X_transformed = preprocessor.transform(sample)

print("Transformed shape:", X_transformed.shape)

assert X_transformed.shape[1] == 22, (
    "Expected 22 transformed features"
)

print("\nTesting Stacking prediction...")

prediction = heart_model.predict(sample)

probabilities = heart_model.predict_proba(sample)

print("Prediction:", prediction[0])
print("Probabilities:", probabilities[0])


# ==========================================
# 8. SAVE RECONSTRUCTED MODEL
# ==========================================

output_path = os.path.join(
    MODEL_DIR,
    "heart_binary_rebuilt.joblib"
)

joblib.dump(heart_model, output_path)

print("\nReconstructed model saved successfully!")
print(output_path)
