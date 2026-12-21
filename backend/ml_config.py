DISEASES = {
    "liver": {
        "name": "Liver Disease",
        "icon": "fa-flask",
                "model_dir": "liver_disease",          # ← nouvelle ligne

        "model_file": "modele_binaire.joblib",
        "level_model_file": "modele_niveau.joblib",

"level_labels": {
    0: "Sain",
    1: "Moyen",
    2: "Sévère"
},
"labels": {
    0: "Healthy (Class 0)",
    1: "Liver Disease (Class 1)"
},        "fields": [
            {"name": "Age", "label": "Age (years)", "type": "number", "step": "1", "min": 1, "max": 100},
            {"name": "Gender", "label": "Gender", "type": "select",
             "options": [("1", "Male"), ("0", "Female")]},
            {"name": "TB", "label": "Total Bilirubin (mg/dL)", "type": "number", "step": "0.1", "min": 0.1, "max": 30},
            {"name": "Alkphos", "label": "Alkaline Phosphatase (U/L)", "type": "number", "step": "1", "min": 10, "max": 2000},
            {"name": "Sgpt", "label": "ALT / SGPT (U/L)", "type": "number", "step": "1", "min": 1, "max": 2000},
            {"name": "Sgot", "label": "AST / SGOT (U/L)", "type": "number", "step": "1", "min": 1, "max": 2000},
            {"name": "TP", "label": "Total Proteins (g/dL)", "type": "number", "step": "0.1", "min": 2, "max": 12},
            {"name": "ALB", "label": "Albumin (g/dL)", "type": "number", "step": "0.1", "min": 1, "max": 6},
            {"name": "GGT", "label": "GGT (U/L)", "type": "number", "step": "0.1", "min": 0},

{"name": "CHE", "label": "Cholinesterase", "type": "number", "step": "0.01", "min": 0},

{"name": "CHOL", "label": "Cholesterol", "type": "number", "step": "0.1", "min": 0},

{"name": "CREA", "label": "Creatinine", "type": "number", "step": "0.1", "min": 0}
        ],
    },

    "heart": {
        "name": "Heart Disease",
        "icon": "fa-heart",
        "model_dir": "heart_disease",

"model_file": "heart_binary_rebuilt.joblib",        "level_model_file": "heart_multiclass_model.joblib",
        "segmentation_model_file": "heart_kmeans_pipeline.joblib",

        "labels": {
            0: "No Heart Disease",
            1: "Heart Disease"
        },

        "level_labels": {
            0: "Class 0 - No Disease",
            1: "Class 1",
            2: "Class 2",
            3: "Class 3",
            4: "Class 4"
        },

        "cluster_labels": {
            0: "Cluster 0",
            1: "Cluster 1"
        },

        "fields": [
            {
                "name": "age",
                "label": "Age (years)",
                "type": "number",
                "min": 1,
                "max": 120
            },
            {
                "name": "sex",
                "label": "Sex",
                "type": "select",
                "options": [("1", "Male"), ("0", "Female")]
            },
            {
                "name": "cp",
                "label": "Chest Pain Type",
                "type": "select",
                "options": [
                    ("1", "Typical Angina"),
                    ("2", "Atypical Angina"),
                    ("3", "Non-anginal Pain"),
                    ("4", "Asymptomatic")
                ]
            },
            {
                "name": "trestbps",
                "label": "Resting Blood Pressure (mm Hg)",
                "type": "number",
                "min": 50,
                "max": 250
            },
            {
                "name": "chol",
                "label": "Cholesterol (mg/dl)",
                "type": "number",
                "min": 50,
                "max": 700
            },
            {
                "name": "fbs",
                "label": "Fasting Blood Sugar > 120 mg/dl",
                "type": "select",
                "options": [("1", "Yes"), ("0", "No")]
            },
            {
                "name": "restecg",
                "label": "Resting ECG",
                "type": "select",
                "options": [
                    ("0", "Normal"),
                    ("1", "ST-T Abnormality"),
                    ("2", "Left Ventricular Hypertrophy")
                ]
            },
            {
                "name": "thalach",
                "label": "Maximum Heart Rate",
                "type": "number",
                "min": 50,
                "max": 250
            },
            {
                "name": "exang",
                "label": "Exercise Induced Angina",
                "type": "select",
                "options": [("1", "Yes"), ("0", "No")]
            },
            {
                "name": "oldpeak",
                "label": "ST Depression",
                "type": "number",
                "step": "0.1",
                "min": 0,
                "max": 10
            },
            {
                "name": "slope",
                "label": "Slope of Peak Exercise ST",
                "type": "select",
                "options": [
                    ("1", "Upsloping"),
                    ("2", "Flat"),
                    ("3", "Downsloping")
                ]
            },
            {
                "name": "ca",
                "label": "Number of Major Vessels",
                "type": "select",
                "options": [
                    ("0", "0"),
                    ("1", "1"),
                    ("2", "2"),
                    ("3", "3")
                ]
            },
            {
                "name": "thal",
                "label": "Thalassemia",
                "type": "select",
                "options": [
                    ("3", "Normal"),
                    ("6", "Fixed Defect"),
                    ("7", "Reversible Defect")
                ]
            }
        ]
    },

    "kidney": {
        "name": "Kidney Disease",
        "icon": "fa-kidney",
        "model_dir": "kidney_disease",

        "model_file": "ckd_binary_model.joblib",
        "level_model_file": "ckd_multiclass_model.joblib",
        "segmentation_model_file": "ckd_segmentation_model.joblib",
        "metadata_file": "ckd_metadata.joblib",

        "labels": {
            0: "No Kidney Disease",
            1: "Kidney Disease"
        },

      "level_labels": {
    "s1": "Stage 1",
    "s2": "Stage 2",
    "s3": "Stage 3",
    "s4": "Stage 4",
    "s5": "Stage 5"
},

        "cluster_labels": {
            0: "Cluster 0",
            1: "Cluster 1",
            2: "Cluster 2"
        },

        "fields": [
            {"name": "age", "label": "Age (years)", "type": "number", "min": 1, "max": 120},
            {"name": "bp", "label": "Blood Pressure (diastolic)", "type": "number", "min": 40, "max": 200},
            {"name": "sg", "label": "Specific Gravity", "type": "number", "step": "0.001"},
            {"name": "al", "label": "Albumin", "type": "number", "min": 0, "max": 5},
            {"name": "rbc", "label": "Red Blood Cells", "type": "select", "options": [("normal", "Normal"), ("abnormal", "Abnormal")]},
            {"name": "su", "label": "Sugar", "type": "number", "min": 0, "max": 5},
            {"name": "pc", "label": "Pus Cell", "type": "select", "options": [("normal", "Normal"), ("abnormal", "Abnormal")]},
            {"name": "pcc", "label": "Pus Cell Clumps", "type": "select", "options": [("present", "Present"), ("notpresent", "Not Present")]},
            {"name": "ba", "label": "Bacteria", "type": "select", "options": [("present", "Present"), ("notpresent", "Not Present")]},
            {"name": "bgr", "label": "Blood Glucose Random", "type": "number", "min": 0},
            {"name": "bu", "label": "Blood Urea", "type": "number", "min": 0},
            {"name": "sc", "label": "Serum Creatinine", "type": "number", "min": 0},
            {"name": "sod", "label": "Sodium", "type": "number", "min": 0},
            {"name": "pot", "label": "Potassium", "type": "number", "min": 0},
            {"name": "hemo", "label": "Hemoglobin", "type": "number", "min": 0},
            {"name": "pcv", "label": "Packed Cell Volume", "type": "number", "min": 0},
            {"name": "wc", "label": "White Blood Cell Count", "type": "number", "min": 0},
            {"name": "rc", "label": "Red Blood Cell Count", "type": "number", "min": 0},
            {"name": "htn", "label": "Hypertension", "type": "select", "options": [("yes", "Yes"), ("no", "No")]},
            {"name": "dm", "label": "Diabetes Mellitus", "type": "select", "options": [("yes", "Yes"), ("no", "No")]},
            {"name": "cad", "label": "Coronary Artery Disease", "type": "select", "options": [("yes", "Yes"), ("no", "No")]},
            {"name": "appet", "label": "Appetite", "type": "select", "options": [("good", "Good"), ("poor", "Poor")]},
            {"name": "pe", "label": "Pedal Edema", "type": "select", "options": [("yes", "Yes"), ("no", "No")]},
            {"name": "ane", "label": "Anemia", "type": "select", "options": [("yes", "Yes"), ("no", "No")]}
        ]
    }


}
