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
}