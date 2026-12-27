"""Constants, navigation registry, and dataset/algorithm catalogs for MLVerse."""

from __future__ import annotations

from typing import Dict, List, TypedDict


APP_NAME = "MLVerse"
APP_SUBTITLE = "ML Playground"
APP_TAGLINE = "Learn ML. Experiment with Data. Visualize Algorithms. Understand Models."
APP_VERSION = "0.4.0 (Phase 4)"
RANDOM_STATE = 42

# Upload & analysis guardrails
MAX_CSV_SIZE_MB = 50
MAX_PREVIEW_ROWS = 200
HIGH_CARDINALITY_RATIO = 0.5
HIGH_CARDINALITY_MIN_UNIQUE = 20
ID_UNIQUENESS_RATIO = 0.95
LEAKAGE_CORR_THRESHOLD = 0.95
CLASS_IMBALANCE_RATIO_THRESHOLD = 3.0


class NavItem(TypedDict):
    id: str
    label: str
    icon: str
    group: str
    phase: int
    available: bool


NAVIGATION_ITEMS: List[NavItem] = [
    # Workspace
    {"id": "home", "label": "Home Dashboard", "icon": "🏠", "group": "Overview", "phase": 1, "available": True},
    {"id": "dataset_explorer", "label": "Dataset Explorer", "icon": "🗂️", "group": "Data & Features", "phase": 1, "available": True},
    {"id": "preprocessing", "label": "Data Preprocessing Center", "icon": "🧹", "group": "Data & Features", "phase": 2, "available": True},
    {"id": "feature_intelligence", "label": "Feature Intelligence Center", "icon": "🧠", "group": "Data & Features", "phase": 3, "available": True},
    # Playgrounds
    {"id": "classification", "label": "Classification Playground", "icon": "🎯", "group": "Model Playgrounds", "phase": 4, "available": True},
    {"id": "regression", "label": "Regression Playground", "icon": "📈", "group": "Model Playgrounds", "phase": 5, "available": False},
    {"id": "clustering", "label": "Clustering Playground", "icon": "🫧", "group": "Model Playgrounds", "phase": 5, "available": False},
    {"id": "dimensionality_reduction", "label": "Dimensionality Reduction", "icon": "🔬", "group": "Model Playgrounds", "phase": 5, "available": False},
    {"id": "ensemble", "label": "Ensemble Learning", "icon": "🧩", "group": "Model Playgrounds", "phase": 5, "available": False},
    # Visual Explorers
    {"id": "decision_boundary", "label": "Decision Boundary Explorer", "icon": "🗺️", "group": "Visual Explorers", "phase": 4, "available": True},
    {"id": "regression_explorer", "label": "Regression Curve Explorer", "icon": "〰️", "group": "Visual Explorers", "phase": 4, "available": False},
    # Analysis & Tuning
    {"id": "hyperparameter_analyzer", "label": "Hyperparameter Impact Analyzer", "icon": "🎛️", "group": "Analysis & Labs", "phase": 6, "available": False},
    {"id": "comparison", "label": "Algorithm Comparison", "icon": "⚖️", "group": "Analysis & Labs", "phase": 6, "available": False},
    {"id": "overfitting_lab", "label": "Overfitting & Underfitting Lab", "icon": "📉", "group": "Analysis & Labs", "phase": 6, "available": False},
    {"id": "feature_importance", "label": "Feature Importance Explorer", "icon": "🏆", "group": "Analysis & Labs", "phase": 3, "available": True},
    # Guidance & History
    {"id": "recommendation", "label": "Algorithm Recommendation", "icon": "🧭", "group": "Learning & History", "phase": 7, "available": False},
    {"id": "learning_center", "label": "ML Learning Center", "icon": "📚", "group": "Learning & History", "phase": 7, "available": False},
    {"id": "experiment_history", "label": "Experiment History", "icon": "🕒", "group": "Learning & History", "phase": 7, "available": False},
]

NAV_BY_ID: Dict[str, NavItem] = {item["id"]: item for item in NAVIGATION_ITEMS}


ALGORITHM_CATALOG: Dict[str, List[str]] = {
    "Classification": [
        "Logistic Regression",
        "KNN Classifier",
        "SVM Classifier",
        "Decision Tree Classifier",
        "Random Forest Classifier",
        "Gaussian Naive Bayes",
        "Multinomial Naive Bayes",
        "Bernoulli Naive Bayes",
        "Gradient Boosting Classifier",
        "AdaBoost Classifier",
        "Extra Trees Classifier",
        "Bagging Classifier",
        "Voting Classifier",
        "Stacking Classifier",
        "XGBoost Classifier (optional)",
    ],
    "Regression": [
        "Linear Regression",
        "Polynomial Regression",
        "Ridge Regression",
        "Lasso Regression",
        "ElasticNet",
        "KNN Regressor",
        "Decision Tree Regressor",
        "Random Forest Regressor",
        "SVR",
        "Gradient Boosting Regressor",
        "AdaBoost Regressor",
        "Extra Trees Regressor",
        "Bagging Regressor",
        "Voting Regressor",
        "XGBoost Regressor (optional)",
    ],
    "Clustering": [
        "K-Means",
        "DBSCAN",
        "Agglomerative Clustering",
        "Hierarchical Clustering",
    ],
    "Dimensionality Reduction": [
        "PCA",
        "t-SNE",
        "Truncated SVD",
    ],
    "Ensemble Learning": [
        "Voting (Classifier / Regressor)",
        "Bagging (Classifier / Regressor)",
        "Random Forest",
        "Extra Trees",
        "AdaBoost",
        "Gradient Boosting",
        "Stacking (Classifier / Regressor)",
        "XGBoost (optional)",
    ],
}


BUILTIN_DATASETS_INFO: List[Dict[str, str]] = [
    {"id": "iris", "name": "Iris", "category": "Classification", "description": "Classic 3-class flower species dataset (150 rows, 4 features)."},
    {"id": "breast_cancer", "name": "Breast Cancer", "category": "Classification", "description": "Binary medical diagnosis dataset (569 rows, 30 numeric features)."},
    {"id": "wine", "name": "Wine", "category": "Classification", "description": "3-class wine cultivar recognition dataset (178 rows, 13 features)."},
    {"id": "digits", "name": "Digits", "category": "Classification", "description": "Handwritten digit recognition dataset (1,797 rows, 64 pixel features)."},
    {"id": "synthetic_clf", "name": "Synthetic Classification", "category": "Classification", "description": "Configurable multi-class synthetic dataset via make_classification."},
    {"id": "diabetes", "name": "Diabetes", "category": "Regression", "description": "Disease progression regression dataset (442 rows, 10 numeric features)."},
    {"id": "california_housing", "name": "California Housing", "category": "Regression", "description": "Housing price regression dataset (requires network/cache; graceful fallback)."},
    {"id": "synthetic_reg", "name": "Synthetic Regression", "category": "Regression", "description": "Configurable noisy linear regression dataset via make_regression."},
    {"id": "make_blobs", "name": "Make Blobs", "category": "Clustering", "description": "Isotropic Gaussian blobs for clustering experiments."},
    {"id": "make_moons", "name": "Make Moons", "category": "Clustering", "description": "Two interleaving half-circles ideal for testing non-convex clustering."},
    {"id": "make_circles", "name": "Make Circles", "category": "Clustering", "description": "Concentric circles highlighting limitations of linear/centroid clustering."},
    {"id": "sample_customers", "name": "Sample Customers (Mixed CSV)", "category": "Sample Real-World", "description": "Local mixed-type CSV with numeric, categorical, boolean, datetime, missing, constant, duplicate, and ID columns."},
]

# Theme palettes
PALETTES = {
    "dark": {
        "bg": "#0e1117",
        "surface": "#161b26",
        "surface_alt": "#1d2433",
        "border": "#2a3347",
        "text": "#eef2f7",
        "muted": "#9aa6b8",
        "accent": "#4f8cff",
        "accent_secondary": "#22c55e",
        "warning": "#f59e0b",
        "danger": "#ef4444",
        "plotly_template": "plotly_dark",
    },
    "light": {
        "bg": "#f6f8fc",
        "surface": "#ffffff",
        "surface_alt": "#eef2f9",
        "border": "#d6dfec",
        "text": "#152033",
        "muted": "#526076",
        "accent": "#2563eb",
        "accent_secondary": "#16a34a",
        "warning": "#d97706",
        "danger": "#dc2626",
        "plotly_template": "plotly_white",
    },
}
