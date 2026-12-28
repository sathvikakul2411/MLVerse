"""Constants, navigation registry, and dataset/algorithm catalogs for MLVerse."""

from __future__ import annotations

from typing import Dict, List, TypedDict


APP_NAME = "MLVerse"
APP_SUBTITLE = "ML Playground"
APP_TAGLINE = "Learn ML. Experiment with Data. Visualize Algorithms. Understand Models."
APP_VERSION = "1.0.0 (Release)"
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
    {"id": "regression", "label": "Regression Playground", "icon": "📈", "group": "Model Playgrounds", "phase": 5, "available": True},
    {"id": "clustering", "label": "Clustering Playground", "icon": "🫧", "group": "Model Playgrounds", "phase": 6, "available": True},
    {"id": "dimensionality_reduction", "label": "Dimensionality Reduction", "icon": "🔬", "group": "Model Playgrounds", "phase": 6, "available": True},
    {"id": "ensemble", "label": "Ensemble Learning", "icon": "🧩", "group": "Model Playgrounds", "phase": 6, "available": True},
    # Visual Explorers
    {"id": "decision_boundary", "label": "Decision Boundary Explorer", "icon": "🗺️", "group": "Visual Explorers", "phase": 4, "available": True},
    {"id": "regression_explorer", "label": "Regression Curve Explorer", "icon": "〰️", "group": "Visual Explorers", "phase": 5, "available": True},
    # Analysis & Tuning
    {"id": "hyperparameter_analyzer", "label": "Hyperparameter Impact Analyzer", "icon": "🎛️", "group": "Analysis & Labs", "phase": 7, "available": True},
    {"id": "comparison", "label": "Algorithm Comparison", "icon": "⚖️", "group": "Analysis & Labs", "phase": 7, "available": True},
    {"id": "overfitting_lab", "label": "Overfitting & Underfitting Lab", "icon": "📉", "group": "Analysis & Labs", "phase": 7, "available": True},
    {"id": "feature_importance", "label": "Feature Importance Explorer", "icon": "🏆", "group": "Analysis & Labs", "phase": 3, "available": True},
    # Guidance & History
    {"id": "recommendation", "label": "Algorithm Recommendation", "icon": "🧭", "group": "Learning & History", "phase": 7, "available": True},
    {"id": "learning_center", "label": "ML Learning Center", "icon": "📚", "group": "Learning & History", "phase": 8, "available": True},
    {"id": "experiment_history", "label": "Experiment History", "icon": "🕒", "group": "Learning & History", "phase": 7, "available": True},
    {"id": "model_export", "label": "Model Export Center", "icon": "📦", "group": "Learning & History", "phase": 8, "available": True},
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

# Theme palettes (centralized design tokens — single source of truth)
PALETTES = {
    "dark": {
        "bg": "#0f1420",
        "surface": "#161d2e",
        "surface_elevated": "#1b2438",
        "surface_alt": "#222d44",
        "surface_header": "rgba(15, 20, 32, 0.92)",
        "input_bg": "#131928",
        "border": "#2a354d",
        "border_strong": "#3b4b6b",
        "text": "#f1f5f9",
        "text_secondary": "#cbd5e1",
        "muted": "#94a3b8",
        "accent": "#6366f1",
        "accent_hover": "#818cf8",
        "accent_grad_end": "#3b82f6",
        "accent_soft": "rgba(99, 102, 241, 0.16)",
        "accent_glow": "rgba(99, 102, 241, 0.28)",
        "accent_secondary": "#10b981",
        "warning": "#f59e0b",
        "danger": "#ef4444",
        "info": "#38bdf8",
        "success_bg": "rgba(16, 185, 129, 0.12)",
        "warning_bg": "rgba(245, 158, 11, 0.12)",
        "danger_bg": "rgba(239, 68, 68, 0.12)",
        "info_bg": "rgba(56, 189, 248, 0.12)",
        "code_bg": "#0b0f19",
        "grid": "rgba(148, 163, 184, 0.14)",
        "shadow": "0 8px 24px rgba(2, 6, 23, 0.36)",
        "shadow_sm": "0 2px 10px rgba(2, 6, 23, 0.24)",
        "scrollbar_track": "#131928",
        "scrollbar_thumb": "#334155",
        "plotly_template": "plotly_dark",
        "plotly_paper": "#161d2e",
        "plotly_plot": "#111827",
        "plotly_hover_bg": "#1e293b",
        "plotly_hover_border": "#475569",
        "plotly_colorway": [
            "#6366f1",
            "#38bdf8",
            "#10b981",
            "#f59e0b",
            "#f472b6",
            "#a78bfa",
            "#fb7185",
            "#34d399",
        ],
    },
    "light": {
        "bg": "#f4f6fb",
        "surface": "#ffffff",
        "surface_elevated": "#ffffff",
        "surface_alt": "#eef2f9",
        "surface_header": "rgba(255, 255, 255, 0.92)",
        "input_bg": "#ffffff",
        "border": "#dce3ef",
        "border_strong": "#b8c5db",
        "text": "#0f172a",
        "text_secondary": "#334155",
        "muted": "#64748b",
        "accent": "#4f46e5",
        "accent_hover": "#4338ca",
        "accent_grad_end": "#2563eb",
        "accent_soft": "rgba(79, 70, 229, 0.10)",
        "accent_glow": "rgba(79, 70, 229, 0.20)",
        "accent_secondary": "#059669",
        "warning": "#d97706",
        "danger": "#dc2626",
        "info": "#0284c7",
        "success_bg": "rgba(5, 150, 105, 0.08)",
        "warning_bg": "rgba(217, 119, 6, 0.08)",
        "danger_bg": "rgba(220, 38, 38, 0.08)",
        "info_bg": "rgba(2, 132, 199, 0.08)",
        "code_bg": "#f1f5f9",
        "grid": "rgba(100, 116, 139, 0.18)",
        "shadow": "0 8px 24px rgba(15, 23, 42, 0.07)",
        "shadow_sm": "0 1px 4px rgba(15, 23, 42, 0.05)",
        "scrollbar_track": "#eef2f9",
        "scrollbar_thumb": "#cbd5e1",
        "plotly_template": "plotly_white",
        "plotly_paper": "#ffffff",
        "plotly_plot": "#f8fafc",
        "plotly_hover_bg": "#ffffff",
        "plotly_hover_border": "#cbd5e1",
        "plotly_colorway": [
            "#4f46e5",
            "#0284c7",
            "#059669",
            "#d97706",
            "#db2777",
            "#7c3aed",
            "#e11d48",
            "#0d9488",
        ],
    },
}
