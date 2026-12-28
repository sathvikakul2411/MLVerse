"""Structured educational content for Phase 8 ML Learning Center.

Reuses existing algorithm registries as the single source of truth so all
descriptions, assumptions, imports, and code examples stay 100% consistent
with MLVerse's actual Scikit-learn implementations.
"""

from __future__ import annotations

from typing import Dict, List

from core.clustering import CLUSTERING_INFO
from core.dimensionality_reduction import DR_INFO
from core.ensemble import ENSEMBLE_CONCEPTS
from core.model_factory import CLASSIFICATION_REGISTRY
from core.regression_factory import REGRESSION_REGISTRY


MATH_INTUITION: Dict[str, str] = {
    # Classification
    "Logistic Regression": "Models log-odds linearly: log(p/(1-p)) = wᵀx + b, mapped through sigmoid σ(z) = 1/(1+e⁻ᶻ), minimizing regularized cross-entropy loss.",
    "K-Nearest Neighbors": "Non-parametric local vote using Minkowski/Euclidean distance d(x, x') = (Σ|xᵢ − x'ᵢ|ᵖ)^(1/p) over the K closest training samples.",
    "Support Vector Machine": "Maximizes margin 2/‖w‖ subject to yᵢ(wᵀφ(xᵢ)+b) ≥ 1−ξᵢ; kernels compute ⟨φ(x), φ(x')⟩ implicitly.",
    "Decision Tree": "Greedy recursive partitioning minimizing weighted Gini impurity G = 1 − Σpₖ² or Entropy H = −Σpₖ log₂(pₖ).",
    "Random Forest": "Averages B decorrelated trees trained on bootstrap samples with mtry random candidate features per split to reduce variance.",
    "Gaussian Naive Bayes": "Applies Bayes' theorem P(y|x) ∝ P(y)∏ᵢ N(xᵢ | μ_{y,i}, σ²_{y,i}) under conditional independence.",
    "Multinomial Naive Bayes": "Computes P(y|x) ∝ P(y)∏ᵢ θ_{y,i}^{xᵢ} with Laplace smoothing α for non-negative count/frequency vectors.",
    "Bernoulli Naive Bayes": "Models binary indicators xᵢ ∈ {0,1} via P(y|x) ∝ P(y)∏ᵢ p_{y,i}^{xᵢ}(1−p_{y,i})^{1−xᵢ}.",
    "Gradient Boosting": "Stage-wise additive model Fₘ(x) = Fₘ₋₁(x) + η·hₘ(x) where tree hₘ fits the negative loss gradient.",
    "AdaBoost": "Reweights misclassified samples exponentially each round and combines weak learners by weighted vote based on accuracy.",
    "Extra Trees": "Same variance-reduction idea as Random Forest, but picks split thresholds uniformly at random instead of optimizing them.",
    "Bagging Classifier": "Averages votes of M estimators each trained on an independent bootstrap sample drawn with replacement.",
    "Voting Classifier": "Hard voting: mode(ŷ₁, ..., ŷₘ). Soft voting: argmax_k (1/M) Σ Pₘ(y=k|x).",
    "Stacking Classifier": "Trains a meta-classifier g(z) on cross-validated out-of-fold predictions z = [f₁(x), ..., fₘ(x)] to avoid overfitting the meta-layer.",
    "XGBoost": "Second-order Taylor expansion of regularized loss Σl(yᵢ,ŷᵢ) + Σ[γT + ½λ‖w‖²] guiding exact/histogram tree splits.",
    # Regression
    "Linear Regression": "Ordinary Least Squares minimizes ‖y − Xβ‖₂² (closed form β = (XᵀX)⁻¹Xᵀy when full rank).",
    "Polynomial Regression": "Maps x → [1, x, x², ..., xᵈ] (plus interactions) and solves linear least squares in the expanded basis.",
    "Ridge Regression": "Adds L2 penalty: min ‖y − Xβ‖₂² + α‖β‖₂², shrinking collinear weights smoothly toward zero.",
    "Lasso Regression": "Adds L1 penalty: min (1/2n)‖y − Xβ‖₂² + α‖β‖₁, creating corners at zero that perform sparse selection.",
    "ElasticNet": "Combines L1 & L2 penalties: α·l1_ratio·‖β‖₁ + 0.5·α·(1−l1_ratio)·‖β‖₂².",
    "KNN Regressor": "Outputs uniform or inverse-distance weighted mean of the K nearest training targets.",
    "Decision Tree Regressor": "Splits space into axis-aligned boxes predicting each leaf's sample mean (MSE) or median (MAE).",
    "Random Forest Regressor": "Averages predictions of B decorrelated regression trees to reduce variance.",
    "SVR": "Minimizes ½‖w‖² + CΣ(ξᵢ + ξᵢ*) ignoring errors inside the ±ε tube.",
    "Gradient Boosting Regressor": "Iteratively adds shallow trees fitting residual errors rᵢ = yᵢ − Fₘ₋₁(xᵢ) scaled by learning_rate η.",
    "AdaBoost Regressor": "Sequentially reweights high-error samples and aggregates weak regressors via weighted median.",
    "Extra Trees Regressor": "Averages trees trained with randomized split thresholds for fast variance reduction.",
    "Bagging Regressor": "Averages independent base regressors fitted on bootstrap row resamples.",
    "Voting Regressor": "Outputs the arithmetic mean ŷ = (1/M) Σ fₘ(x) across diverse base regressors.",
    "XGBoost Regressor": "Regularized second-order gradient boosted regression trees optimizing squared error.",
    # Clustering
    "K-Means": "Minimizes within-cluster sum of squares (inertia) Σₖ Σ_{x∈Cₖ} ‖x − μₖ‖² via Lloyd's alternating updates.",
    "DBSCAN": "Defines ε-neighborhood density; core points with ≥ min_samples neighbors seed connected clusters; isolated points are labeled −1.",
    "Agglomerative Clustering": "Iteratively merges closest cluster pairs using ward (variance increase), complete, average, or single linkage.",
    "Hierarchical Clustering": "Builds the full binary merge tree (linkage matrix Z) encoding distance at every merge step.",
    # Dimensionality Reduction
    "PCA": "Finds orthogonal eigenvectors of covariance matrix (1/n)XᵀX maximizing projected variance via SVD.",
    "t-SNE": "Minimizes KL(P‖Q) between high-dimensional Gaussian affinities P and low-dimensional Student-t affinities Q.",
    "Truncated SVD": "Low-rank approximation X ≈ UₖΣₖVₖᵀ without mean-centering (safe for sparse/uncentered matrices).",
}

REAL_WORLD_USES: Dict[str, str] = {
    "Logistic Regression": "Spam detection, credit default scoring, medical triage baselines.",
    "K-Nearest Neighbors": "Simple recommendation baselines, anomaly lookup, small-scale pattern matching.",
    "Support Vector Machine": "Text classification, bioinformatics gene expression, image features.",
    "Decision Tree": "Business rule extraction, loan approval explainability, clinical decision charts.",
    "Random Forest": "Customer churn, fraud detection, tabular Kaggle-style classification.",
    "Gaussian Naive Bayes": "Real-time lightweight baselines, sensor classification with continuous readings.",
    "Multinomial Naive Bayes": "Document categorization, sentiment/topic baselines on word counts or TF-IDF.",
    "Bernoulli Naive Bayes": "Short-text presence/absence filtering, binary click/event flags.",
    "Gradient Boosting": "Credit risk, click-through rate prediction, high-accuracy tabular tasks.",
    "AdaBoost": "Classic face detection cascades and clean tabular classification.",
    "Extra Trees": "Noisy continuous sensor/tabular datasets needing fast ensemble baselines.",
    "Bagging Classifier": "Stabilizing unstable trees or small-sample classifiers.",
    "Voting Classifier": "Combining diverse model families in production risk ensembles.",
    "Stacking Classifier": "Model competitions and multi-family tabular systems.",
    "XGBoost": "Structured finance, retail forecasting, and high-stakes tabular classification.",
    "Linear Regression": "Baseline price/demand modeling, trend analysis, elasticity estimates.",
    "Polynomial Regression": "Physical/engineering curves, dose-response modeling on few inputs.",
    "Ridge Regression": "Multicollinear economic indicators, wide gene/feature regression.",
    "Lasso Regression": "Sparse biomarker discovery, selecting key linear drivers.",
    "ElasticNet": "Correlated financial/genomic factor regression.",
    "KNN Regressor": "Localized spatial pricing (e.g., nearby property valuation).",
    "Decision Tree Regressor": "Interpretable pricing bands and threshold-based KPI rules.",
    "Random Forest Regressor": "House valuation, energy demand, tabular forecasting.",
    "SVR": "Small-to-medium calibration curves, chemical property prediction.",
    "Gradient Boosting Regressor": "ETA prediction, sales forecasting, insurance claim severity.",
    "AdaBoost Regressor": "Clean medium-scale regression with shallow weak trees.",
    "Extra Trees Regressor": "Fast nonlinear tabular regression baselines.",
    "Bagging Regressor": "Reducing variance of noisy single-tree regressors.",
    "Voting Regressor": "Blending linear extrapolation with nonlinear tree accuracy.",
    "XGBoost Regressor": "Large-scale structured regression and forecasting.",
    "K-Means": "Customer segmentation, color quantization, document grouping.",
    "DBSCAN": "Geospatial hotspot detection, noisy outlier discovery, non-convex clusters.",
    "Agglomerative Clustering": "Taxonomy building, gene clustering, small cohort grouping.",
    "Hierarchical Clustering": "Phylogenetic trees, nested product categories, dendrogram exploration.",
    "PCA": "Data compression, collinearity removal, 2D/3D exploratory visualization.",
    "t-SNE": "Visualizing embeddings, image/digit clusters, single-cell biology maps.",
    "Truncated SVD": "Latent Semantic Analysis (LSA) on sparse text/TF-IDF matrices.",
}

COMMON_MISTAKES: Dict[str, str] = {
    "Logistic Regression": "Forgetting feature scaling or misreading correlated coefficients as causal.",
    "K-Nearest Neighbors": "Skipping scaling (large-unit columns dominate distance) or keeping noisy features.",
    "Support Vector Machine": "Running RBF kernel on unscaled data or massive datasets without tuning C/gamma.",
    "Decision Tree": "Leaving max_depth unlimited on noisy data and overfitting training points.",
    "Random Forest": "Treating impurity importance as unbiased causal truth on high-cardinality columns.",
    "Gaussian Naive Bayes": "Using it on strongly correlated or heavily skewed features expecting calibrated probabilities.",
    "Multinomial Naive Bayes": "Passing negative features (e.g. StandardScaler output) — use non-negative inputs or MinMaxScaler.",
    "Bernoulli Naive Bayes": "Ignoring the binarize threshold on continuous data.",
    "Gradient Boosting": "Setting learning_rate too high or ignoring validation overfitting curves.",
    "AdaBoost": "Applying to noisy targets with severe outliers that dominate sample weights.",
    "Extra Trees": "Expecting extrapolation beyond training targets (regression) or single-tree interpretability.",
    "Bagging Classifier": "Bagging already low-variance linear models expecting large accuracy jumps.",
    "Voting Classifier": "Trying to request ROC/PR curves when using hard voting (no probabilities).",
    "Stacking Classifier": "Using too many CV folds on tiny classes or fitting meta-learners on in-sample predictions.",
    "XGBoost": "Treating it as universally superior without tuning or proper baseline comparisons.",
}

SELECTION_GUIDE_ROWS: List[Dict[str, str]] = [
    {"Scenario": "Fast, interpretable classification baseline", "Recommended Starting Point": "Logistic Regression", "Key Preprocessing": "StandardScaler + OneHotEncoder"},
    {"Scenario": "Strong general-purpose tabular classification", "Recommended Starting Point": "Random Forest / Gradient Boosting", "Key Preprocessing": "Imputation + encoding (scaling optional)"},
    {"Scenario": "Text / word count frequencies (non-negative)", "Recommended Starting Point": "Multinomial Naive Bayes", "Key Preprocessing": "Keep non-negative counts / MinMaxScaler"},
    {"Scenario": "Small-to-medium nonlinear margins", "Recommended Starting Point": "Support Vector Machine (RBF)", "Key Preprocessing": "StandardScaler required"},
    {"Scenario": "Interpretable linear regression w/ collinearity", "Recommended Starting Point": "Ridge Regression / ElasticNet", "Key Preprocessing": "StandardScaler required"},
    {"Scenario": "Sparse linear feature selection", "Recommended Starting Point": "Lasso Regression", "Key Preprocessing": "StandardScaler required"},
    {"Scenario": "Nonlinear tabular regression (no extrapolation)", "Recommended Starting Point": "Random Forest / Gradient Boosting Regressor", "Key Preprocessing": "Imputation + encoding (scaling optional)"},
    {"Scenario": "Spherical, similarly sized clusters", "Recommended Starting Point": "K-Means (+ Elbow/Silhouette)", "Key Preprocessing": "StandardScaler required"},
    {"Scenario": "Non-convex clusters or noisy outliers", "Recommended Starting Point": "DBSCAN", "Key Preprocessing": "StandardScaler required"},
    {"Scenario": "Choosing cluster count visually via merges", "Recommended Starting Point": "Hierarchical Clustering (Dendrogram)", "Key Preprocessing": "StandardScaler required"},
    {"Scenario": "Linear compression & variance explanation", "Recommended Starting Point": "PCA (or Truncated SVD for sparse)", "Key Preprocessing": "StandardScaler for PCA"},
    {"Scenario": "Nonlinear 2D/3D visual cluster inspection", "Recommended Starting Point": "t-SNE (max_iter ≥ 300)", "Key Preprocessing": "StandardScaler; visual use only"},
]


def get_all_learning_categories() -> Dict[str, List[str]]:
    return {
        "Classification": list(CLASSIFICATION_REGISTRY.keys()),
        "Regression": list(REGRESSION_REGISTRY.keys()),
        "Clustering": list(CLUSTERING_INFO.keys()),
        "Dimensionality Reduction": list(DR_INFO.keys()),
        "Ensemble Concepts": list(ENSEMBLE_CONCEPTS.keys()),
    }


def get_algorithm_guide(category: str, name: str) -> Dict[str, object]:
    """Return accurate, unified educational guide derived from the actual code registries."""
    if category == "Classification":
        m = CLASSIFICATION_REGISTRY[name]
        return {
            "name": name,
            "summary": m.short_desc,
            "how_it_works": m.how_it_works,
            "math": MATH_INTUITION.get(name, ""),
            "when_to_use": m.when_to_use,
            "when_to_avoid": m.when_to_avoid,
            "real_world": REAL_WORLD_USES.get(name, ""),
            "assumptions": m.assumptions,
            "pros": m.pros,
            "cons": m.cons,
            "scaling": m.recommended_scaler,
            "common_mistake": COMMON_MISTAKES.get(name, "Always verify generalization on a held-out test split."),
            "code": f"{m.import_stmt}\n\n{m.example_code}",
            "viz_tip": "Inspect Confusion Matrix, ROC/PR curves, Feature Importance, and 2D Decision Boundaries.",
        }
    if category == "Regression":
        m = REGRESSION_REGISTRY[name]
        return {
            "name": name,
            "summary": m.short_desc,
            "how_it_works": m.how_it_works,
            "math": MATH_INTUITION.get(name, ""),
            "when_to_use": m.when_to_use,
            "when_to_avoid": m.when_to_avoid,
            "real_world": REAL_WORLD_USES.get(name, ""),
            "assumptions": m.assumptions,
            "pros": m.pros,
            "cons": m.cons,
            "scaling": m.recommended_scaler,
            "common_mistake": COMMON_MISTAKES.get(name, "Check residual plots for bias or heteroscedasticity, not just R²."),
            "code": f"{m.import_stmt}\n\n{m.example_code}",
            "viz_tip": "Inspect Actual vs Predicted (diagonal y = x), Residual Plot (random around 0), and Residual Distribution.",
        }
    if category == "Clustering":
        d = CLUSTERING_INFO[name]
        return {
            "name": name,
            "summary": d["short"],
            "how_it_works": d["how"],
            "math": MATH_INTUITION.get(name, ""),
            "when_to_use": d["when"],
            "when_to_avoid": d["avoid"],
            "real_world": REAL_WORLD_USES.get(name, ""),
            "assumptions": "Features are meaningfully comparable under the chosen distance/density metric.",
            "pros": ["Works strictly without ground-truth labels", "Reveals latent structure"],
            "cons": ["Sensitive to scaling and hyperparameter choice", "No single ground-truth accuracy metric"],
            "scaling": "standard",
            "common_mistake": "Skipping feature scaling or evaluating unlabeled clusters with supervised metrics like accuracy.",
            "code": d["code"],
            "viz_tip": "Inspect Cluster Scatter Plot, Elbow/Silhouette curves (K-Means), and Dendrogram merge heights (Hierarchical).",
        }
    if category == "Dimensionality Reduction":
        d = DR_INFO[name]
        return {
            "name": name,
            "summary": d["short"],
            "how_it_works": d["how"],
            "math": MATH_INTUITION.get(name, ""),
            "when_to_use": d["when"],
            "when_to_avoid": d["avoid"],
            "real_world": REAL_WORLD_USES.get(name, ""),
            "assumptions": "PCA/SVD assume linear subspace variance captures key structure; t-SNE focuses on local neighborhoods.",
            "pros": ["Simplifies high-dimensional visualization", "Highlights redundancy and outliers"],
            "cons": ["Incurs information loss when discarding dimensions"],
            "scaling": "standard (PCA/t-SNE) or none (sparse SVD)",
            "common_mistake": "Over-interpreting global distances in t-SNE or assuming a 2D plot shows 100% of original variance.",
            "code": d["code"],
            "viz_tip": "Always inspect cumulative explained variance (%) alongside 2D/3D scatter projections for PCA/SVD.",
        }
    # Ensemble Concepts
    desc = ENSEMBLE_CONCEPTS[name]
    return {
        "name": name,
        "summary": desc,
        "how_it_works": desc,
        "math": "Variance drops when averaging diverse estimators; boosting reduces bias iteratively via weighted weak learners.",
        "when_to_use": "When single models suffer from high variance (bagging/voting) or systematic bias (boosting/stacking).",
        "when_to_avoid": "When a simple interpretable model already meets your accuracy and latency goals.",
        "real_world": "Fraud detection, credit scoring, forecasting, and competitive tabular ML.",
        "assumptions": "Component models are individually stronger than random guessing and make partially uncorrelated errors.",
        "pros": ["Often improves generalization over single models"],
        "cons": ["Higher compute cost and reduced interpretability"],
        "scaling": "Depends on base estimators",
        "common_mistake": "Assuming an ensemble always beats the best single base estimator without benchmarking on the same split.",
        "code": "from sklearn.ensemble import VotingClassifier, StackingClassifier, BaggingClassifier",
        "viz_tip": "Compare ensemble metrics directly against each individual base model in the Ensemble Learning Playground.",
    }
