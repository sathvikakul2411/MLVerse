"""Reusable Classification Model Factory & Educational Metadata (Phase 4).

Implements all 15 classification algorithms using actual Scikit-learn models,
with XGBoost supported as an optional dependency with graceful fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from utils.constants import RANDOM_STATE
from utils.helpers import is_package_available


def is_xgboost_available() -> bool:
    """Return True only when the optional xgboost package can be imported."""
    return is_package_available("xgboost")


@dataclass(frozen=True)
class ClassifierMeta:
    """Educational metadata and pipeline hints for a classification algorithm."""

    name: str
    short_desc: str
    how_it_works: str
    when_to_use: str
    when_to_avoid: str
    pros: List[str]
    cons: List[str]
    assumptions: str
    needs_scaling: bool
    requires_non_negative: bool
    recommended_scaler: str
    supports_proba: bool
    native_importance: str  # "coef" | "tree" | "none"
    import_stmt: str
    example_code: str
    optional_dependency: Optional[str] = None
    default_params: Dict[str, Any] = field(default_factory=dict)


CLASSIFICATION_REGISTRY: Dict[str, ClassifierMeta] = {
    "Logistic Regression": ClassifierMeta(
        name="Logistic Regression",
        short_desc="Linear classifier modeling class probabilities via the sigmoid/softmax function.",
        how_it_works="Computes a weighted linear sum of input features and maps it through a logistic (binary) or softmax (multiclass) function, trained by minimizing regularized log-loss.",
        when_to_use="Linearly separable or high-dimensional tabular data, fast baselines, and cases needing calibrated probabilities and interpretable coefficients.",
        when_to_avoid="Highly nonlinear decision boundaries without feature engineering, or strong unaddressed multicollinearity.",
        pros=["Fast and interpretable", "Outputs well-calibrated probabilities", "Works well with L1/L2 regularization"],
        cons=["Assumes linear log-odds boundary", "Sensitive to feature scaling and outliers"],
        assumptions="Linear relationship between features and log-odds; minimal multicollinearity; independent observations.",
        needs_scaling=True,
        requires_non_negative=False,
        recommended_scaler="standard",
        supports_proba=True,
        native_importance="coef",
        import_stmt="from sklearn.linear_model import LogisticRegression",
        example_code="model = LogisticRegression(C=1.0, max_iter=1000)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"C": 1.0, "max_iter": 1000},
    ),
    "K-Nearest Neighbors": ClassifierMeta(
        name="K-Nearest Neighbors",
        short_desc="Instance-based learner predicting the majority label of the K closest training points.",
        how_it_works="Stores the training set and classifies each query sample by computing distances (Euclidean or Manhattan) and taking a uniform or distance-weighted majority vote among the K nearest neighbors.",
        when_to_use="Small-to-medium datasets with meaningful local geometry and clean, scaled numerical features.",
        when_to_avoid="High-dimensional sparse data (curse of dimensionality), very large datasets, or unscaled features.",
        pros=["No parametric assumptions", "Simple and intuitive", "Naturally handles multiclass"],
        cons=["Slow prediction on large datasets", "Very sensitive to scaling and noisy features"],
        assumptions="Similar points in feature space share similar class labels.",
        needs_scaling=True,
        requires_non_negative=False,
        recommended_scaler="standard",
        supports_proba=True,
        native_importance="none",
        import_stmt="from sklearn.neighbors import KNeighborsClassifier",
        example_code="model = KNeighborsClassifier(n_neighbors=5, weights='uniform')\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"n_neighbors": 5, "weights": "uniform", "metric": "minkowski"},
    ),
    "Support Vector Machine": ClassifierMeta(
        name="Support Vector Machine",
        short_desc="Maximum-margin classifier using linear or kernel functions (RBF, Poly, Sigmoid).",
        how_it_works="Finds the separating hyperplane that maximizes the margin between classes; kernel tricks project inputs into higher dimensions for nonlinear separation.",
        when_to_use="Medium-sized datasets with clear margins, complex nonlinear boundaries (RBF kernel), or high feature-to-sample ratios.",
        when_to_avoid="Very large datasets (O(n²–n³) scaling) or noisy overlapping labels without tuning C and gamma.",
        pros=["Strong generalization in high dimensions", "Flexible kernel choices", "Effective with clear margins"],
        cons=["Sensitive to feature scaling and hyperparameters", "Slow on large datasets", "Probability estimation adds overhead"],
        assumptions="Classes are separable in the original or kernel-transformed space.",
        needs_scaling=True,
        requires_non_negative=False,
        recommended_scaler="standard",
        supports_proba=True,
        native_importance="none",
        import_stmt="from sklearn.svm import SVC",
        example_code="model = SVC(C=1.0, kernel='rbf', probability=True)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"C": 1.0, "kernel": "rbf", "gamma": "scale"},
    ),
    "Decision Tree": ClassifierMeta(
        name="Decision Tree",
        short_desc="Rule-based tree classifier recursively splitting features to maximize class purity.",
        how_it_works="Chooses axis-aligned feature thresholds that minimize impurity (Gini or Entropy) at each node until reaching a stopping condition.",
        when_to_use="Interpretable rules, mixed nonlinear patterns, and fast exploratory modeling without scaling.",
        when_to_avoid="Unpruned trees on small or noisy datasets where they memorize training data easily.",
        pros=["No feature scaling required", "Very interpretable", "Captures nonlinear interactions"],
        cons=["Prone to overfitting", "High variance (small data changes alter the tree)"],
        assumptions="Decision boundaries can be approximated by axis-aligned splits.",
        needs_scaling=False,
        requires_non_negative=False,
        recommended_scaler="none",
        supports_proba=True,
        native_importance="tree",
        import_stmt="from sklearn.tree import DecisionTreeClassifier",
        example_code="model = DecisionTreeClassifier(max_depth=5, criterion='gini', random_state=42)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"max_depth": 5, "criterion": "gini", "min_samples_split": 2},
    ),
    "Random Forest": ClassifierMeta(
        name="Random Forest",
        short_desc="Bagged ensemble of decorrelated decision trees trained on bootstrap samples.",
        how_it_works="Builds many trees on random bootstrap row samples and random feature subsets at each split, averaging class probabilities across all trees.",
        when_to_use="General-purpose tabular classification needing strong accuracy, nonlinear modeling, and low overfitting risk.",
        when_to_avoid="Ultra-low-latency inference or strict requirement for a single human-readable rule set.",
        pros=["Strong out-of-the-box accuracy", "No scaling required", "Robust to outliers and noise"],
        cons=["Less interpretable than a single tree", "Larger memory footprint", "Impurity importance favors high cardinality"],
        assumptions="Ensemble variance reduction holds across sufficiently diverse trees.",
        needs_scaling=False,
        requires_non_negative=False,
        recommended_scaler="none",
        supports_proba=True,
        native_importance="tree",
        import_stmt="from sklearn.ensemble import RandomForestClassifier",
        example_code="model = RandomForestClassifier(n_estimators=100, random_state=42)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"n_estimators": 100, "max_depth": 10, "criterion": "gini"},
    ),
    "Gaussian Naive Bayes": ClassifierMeta(
        name="Gaussian Naive Bayes",
        short_desc="Probabilistic Bayes classifier modeling continuous features with Gaussian distributions.",
        how_it_works="Estimates class priors and per-class feature mean/variance, predicting the class maximizing posterior probability under conditional independence.",
        when_to_use="Fast probabilistic baselines on small or continuous numerical datasets.",
        when_to_avoid="Strongly correlated features or severely non-Gaussian skewed distributions.",
        pros=["Extremely fast", "Works well with small datasets", "No scaling required"],
        cons=["Strong independence assumption", "Probability outputs can be overconfident"],
        assumptions="Features are conditionally independent given the class and follow Gaussian distributions.",
        needs_scaling=False,
        requires_non_negative=False,
        recommended_scaler="none",
        supports_proba=True,
        native_importance="none",
        import_stmt="from sklearn.naive_bayes import GaussianNB",
        example_code="model = GaussianNB(var_smoothing=1e-9)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"var_smoothing": 1e-9},
    ),
    "Multinomial Naive Bayes": ClassifierMeta(
        name="Multinomial Naive Bayes",
        short_desc="Probabilistic Bayes classifier designed for non-negative count/frequency features.",
        how_it_works="Models feature likelihoods using multinomial distributions per class; requires strictly non-negative feature values.",
        when_to_use="Text counts, TF-IDF vectors, or non-negative discrete frequency data.",
        when_to_avoid="Continuous datasets containing negative values (unless rescaled with MinMaxScaler).",
        pros=["Very fast and scalable", "Strong baseline for count/text data"],
        cons=["Requires strictly non-negative features", "Assumes feature independence"],
        assumptions="Non-negative counts generated from class-conditional multinomial distributions.",
        needs_scaling=False,
        requires_non_negative=True,
        recommended_scaler="minmax",
        supports_proba=True,
        native_importance="none",
        import_stmt="from sklearn.naive_bayes import MultinomialNB",
        example_code="model = MultinomialNB(alpha=1.0)\nmodel.fit(X_train_nonneg, y_train)\ny_pred = model.predict(X_test_nonneg)",
        default_params={"alpha": 1.0},
    ),
    "Bernoulli Naive Bayes": ClassifierMeta(
        name="Bernoulli Naive Bayes",
        short_desc="Probabilistic Bayes classifier operating on binary/binarized feature indicators.",
        how_it_works="Binarizes features around a threshold and models presence/absence probabilities per class using Bernoulli distributions.",
        when_to_use="Binary indicator features or short text presence/absence matrices.",
        when_to_avoid="Continuous features where exact magnitude (not just above/below threshold) matters.",
        pros=["Fast on sparse binary data", "Explicitly penalizes feature absence"],
        cons=["Loses magnitude information on continuous features", "Assumes conditional independence"],
        assumptions="Conditionally independent binary features.",
        needs_scaling=True,
        requires_non_negative=False,
        recommended_scaler="standard",
        supports_proba=True,
        native_importance="none",
        import_stmt="from sklearn.naive_bayes import BernoulliNB",
        example_code="model = BernoulliNB(alpha=1.0, binarize=0.0)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"alpha": 1.0, "binarize": 0.0},
    ),
    "Gradient Boosting": ClassifierMeta(
        name="Gradient Boosting",
        short_desc="Sequential boosting ensemble fitting shallow trees to minimize log-loss gradients.",
        how_it_works="Adds weak trees one at a time, where each new tree predicts the negative gradient (pseudo-residuals) of the loss function scaled by learning_rate.",
        when_to_use="Structured tabular problems seeking high predictive accuracy with modest dataset sizes.",
        when_to_avoid="Very noisy labels without careful regularization or extremely large real-time training loops.",
        pros=["High accuracy on tabular data", "Flexible loss optimization", "No scaling required"],
        cons=["Slower sequential training", "Sensitive to overfitting if learning_rate/depth are too large"],
        assumptions="Target signal can be approximated additively by shallow trees.",
        needs_scaling=False,
        requires_non_negative=False,
        recommended_scaler="none",
        supports_proba=True,
        native_importance="tree",
        import_stmt="from sklearn.ensemble import GradientBoostingClassifier",
        example_code="model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
    ),
    "AdaBoost": ClassifierMeta(
        name="AdaBoost",
        short_desc="Adaptive boosting ensemble that upweights misclassified samples across rounds.",
        how_it_works="Trains sequential weak learners (shallow trees) while increasing weights on misclassified points so later learners focus on harder cases.",
        when_to_use="Relatively clean tabular data benefiting from boosted decision stumps.",
        when_to_avoid="Datasets with heavy label noise or extreme outliers, which receive escalating weights.",
        pros=["Simple boosting mechanism", "No scaling required", "Strong on clean datasets"],
        cons=["Sensitive to noisy labels and outliers"],
        assumptions="Weak learners consistently perform slightly better than random guessing.",
        needs_scaling=False,
        requires_non_negative=False,
        recommended_scaler="none",
        supports_proba=True,
        native_importance="tree",
        import_stmt="from sklearn.ensemble import AdaBoostClassifier",
        example_code="model = AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=42)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"n_estimators": 50, "learning_rate": 1.0},
    ),
    "Extra Trees": ClassifierMeta(
        name="Extra Trees",
        short_desc="Extremely Randomized Trees ensemble using random split thresholds.",
        how_it_works="Similar to Random Forest, but selects random split thresholds per candidate feature instead of searching for optimal splits, further reducing variance.",
        when_to_use="Fast variance-reduced ensembles on noisy continuous features.",
        when_to_avoid="Small datasets where slightly higher bias from random thresholds hurts.",
        pros=["Faster than Random Forest", "Often lowers variance further", "No scaling required"],
        cons=["Slightly higher bias per tree", "Less interpretable"],
        assumptions="Randomly chosen splits still separate class regions effectively in aggregate.",
        needs_scaling=False,
        requires_non_negative=False,
        recommended_scaler="none",
        supports_proba=True,
        native_importance="tree",
        import_stmt="from sklearn.ensemble import ExtraTreesClassifier",
        example_code="model = ExtraTreesClassifier(n_estimators=100, random_state=42)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"n_estimators": 100, "max_depth": 12, "criterion": "gini"},
    ),
    "Bagging Classifier": ClassifierMeta(
        name="Bagging Classifier",
        short_desc="Bootstrap Aggregating meta-ensemble training base estimators on random row subsets.",
        how_it_works="Draws bootstrap samples (with replacement) to train independent copies of a base classifier (Decision Tree, KNN, or Logistic Regression) and aggregates votes.",
        when_to_use="Reducing variance of unstable learners such as unpruned decision trees.",
        when_to_avoid="Low-variance linear models where bagging adds compute without major gain.",
        pros=["Flexible base estimator choice", "Reduces variance effectively", "Parallelizable"],
        cons=["Less interpretable", "Multiple copies increase memory usage"],
        assumptions="Bootstrap resamples approximate the underlying data distribution.",
        needs_scaling=True,
        requires_non_negative=False,
        recommended_scaler="standard",
        supports_proba=True,
        native_importance="none",
        import_stmt="from sklearn.ensemble import BaggingClassifier",
        example_code="model = BaggingClassifier(n_estimators=30, max_samples=0.8, random_state=42)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"n_estimators": 30, "max_samples": 0.8, "base_estimator": "Decision Tree"},
    ),
    "Voting Classifier": ClassifierMeta(
        name="Voting Classifier",
        short_desc="Combines diverse classifiers via hard (majority label) or soft (probability average) voting.",
        how_it_works="Trains Logistic Regression, Random Forest, and SVC (or chosen subset) independently and merges their predictions using hard or soft voting.",
        when_to_use="When diverse model families make complementary errors on the same dataset.",
        when_to_avoid="When all base models are weak or strongly correlated.",
        pros=["Combines complementary inductive biases", "Soft voting leverages confidence scores"],
        cons=["Slower to train and maintain", "Hard voting has no probability outputs"],
        assumptions="Base classifiers are sufficiently accurate and diverse.",
        needs_scaling=True,
        requires_non_negative=False,
        recommended_scaler="standard",
        supports_proba=True,
        native_importance="none",
        import_stmt="from sklearn.ensemble import VotingClassifier",
        example_code="model = VotingClassifier(estimators=[('lr', lr), ('rf', rf), ('svc', svc)], voting='soft')\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"voting": "soft", "base_models": ["Logistic Regression", "Random Forest", "SVM"]},
    ),
    "Stacking Classifier": ClassifierMeta(
        name="Stacking Classifier",
        short_desc="Meta-learning ensemble feeding out-of-fold base predictions into a final classifier.",
        how_it_works="Generates out-of-fold predictions from diverse base estimators using internal cross-validation and trains a Logistic Regression meta-learner on top.",
        when_to_use="Squeezing extra accuracy from heterogeneous models on medium/large datasets.",
        when_to_avoid="Tiny datasets where internal CV folds become unstable or overfit.",
        pros=["Learns optimal weighting across models", "Combines linear & nonlinear learners"],
        cons=["Higher training time", "More complex debugging and interpretation"],
        assumptions="Sufficient samples per class to produce reliable out-of-fold predictions.",
        needs_scaling=True,
        requires_non_negative=False,
        recommended_scaler="standard",
        supports_proba=True,
        native_importance="none",
        import_stmt="from sklearn.ensemble import StackingClassifier",
        example_code="model = StackingClassifier(estimators=[('lr', lr), ('rf', rf)], final_estimator=LogisticRegression())\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"cv": 3, "base_models": ["Logistic Regression", "Random Forest", "KNN"]},
    ),
    "XGBoost": ClassifierMeta(
        name="XGBoost",
        short_desc="Extreme Gradient Boosting (optional library) with regularized second-order trees.",
        how_it_works="Uses first- and second-order gradient statistics, L1/L2 leaf regularization, and histogram splitting for high-speed gradient boosting.",
        when_to_use="Competitive tabular ML when the optional xgboost package is installed.",
        when_to_avoid="When xgboost is not installed in the environment (use Gradient Boosting as fallback).",
        pros=["Strong accuracy and speed", "Built-in L1/L2 regularization", "Handles complex interactions"],
        cons=["Optional external dependency", "Requires tuning to prevent overfitting"],
        assumptions="Structured tabular signal modeled by regularized additive trees.",
        needs_scaling=False,
        requires_non_negative=False,
        recommended_scaler="none",
        supports_proba=True,
        native_importance="tree",
        import_stmt="from xgboost import XGBClassifier",
        example_code="model = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, eval_metric='logloss')\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        optional_dependency="xgboost",
        default_params={"n_estimators": 100, "learning_rate": 0.1, "max_depth": 4},
    ),
}

ALL_CLASSIFIER_NAMES: List[str] = list(CLASSIFICATION_REGISTRY.keys())


def _build_base_member(name: str, random_state: int) -> Any:
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, random_state=random_state)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=60, random_state=random_state, n_jobs=-1)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=5)
    if name == "SVM":
        return SVC(kernel="rbf", probability=True, random_state=random_state)
    if name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=6, random_state=random_state)
    if name == "Gaussian Naive Bayes":
        return GaussianNB()
    return DecisionTreeClassifier(max_depth=6, random_state=random_state)


def build_classifier(
    algorithm: str,
    params: Optional[Dict[str, Any]] = None,
    random_state: int = RANDOM_STATE,
    min_class_count: int = 5,
) -> Any:
    """Instantiate a real Scikit-learn (or optional XGBoost) classifier."""
    if algorithm not in CLASSIFICATION_REGISTRY:
        raise ValueError(f"Unsupported classification algorithm: '{algorithm}'.")

    meta = CLASSIFICATION_REGISTRY[algorithm]
    cfg = dict(meta.default_params)
    if params:
        cfg.update(params)

    if algorithm == "Logistic Regression":
        return LogisticRegression(
            C=float(cfg.get("C", 1.0)),
            max_iter=int(cfg.get("max_iter", 1000)),
            random_state=random_state,
        )

    if algorithm == "K-Nearest Neighbors":
        return KNeighborsClassifier(
            n_neighbors=int(cfg.get("n_neighbors", 5)),
            weights=str(cfg.get("weights", "uniform")),
            metric=str(cfg.get("metric", "minkowski")),
        )

    if algorithm == "Support Vector Machine":
        return SVC(
            C=float(cfg.get("C", 1.0)),
            kernel=str(cfg.get("kernel", "rbf")),
            gamma=cfg.get("gamma", "scale"),
            probability=True,
            random_state=random_state,
        )

    if algorithm == "Decision Tree":
        max_d = cfg.get("max_depth", 5)
        max_d = None if (max_d is None or int(max_d) <= 0) else int(max_d)
        return DecisionTreeClassifier(
            max_depth=max_d,
            criterion=str(cfg.get("criterion", "gini")),
            min_samples_split=max(2, int(cfg.get("min_samples_split", 2))),
            random_state=random_state,
        )

    if algorithm == "Random Forest":
        max_d = cfg.get("max_depth", 10)
        max_d = None if (max_d is None or int(max_d) <= 0) else int(max_d)
        return RandomForestClassifier(
            n_estimators=int(cfg.get("n_estimators", 100)),
            max_depth=max_d,
            criterion=str(cfg.get("criterion", "gini")),
            random_state=random_state,
            n_jobs=-1,
        )

    if algorithm == "Gaussian Naive Bayes":
        return GaussianNB(var_smoothing=float(cfg.get("var_smoothing", 1e-9)))

    if algorithm == "Multinomial Naive Bayes":
        return MultinomialNB(alpha=float(cfg.get("alpha", 1.0)))

    if algorithm == "Bernoulli Naive Bayes":
        return BernoulliNB(
            alpha=float(cfg.get("alpha", 1.0)),
            binarize=float(cfg.get("binarize", 0.0)),
        )

    if algorithm == "Gradient Boosting":
        return GradientBoostingClassifier(
            n_estimators=int(cfg.get("n_estimators", 100)),
            learning_rate=float(cfg.get("learning_rate", 0.1)),
            max_depth=int(cfg.get("max_depth", 3)),
            random_state=random_state,
        )

    if algorithm == "AdaBoost":
        return AdaBoostClassifier(
            n_estimators=int(cfg.get("n_estimators", 50)),
            learning_rate=float(cfg.get("learning_rate", 1.0)),
            random_state=random_state,
        )

    if algorithm == "Extra Trees":
        max_d = cfg.get("max_depth", 12)
        max_d = None if (max_d is None or int(max_d) <= 0) else int(max_d)
        return ExtraTreesClassifier(
            n_estimators=int(cfg.get("n_estimators", 100)),
            max_depth=max_d,
            criterion=str(cfg.get("criterion", "gini")),
            random_state=random_state,
            n_jobs=-1,
        )

    if algorithm == "Bagging Classifier":
        base_name = str(cfg.get("base_estimator", "Decision Tree"))
        base = _build_base_member(base_name, random_state)
        return BaggingClassifier(
            estimator=base,
            n_estimators=int(cfg.get("n_estimators", 30)),
            max_samples=float(cfg.get("max_samples", 0.8)),
            random_state=random_state,
            n_jobs=-1,
        )

    if algorithm == "Voting Classifier":
        base_models = list(cfg.get("base_models", ["Logistic Regression", "Random Forest", "SVM"]))
        if len(base_models) < 2:
            raise ValueError("Voting Classifier requires at least 2 base estimators.")
        estimators = [(f"m{i}_{m[:3].lower()}", _build_base_member(m, random_state)) for i, m in enumerate(base_models)]
        voting = str(cfg.get("voting", "soft"))
        return VotingClassifier(estimators=estimators, voting=voting)

    if algorithm == "Stacking Classifier":
        base_models = list(cfg.get("base_models", ["Logistic Regression", "Random Forest", "KNN"]))
        if len(base_models) < 2:
            raise ValueError("Stacking Classifier requires at least 2 base estimators.")
        safe_cv = max(2, min(int(cfg.get("cv", 3)), max(2, min_class_count)))
        if min_class_count < 2:
            raise ValueError("Stacking Classifier requires at least 2 samples per class in the training split.")
        estimators = [(f"m{i}_{m[:3].lower()}", _build_base_member(m, random_state)) for i, m in enumerate(base_models)]
        return StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=1000, random_state=random_state),
            cv=safe_cv,
            n_jobs=-1,
        )

    if algorithm == "XGBoost":
        if not is_xgboost_available():
            raise ImportError(
                "Optional dependency 'xgboost' is not installed in this environment. "
                "Install it with `pip install xgboost` or select Gradient Boosting instead."
            )
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=int(cfg.get("n_estimators", 100)),
            learning_rate=float(cfg.get("learning_rate", 0.1)),
            max_depth=int(cfg.get("max_depth", 4)),
            random_state=random_state,
            eval_metric="logloss",
        )

    raise ValueError(f"Unhandled classifier: '{algorithm}'.")
