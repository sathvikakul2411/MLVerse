"""Reusable Regression Model Factory & Educational Metadata (Phase 5).

Implements all 15 regression algorithms using actual Scikit-learn models,
with XGBoost supported as an optional dependency with graceful fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from core.model_factory import is_xgboost_available
from utils.constants import RANDOM_STATE


@dataclass(frozen=True)
class RegressorMeta:
    """Educational metadata and pipeline hints for a regression algorithm."""

    name: str
    short_desc: str
    how_it_works: str
    when_to_use: str
    when_to_avoid: str
    pros: List[str]
    cons: List[str]
    assumptions: str
    needs_scaling: bool
    recommended_scaler: str
    native_importance: str  # "coef" | "tree" | "none"
    import_stmt: str
    example_code: str
    optional_dependency: Optional[str] = None
    default_params: Dict[str, Any] = field(default_factory=dict)


REGRESSION_REGISTRY: Dict[str, RegressorMeta] = {
    "Linear Regression": RegressorMeta(
        name="Linear Regression",
        short_desc="Ordinary Least Squares fitting a linear hyperplane to minimize squared residuals.",
        how_it_works="Solves for coefficients β minimizing Σ(yᵢ − (β₀ + βᵀxᵢ))² across training observations.",
        when_to_use="Fast interpretable baselines when relationships between features and target are roughly additive and linear.",
        when_to_avoid="Strong nonlinearity, severe outliers, or heavily collinear features without regularization.",
        pros=["Very fast and exact", "Directly interpretable coefficients", "No hyperparameters required"],
        cons=["Sensitive to outliers", "Struggles with nonlinear patterns", "Unstable under multicollinearity"],
        assumptions="Linearity, independent errors, homoscedasticity (constant residual variance), minimal multicollinearity.",
        needs_scaling=True,
        recommended_scaler="standard",
        native_importance="coef",
        import_stmt="from sklearn.linear_model import LinearRegression",
        example_code="model = LinearRegression(fit_intercept=True)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"fit_intercept": True},
    ),
    "Polynomial Regression": RegressorMeta(
        name="Polynomial Regression",
        short_desc="Extends Linear Regression with polynomial and interaction terms up to degree d.",
        how_it_works="Expands features via PolynomialFeatures(degree=d) inside a Pipeline, then fits Ridge/Linear Regression on the expanded basis.",
        when_to_use="Smooth curved relationships on a small number of numerical features.",
        when_to_avoid="High-dimensional inputs (feature count explodes combinatorially) or high degrees that severely overfit.",
        pros=["Captures smooth nonlinear curves", "Linear in parameters (fast fit)"],
        cons=["Rapidly overfits at high degree", "Poor extrapolation outside training range", "Feature explosion with many inputs"],
        assumptions="True target function can be approximated locally by a low-degree polynomial.",
        needs_scaling=True,
        recommended_scaler="standard",
        native_importance="none",
        import_stmt="from sklearn.preprocessing import PolynomialFeatures\nfrom sklearn.linear_model import LinearRegression",
        example_code="model = make_pipeline(PolynomialFeatures(degree=2), LinearRegression())\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"degree": 2, "include_bias": False},
    ),
    "Ridge Regression": RegressorMeta(
        name="Ridge Regression",
        short_desc="L2-regularized linear regression shrinking large coefficients smoothly toward zero.",
        how_it_works="Minimizes squared residuals plus α‖β‖₂², reducing variance and stabilizing correlated feature weights.",
        when_to_use="Linear problems with multicollinearity or more features than samples.",
        when_to_avoid="When you need exact zero coefficients for sparse automatic feature elimination.",
        pros=["Handles multicollinearity cleanly", "Reduces overfitting vs OLS", "Stable closed-form solution"],
        cons=["Keeps all features (no sparsity)", "Requires feature scaling"],
        assumptions="Linear relationship; scaled inputs so L2 penalty applies equally.",
        needs_scaling=True,
        recommended_scaler="standard",
        native_importance="coef",
        import_stmt="from sklearn.linear_model import Ridge",
        example_code="model = Ridge(alpha=1.0)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"alpha": 1.0},
    ),
    "Lasso Regression": RegressorMeta(
        name="Lasso Regression",
        short_desc="L1-regularized linear regression performing embedded feature selection via exact zeros.",
        how_it_works="Minimizes squared residuals plus α‖β‖₁, driving weak feature coefficients to exact zero.",
        when_to_use="High-dimensional linear tasks where only a subset of features is truly informative.",
        when_to_avoid="Groups of highly correlated features where Lasso arbitrarily picks one and drops the rest.",
        pros=["Produces sparse, interpretable models", "Built-in feature selection"],
        cons=["Requires scaling", "Unstable among tightly correlated features"],
        assumptions="Sparse linear signal across scaled inputs.",
        needs_scaling=True,
        recommended_scaler="standard",
        native_importance="coef",
        import_stmt="from sklearn.linear_model import Lasso",
        example_code="model = Lasso(alpha=0.1, max_iter=5000)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"alpha": 0.1, "max_iter": 5000},
    ),
    "ElasticNet": RegressorMeta(
        name="ElasticNet",
        short_desc="Combines L1 (Lasso) and L2 (Ridge) penalties controlled by l1_ratio.",
        how_it_works="Minimizes squared residuals plus α·l1_ratio·‖β‖₁ + 0.5·α·(1−l1_ratio)·‖β‖₂².",
        when_to_use="High-dimensional regression with correlated feature groups needing both sparsity and stability.",
        when_to_avoid="Simple low-dimensional tasks where Ridge or OLS suffices.",
        pros=["Balanced sparsity and grouping stability", "Less erratic than Lasso on collinear data"],
        cons=["Two regularization hyperparameters to tune", "Requires scaling"],
        assumptions="Linear relationship with scaled inputs.",
        needs_scaling=True,
        recommended_scaler="standard",
        native_importance="coef",
        import_stmt="from sklearn.linear_model import ElasticNet",
        example_code="model = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"alpha": 0.1, "l1_ratio": 0.5, "max_iter": 5000},
    ),
    "KNN Regressor": RegressorMeta(
        name="KNN Regressor",
        short_desc="Non-parametric regressor averaging target values of the K nearest training points.",
        how_it_works="Finds the K closest training samples by distance metric and outputs their uniform or distance-weighted mean target.",
        when_to_use="Low-dimensional smooth nonlinear surfaces with well-scaled features.",
        when_to_avoid="High dimensions, sparse features, or predicting outside the training range (cannot extrapolate).",
        pros=["No parametric assumptions", "Simple and intuitive"],
        cons=["Very sensitive to scaling and noise", "Slow prediction on large data", "No extrapolation"],
        assumptions="Nearby points in scaled feature space have similar target values.",
        needs_scaling=True,
        recommended_scaler="standard",
        native_importance="none",
        import_stmt="from sklearn.neighbors import KNeighborsRegressor",
        example_code="model = KNeighborsRegressor(n_neighbors=5, weights='uniform')\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"n_neighbors": 5, "weights": "uniform", "metric": "minkowski"},
    ),
    "Decision Tree Regressor": RegressorMeta(
        name="Decision Tree Regressor",
        short_desc="Rule-based regression tree predicting the mean target within piecewise regions.",
        how_it_works="Recursively splits features to minimize within-node variance (MSE / MAE) until stopping rules trigger.",
        when_to_use="Interpretable piecewise rules and quick nonlinear checks without feature scaling.",
        when_to_avoid="Smooth continuous trends or unpruned deep trees prone to step-function overfitting.",
        pros=["Scale-invariant", "Interpretable rules", "Captures feature interactions"],
        cons=["Step-like predictions", "High variance / overfits easily", "Cannot extrapolate trends"],
        assumptions="Target can be approximated by axis-aligned rectangular regions.",
        needs_scaling=False,
        recommended_scaler="none",
        native_importance="tree",
        import_stmt="from sklearn.tree import DecisionTreeRegressor",
        example_code="model = DecisionTreeRegressor(max_depth=5, random_state=42)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"max_depth": 5, "criterion": "squared_error", "min_samples_split": 2},
    ),
    "Random Forest Regressor": RegressorMeta(
        name="Random Forest Regressor",
        short_desc="Bagged ensemble of decorrelated regression trees averaging individual predictions.",
        how_it_works="Trains many trees on bootstrap samples with random feature subsets per split and averages their outputs.",
        when_to_use="Strong default baseline for nonlinear tabular regression with mixed scales and outliers.",
        when_to_avoid="Extrapolating linear trends beyond the training target range or ultra-low-latency serving.",
        pros=["High accuracy out of the box", "Robust to outliers and noise", "No scaling required"],
        cons=["Cannot extrapolate beyond training min/max", "Impurity importance can favor high cardinality"],
        assumptions="Averaging diverse trees reduces variance without adding large bias.",
        needs_scaling=False,
        recommended_scaler="none",
        native_importance="tree",
        import_stmt="from sklearn.ensemble import RandomForestRegressor",
        example_code="model = RandomForestRegressor(n_estimators=100, random_state=42)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"n_estimators": 100, "max_depth": 12, "criterion": "squared_error"},
    ),
    "SVR": RegressorMeta(
        name="SVR",
        short_desc="Support Vector Regression fitting a smooth ε-insensitive tube around target values.",
        how_it_works="Ignores errors smaller than ε while penalizing larger deviations by C, using linear or kernel mappings (RBF, Poly).",
        when_to_use="Small-to-medium smooth nonlinear datasets with carefully scaled inputs.",
        when_to_avoid="Very large datasets (quadratic/cubic scaling) or unscaled multi-unit features.",
        pros=["Effective in high-dimensional spaces", "Smooth nonlinear fits with RBF kernel", "Robust to small noise (ε tube)"],
        cons=["Requires scaling and tuning C/epsilon", "Slow on large datasets"],
        assumptions="Smooth functional mapping in kernel space.",
        needs_scaling=True,
        recommended_scaler="standard",
        native_importance="none",
        import_stmt="from sklearn.svm import SVR",
        example_code="model = SVR(C=1.0, epsilon=0.1, kernel='rbf')\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"C": 1.0, "epsilon": 0.1, "kernel": "rbf"},
    ),
    "Gradient Boosting Regressor": RegressorMeta(
        name="Gradient Boosting Regressor",
        short_desc="Sequential boosting ensemble fitting shallow trees to residual error gradients.",
        how_it_works="Builds additive weak trees one by one, each correcting the previous ensemble's negative loss gradient scaled by learning_rate.",
        when_to_use="Structured tabular regression aiming for high predictive accuracy.",
        when_to_avoid="Heavy target noise without careful regularization or strict real-time training limits.",
        pros=["Top-tier accuracy on tabular data", "Handles nonlinear interactions", "No scaling required"],
        cons=["Slower sequential fitting", "Sensitive to learning_rate / max_depth overfitting"],
        assumptions="Target signal is well modeled additively by shallow trees.",
        needs_scaling=False,
        recommended_scaler="none",
        native_importance="tree",
        import_stmt="from sklearn.ensemble import GradientBoostingRegressor",
        example_code="model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
    ),
    "AdaBoost Regressor": RegressorMeta(
        name="AdaBoost Regressor",
        short_desc="Adaptive boosting regressor focusing successive trees on high-error observations.",
        how_it_works="Trains sequential weak regression trees while increasing weights on poorly predicted samples using linear/square/exponential loss.",
        when_to_use="Relatively clean tabular regression datasets.",
        when_to_avoid="Datasets with severe target outliers that destabilize sample weighting.",
        pros=["Simple boosting approach", "No scaling required"],
        cons=["Very sensitive to outliers and noisy targets"],
        assumptions="Weak learners reliably improve over a constant baseline.",
        needs_scaling=False,
        recommended_scaler="none",
        native_importance="tree",
        import_stmt="from sklearn.ensemble import AdaBoostRegressor",
        example_code="model = AdaBoostRegressor(n_estimators=50, learning_rate=1.0, random_state=42)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"n_estimators": 50, "learning_rate": 1.0, "loss": "linear"},
    ),
    "Extra Trees Regressor": RegressorMeta(
        name="Extra Trees Regressor",
        short_desc="Extremely Randomized Trees regressor using random split thresholds.",
        how_it_works="Like Random Forest, but picks split thresholds randomly per feature rather than searching greedily, trading slight bias for lower variance and speed.",
        when_to_use="Noisy continuous tabular regression when faster ensemble fitting is helpful.",
        when_to_avoid="Tiny datasets or tasks requiring extrapolation outside training bounds.",
        pros=["Faster than Random Forest", "Often lowers variance further", "No scaling required"],
        cons=["Slightly higher bias per tree", "No extrapolation"],
        assumptions="Randomly drawn splits approximate smooth response surfaces when averaged.",
        needs_scaling=False,
        recommended_scaler="none",
        native_importance="tree",
        import_stmt="from sklearn.ensemble import ExtraTreesRegressor",
        example_code="model = ExtraTreesRegressor(n_estimators=100, random_state=42)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"n_estimators": 100, "max_depth": 12},
    ),
    "Bagging Regressor": RegressorMeta(
        name="Bagging Regressor",
        short_desc="Bootstrap Aggregating meta-regressor averaging independent copies of a base estimator.",
        how_it_works="Draws bootstrap row samples to fit multiple base regressors (Decision Tree, KNN, or Ridge) and averages predictions.",
        when_to_use="Stabilizing high-variance regressors such as deep trees.",
        when_to_avoid="Low-variance linear models where bagging yields minimal accuracy benefit.",
        pros=["Flexible base estimator selection", "Effective variance reduction", "Parallelizable"],
        cons=["Higher memory footprint", "Reduced single-model interpretability"],
        assumptions="Bootstrap samples represent the true data distribution.",
        needs_scaling=True,
        recommended_scaler="standard",
        native_importance="none",
        import_stmt="from sklearn.ensemble import BaggingRegressor",
        example_code="model = BaggingRegressor(n_estimators=30, max_samples=0.8, random_state=42)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"n_estimators": 30, "max_samples": 0.8, "base_estimator": "Decision Tree"},
    ),
    "Voting Regressor": RegressorMeta(
        name="Voting Regressor",
        short_desc="Averages predictions across diverse regression model families.",
        how_it_works="Trains multiple heterogeneous regressors independently on the same split and returns the unweighted mean prediction.",
        when_to_use="Combining linear extrapolation with nonlinear tree/kernel accuracy when errors are complementary.",
        when_to_avoid="When one poor base model pulls down the ensemble average.",
        pros=["Blends complementary strengths", "Simple and low risk of overfitting"],
        cons=["Slower training than a single model", "Less interpretable"],
        assumptions="Base regressors are individually competitive and reasonably diverse.",
        needs_scaling=True,
        recommended_scaler="standard",
        native_importance="none",
        import_stmt="from sklearn.ensemble import VotingRegressor",
        example_code="model = VotingRegressor([('lr', lr), ('rf', rf), ('svr', svr)])\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        default_params={"base_models": ["Ridge Regression", "Random Forest", "SVR"]},
    ),
    "XGBoost Regressor": RegressorMeta(
        name="XGBoost Regressor",
        short_desc="Extreme Gradient Boosting regressor (optional library) with regularized trees.",
        how_it_works="Optimizes squared error using second-order gradient statistics and L1/L2 leaf regularization.",
        when_to_use="High-performance tabular regression when the optional xgboost package is installed.",
        when_to_avoid="When xgboost is unavailable (use Gradient Boosting Regressor instead).",
        pros=["Strong accuracy and speed", "Built-in regularization"],
        cons=["Optional external dependency", "Requires tuning to avoid overfitting"],
        assumptions="Additive regularized tree structure fits the target well.",
        needs_scaling=False,
        recommended_scaler="none",
        native_importance="tree",
        import_stmt="from xgboost import XGBRegressor",
        example_code="model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=4)\nmodel.fit(X_train, y_train)\ny_pred = model.predict(X_test)",
        optional_dependency="xgboost",
        default_params={"n_estimators": 100, "learning_rate": 0.1, "max_depth": 4},
    ),
}

ALL_REGRESSOR_NAMES: List[str] = list(REGRESSION_REGISTRY.keys())


def _build_base_regressor(name: str, random_state: int) -> Any:
    if name == "Ridge Regression":
        return Ridge(alpha=1.0)
    if name == "Linear Regression":
        return LinearRegression()
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=60, random_state=random_state, n_jobs=-1)
    if name == "KNN":
        return KNeighborsRegressor(n_neighbors=5)
    if name == "SVR":
        return SVR(kernel="rbf")
    if name == "Decision Tree":
        return DecisionTreeRegressor(max_depth=6, random_state=random_state)
    return DecisionTreeRegressor(max_depth=6, random_state=random_state)


def build_regressor(
    algorithm: str,
    params: Optional[Dict[str, Any]] = None,
    random_state: int = RANDOM_STATE,
) -> Any:
    """Instantiate a real Scikit-learn (or optional XGBoost) regressor."""
    if algorithm not in REGRESSION_REGISTRY:
        raise ValueError(f"Unsupported regression algorithm: '{algorithm}'.")

    meta = REGRESSION_REGISTRY[algorithm]
    cfg = dict(meta.default_params)
    if params:
        cfg.update(params)

    if algorithm == "Linear Regression":
        return LinearRegression(fit_intercept=bool(cfg.get("fit_intercept", True)))

    if algorithm == "Polynomial Regression":
        degree = max(1, min(5, int(cfg.get("degree", 2))))
        include_bias = bool(cfg.get("include_bias", False))
        return Pipeline(
            [
                ("poly", PolynomialFeatures(degree=degree, include_bias=include_bias)),
                ("lr", LinearRegression()),
            ]
        )

    if algorithm == "Ridge Regression":
        return Ridge(alpha=float(cfg.get("alpha", 1.0)))

    if algorithm == "Lasso Regression":
        return Lasso(alpha=float(cfg.get("alpha", 0.1)), max_iter=int(cfg.get("max_iter", 5000)), random_state=random_state)

    if algorithm == "ElasticNet":
        return ElasticNet(
            alpha=float(cfg.get("alpha", 0.1)),
            l1_ratio=float(cfg.get("l1_ratio", 0.5)),
            max_iter=int(cfg.get("max_iter", 5000)),
            random_state=random_state,
        )

    if algorithm == "KNN Regressor":
        return KNeighborsRegressor(
            n_neighbors=int(cfg.get("n_neighbors", 5)),
            weights=str(cfg.get("weights", "uniform")),
            metric=str(cfg.get("metric", "minkowski")),
        )

    if algorithm == "Decision Tree Regressor":
        max_d = cfg.get("max_depth", 5)
        max_d = None if (max_d is None or int(max_d) <= 0) else int(max_d)
        return DecisionTreeRegressor(
            max_depth=max_d,
            criterion=str(cfg.get("criterion", "squared_error")),
            min_samples_split=max(2, int(cfg.get("min_samples_split", 2))),
            random_state=random_state,
        )

    if algorithm == "Random Forest Regressor":
        max_d = cfg.get("max_depth", 12)
        max_d = None if (max_d is None or int(max_d) <= 0) else int(max_d)
        return RandomForestRegressor(
            n_estimators=int(cfg.get("n_estimators", 100)),
            max_depth=max_d,
            criterion=str(cfg.get("criterion", "squared_error")),
            random_state=random_state,
            n_jobs=-1,
        )

    if algorithm == "SVR":
        return SVR(
            C=float(cfg.get("C", 1.0)),
            epsilon=float(cfg.get("epsilon", 0.1)),
            kernel=str(cfg.get("kernel", "rbf")),
        )

    if algorithm == "Gradient Boosting Regressor":
        return GradientBoostingRegressor(
            n_estimators=int(cfg.get("n_estimators", 100)),
            learning_rate=float(cfg.get("learning_rate", 0.1)),
            max_depth=int(cfg.get("max_depth", 3)),
            random_state=random_state,
        )

    if algorithm == "AdaBoost Regressor":
        return AdaBoostRegressor(
            n_estimators=int(cfg.get("n_estimators", 50)),
            learning_rate=float(cfg.get("learning_rate", 1.0)),
            loss=str(cfg.get("loss", "linear")),
            random_state=random_state,
        )

    if algorithm == "Extra Trees Regressor":
        max_d = cfg.get("max_depth", 12)
        max_d = None if (max_d is None or int(max_d) <= 0) else int(max_d)
        return ExtraTreesRegressor(
            n_estimators=int(cfg.get("n_estimators", 100)),
            max_depth=max_d,
            random_state=random_state,
            n_jobs=-1,
        )

    if algorithm == "Bagging Regressor":
        base_name = str(cfg.get("base_estimator", "Decision Tree"))
        base = _build_base_regressor(base_name, random_state)
        return BaggingRegressor(
            estimator=base,
            n_estimators=int(cfg.get("n_estimators", 30)),
            max_samples=float(cfg.get("max_samples", 0.8)),
            random_state=random_state,
            n_jobs=-1,
        )

    if algorithm == "Voting Regressor":
        base_models = list(cfg.get("base_models", ["Ridge Regression", "Random Forest", "SVR"]))
        if len(base_models) < 2:
            raise ValueError("Voting Regressor requires at least 2 base estimators.")
        estimators = [(f"m{i}_{m[:3].lower()}", _build_base_regressor(m, random_state)) for i, m in enumerate(base_models)]
        return VotingRegressor(estimators=estimators)

    if algorithm == "XGBoost Regressor":
        if not is_xgboost_available():
            raise ImportError(
                "Optional dependency 'xgboost' is not installed in this environment. "
                "Install it with `pip install xgboost` or select Gradient Boosting Regressor instead."
            )
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=int(cfg.get("n_estimators", 100)),
            learning_rate=float(cfg.get("learning_rate", 0.1)),
            max_depth=int(cfg.get("max_depth", 4)),
            random_state=random_state,
        )

    raise ValueError(f"Unhandled regressor: '{algorithm}'.")
