# MLVerse — ML Playground

**Learn ML. Experiment with Data. Visualize Algorithms. Understand Models.**

An interactive, end-to-end Machine Learning experimentation, visualization, and learning platform built with **Python**, **Scikit-learn**, **SciPy**, **Pandas**, **NumPy**, **Plotly**, and **Streamlit**.

**Version:** `1.0.0 (Release)` — All 8 Phases Implemented (`19` active workspace modules).

---

## Key Features

### Data Exploration & Leakage-Free Preparation
1. **Home Dashboard** — Platform overview, algorithm/dataset catalogs, active module counts, quick-start actions, and recent session experiments.
2. **Dataset Explorer** — Drag-and-drop CSV upload (auto-delimiter detection for `,`, `;`, `\t`, `|`; UTF-8/UTF-8-BOM/Latin-1/CP1252 decoding; duplicate/whitespace header cleanup; validation guards) plus 12 built-in datasets (`Iris`, `Breast Cancer`, `Wine`, `Digits`, `Synthetic Classification`, `Diabetes`, `California Housing` with offline fallback, `Synthetic Regression`, `Make Blobs`, `Make Moons`, `Make Circles`, and `sample_customers.csv`). Interactive preview, schema summaries, missing/duplicate inspector, histograms, box plots, correlation heatmaps, scatter explorer, and class imbalance checks.
3. **Data Preprocessing Center** — Reusable Scikit-learn `ColumnTransformer` + `Pipeline` strictly fitted on `X_train` to prevent data leakage. Supports missing-value imputation (`mean`, `median`, `most_frequent`, `constant`), duplicate removal before splitting, encoding (`OneHotEncoder`, `OrdinalEncoder`), scaling (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, or none), stratified train/test splitting, IQR outlier inspection, and before-vs-after visual comparisons.
4. **Feature Intelligence Center** — Automatic semantic column detection (numerical, categorical, boolean, datetime, empty, constant, duplicate, ID-like, high-cardinality, leakage risk), algorithm-specific recommendations (`Recommended` / `Neutral` / `Excluded`) with technical rationale, manual selection controls (search, select all/none, restore recommendations), leakage-free Filter/Wrapper/Embedded feature selection (`VarianceThreshold`, `Correlation`, `Mutual Information`, `ANOVA F-test`, `Chi-Square`, `RFE`, `RFECV`, `L1`, `Tree-based`), mapped feature importance, and fair A/B/C comparison experiments.

### Interactive Model Playgrounds & Visual Explorers
5. **Classification Playground** — All 15 classification algorithms (`Logistic Regression`, `K-Nearest Neighbors`, `Support Vector Machine`, `Decision Tree`, `Random Forest`, `Gaussian Naive Bayes`, `Multinomial Naive Bayes`, `Bernoulli Naive Bayes`, `Gradient Boosting`, `AdaBoost`, `Extra Trees`, `Bagging Classifier`, `Voting Classifier`, `Stacking Classifier`, and optional `XGBoost`). Binary & multiclass metrics (Accuracy, Precision, Recall, F1, ROC-AUC), confusion matrix (counts & normalized %), ROC & Precision-Recall curves, classification report, predictions table, timing, and mapped feature importance.
6. **Regression Playground** — All 15 regression algorithms (`Linear Regression`, `Polynomial Regression`, `Ridge Regression`, `Lasso Regression`, `ElasticNet`, `KNN Regressor`, `Decision Tree Regressor`, `Random Forest Regressor`, `SVR`, `Gradient Boosting Regressor`, `AdaBoost Regressor`, `Extra Trees Regressor`, `Bagging Regressor`, `Voting Regressor`, and optional `XGBoost Regressor`). MAE, MSE, RMSE, R², Actual vs Predicted, Residual Plot, Residual Distribution, honest 1D regression curves, feature importance, and multi-model comparison.
7. **Clustering Playground** — Strictly unsupervised `K-Means`, `DBSCAN`, `Agglomerative Clustering`, and `Hierarchical Clustering` (SciPy linkage dendrogram). Internal metrics only (`Silhouette`, `Davies-Bouldin`, `Calinski-Harabasz`, `Inertia`), noise point diagnostics, K-Means Elbow & Silhouette curves, and cluster visualizations.
8. **Dimensionality Reduction** — `PCA`, `t-SNE`, and `Truncated SVD` with 2D & 3D projections, explained/cumulative variance charts, explicit information loss %, component loadings, and KL divergence tracking (`t-SNE` `max_iter ≥ 300`).
9. **Ensemble Learning Playground** — Compare `Voting`, `Bagging`, `Random Forest`, `Extra Trees`, `AdaBoost`, `Gradient Boosting`, `Stacking`, and optional `XGBoost` directly against individual base estimators on identical splits for both classification and regression.
10. **Decision Boundary Explorer** — Standalone 2D decision region explorer supporting exact two-feature plots and clearly labeled PCA 2D projections (with misclassified test samples highlighted).
11. **Regression Curve Explorer** — Standalone 1D regression curve explorer with previous-vs-current run comparison.

### Analysis, Learning, History & Export
12. **Hyperparameter Impact Analyzer** — Single-parameter sweeps across real models on identical splits with Train vs Test score and training-time charts.
13. **Algorithm Comparison** — Unified benchmarking across Classification, Regression, and Clustering with selectable ranking metrics.
14. **Overfitting & Underfitting Lab** — Model complexity curves and cross-validated leakage-free learning curves on active or synthetic sandbox datasets (adjustable size & noise).
15. **Feature Importance Explorer** — Native linear coefficients, tree impurity importance, and held-out permutation importance accurately mapped back to original columns.
16. **Algorithm Recommendation** — Dataset-driven shortlist with rationale, scaling guidance, and limitations (never claiming a universal winner).
17. **ML Learning Center** — Encyclopedia covering intuition, math foundations, assumptions, pros/cons, common mistakes, real-world uses, and Scikit-learn code examples for every implemented algorithm, plus a practical selection guide.
18. **Experiment History** — Automatic session-state experiment logging (`EXP-001`, ...), task/dataset filtering, side-by-side comparison, and CSV export.
19. **Model Export Center** — Download full fitted Scikit-learn `Pipeline` objects via `joblib` (classification, regression, and `K-Means` clustering), predictions/assignments (`.csv`), and metadata (`.json`) with reload snippets and explicit security warnings.

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install core dependencies
pip install -r requirements.txt

# (Optional) Install XGBoost to enable optional XGBoost classifiers/regressors
pip install xgboost

# 3. Run the complete automated test suite
pytest -v

# 4. Launch MLVerse
streamlit run app.py
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
streamlit run app.py
```

---

## Dependencies

Core requirements are pinned safely in `requirements.txt`:
- **Web UI:** `streamlit>=1.36.0,<2.0.0`
- **Data & Math:** `pandas>=2.1.0,<3.0.0`, `numpy>=1.26.0,<3.0.0`, `scipy>=1.11.0,<2.0.0`
- **Machine Learning:** `scikit-learn>=1.4.0,<2.0.0`, `joblib>=1.3.0,<2.0.0`
- **Visualization:** `plotly>=5.20.0,<6.0.0`, `matplotlib>=3.8.0,<4.0.0`, `seaborn>=0.13.0,<1.0.0`
- **Testing:** `pytest>=8.0.0,<9.0.0`
- **Optional:** `xgboost` (gracefully skipped with clear warnings when not installed)

---

## Project Structure

```text
MLVerse/
├── app.py                          # Entry point, theme CSS, session state & routing
├── requirements.txt                # Stable dependency constraints
├── .streamlit/config.toml          # Streamlit configuration (custom sidebar nav)
├── core/
│   ├── data_loader.py              # CSV parser & 12 built-in datasets
│   ├── validation.py               # Upload, DataFrame & leakage validation
│   ├── feature_analyzer.py         # Automatic semantic type & quality profiling
│   ├── preprocessing.py            # Leakage-free ColumnTransformer / Pipeline engine
│   ├── feature_selector.py         # Algorithm recommendations & Filter/Wrapper/Embedded selectors
│   ├── feature_importance.py       # Native + permutation importance & A/B/C comparison
│   ├── model_factory.py            # 15 classification models & metadata
│   ├── evaluation.py               # Classification metrics, curves & evaluation
│   ├── regression_factory.py       # 15 regression models & metadata
│   ├── regression_evaluation.py    # Regression metrics & comparison
│   ├── clustering.py               # K-Means, DBSCAN, Agglomerative & Hierarchical
│   ├── dimensionality_reduction.py # PCA, t-SNE & Truncated SVD
│   ├── ensemble.py                 # Ensemble vs base estimator benchmarking
│   ├── model_analysis.py           # HP sweeps, unified comparison & CV learning curves
│   ├── recommendation.py           # Heuristic dataset-based algorithm recommender
│   ├── experiment_manager.py       # Session-state experiment history & CSV export
│   ├── learning_content.py         # Learning Center encyclopedia & selection guide
│   └── model_export.py             # Joblib pipeline, CSV predictions & JSON metadata export
├── pages/                          # 19 Streamlit views (plus upcoming.py fallback)
├── components/                     # Reusable sidebar, KPI cards, dataset & feature widgets
├── visualization/                  # Modular Plotly chart builders
├── utils/                          # Constants, registries, palettes & helpers
├── data/sample_datasets/           # Local mixed-type CSV (sample_customers.csv)
└── tests/                          # Comprehensive pytest suite (Phases 1–8)
```

---

## Capturing Screenshots (Optional)

To add screenshots to your repository documentation:
1. Run `streamlit run app.py` and open `http://127.0.0.1:8501`.
2. Switch between **Dark** and **Light** themes using the sidebar toggle.
3. Save captures under `docs/screenshots/` (e.g., `home.png`, `dataset_explorer.png`, `classification.png`, `decision_boundary.png`, `regression.png`, `clustering.png`, `learning_center.png`) and link them using standard Markdown `![Caption](docs/screenshots/home.png)`.

---

## Security & Known Limitations

- **Pickle / Joblib Security:** Serialized `.joblib` files can execute arbitrary code when deserialized. **Never load `.joblib` or `.pkl` files from untrusted or unverified sources.**
- **Optional `xgboost`:** Disabled gracefully unless installed via `pip install xgboost`.
- **Offline `California Housing`:** Requires internet access on first fetch; when offline, MLVerse falls back to a local synthetic housing-style regression dataset with an explicit warning.
- **Session-Based History:** Experiment history is stored safely in Streamlit session state (up to 200 records) and resets when the browser session restarts; export to CSV to persist runs.
- **Transductive Clustering:** `DBSCAN`, `Agglomerative Clustering`, and `Hierarchical Clustering` do not expose `.predict()` on unseen points, so only assignments and metadata are exported; `K-Means` exports a full `.joblib` Pipeline.
- **Minor Scikit-learn 1.9 Deprecation Notices:** `SVC(probability=True)` emits a `FutureWarning` scheduled for removal in scikit-learn `1.11` (all tests and functionality pass).
 