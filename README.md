# MLVerse — ML Playground

**Learn ML. Experiment with Data. Visualize Algorithms. Understand Models.**

An interactive Machine Learning experimentation, visualization, and learning platform built with Python, Scikit-learn, Plotly, and Streamlit.

## Current Status: Phase 1 Complete

Phase 1 delivers the modular foundation, environment setup, CSV upload & built-in datasets, Dataset Explorer, automatic feature detection, explicit target & manual feature selection, and interactive EDA visualizations.

## Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run automated tests
pytest -v

# 4. Launch the application
streamlit run app.py
```

## Project Structure

- `app.py` — Streamlit application entry point, theme styling, session state, routing.
- `core/` — Data loading, validation, and automatic feature detection engine.
- `components/` — Reusable sidebar, metric cards, dataset preview, and feature selection controls.
- `visualization/` — Interactive Plotly visualizations for EDA.
- `pages/` — Application views (Home Dashboard, Dataset Explorer, Feature Intelligence).
- `utils/` — Constants, registries, and helper utilities.
- `tests/` — Pytest test suite.
- `data/sample_datasets/` — Sample real-world style mixed-type CSV dataset for testing.
