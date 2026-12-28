"""Experiment History page (Phase 7) — safe session-state tracking & CSV export."""

from __future__ import annotations

import streamlit as st

from components.metric_cards import render_kpi_row, render_page_header
from core.experiment_manager import experiments_to_dataframe, export_experiments_csv_bytes


def render() -> None:
    """Render session Experiment History viewer, filter, compare, and CSV export."""
    render_page_header(
        title="Experiment History",
        subtitle="Review, filter, compare, and export real experiment runs logged during your current session.",
        badge="Learning & History",
    )

    experiments = st.session_state.get("experiments", [])
    if not experiments:
        st.info(
            "No experiments have been logged yet in this session. "
            "Train a model in **Classification Playground**, **Regression Playground**, **Ensemble Learning**, "
            "**Hyperparameter Impact Analyzer**, or **Algorithm Comparison** to populate history automatically."
        )
        return

    df = experiments_to_dataframe(experiments)
    tasks = sorted(df["Task"].dropna().unique().tolist()) if "Task" in df.columns else []

    render_kpi_row(
        [
            ("Logged Experiments", str(len(df)), "Stored safely in session state"),
            ("Datasets Tested", str(df["Dataset"].nunique()) if "Dataset" in df.columns else "0", "Unique sources"),
            ("Task Types", str(len(tasks)), ", ".join(tasks) if tasks else "—"),
            ("Algorithms Tried", str(df["Algorithm"].nunique()) if "Algorithm" in df.columns else "0", "Unique entries"),
        ]
    )

    c_f1, c_f2, c_dl, c_clr = st.columns([1.4, 1.4, 1.2, 1.0])
    task_filter = c_f1.multiselect("Filter by task", options=tasks, default=tasks, key="hist_task_filter")
    ds_opts = sorted(df["Dataset"].dropna().unique().tolist()) if "Dataset" in df.columns else []
    ds_filter = c_f2.multiselect("Filter by dataset", options=ds_opts, default=ds_opts, key="hist_ds_filter")

    filtered = df.copy()
    if task_filter and "Task" in filtered.columns:
        filtered = filtered[filtered["Task"].isin(task_filter)]
    if ds_filter and "Dataset" in filtered.columns:
        filtered = filtered[filtered["Dataset"].isin(ds_filter)]

    c_dl.download_button(
        "⬇️ Export CSV",
        data=export_experiments_csv_bytes(experiments),
        file_name="mlverse_experiment_history.csv",
        mime="text/csv",
        width="stretch",
        key="hist_export_csv",
    )
    if c_clr.button("Clear History", width="stretch", key="hist_clear_btn"):
        st.session_state["experiments"] = []
        st.rerun()

    st.dataframe(filtered, width="stretch", hide_index=True)

    if len(filtered) >= 2 and "Primary Score" in filtered.columns:
        with st.expander("Compare Two Logged Experiments"):
            ids = filtered["Experiment ID"].tolist()
            p1, p2 = st.columns(2)
            id_a = p1.selectbox("Experiment A", options=ids, index=0, key="hist_cmp_a")
            id_b = p2.selectbox("Experiment B", options=ids, index=min(1, len(ids) - 1), key="hist_cmp_b")
            row_a = filtered[filtered["Experiment ID"] == id_a].iloc[0]
            row_b = filtered[filtered["Experiment ID"] == id_b].iloc[0]
            st.dataframe(filtered[filtered["Experiment ID"].isin([id_a, id_b])], width="stretch", hide_index=True)
            st.caption(
                f"Comparing **{row_a['Algorithm']}** ({row_a['Primary Metric']}={row_a['Primary Score']}) "
                f"vs **{row_b['Algorithm']}** ({row_b['Primary Metric']}={row_b['Primary Score']}). "
                "Verify both experiments used the same dataset, target, and split before interpreting differences."
            )
