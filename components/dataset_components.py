"""Reusable dataset preview and statistical summary components."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.feature_analyzer import DatasetProfile
from utils.constants import MAX_PREVIEW_ROWS
from utils.helpers import dataframe_memory_bytes, format_bytes


def render_dataset_preview(df: pd.DataFrame) -> None:
    """Interactive preview table with row count slider and column filter."""
    max_rows = min(len(df), MAX_PREVIEW_ROWS)
    default_rows = min(15, max_rows)

    c1, c2 = st.columns([2, 3])
    with c1:
        n_rows = st.slider(
            "Rows to preview",
            min_value=1 if max_rows >= 1 else 0,
            max_value=max(1, max_rows),
            value=max(1, default_rows),
            key="preview_row_slider",
        )
    with c2:
        mode = st.radio(
            "Sample mode",
            options=["Head", "Tail", "Random sample"],
            horizontal=True,
            key="preview_mode_radio",
        )

    if mode == "Head":
        preview_df = df.head(n_rows)
    elif mode == "Tail":
        preview_df = df.tail(n_rows)
    else:
        preview_df = df.sample(n=min(n_rows, len(df)), random_state=42)

    st.dataframe(preview_df, width="stretch", height=min(420, 42 + 35 * len(preview_df)))
    st.caption(
        f"Showing {len(preview_df):,} of {len(df):,} rows · {len(df.columns)} columns · "
        f"Memory footprint: {format_bytes(dataframe_memory_bytes(df))}"
    )


def render_column_summary_tables(df: pd.DataFrame, profile: DatasetProfile) -> None:
    """Display numerical and categorical statistical summaries plus column metadata."""
    tab_schema, tab_num, tab_cat, tab_missing = st.tabs(
        ["Column Overview", "Numerical Summary", "Categorical Summary", "Missing & Duplicates"]
    )

    with tab_schema:
        schema_rows = []
        for cp in profile.column_profiles:
            schema_rows.append(
                {
                    "Column": cp.name,
                    "Detected Type": cp.detected_type.title(),
                    "Pandas Dtype": cp.raw_dtype,
                    "Non-Null": profile.n_rows - cp.missing_count,
                    "Missing": cp.missing_count,
                    "Missing %": cp.missing_pct,
                    "Unique": cp.unique_count,
                    "Unique %": round(cp.unique_ratio * 100, 1),
                    "Quality Flags": ", ".join(cp.flags) if cp.flags else "Clean",
                }
            )
        st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)

    with tab_num:
        num_cols = [c for c in profile.numerical_cols if c in df.columns]
        if num_cols:
            desc = df[num_cols].describe().T
            desc["skewness"] = df[num_cols].skew(numeric_only=True)
            desc["median"] = df[num_cols].median(numeric_only=True)
            st.dataframe(desc.round(4), width="stretch")
        else:
            st.info("No numerical columns detected in this dataset.")

    with tab_cat:
        cat_cols = [c for c in (profile.categorical_cols + profile.boolean_cols) if c in df.columns]
        if cat_cols:
            cat_rows = []
            for col in cat_cols:
                vc = df[col].dropna().astype(str).value_counts()
                top_val = vc.index[0] if not vc.empty else "—"
                top_freq = int(vc.iloc[0]) if not vc.empty else 0
                top_pct = round(top_freq / max(len(df[col].dropna()), 1) * 100, 1)
                cat_rows.append(
                    {
                        "Column": col,
                        "Unique Categories": int(df[col].nunique(dropna=True)),
                        "Missing": int(df[col].isna().sum()),
                        "Most Frequent": top_val,
                        "Top Count": top_freq,
                        "Top %": top_pct,
                    }
                )
            st.dataframe(pd.DataFrame(cat_rows), width="stretch", hide_index=True)
        else:
            st.info("No categorical or boolean columns detected in this dataset.")

    with tab_missing:
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Total Missing Cells", f"{profile.total_missing_cells:,}", f"{profile.total_missing_pct:.2f}% of all cells")
        with c2:
            st.metric("Exact Duplicate Rows", f"{profile.n_duplicates_rows:,}")

        missing_series = df.isna().sum()
        missing_series = missing_series[missing_series > 0].sort_values(ascending=False)
        if not missing_series.empty:
            miss_df = pd.DataFrame(
                {
                    "Column": missing_series.index,
                    "Missing Count": missing_series.values,
                    "Missing %": (missing_series.values / max(len(df), 1) * 100).round(2),
                }
            )
            st.dataframe(miss_df, width="stretch", hide_index=True)
        else:
            st.success("No missing values detected in any column.")

        if profile.n_duplicates_rows > 0:
            with st.expander(f"Inspect duplicate rows ({profile.n_duplicates_rows})"):
                st.dataframe(df[df.duplicated(keep=False)].head(50), width="stretch")
