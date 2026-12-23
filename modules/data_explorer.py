import streamlit as st
import pandas as pd
from modules.data_loader import display_safe
from modules.column_roles import semantic_profile


def show_data_explorer(df):

    st.header("Data Explorer")

    numerical = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical = df.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Numerical", len(numerical))
    c4.metric("Categorical", len(categorical))

    preview_tab, schema_tab, stats_tab = st.tabs([
        "Data Preview",
        "Column Information",
        "Descriptive Statistics"
    ])

    with preview_tab:

        row_count = st.number_input(
            "Number of rows to display",
            min_value=1,
            max_value=min(100, len(df)),
            value=min(5, len(df)),
            step=1
        )

        st.subheader("First Rows")

        st.dataframe(
            display_safe(df.head(row_count)),
            width="stretch"
        )

        st.subheader("Last Rows")

        st.dataframe(
            display_safe(df.tail(row_count)),
            width="stretch"
        )

    with schema_tab:

        schema = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null": df.notna().sum().values,
            "Missing": df.isna().sum().values,
            "Unique Values": df.nunique().values
        })

        schema = schema.merge(semantic_profile(df), on="Column", how="left")
        st.caption("Suggested analytical roles are heuristic; stored data types are unchanged.")
        st.dataframe(
            schema,
            hide_index=True,
            width="stretch"
        )

        st.subheader("Numerical Columns")

        st.write(
            ", ".join(map(str, numerical)) or "None"
        )

        st.subheader("Categorical Columns")

        st.write(
            ", ".join(map(str, categorical)) or "None"
        )

    with stats_tab:

        st.subheader("Descriptive Statistics")

        statistics = df.describe(include="all").transpose()

        st.dataframe(
            display_safe(statistics),
            width="stretch"
        )
