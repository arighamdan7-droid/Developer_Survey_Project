import streamlit as st
import pandas as pd
import plotly.express as px

from modules.data_loader import display_safe
from modules.column_roles import analysis_columns
from modules.filters import (
    filtered_dataset,
    numeric_columns,
    numeric_values
)


from modules.analytics import frequency_table, group_table, statistics_table


def descriptive_statistics(df):

    columns = numeric_columns(df)

    if not columns:
        st.info("No numerical columns detected.")
        return

    selected = st.multiselect(
        "Select numerical columns",
        columns,
        default=columns,
        key="eda_statistics_columns"
    )

    if selected:
        st.dataframe(statistics_table(df, selected), hide_index=True, width="stretch")

    st.caption(
        "Sample standard deviation is used. "
        "Missing and non-finite values are excluded."
    )


def frequency_analysis(df):

    eligible = analysis_columns(df)
    if not eligible:
        st.info("No analytical columns available.")
        return
    column = st.selectbox(
        "Frequency column",
        eligible,
        key="eda_freq_column"
    )

    multi = st.checkbox(
        "Split multiple choices by semicolon",
        key="eda_freq_multi"
    )

    result, denominator = frequency_table(df[column], multi)

    st.metric("Non-missing responses", denominator)

    st.dataframe(
        result,
        hide_index=True,
        width="stretch"
    )

    if multi:
        st.caption(
            "Percentages represent respondents. "
            "Their total may exceed 100%."
        )

    if not result.empty:

        fig = px.bar(
            result.head(15),
            x="Count",
            y="Category",
            orientation="h",
            title=f"Top responses: {column}"
        )

        fig.update_layout(
            template="plotly_white",
            yaxis={"autorange": "reversed"}
        )

        st.plotly_chart(fig, width="stretch")


def group_analysis(df):

    eligible = analysis_columns(df)
    if not eligible:
        st.info("No analytical columns available.")
        return
    group = st.selectbox(
        "Group by column",
        eligible,
        key="eda_group"
    )

    numbers = [
        column for column in numeric_columns(df)
        if column != group
    ]

    metric = st.selectbox(
        "Measurement",
        [None] + numbers,
        format_func=lambda value: (
            "Count rows" if value is None else str(value)
        )
    )

    aggregation = "Mean"

    if metric is not None:

        aggregation = st.selectbox(
            "Aggregation",
            [
                "Mean", "Median", "Sum", "Min",
                "Max", "Count", "Std"
            ],
            key="eda_aggregation"
        )

    include_missing = st.checkbox("Include missing group labels", key="eda_group_missing")
    source = df if include_missing else df.loc[df[group].notna()]
    result = group_table(source, group, metric, aggregation)
    counts = group_table(source, group, metric, "Count").rename(columns={"Value": "Valid N"})
    result = result.merge(counts, on="Group", how="left")
    min_count = st.number_input("Minimum valid observations per group", min_value=1, value=1, step=1)
    result = result.loc[result["Valid N"] >= min_count].sort_values("Value", ascending=False)
    st.dataframe(display_safe(result), hide_index=True, width="stretch")
    if not result.empty:
        top = st.slider("Maximum categories in chart", 3, 30, 15, key="eda_group_top")
        visible = result.dropna(subset=["Value"]).head(top).copy()
        visible["Group"] = visible["Group"].fillna("(Missing)")
        if not visible.empty:
            fig = px.bar(visible, x="Value", y="Group", orientation="h",
                         hover_data=["Valid N"],
                         title=f"{'Row count' if metric is None else aggregation + ' of ' + metric} by {group}")
            fig.update_layout(template="plotly_white", yaxis={"autorange": "reversed"})
            st.plotly_chart(fig, width="stretch", key="eda_group_chart")
    st.caption("Missing measurement values are excluded from numerical aggregations. Valid N is the number of contributing records.")


def relationship_analysis(df):

    numbers = numeric_columns(df)

    st.subheader("Correlation Analysis")

    if len(numbers) >= 2:

        selected = st.multiselect(
            "Select columns for correlation",
            numbers,
            default=numbers[:8],
            key="eda_correlation_columns"
        )

        method = st.selectbox(
            "Correlation method",
            ["pearson", "spearman"],
            key="eda_correlation_method"
        )

        if len(selected) >= 2:

            matrix = df[selected].apply(numeric_values)

            correlation = matrix.corr(
                method=method,
                min_periods=2
            )

            st.dataframe(
                correlation.round(3),
                width="stretch"
            )

            fig = px.imshow(
                correlation,
                zmin=-1,
                zmax=1,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                aspect="auto"
            )

            st.plotly_chart(fig, width="stretch")

            valid = matrix.notna().astype(int)

            st.write("Pairwise valid observations")

            st.dataframe(
                valid.T.dot(valid),
                width="stretch"
            )

    else:

        st.info(
            "At least two numerical columns are needed."
        )

    st.caption(
        "Correlation does not imply causation. "
        "Avoid including identifiers."
    )

    st.divider()
    st.subheader("Cross-Tabulation")

    eligible = analysis_columns(df)
    if len(eligible) < 2:
        st.info("At least two columns are required.")
        return

    x = st.selectbox(
        "First column",
        eligible,
        key="cross_x"
    )

    y = st.selectbox(
        "Second column",
        [column for column in eligible if column != x],
        key="cross_y"
    )

    if df[x].nunique() > 100 or df[y].nunique() > 100:

        st.warning(
            "Choose columns with fewer unique categories."
        )

    else:

        pair = df[[x, y]].dropna()

        cross = pd.crosstab(pair[x].astype("string"), pair[y].astype("string"))
        mode = st.radio("Table measure", ["Counts", "Row percentages", "Column percentages"],
                        horizontal=True, key="cross_mode")
        if mode == "Row percentages":
            shown = cross.div(cross.sum(axis=1), axis=0) * 100
        elif mode == "Column percentages":
            shown = cross.div(cross.sum(axis=0), axis=1) * 100
        else:
            shown = cross
        st.dataframe(shown.round(2), width="stretch")
        st.caption(f"Valid paired responses: {len(pair):,}.")
        if not cross.empty:
            st.dataframe(cross.sum(axis=1).rename("Valid N"), width="stretch")
            if max(cross.shape) <= 30:
                fig = px.imshow(shown.round(2), aspect="auto", color_continuous_scale="Blues",
                                labels={"x": y, "y": x, "color": mode},
                                title=f"{mode}: {x} vs {y}")
                st.plotly_chart(fig, width="stretch", key="eda_cross_chart")


def show_eda():

    st.header("Exploratory Data Analysis")

    df = filtered_dataset("eda")

    if df.empty:
        st.warning("No records match the selected filters.")
        return

    titles = [
        "Descriptive Statistics",
        "Frequency Distribution",
        "Group-by & Aggregation",
        "Relationships"
    ]

    tabs = st.tabs(titles)

    with tabs[0]:
        descriptive_statistics(df)

    with tabs[1]:
        frequency_analysis(df)

    with tabs[2]:
        group_analysis(df)

    with tabs[3]:
        relationship_analysis(df)

